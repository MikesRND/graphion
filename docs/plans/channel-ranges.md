# Implementation plan for channel ranges in connections

**Implemented.** Commits `83661bd` and `a529e04` implement selection and assembly.
The follow-up adopts the approved [S4 wording](../model-semantics.md#s4-hierarchy)
and specifies whole-port coverage and query diagnostics.

This plan answers a feature request to slice and assemble channels in
connections. It adds two things to the Python/NumPy frame Implementation Profile:

1. **Selection.** A connection can give its destination a contiguous range of
   its source's leading axis.
2. **Assembly.** A composite can declare one boundary Out as built from its
   children's outputs over disjoint ranges, in one buffer and without copies.

Both are recorded as connection records, so the wiring a reviewer reads is the
wiring the runtime uses. Ordinary blocks are unchanged: they still read
`self.x` and write `self.y`. [Graphion charter](../CHARTER.md)

## Behavior before implementation

A probe against `main` at `e2a8be8` confirmed the three limits in the request.

| Attempt | Result |
|---|---|
| Bind two children's outputs into slices of the owner's own Out | `StorageError: storage overlaps` between the owner's Out and the child's Out |
| Record a second forwarding connection into one boundary Out | `WiringError: destination already has a source` |
| Read the owner's Out inside its setup body to slice it | `UnavailablePortError`; the Out is allocated after the body |

At that revision, splits needed a copying block and joins copied their children's
results in `process()`. `MultiChannelDDC` used one Out per band. [MultiChannelDDC](../../examples/blocks/multichannel_ddc.py)

## Decisions

These were settled in design review. Each has a consequence for the steps below.

| Decision | Reason |
|---|---|
| Selection is an argument to `connect()`, not a block | A range moves no data, so there is nothing to run or schedule. |
| Assembly is one `assemble_output()` call, not several `connect()` calls | The mapping is recorded atomically, and literal gaps and overlaps are rejected in the call. |
| Each contribution is still one connection record | Connections stay the single authority for runtime lookup and diagrams. |
| Ranges apply to the leading axis and preserve rank | Rank does not identify a channel axis: `ErrorCounter.errors` is `Out(C)`. A leading-axis range is always a read-only view of the source's storage, with no copy, whatever its layout. |
| Bounds are non-negative integers or exact expressions over `C` and `N` | A branch that contributes `C` rows cannot be written with literals. |
| Symbolic bounds use the ctx of the owner that records the connection | That ctx is stored before any descendant resolves a declaration. |
| The assembled buffer's width comes from the resolved ranges | The boundary's own axes may depend on its children, so they are checked at their usual point. |
| The buffer is allocated when the first contributing producer resolves | Producers get final storage at local setup, and forwarding needs no change. |
| `resolve_endpoint()` depends on topology alone | It must keep working before setup without evaluating a range. It raises whenever a path crosses an assembled Out. |
| `resolve_sources()` answers exactly or refuses | A candidate list with unknown ranges would be read as fact. `describe()` already reports declared bounds before setup. |
| Self-wiring is decided on integer row intervals and raises `WiringError` | Literal and symbolic spellings get the same outcome. Byte overlap misses empty arrays: two overlapping row ranges of a `(4, 0)` array share no memory. |
| Schema version 3 is defined in full in step 1 | Description consumers migrate once. |
| Model Semantics S1 is unchanged | The shared model has no arrays or channels. The range belongs to the NumPy profile. |
| No routing block, port arrays or assembly onto a child In in this plan | See [Deferred](#deferred). |

## Authoring surface

```python
def build(self):
    self.left = self.child("left", Stage())
    self.right = self.child("right", Stage())

    self.connect(self, "x", self.left, "x", channels=slice(0, 2))
    self.connect(self, "x", self.right, "x", channels=slice(2, 4))

    self.assemble_output(
        "y",
        [
            (self.left, "y", slice(0, 2)),
            (self.right, "y", slice(2, 4)),
        ],
    )


def setup(self, ctx):
    for stage in self.children.values():
        stage.setup(ctx.replace(channels=2))


def process(self):
    self.left.run()
    self.right.run()
```

A range that follows the channel count uses the existing size tokens:

```python
self.assemble_output("bands", [(ddc, "y", slice(i * C, (i + 1) * C)) for i, ddc in enumerate(branches)])
```

## One wiring authority, two stopping points

Every use of the wiring reads the same recorded edges and must agree on row
offsets. Two uses stop at different places once assembly exists:

- **Binding** stops at storage: a direct producer's export, an external input
  slot, or the nearest assembled Out's cached export.
- **Inspection** continues through assembled Outs to the direct producers.

Binding and inspection share the recorded path. The regression test reads
values through a bound reader and checks that `resolve_sources()` identifies
the producer and row of each value. [Connection tests](../../tests/test_connections.py)

## 1. Channel selection on `connect()`

`connect()` gains one keyword-only argument, `channels`, default `None`. The
destination reads `source[start:stop]` on the leading axis. All three existing
[connection patterns](../reference/ports-and-connections.md#recording-a-connection)
accept it.

### Recording

In [`connect()`](../../src/graphion/profile/numpy_frame/block.py):

- Accept a `slice` whose step is `None`. Each bound is a non-negative integer
  (not a bool) or an exact dimension expression built from `C`, `N` and exact
  numbers. Reject open ends, negative bounds, steps and expressions that
  reference a Param. Build bodies read Param values directly, so they pass integers.
- Reject a literal range whose start is not below its stop.
- Reject a range on a zero-axis source.
- Raise `WiringError` for each rejection and leave the records unchanged.

The connection record gains `source_channels` and `destination_channels`
attributes, each `None` or the recorded `slice`. Selection sets
`source_channels`. Step 2 sets `destination_channels`.

### Resolution and checks

- Resolve an owner's ranges once, after its ctx is stored and before its author
  setup body runs ([setup](../../src/graphion/profile/numpy_frame/block.py)).
  A bound that does not resolve to a non-negative integer, or an empty resolved
  range, raises `SetupError` naming the connection.
- In [`_configure_connections()`](../../src/graphion/profile/numpy_frame/block.py),
  require `stop <= source_shape[0]`, then compare the destination shape with
  `(stop - start, *source_shape[1:])`. Dtypes must still match exactly. Raise
  `ShapeError` or `DtypeError` with the existing connection label plus the range.

The owner sets up a child whose channel count differs with
`ctx.replace(channels=...)`, as it already does for derived contexts.

### Binding

Run paths do not change. Views are made at setup and at input binding only.

- Endpoint resolution carries a composed range. Walking from a reader toward its
  terminal, each ranged edge adds its start to the offset and keeps the reader's
  length. [`storage_endpoint()`](../../src/graphion/profile/numpy_frame/_wiring.py)
- In [`_finalize_tree()`](../../src/graphion/profile/numpy_frame/block.py),
  a ranged reader gets `export[start:stop]`. Readers with the same terminal and
  the same composed range share one view object.
- A sliced reader of an external input that is still unassigned at root setup
  stays missing. Its range is recorded with the slot's readers, and its view is
  made on the first successful bind.
- In [`_bind_input()`](../../src/graphion/profile/numpy_frame/block.py),
  build every affected reader's view first, then switch all of them. A rejected
  bind, first or later, keeps every reader's previous state, including readers
  behind another composite.
- A ranged forwarding connection gives the boundary Out a read-only view of the
  range.
- The guarantee is a read-only view with no copy, not contiguity. It holds when
  the source is a strided external input or a supplied output with a stepped,
  reversed or transposed layout. Whether the view is contiguous follows from the
  source's layout, whoever allocated it.

A range adds a reader, never a writer, so
[overlap validation](../reference/storage-and-lifetime.md#tree-wide-overlap-validation)
is unchanged.

One cost to record: a host that rebinds a sliced external input to a different
array creates one view per distinct range on each rebind. Refilling the same
array creates none.

### Description schema version 3

Step 1 defines the whole version 3 vocabulary, including the parts only step 2
emits. [Description schema](../reference/introspection.md#description-schema)

- Both endpoints of a connection gain a `channels` key: `null`, or
  `{"start": d, "stop": d}` using the existing dimension records. Bounds are
  reported in declared form until the owner's local setup succeeds, and as
  resolved integers after it. A destination's `channels` is `null` until step 2.
- `channels` joins the `unresolved` facts, reported once per owner that still
  has symbolic bounds.
- `assembled_output` joins the storage roles. It is not emitted until step 2.
- Update the JSON fixture, the three tests that assert version 2, and the BER
  diagram, which rejects every other version today.
  [BER diagram](../../examples/ber/diagram.py)

### Topology queries

`resolve_endpoint()` keeps its contract and return value. Step 1 changes nothing
it can observe: a selection-only path always has one terminal.
[Topology queries](../reference/introspection.md#topology-queries)

`resolve_sources(root, block, port, *, channels=None)` is new. It returns one
record per contributing terminal, in the order of the queried rows:

| Field | Value |
|---|---|
| `block`, `port` | The terminal: a direct producer's Out, or an external In of the selected scope. |
| `channels` | The rows of the queried port that this terminal supplies, as `(start, stop)`, or `None` for the whole port. |
| `source_channels` | The rows of the terminal that are read, as `(start, stop)`, or `None` for the whole terminal. |

- `channels=` restricts the query to a literal range of the queried port.
  A query extending beyond that port raises `WiringError`. Each coordinate
  field is `None` for full coverage of its respective port, including when
  the caller explicitly requests its full width.
- The result is exact. It needs both the mapping and the bounds: every range on
  the path must be resolved, and a `channels=` query must be provably in bounds.
  A literal query on `Out(C, N)` cannot be checked before that port's local
  setup. When the declarations and cached specs cannot establish the answer,
  raise `SetupError` naming what is unresolved.
- A path with no ranges resolves before setup, as `resolve_endpoint()` does.
- A literal range resolves before setup only when the size it selects from is
  also known: from a literal declared leading axis, from a cached spec, or from
  an enclosing literal range that is itself provably in bounds on its source.
  Otherwise the range cannot be shown to be in bounds, and composing it could
  report rows that do not exist. A literal `x[0:2]` resolves on `Out(4, N)`,
  where the four-row extent is known. On `Out(C, N)` it refuses until `C` is known.
- Placement also proves widths. A resolved tiling gives an assembled
  boundary its width, and a whole-output placement gives a contribution the
  width of its slot, for whole and partial queries. The slot width reaches the
  direct producer through whole forwarding, so querying the assembled Out, the
  producer or one of its readers gives the same records. Only placements inside
  the selected subtree count. Setup checks each width against the resolved
  declaration, so every tree that sets up gets the same records before and
  after setup.
- Subtree and port validation match `resolve_endpoint()`.

After step 1 it returns exactly one record.

### Acceptance

- A sliced input shares memory with the producer's buffer, is read-only and sees
  the producer's next run without a copy.
- A sliced reader of a strided external input, and of a producer whose supplied
  output is stepped, shares memory with that storage and makes no copy.
- Two readers of the same range receive the identical view object.
- Ranges compose through two hierarchy levels and through boundary forwarding.
- Rebinding a sliced external input is atomic for every reader.
- A failed first bind of an unassigned sliced input leaves every reader missing.
  A following valid bind reaches all of them, including nested readers that share
  a range.
- Out-of-bounds, empty, stepped, open-ended and negative ranges are rejected with
  the error named above. Negative tests wrap the bad argument in `misuse()`.
- `C`-relative bounds resolve against the recording owner's ctx.
- The description reports declared bounds before setup and resolved bounds after.
- `resolve_sources()` reports the producer and rows a sliced reader's values come
  from, refuses an unresolved path with `SetupError`, and refuses a `channels=`
  query it cannot bounds-check.
- Before setup, `resolve_sources()` answers a literal range read from a port with
  a literal leading axis, and refuses the same range read from `Out(C, N)`. After
  setup it answers both.
- The BER diagram's headless path renders a version 3 description.
- The allocation tests show no new framework buffers or views across repeated runs.

## 2. Assembled boundary outputs

`assemble_output(name, contributions)` declares the owner's Out `name` as built
from direct children's outputs. Each contribution is `(child, port, slice)`,
where the slice is the destination range on the owner's leading axis. The name
joins the framework-owned names in
[block.py](../../src/graphion/profile/numpy_frame/block.py).

### Recording

The call validates everything it can, then appends one connection record per
contribution, in list order, or changes nothing.

- The owner is unbuilt. `name` is one of its Outs with at least one axis, with no
  source, no assembly and no supplied storage.
- The list is not empty. The setup algorithm needs a first producer.
- Each contribution names an Out of a direct child with at least one axis. No
  child output appears twice.
- When every bound is literal, the ranges must tile from zero with no gap or
  overlap. In a mixed list, literal ranges must not overlap, since no symbolic
  range can repair that. Gaps a symbolic range could fill are checked at setup.
- These rejections raise `WiringError`.
- A contributing child that directly produces the Out and already has supplied
  storage raises `StorageError`, as `connect()` does for a supplied forwarded Out.

The destination's incoming records distinguish a whole-port connection from
the contributions to an assembled Out. Build validation, setup, binding and
inspection use these same records.

### Build

At root build, trace each contribution down through whole forwarding to its
direct producer.

- Reject a path that crosses a ranged forwarding connection. Only a whole output
  can be placed.
- Reject a producer that would be placed twice.
- Reject a traced producer that already has supplied storage, with `StorageError`.
- Allow nesting. A contribution that is itself an assembled Out places its
  producers in the outermost buffer. Offsets are composed once.
- Extend the [self-wiring check](../../src/graphion/profile/numpy_frame/block.py)
  to rows. Reject a reader whose selected rows are produced by its own block.
  A producer that writes `bands[0:2]` may read `bands[2:4]` when another producer
  owns those rows. Decide here the cases the recorded ranges settle without
  arithmetic on symbolic bounds: a path with no assembly, a whole or exact
  partial read reaching a known slot of the reader's own block, rows bounded by
  a literal selection nearer the storage, and slots that could be reached all
  leading to the reader's own block. Name an output when the read is certain to
  include it; when only the writer block is certain, name the input and the
  block. Setup is the definitive check for everything else.

Build still allocates nothing and runs no author hook.

### Setup

1. **Owner setup entry.** Resolve the ranges. Verify that they tile from zero.
   The width is the final stop. A nested assembly also checks its width against
   the range it was given.
2. **Producer allocation**
   ([allocation loop](../../src/graphion/profile/numpy_frame/block.py)).
   The first contributing producer to resolve its Out allocates
   `(width, *its_shape[1:])` with its dtype, using the outermost assembly's
   width. The buffer belongs to that assembly, not to the producer. Every
   producer then checks its leading size against its range and its trailing
   shape and dtype against the buffer, and takes its rows as its writable Out.
3. **Supplied storage.** A placed producer with supplied storage raises
   `StorageError` at this point. Every known order is rejected earlier, as the
   table below shows, so this is a safeguard and not the expected rejection.
4. **Owner connections.** Validate the boundary declaration at its usual point,
   so child-dependent axes still work. The owner's Out and export are one cached
   read-only view of exactly its own rows. For the outermost assembly that is
   the whole buffer. For an inner assembly placed at `outer[2:4]`, it is those
   two rows.
5. **Result.** The cached `run()` result keeps its existing form. A single-output
   owner returns the assembled view directly. An owner with several outputs
   returns its tuple, with the assembled view in its declaration-order slot.
   [Entry points](../reference/execution.md#entry-points)
6. **Self-wiring.** Once symbolic ranges have resolved to integer intervals,
   finish the row check from build. A reader whose rows come from its own block
   raises `WiringError` before the tree becomes runnable.

### Supplied storage, by order

`bind_output()` on a producer is legal until its placement is known, so the
conflict is rejected wherever it first becomes visible:

| Order | Rejected at |
|---|---|
| Placement traced by build, then `bind_output()` | `bind_output()` |
| Producer binds in its own setup body | `bind_output()`; setup runs after build has traced placement |
| Direct child bound, then `assemble_output()` names it | `assemble_output()` |
| Deeper producer bound, then the root builds | Build |

Each is a `StorageError`. The allocation-time check in setup step 3 remains as a
safeguard behind these. There is no unbind, so a tree rejected at build for this
reason has to be constructed again.

### Storage and lifetime

- Each direct producer keeps its own writer entry, built as today. External
  inputs and supplied outputs are checked against each one.
- Contributors cannot overwrite each other because their integer ranges tile one
  fresh contiguous buffer. The existing validator skips pairs of
  framework-allocated writers, so this proof replaces a memory comparison.
  [Writer validation](../../src/graphion/profile/numpy_frame/_storage.py)
- A reader of an assembled Out is bound to that Out's export, or to a range of it.
- A borrow of the assembled result expires when any contributor enters its next
  `process` or `output` hook, or is reset. `run_update()` and a call rejected
  before hook entry preserve it.
  [Buffer contract](../reference/storage-and-lifetime.md#the-buffer-contract)
- `describe()` reports the owner's Out as `assembled_output`. Producers remain
  `direct_output`.

### Topology queries

- `resolve_endpoint()` raises `WiringError` whenever the path crosses an
  assembled Out, including for a range that lands on one producer. The message
  says the port reads an assembled output and names `resolve_sources()`.
- `resolve_sources()` continues to the direct producers and clips them to the
  queried rows. Ranges are in the coordinates of the queried port: a query for
  `bands[1:3]` reports contributions at `bands[1:2]` and `bands[2:3]`.

### Acceptance

Use three DDCs with two ADC channels each, and distinguishable signals on the two
ADC rows.

- `MultiChannelDDC` replaces `y0`, `y1` and `y2` with one `bands` Out of `3 * C`
  rows. The testbench connects each scope with
  `channels=slice(i * C, (i + 1) * C)`.
- Every scope verifies both of its rows using distinguishable tone offsets.
  [DDC testbench](../../examples/ddc/ddc_tb.py)
- `resolve_sources(tb, dut, "bands", channels=slice(3, 4))` returns `ddc1.fir.y`
  with `source_channels` `(1, 2)`.
- A two-row reader wired to `bands[1:3]` gets one read-only view, and its values
  match `ddc0.fir.y[1]` and `ddc1.fir.y[0]`. Both coordinate systems name those
  same FIR rows:
  - querying `bands` with `channels=slice(1, 3)` reports them at `(1, 2)` and
    `(2, 3)`;
  - querying the reader's own port reports them at `(0, 1)` and `(1, 2)`.
- `resolve_endpoint()` on a reader of `bands` raises with the assembled-output
  message.
- Running only `ddc1` changes rows 2 and 3 and leaves the other four untouched.
- Literal gaps and overlaps, an empty list and a scalar contribution are rejected
  in the call, and so are overlapping literal ranges in a mixed list. Symbolic
  gaps and overlaps, and a boundary whose leading size differs from the width,
  are rejected at setup.
- A producer may read rows of the assembled Out that another producer writes. A
  reader of its own rows is rejected with `WiringError`. Build rejects it when
  the recorded ranges decide it, and setup rejects it when resolved rows choose
  the producer.
- Each order in the supplied-storage table is rejected at the earliest point the
  table names. A bind in the producer's setup body fails in `bind_output()`, not
  at allocation.
- An owner with an assembled Out and a second Out returns its cached tuple with
  the assembled view in declaration order. A single-output owner returns the view.
- A nested assembly at a nonzero offset places its producers in the outer buffer,
  and its own Out and `run()` result expose exactly its rows.
- The allocation tests show no new framework buffers or views across repeated runs.

## Contract changes

Each step updates the reference in the same change.

| Document | Change | Step |
|---|---|---|
| [Ports and connections](../reference/ports-and-connections.md#recording-a-connection) | Replace "never ... concatenate, slice": a recorded range is a selection that moves no data. Each destination channel has one source. | 1, 2 |
| [Storage and lifetime](../reference/storage-and-lifetime.md#the-buffer-contract) | Sliced inputs, the assembled buffer, the tiling proof and the assembled borrow rule. | 1, 2 |
| [Lifecycle](../reference/lifecycle.md#setup) | Range resolution at setup entry. Amend "There is no lazy allocation" for the assembled buffer. Restate that binding and inspection share the recorded edges. | 1, 2 |
| [Introspection](../reference/introspection.md#description-schema) | Schema version 3 in full, and `resolve_sources()`. The `resolve_endpoint()` rule for assembled Outs. | 1, 2 |
| [Errors](../reference/errors.md#errors-and-validation-limits) | The new rejections under their existing error types. | 1, 2 |
| [Model Semantics S4](../model-semantics.md#s4-hierarchy) | Forwarding preserves the Direct Producer and lifetime of each portion of an Output. | 2 |
| [Design](../DESIGN.md) | Predictable storage covers ranges and assembly. Strided and sample-axis slices stay outside the profile. | 2 |
| Examples and their READMEs | The BER diagram's schema version. | 1 |
| Examples and their READMEs | `MultiChannelDDC.bands` and the testbench wiring. | 2 |

The S4 amendment covers nesting. If two Children compute portions of a Child's
Output and its parent forwards that Output, each original Child remains the
Direct Producer of its portion.

The charter needs no amendment. It places memory planning outside the core. Here
the author declares the placement and the framework only carries it out.

## Deferred

- **A join-only routing block.** A hookless block whose Out is assembled from its
  own inputs gives an internal joined signal a declared Out that several siblings
  can read. One issue is open: a sibling producer can set up before the join has
  a ctx. Revisit when a model needs an assembled signal inside a composite.
- **Assembly onto a child In.** Rejected, because it would create a signal buffer
  with no declaration.
- **Port arrays counted by a Param.** Revisit when a model needs independently
  addressable ports that cannot be stacked into one Out.
- **Supplying the assembled buffer with `bind_output()`.** Plausible, but no use
  is named.
- **Strided, sample-axis and arbitrary-index selection.** These move or reorder
  samples and belong in ordinary copying blocks.

## Verification and order of work

Step 1 and step 2 are separate changes. Step 2 depends on step 1's record
fields, range resolution, schema and query.

- `feat(profile): select channel ranges in connections`
- `feat(profile): assemble boundary outputs from child outputs`

Each change runs `uv run --locked just check` and extends
`tests/test_connections.py`, `tests/test_finalization.py`,
`tests/test_describe.py` and `tests/test_allocations.py`. Step 1 also touches
`tests/test_ber_diagram.py`, and step 2 touches `tests/test_examples.py`.
