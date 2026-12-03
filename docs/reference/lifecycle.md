# Lifecycle

[Programming reference](index.md)

<a id="construction-children-setup-and-reset"></a>
## Construction, children, build, setup and reset

- **Construction assembles a block's initial structure.** The constructor runs the author build body.
- **Build commits the assembled model's topology.** The public operation validates and freezes the tree.
- **Setup prepares that model for execution.** It builds an unbuilt root first.

<a id="children"></a>

### Children

```python
def build(self):
    self.filter = self.child("filter", OnePoleLowpass(pole=0.8))
```

`child(name, block)` registers a lifecycle/diagram child and returns it.
The registration name is its stable name in the hierarchy. A child can
also be supplied as a constructor Param and registered in `build()`;
it does not have to be created there.

Registration requires a previously unconfigured child and at most one lifecycle
parent. Names must be nonempty strings, unique within the parent, and must not
equal any of the parent's declaration names. They need not be Python identifiers;
description paths use the [documented escaping](introspection.md#description-schema).
Invalid names, declaration-name collisions, duplicate names, invalid child state,
a second lifecycle parent and registration cycles raise `RegistrationError` at
registration. This checks recursive setup/reset bookkeeping, not signal-flow
feedback.

Registration and wiring happen in the author `build()` body, which the constructor
runs, or by a caller on an unbuilt tree. They close when the lifecycle root builds;
they are not allowed in author setup bodies. Arbitrary other Python references
between blocks are allowed and carry no lifecycle meaning.

Built, unconfigured subtrees may be registered under an unbuilt parent. Their
owners stay frozen, while the parent may connect their boundary ports through
parent-owned connections. Adoption shares the new parent's tree status, so the
subtree reports open topology until its new lifecycle root builds and validates
the entire tree again. Configured or failed descendants cannot be adopted.

<a id="build"></a>

### Build

Public `build()` commits the assembled tree without a context:

1. Require the lifecycle root; calling `build()` on a registered child raises
   `SetupError`. Repeated root `build()` calls are no-ops after a successful build,
   including after a later setup failure.
2. Trace assembly contributions through whole-output forwarding. Check for
   duplicate placements and conflicting supplied storage. Resolve each input
   through recorded connections. An input selecting its own block's output
   rows raises `WiringError`. Build rejects it in these cases, using only the
   recorded ranges and no arithmetic on symbolic bounds:
   - The input's path crosses no assembled Out, so every valid selection on it
     reads the same producer.
   - A whole read of an assembled Out reaches every contribution, and an exact
     partial read reaches every known slot it overlaps. Either proves a
     self-read when one of those slots leads to that block, even if other
     blocks also contribute.
   - A literal selection nearer the storage bounds the rows an unresolved
     selection leaves unknown, and a known slot holding every row in that bound
     leads to that block.
   - Every slot the read could reach, because its range overlaps the known or
     bounded rows or is unresolved, leads to that block.

   Build infers nothing further. Setup checks every input again once all
   ranges resolve and is the definitive check. Signal cycles between distinct
   writers remain valid.
3. Only after every check succeeds, freeze every owner still in phase `new` to
   phase `built`, then mark the shared tree status built.

No author body runs. Build does not resolve interface dimensions or dtypes,
allocate signal or State buffers, or initialize execution. Build records producer placements. Setup resolves the final
reader bindings when arrays exist. Build creates ordinary
temporary Python objects, such as the hierarchy traversal generators.

Build is atomic and rejection is nonfatal. Validation failure leaves all prior
topology and lifecycle state unchanged: no additional owner becomes frozen,
previously built descendants remain frozen, and the tree is not marked failed.
The root cannot pass setup until build passes. This also applies when an enclosing
connection introduces a self-alias through a previously built subtree's boundary.
Rejection preserves previously recorded connections and does not guarantee that
erroneous wiring can be repaired. Corrections requiring removal or replacement of
a recorded connection require reconstructing the affected model.

`setup()` on an unbuilt root builds first. A registered child never builds the
tree itself; its root must already have built it. A successful build makes topology
`complete`; `open` means the current root has not certified it, as defined in
[introspection](introspection.md#the-structural-description).

<a id="setup"></a>

### Setup

`setup(ctx)` is a framework operation around an optional author body:

1. Build the tree if this is an unbuilt root; rejection here preserves prior
   state. Then enter setup, validate the supported namespace and store ctx. A
   second setup attempt raises. A registered child must be built and is configured
   only within its parent's setup; only the lifecycle root performs tree finalization.
2. Resolve the recording owner's channel bounds using its stored ctx. Check
   assembly tiling and each nested assembly's width, then run the author's `setup(ctx)` body. It may compute coefficients and
   axis sizes, and explicitly set up children with derived contexts.
3. Resolve this block's declarations. Allocate its array State and each
   directly produced Out that has no supplied buffer. Validate supplied
   buffers instead of allocating replacements. Forwarded Outs allocate
   no storage of their own. A placed producer takes writable rows in the
   outermost assembly buffer. The first contributing producer to resolve its
   Out allocates that buffer using the assembly width and its trailing shape
   and dtype.
4. Set up each remaining registered child with this block's ctx, in
   registration order. Registered children are configured as part of
   their parent's setup, not independently beforehand.
5. Validate this owner's connections whose specs are available. Create direct
   producer export views; resolve local forwarded output exports and cache this
   block's result object. Bindings that depend on producers elsewhere in the tree
   are completed at root finalization (see [whole-tree finalization](#whole-tree-finalization)).
6. Restore this block's State defaults, then run its author `reset()` body,
   with children already initialized. Do not reset those children a second time.
7. Finish local configuration.
   An explicitly configured child can supply configured properties and resolved
   [port specs](introspection.md#resolved-port-specs) to its parent,
   but public processing remains unavailable until the whole tree is ready.
8. At the root, finalize every connection-dependent input binding and input
   readiness record from the final endpoint records. Validate all connections,
   then build the complete writer list and check supplied storage and external
   inputs. Mark the tree ready only after all checks succeed. No child's `run()`
   bypasses pending or failed finalization.

Reading `block.ctx` before setup has assigned its context raises `SetupError`
identifying that block. The context is available to the author setup body and
remains available during reset and execution. It is managed by the framework;
assigning to `block.ctx` raises `SetupError`. Pass the context to `setup()` instead.

The author setup body computes sizes, coefficients and private scratch
from configuration and ctx. Automatically allocated Out/State arrays are
available after that body, during reset and execution. To supply custom
Out storage, allocate it and call `bind_output()` in the setup body;
the framework will not also allocate a default buffer.

Initial conditions that need declared storage go in the reset body. A
child with a different ctx is set up explicitly before step 4. The same
rule applies when a parent's dimensions read a child's configured
properties, even if both use the same ctx. Reading only construction-time
child Params does not require setup. If an axis reads unavailable child
configuration, the `SetupError` identifies the unresolved axis and child,
preserving the underlying cause. Unrelated exceptions raised by author axis
properties propagate unchanged rather than being relabeled as missing child setup.
All declared storage, including assembly buffers, is ready before processing begins.
Setup does not execute the numerical graph.

Setup runs once. Automatic build rejection occurs before setup begins and preserves
the prior state. Once setup begins, failure makes the tree unusable; the topology
remains complete. Setup has no rollback; fix the configuration and construct a new
tree. Recovery from partial setup is unsupported.

<a id="reset"></a>

### Reset

Public `reset()` requires successful setup of the entire lifecycle tree.
The initial State restoration and author reset bodies invoked internally
by setup run before that readiness flag is set. A public reset:

1. Abandons all pending iterations in the entire subtree before any reset body runs.
2. Recursively resets registered children in registration order.
3. Restores this block's declared State defaults in their existing storage.
4. Runs this block's author `reset()` body.

Author reset bodies should restore only their own block's state. Children have
already been initialized or reset by the framework; calling `child.reset()` from
the parent's setup-time reset body raises `SetupError` because the tree is not
yet ready.

Params, Controls, external input values, output storage and connection
records remain. The framework does not clear or replace output buffers.
Their contents are unspecified after reset. Reset bodies must not write Outputs. Array State and outputs
retain their identities, as do cached export views and return tuples.
Ordinary scratch is left to the author's hook. The writer list is unchanged.

Calling `child.reset()` directly resets only that child's subtree once the
tree is ready. Parent and sibling state remain unchanged. Use the root's
reset for a complete model restart. Adopted subtrees share their lifecycle root's
readiness state; see [children](#children). Readiness storage and propagation are
private implementation details.

A retained result requires an earlier explicit copy. Reset is not a
snapshot operation and provides no promise about the data in borrowed
result references after it returns.

A failed Reset makes the called Block require Reset, even if previously healthy.
Processing remains blocked until Reset succeeds. Reset does not roll back external
effects. Controls may be corrected after failure unless an ancestor remains pending.

Processing hooks must not call `reset()`. An algorithmic clear uses a declared Input
and an ordinary State transition; see [S9](../model-semantics.md#s9-reset).

The same inputs, Schedule and control settings after
reset produce the same results. Custom state, including random-generator
state if applicable, remains the author's reset responsibility.

<a id="method-wrapping-and-inheritance"></a>

### Method wrapping and inheritance

The author hooks are named `build`, `setup`, `reset`, `process`, `output` and `update`.
`__init_subclass__` collects declarations and wraps the effective build/setup/reset
hooks resolved through the method resolution order, including hooks inherited from
non-Block mixins. Inherited framework wrappers are reused.
Inside author hooks, `super().build()`, `super().setup(ctx)` and `super().reset()`
run base author bodies only; framework steps occur once per outer lifecycle call.
The guards must be separate for build, setup and reset and must unwind on exceptions.
Setup invokes its final reset body under the reset-body guard too, so a
`super().reset()` there cannot trigger another recursive framework reset.

The constructor runs the most-derived build body under the build-hook guard;
public `build()` performs the framework operation and never re-runs author bodies.
Processing hooks are ordinary author methods; callers use the framework
[entry points](execution.md), which check readiness and sequence.

<a id="whole-tree-finalization"></a>

## Whole-tree finalization

Locally configured children remain part of an unready tree. Root finalization
resolves input forwarding to canonical external slots or cached direct or assembled exports
after all local setup finishes, using the topology fixed by build. Unbound
canonical external slots remain legal at setup and required before a consuming
Phase. A consumer checks the slots feeding that Phase's dependencies; it does not
require unused siblings' external inputs to be bound merely to run that consumer.

Building the final input bindings must not depend on sibling registration order.
A signal cycle with distinct writers is valid: endpoint resolution stops at
producer output storage and does not recursively follow that producer's inputs.
Binding and [source inspection](introspection.md#topology-queries) follow the
same recorded edges. Binding stops at an assembled export. Inspection can
continue through it to the producers of individual rows.
Output forwarding itself travels upward through the hierarchy and has no signal
cycle.

Author setup/reset hooks may initialize their own State and inspect
locally initialized child properties. They must not rely on connected input values
before root finalization. Public run/reset on the pending tree remain forbidden.
Setup failure has no rollback and leaves the tree unusable. Finalization is not
a public live-rewiring operation or a setup-time execution pass.

After successful setup, rebinding a canonical external slot validates the new
array against the complete root writer list before changing any readers. Either
all forwarded readers observe the new binding, or rejection preserves every old
binding/view. Reusing the original caller array remains a no-op. These are
observable requirements, not a required cache representation.
