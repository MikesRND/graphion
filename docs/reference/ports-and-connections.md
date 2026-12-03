# Ports and connections

[Programming reference](index.md)

<a id="port-values"></a>

## Port values and connections

Output attributes such as `block.y` expose array storage, not port handles.
Input attributes such as `block.x` expose cached read-only views of their bound
arrays; an unassigned Input raises `UnavailablePortError`. Wiring uses
explicit `(block, name)` endpoints.

<a id="recording-a-connection"></a>

### Recording a connection

Connections belong to a containing block:

```python
self.connect(source, "source_port", destination, "destination_port")
```

The supported boundary patterns are:

| Source | Destination | Meaning |
|---|---|---|
| This block's In | A direct child's In | Pass a boundary input into the implementation. |
| A direct child's Out | A direct child's In | Connect sibling blocks. |
| A direct child's Out | This block's Out | Expose a child's result at the boundary. |

These rules make hierarchy explicit. A connection across deeper nesting
passes through declared boundary ports. Input forwarding goes down the
lifecycle tree; output forwarding goes up it. Neither operation executes
a producer. Runtime endpoint references can be resolved during setup;
there is no graph traversal to schedule work.

Every child endpoint must already be registered as a direct child of the
containing owner when `connect()` is called. Otherwise it raises `WiringError`.
The child need not have been set up. Boundary endpoints refer to the owner itself.

The owner's immutable `connections` view holds records in recording order.
Each record has `source_block` and `destination_block` attributes referring to
the endpoint Block instances, and `source_port` and `destination_port` attributes
holding declaration-name strings. Record attributes cannot be reassigned.
Ownership is given by the containing view; these runtime records are distinct
from the serialized path records returned by `describe()`.

Each destination channel has at most one source. A source may feed many
destinations. On any of the three patterns, `channels=slice(start, stop)`
selects contiguous rows on the source's leading axis and preserves rank.
Both ends are required. Bounds are non-negative integers or exact dimension
expressions over `C` and `N` in the recording owner's context. The slice must
have no step and resolve to a nonempty interval within the source. The
destination must match its width, trailing dimensions and dtype exactly.
Set up children with derived contexts when their channel counts differ.

The record's `source_channels` and `destination_channels` hold the declared
slices, or `None` for a whole port. Selection sets `source_channels`.

A direct input-to-output pass-through is an ordinary block that calls
`np.copyto(self.y, self.x, casting="no")` in `output(self)`. It writes its own output buffer
without allocating another signal array.

Connections are recorded before the lifecycle root builds and are fixed by
[build](lifecycle.md#build). They refer to port declarations, so no arrays or
configured children are needed when recording them. Their resolved shapes and
dtypes are checked during setup.

An external input value and a connection cannot coexist at one destination;
adding a connection to a supplied input raises `WiringError` instead of ignoring
data. A rejected connection does not change existing connection records or bindings.

<a id="forwarded-outputs"></a>

### Forwarded outputs

A whole-output forwarding connection resolves to the child's cached read-only
export during setup. The boundary allocates no additional data
buffer or view, and execution does not copy or republish a result.

The forwarding record supplies both the runtime connection and the
diagram edge. No assignment or copy is needed in the owner's processing hook.

Forwarding does not process the source. The owner must have scheduled the
work it needs. A forwarded output changes when its actual producer writes
the buffer, including if that child is run directly. There is no
producer-freshness or execution-order check.

### Assembled outputs

`assemble_output(name, contributions)` places whole child Outs in a single
boundary Out. Give each direct child, output name and destination slice together.

```python
self.assemble_output(
    "bands",
    [
        (self.low, "y", slice(0, C)),
        (self.high, "y", slice(C, 2 * C)),
    ],
)
```

The boundary and each contribution must have a leading axis. The list must
be nonempty. The ranges must tile from zero to the full boundary width with
no gaps or overlaps. The call records one connection per contribution in
list order, with its slice in `destination_channels`. Rejection preserves all
previous records. The call checks the tiling of an all-literal list and
rejects overlapping literal ranges in any list. A symbolic range may fill a
gap, so the remaining tiling check uses the recording owner's context at setup
entry.

A contribution may forward an entire descendant Out or contain another
assembly. Each direct producer occupies exactly one range in the outermost
buffer. A ranged forwarding path, a repeated placement or supplying storage
for a placed producer is an error. All contributions must agree on trailing
shape and dtype. The boundary declaration is checked at its usual point in setup.
