# Workbench contracts

## Structure document

**Provisional.** `workbench.structure_document(root)` returns a detached,
JSON-compatible snapshot of the selected subtree. It raises `SetupError`
unless the tree has completed setup. It reads the recorded structure without
running a block or reading signal buffers or State contents.

The document has three keys. Both derived sections have an `origin` string
and a `ports` mapping indexed first by [block path](../docs/reference/introspection.md#root-record)
and then by port name. A block with no entries in a section has no key there.

### Description

`description` preserves [Graphion description schema 3](../docs/reference/introspection.md#description-schema)
with each block's `controls` mapping emptied. Control declarations and their
defaults remain, as do Params, connection records and `unresolved` facts.
Changing a current Control value leaves the document unchanged.

### Sources

`sources.origin` is `graphion.resolve_sources`. Every In and Out has a
list of terminals in queried-row order, using the exported root as the
[query scope](../docs/reference/introspection.md#topology-queries).

| Field | Meaning |
| --- | --- |
| `path`, `port` | The terminal producer's Out or an external In |
| `channels` | Rows on the queried port |
| `source_channels` | Corresponding rows on the terminal port |

Each range is a half-open `[start, stop]` pair or `null` for that port's full
extent. The two coordinate systems are independent. For example, the middle
source of `root/dut.bands` in the two-channel DDC is

```json
{"path": "root/dut/ddc1/fir", "port": "y", "channels": [2, 4], "source_channels": null}
```

At `root/scope1.x` the same producer supplies the entire input, so both
ranges are `null`. Use `description.connections` for the intermediate hops.

### Rates

`rates.origin` is `graphion.dsp.streams.stream_ctx`. Only ports declared
under the [stream convention](../docs/reference/dsp-library.md#stream-contexts)
have entries. Each entry carries the port's `rate` in Hz as a JSON number
and `rate_exact` as a reduced `numerator` and `denominator` object for integer
and Fraction rates. A floating rate has `rate_exact` set to `null`.
For example, `root/dut.bands` runs at 64,000 Hz while `root/scope1.psd`
has no stream rate.

If `stream_ctx` rejects a declared stream, export fails with a `SetupError`
that identifies the block path and port and includes the original reason.
