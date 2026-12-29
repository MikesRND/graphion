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

Each connection endpoint must have a `channels` field. Only an explicit
`null` means the whole port. After setup, a range has resolved `start`
and `stop` records with `0 <= start < stop`. The page requires both
values to be safe integers so it can display the exact row numbers.
The page identifies the connection and endpoint if the field is missing
or malformed. Declared shapes can still contain expressions over `C` and `N`.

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

## Launch

**Provisional.** `workbench.show(root)` takes one
[structure document](#structure-document) from a configured model, serves it
with the built page and blocks until interrupted. `python -m workbench NAME`
does the same for a configured example. Both raise or report an error before
listening if setup has not completed or the page has not been built.

The server holds the page and the document in memory from the moment it
starts. It never reads the model or the disk again, keeps no session and
accepts no command.

The build directory and its `index.html` must both exist and neither may
be a symbolic link. If the page is missing, the launcher prints the setup
and build commands. If either path is a symbolic link, it identifies that
path instead. The server skips symbolic links elsewhere in the build.

| Request | Answer |
| --- | --- |
| `GET /` or a file of the built page | That file |
| `GET /structure.json` | The document taken at launch |
| `GET` of any other path | 404 |
| `GET` with a `Host` that is not `127.0.0.1` or `localhost` | 403 |
| `HEAD`, `POST`, `PUT`, `PATCH`, `DELETE` or `OPTIONS` | 405 |
| Any other method | 501 |

- **Loopback only.** The server binds `127.0.0.1`, on a free port unless one
  is given. The `Host` rule keeps a page from another site from reading the
  document through a name that it points at this address.
- **Paths are names, not files.** A request is matched against the list of
  page files read at start. No request path is joined to a directory.
- **The page loads only its own files.** Responses carry a content security
  policy that allows scripts, styles and requests from the same origin only.

The page refuses a document whose `description.schema_version` is not `3` and
shows the reason instead of a diagram.

## Hierarchy navigation

The page reads one structure document per load. The address fragment
selects a scope within that snapshot. With no fragment the page shows
`root`. A link such as `#root/dut/ddc1` follows the recorded children from
the root. Only a block with children can be opened below the root.
Malformed fragments, unknown paths and links to leaves return to `#root`.

Links percent-encode each [path component](../docs/reference/introspection.md#root-record)
after Graphion escapes the registration name. Breadcrumbs show the original
names and link to every ancestor. A composite block has a double outline
and carries a link, marked by a chevron, that opens it. Leaves and boundary
ports have no links. A block whose name is not well-formed Unicode cannot
be written into an address. It is drawn without a link and its scope
cannot be opened. Following a link or using browser history changes the
diagram without fetching another document. A late layout cannot replace a
more recent choice of scope.

A click, a tap or Enter on a focused link follows it. No navigation needs
hover, a double click, a secondary button or a keyboard. How much of a
block its link covers may change and is not part of this contract. The
link ignores the second click of a double click, so a double click or a
double tap opens one level. A drag or a pinch that starts on a link pans
or zooms the diagram and opens nothing. Keyboard focus on a link pans its
block into view when any of it is hidden. The focus margin shrinks to
show the whole block when space is tight. If the block itself is too
large, the view shows its top left corner so the name stays visible.

Each scope shows its direct children and the connections it owns. Its own
inputs supply signals on the left and its outputs receive signals on the
right. Only the current scope's wiring appears, including channel labels
on the connections to its boundary.

## View host

**Provisional.** A view is built from a host and draws plain data.

```ts
interface ViewHost {
  window: Window & typeof globalThis
  container: HTMLElement
}
interface View<Data> {
  update(data: Data): void
  destroy(): void
}
type MountView<Data> = (host: ViewHost) => View<Data>
```

- **The host is the window that shows the view and the element it draws
  into.** A view takes its document, animation frames, resize observer and
  styles from the host and never from page globals.
- **The window that shows a view loads the view's code.** React Flow binds to
  the window that loaded it. In the page that window is the page itself. The
  browser checks load the view inside a frame and build it there.
- **Data crosses as plain values.** `update` receives data that survives a
  JSON round trip. The view never changes it and draws the same from a copy,
  so the sender may later be in another window. The checks deliver copies.
- **A view moves by being rebuilt.** `destroy` removes everything the view
  added to its container. Mounting again in another host and sending the same
  data gives the same picture. Pan and zoom are not part of the data and
  start over.

### Drawing

The diagram view is a `MountView<Drawing>`. The page supplies an optional
second argument to `mountDiagram(host, linkTo)` to turn composite paths
into links for a single snapshot. `linkTo` answers `null` for a path that
has no address, and that block gets no link. A host that omits `linkTo`
gets a standalone diagram without navigation. A drawing is one scope after
layout, in layout units with the origin at the top left.

| Field | Meaning |
| --- | --- |
| `scope` | Path of the block whose inside is drawn |
| `width`, `height` | Extent of the drawing |
| `nodes` | The scope's own inputs, its direct children in registration order, then its own outputs |
| `wires` | The connections the scope owns, in recording order |

When the root has no children, the drawing contains just the root block.
Its title is the path `root` and its subtitle is the class name. Its ports
appear on the block in their declared directions.

A node has an `id`, a `kind` of `block`, `input` or `output`, a `title`, a
`subtitle`, a `composite` flag, a position, a size and its `ports`. A block's
`id` is its [path](../docs/reference/introspection.md#root-record). Each port
has a `name`, a `side` of `in` or `out` and the point where wires attach,
relative to the node. Ports are listed inputs first, each side in declaration
order.

A wire has an `id`, a `source` and a `destination` that each name a node and a
port, the `points` of its route from port to port, the `junctions` where it
leaves a run shared with another wire of the same port, and a `label` or
`null`. The wire id uses the connection's zero-based index in the full
document and stays the same across scopes. The scene retains both ends'
channel bounds until layout measures the label. A drawn label carries its
text, position and size.

A bare range such as `[2:4]` selects rows at the source. A range at the
destination always follows an arrow, as in `all → [2:4]` for a whole
source or `[0:2] → [2:4]` for a selection. A connection between whole
ports has no label.

The diagram draws exactly this geometry. It lets the reader pan, zoom and
fit, and offers no way to move a block or to add, change or remove a wire.
Fit shows the full drawing, including routes and labels, clear of the
controls. It can shrink below 10% when necessary and never enlarges the
drawing beyond 100%. Each scope starts fitted. Resizing keeps it fitted
until the reader pans or zooms. Fit resumes that behaviour for this scope.
With navigation enabled the view remembers each scope's manual pan and zoom
until the view is destroyed. Returning to a fitted scope fits it to the
current container size. Returning to a remembered view that would show
none of the scope's nodes fits the scope instead. Reloading keeps the path
and starts fitted.
