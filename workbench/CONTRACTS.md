# Workbench contracts

## Structure document

**Provisional.** `workbench.structure_document(root)` returns a detached,
JSON-compatible snapshot of the selected subtree. It raises `SetupError`
unless the tree has completed setup. It reads the recorded structure without
running a block or reading signal buffers or State contents.

The document has four keys. `workbench_version` is the integer `1`.
It versions the snapshot independently of the Graphion description.
Changing the meaning of `sources` or `rates` requires a new Workbench
version even when the Graphion schema stays the same. Readers may ignore
extra fields. The three data sections follow.

Both derived sections have an `origin` string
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

The page requires both `workbench_version: 1` and
`description.schema_version: 3`. If either version is missing or
unsupported, it explains the problem in place of the diagram. Regenerate
unversioned exports. The page also refuses a block record
without a path, a definition, `parameters`, children or declarations with a
name, a kind and a value type. A block's context must be null or carry
the rate, its exact form or null, `n`, `channels`, `dtype` and `xp`. An unresolved
record needs a path, a declaration name or null, a fact and a reason.
The message gives the record's place in its list.

## Hierarchy navigation

The page reads one structure document per load. The workspace holds the
current scope. The address fragment mirrors its path and the tab title
shows the breadcrumb names, the model class and Graphion Workbench.
With no fragment the page shows
`root`. A link such as `#root/dut/ddc1` follows the recorded children from
the root. Only a block with children can be opened below the root.
Malformed fragments, unknown paths and links to leaves return to `#root`
by replacing the invalid address. Each new scope opened from the page
adds one history entry. Reload, Back and Forward read the existing entry.

Links percent-encode each [path component](../docs/reference/introspection.md#root-record)
after Graphion escapes the registration name. Breadcrumbs show the original
names and link to every ancestor. The current breadcrumb is a button that
selects the scope's block without changing the address or browser history.
It works even for a root with no ports or wires.

A double outline marks a composite. The button before the name expands
or collapses it in place. The link after the name enters its scope. The
name itself [selects the block](#workspace-and-inspection). Leaves and
boundary ports have neither control. A composite whose path is not
well-formed Unicode has no link but can still expand. The boxed plus or
minus and the chevron have separate 24-unit targets on either side of
the name. The expanded heading has a separator below the class name.
The appearance and placement of both controls may change.

A click, a tap or Enter activates either control. Space also activates
the button. No action needs hover, a double click, a secondary button or
a keyboard. A double click or double tap acts once. A drag or pinch that
starts on either control pans or zooms the diagram and opens nothing.
Keyboard focus on a control pans its block
into view when any of it is hidden. The focus margin shrinks to show the
whole block when space is tight. When the block cannot fit, the diagram
shows the focused control. For the body this means its top left corner
and name.

Each scope shows its direct children and the connections it owns. Its own
inputs supply signals on the left and its outputs receive signals on the
right. Expanding a composite adds its children and wiring inside its
outline. Wires on both sides meet at the same boundary ports. This works
at any depth. Collapsing hides the interior and leaves the external
connections in place.

Navigation and expansion use the same document. The page caches up to
16 drawings by scope and the set of expanded paths visible in that scope,
evicting the least recently used. Only the latest layout request may
show a drawing or report an error, even when served from the cache.

## Workspace and inspection

**Provisional.** The workspace is what the reader has chosen to look at.
It holds the scope, selection and expanded block paths for one snapshot.

```ts
type Selection =
  | { kind: 'block'; path: string }
  | { kind: 'port'; path: string; port: string }
  | { kind: 'wire'; id: string }
interface Workspace {
  scope: string
  selection: Selection | null
  expanded: readonly string[]
}
type Intent =
  | { type: 'select'; item: Selection }
  | { type: 'clear' }
  | { type: 'enter'; path: string }
  | { type: 'up'; path: string }
  | { type: 'expand'; path: string }
  | { type: 'collapse'; path: string }
```

- **A selection names an item of the document.** A block goes by its
  [path](../docs/reference/introspection.md#root-record). A port goes by its
  block's path and its own name, and is an In or an Out. A wire goes by the
  [id](#drawing) of its connection, such as `wire-12`. The item need not be
  in the diagram on screen.
- **The page is the only writer.** A view sends an intent. The pure function
  `reduce(structure, state, intent)` answers with the next state, and the
  page hands the result to every view.
- **An intent is read as plain data from somewhere else.** The next state
  is rebuilt from the intent's own values and shares no object with it.
  Other keys are dropped. An intent that names nothing in the document, or
  that is not an intent, leaves the state as it was.
- **Selection and navigation are independent.** Selecting never opens a
  scope, and opening a scope never changes the selection. The selection
  belongs to the snapshot and is not in the address, so a reload starts
  with nothing selected.
- **Navigation follows recorded children.** `enter` accepts the root or
  any reachable composite with an address. `up` accepts only an ancestor
  of the current scope, including a jump of several levels. A rejected
  intent leaves the workspace unchanged.
- **Expansion belongs to the snapshot.** `expand` and `collapse` accept
  only a drawn composite. Each path occurs at most once. Closing a parent
  remembers its descendants' choices. Entering a different scope uses the
  same set. Expansion leaves the selection, scope and history unchanged.
  Reload starts with all composites collapsed.

| Action | Result |
| --- | --- |
| Activate the current breadcrumb | Selects the scope's block |
| Click or tap the body of a closed block or the header of an expanded one, away from its controls and ports | Selects the block |
| Click or tap a port's name or dot | Selects the port |
| Click or tap one of the scope's own ports at the edge of the diagram | Selects that port of the scope's block |
| Click or tap a wire or its label | Selects the connection |
| Click or tap an assembly bar | Selects the output port filled by those contributions |
| Click or tap the empty canvas, press Escape, or use the inspector's clear button | Clears the selection |

A drag on the diagram pans wherever it starts and selects nothing. For
selection, navigation and expansion, only the first click acts when the browser
counts a double or triple click, even if the next click lands in another
view or on a new row. This includes a breadcrumb trail that scrolls
between taps. Zoom buttons still accept repeated presses.

After navigation or Clear moves focus to the current breadcrumb, holding
Enter does not also inspect that scope. Release Enter and press it again
to inspect the scope.

A port is the same item on its block and at the edge of that block's own
diagram, and is marked in both. A selected wire is drawn over the wires
that share part of its route and takes the click there.

When the selected item is hidden inside a drawn composite, the nearest
such composite has a dashed outline and an accessible description.
The composite itself remains unselected. A wire is inside its owner.
The owner's ports are visible on the owner. If there is no drawn ancestor,
the diagram has no selection mark. The inspector keeps the selected item
in all three cases.

Each block and each of the scope's own ports is a tab stop that selects on
Enter or Space. Tab reaches the composite's body, its expand or collapse
button and then its enter link. The button reports its expanded state.
Blocks with the same name in different branches use their paths in
accessible names.
Keyboard focus pans a hidden block into view as it does for a link. Ports
on blocks and wires are not tab stops in the diagram. The inspector lists
a block's ports and a port's connections as buttons, which is how the
keyboard reaches them.

### Backward tracing

Selecting a port traces its full extent. Selecting a wire starts at the
rows it delivers to its destination and follows that connection alone
for the first step. Selecting a block or clearing the selection clears
the trace. The trace is derived from the selection and the snapshot.
Navigation, expansion and collapse leave it intact.

`trace(structure, selection)` follows incoming connections in the
description until it reaches a direct output or an external input. It
never crosses from a producer's output to the producer's inputs. Each
connection maps the requested destination rows to the corresponding
source rows. Where an assembly splits the request, each contribution
gets a separate chain in queried-row order. The range at every step of
that chain covers just its contribution.

Each `TraceChain` starts with a `start` port and lists its `hops` upstream.
A hop carries the wire `id`, its `owner` path and its `source` port. The
source of one hop is the destination of the next. A port carries `path`,
`port` and `rows`, a half-open pair in that port's coordinates or `null`
for the whole port. The inspector writes `null` as `all`. The last port
is the terminal, labelled `Producer` or `External input`. A terminal
selected directly has no hops. For every port query the terminals and
the first and last ranges agree with the exported [sources](#sources).

The selection keeps its own mark. The diagram highlights visible wires
and ports on the trace and leaves unrelated wiring visible. The inspector
shows each entire chain. Activating a hop shows its wire without selecting
it. A wire in the current drawing stays in that scope, with no new history
entry. Otherwise the page enters the owning scope through normal navigation.
If a name cannot be encoded in an address, the page expands the remaining
levels inside the nearest addressable ancestor.

### Inspector

The inspector shows the selected item's records and infers nothing.

| Selected | Facts |
| --- | --- |
| Block | Path and definition. The context's `rate`, `n`, `channels`, `dtype` and `xp`. Each Param's current value and type. Each Control's declared default, or `required`, and its type. Each input, output and State with its dtype and shape, or its type for scalar State, and its storage role. |
| Port | Its block, direction, dtype, resolved shape and declared shape. Its [rate](#rates) when the document has one, and its storage role. Every connection that leaves or enters it, in any scope. |
| Wire | The block that owns the connection, and each end's port and channel range. |

[Unresolved facts](../docs/reference/introspection.md#connections-and-unresolved-facts)
appear with the item they apply to. A block shows every record at its
path. A port shows the records of its own declaration. A wire shows
`channels` records of the block that owns it. A group with no facts is
left out, as are the context and storage roles of a block that has none.

A fact that names another item selects it from anywhere in its row. The
button's accessible name includes the label and the value, so inputs with
the same dtype and shape can be distinguished. A selected composite has
an Open link with the same address as its enter control unless that
composite is the current scope. If the composite is drawn, the inspector
also offers Expand or Collapse. Both controls keep their size at any zoom.

Each selection is announced to assistive technology. The inspector starts
a new item at the top. If the inspector has focus when a new selection
is accepted, focus moves to the new title. A failed request cannot move
focus on a later selection. Clearing while the inspector holds focus moves
focus to the current breadcrumb, even when the inspector disappears.
Escape in the diagram leaves focus there.

The page [refuses a document](#launch) whose block or unresolved records
lack what the inspector indexes into. If a record still cannot be read
when it is selected, the page says so in place of the diagram and the
selection stays as it was.

While an error replaces the workspace, selection and clearing are
unavailable, including Escape. The current breadcrumb stays focusable
and is marked unavailable. Below the root, Shift+Tab reaches the nearest
ancestor link. Opening a working scope restores inspection with the previous
selection. If reading an item or laying out an expansion failed, Tab
reaches **Back to diagram**.
It restores the existing diagram and selection and focuses the current
breadcrumb without reloading or changing history. This also works at the
root. A failure to load the model or enter a scope has no such action.

Values use the model's own notation.

| Record | Written as |
| --- | --- |
| Shape | A tuple such as `(2, 4096)`, `(101,)` or `()`. A declared shape keeps its symbols, as in `(3 * C, N / 16)`. A size that could not be read is `?`. |
| Channel range | `[2:4]` for half-open rows, `all` for a whole port. A connection's rows read as its [label](#drawing) does. |
| Rate | `1,024,000 Hz` or `64,000/3 Hz` when exact. A floating rate reads `44100 Hz (float)`. |
| Literal value | Python's spelling for `None`, `True`, `"hann"`, `(1+2j)`, `nan` and `inf`. A NumPy scalar adds its dtype, as in `3 (<i8)`. |
| Number | A whole float such as `10.0` reads `10`. Where an integer is possible, magnitudes of 2^53 or more carry `≈`, as in `≈ 9.223372036854776e+18`. An exact rate with an unsafe numerator or denominator reads `≈` and its floating rate. Numeric overflow reads `overflow` or `-overflow`. |
| Fraction | `3/4`, or `≈ 9.007199254740992e+15/2` if a finite part may have been rounded. If a part overflows, each part is shown separately, as in `-overflow/3`, `1/overflow` or `overflow/(≈ 9.007199254740992e+15)`. |
| Array value | Its dtype and shape, as in `<f8 array (101,)`. Its contents are not in the document. |
| Opaque value | `opaque` and its type, as in `opaque builtins.tuple`. |
| Type | `Array`, a built-in's bare name such as `int`, or a module and name. |

JSON parsing can round large integers. A plain whole-number literal could
also have been a float, so the same warning applies to both. The schema
identifies complex components as floats. They keep their signs and take
no approximation mark. Strings retain repeated spaces.

On a window wider than 720 px the inspector is a column 320 px wide beside
the diagram. It is there whether or not anything is selected, so selecting
never moves or resizes the diagram. At 720 px or less it takes up to
45% of the height below the diagram only while something is selected. The
diagram resizes with it, and a fitted diagram fits the room that is left.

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
  so the sender may later be in another window. What a view sends back is
  plain data too. The checks deliver copies in both directions.
- **A view moves by being rebuilt.** `destroy` removes everything the view
  added to its container. Mounting again in another host and sending the same
  data gives the same picture. Pan and zoom are not part of the data and
  start over.

### Drawing

The diagram view draws a `Drawing`. `mountDiagram(host, options)` takes two
optional functions and returns a view with selection and reveal methods.

```ts
interface DiagramOptions {
  linkTo?: (scope: string) => string | null
  send?: (intent: Intent) => void
}
interface DiagramView extends View<Drawing> {
  update(drawing: Drawing, anchor?: string): void
  select(selection: Selection | null, ancestor?: string | null, chains?: TraceChain[]): void
  reveal(id: string): boolean
}
```

- `linkTo` turns composite paths into links for a single snapshot. It
  answers `null` for a path that has no address, and that block gets no
  link. A host that omits it gets a diagram without navigation.
- `send` receives the reader's [intents](#workspace-and-inspection).
  With both options, a normal press on a composite link requests `enter`.
  Modified clicks follow the browser's link behaviour. Without `send`,
  links still work and the diagram omits selection and expansion controls.
- `update` replaces the drawing. For expansion and collapse the anchor
  is the composite's path. Its button stays at the same screen position
  and zoom, even when part of the new drawing falls outside the view.
- `select` marks the selected item or its supplied ancestor and highlights
  the visible parts of the supplied [trace](#backward-tracing). This leaves
  the geometry, pan and zoom alone.
- `reveal` returns `false` if the wire is absent from the drawing. Otherwise
  it returns `true` and pans only as needed at the current zoom. It shows
  the route and label together when they fit, or the upstream end when
  they do not.

A drawing is one scope after layout, in layout units with the origin at
the top left.

| Field | Meaning |
| --- | --- |
| `scope` | Path of the block whose inside is drawn |
| `width`, `height` | Extent of the drawing |
| `nodes` | The scope's own inputs, its children in registration order, then its own outputs. Each expanded block is followed by its children recursively. |
| `wires` | Connections of expanded composites and the current scope, in recording order within each owner |
| `assemblies` | One bar per visible output with multiple contributions, with its centre `x`, `y` and the output's original `path`, `port` |

When the root has no children, the drawing contains just the root block.
Its title is the path `root` and its subtitle is the class name. Its ports
appear on the block in their declared directions.

A node has an `id`, a `kind` of `block`, `input` or `output`, a `title`, a
`subtitle`, a `composite` flag, a position, a size and its `ports`. A block's
`id` is its [path](../docs/reference/introspection.md#root-record). Each port
has a `name`, a `side` of `in` or `out` and the point where wires attach,
relative to the node. Ports are listed inputs first, each side in declaration
order. An expanded node has `expanded: true`. All node positions, routes,
junctions and labels use the drawing's coordinates, even inside a composite.

A wire has an `id`, a `source` and a `destination` that each name a node and a
port, an `assembly` flag for contributions, the `points` of its route from
port to port, the `junctions` drawn as dots, and a `label` or
`null`. The wire id uses the connection's zero-based index in the full
document and stays the same across scopes. The scene retains both ends'
channel bounds until layout measures the label. A drawn label carries its
text, position and size.

A bare range such as `[2:4]` selects rows at the source. A range at the
destination always follows an arrow, as in `→ [2:4]` for a whole
source or `[0:2] → [2:4]` for a selection. A connection between whole
ports has no label. The wire inspector lists the ranges at both ends.

A contribution places a source in recorded rows of its owner's
`assembled_output`. In the expanded or entered scope, a single vertical
bar marks the final join shared by every route contributing to that port.
The bar stands alone even when four arms meet there. At earlier joins,
three arms form a plain T and four arms meet at a dot. Unrelated wires
cross without a dot. A single contribution has no join and no bar.
Fan-out keeps its dot, including where a writer also supplies a reader.
Pressing the bar shows all the output's upstream paths. Pressing a
contribution or its label selects that wire alone.

The layout prefers to keep the first recorded contribution straight.
This is a placement preference. A straight line through the output can
connect different ranges visually, for example when only the middle band
has a reader. The range labels and upstream trace show which rows reach
that reader. Each scope uses the same rule regardless of its readers.

The diagram draws exactly this geometry. It lets the reader pan, zoom,
fit and select, and offers no way to move a block or to add, change or
remove a wire.
Fit shows the full drawing, including routes and labels, clear of the
controls. It can shrink below 10% when necessary and never enlarges the
drawing beyond 125%. Each scope starts fitted. Resizing keeps it fitted
until the reader pans, zooms, expands or collapses a block. Fit resumes
that behaviour for this scope.
With navigation enabled the view remembers each scope's manual pan and zoom
until the view is destroyed. Returning to a fitted scope fits it to the
current container size. On resize or return to a scope, a manual view
that would show no part of any block or boundary port starts following
Fit again. Reloading keeps the path and starts fitted.

### Readability

One set of sizing, placement and styling rules draws every model. No rule
names a model, a block or a class.

- **Every name has room.** The layout measures each name in the font that
  draws it, in the document that shows it. A block is at least as wide as
  its name with both controls, as its class name, and as its widest input
  and output names side by side. A range label is as wide as its text.
- **Registration names appear on one line.** The diagram measures and displays
  the same text. Spaces are preserved. Backslashes display as
  `\\`, line breaks and tabs as `\n`, `\r` and `\t`, and other control characters
  and Unicode line and paragraph separators as `\uXXXX`. Breadcrumbs, the
  page title and the inspector use the same spelling. Paths in the model,
  navigation and selections keep their original values.
- **A block reads from the top.** The name is on the first line, between
  the expand button and the enter link of a composite. The class name
  is flush left on the next line, below the 24 px targets of both controls.
  The port rows follow, inputs on the left and outputs on the right.
- **An expanded composite keeps its heading.** Its name and class stay in a
  band across the top. Its children and their wiring start below that band.
  Each of its own port names sits just above the port, clear of the wires
  that meet there on either side.
- **A range label sits on its own wire.** The wire enters one end of the
  label and leaves the other on a straight run. No other wire passes under
  the label. It overlaps no block, name, control, port, junction, bar or other
  label.
- **Blocks and wires stay apart.** Two blocks overlap only when one is an
  expanded composite that frames the other. A wire runs inside the composite
  that owns its connection and crosses no other block. No wire passes
  through a name.

The browser checks hold every scene below to these rules in the served page,
in a window of 1360 by 768 pixels after Fit. They read the drawn extent of
every name, control, label, port, junction, bar and wire from the page and compare
the range labels with the document's own ranges.

| Scenes | Shown |
| --- | --- |
| Four | Each example topology as it opens |
| Eight | The DDC root with `dut` expanded and every subset of its branches expanded |
| Eight | `dut` entered with every subset of its branches expanded |
| Three | Each DDC branch entered |

Each scene leaves a screenshot in `workbench/web/tests/browser/results/review`,
named for the scene.

### Inspection

The inspector view is `mountInspector(host, { send, linkTo, revealHop })`.
The optional `revealHop` callback receives a wire id. The page checks
that it belongs to the current trace before revealing it. The view draws an
`Inspection` or, for `null`, a hint that nothing is selected. The page
builds the data with `inspect(structure, selection)`, which answers `null`
for an item the document does not have. It checks that fact labels,
values and any notes are strings before the page commits a selection.

| Field | Meaning |
| --- | --- |
| `selection` | The item the facts describe |
| `title`, `subtitle` | A block's name and class, a port's name and its side of its block, or a wire's two ends |
| `composite` | The selected block's path when it has children. The page omits the action for the current scope by passing `null`, as for a leaf. |
| `expanded` | A boolean supplied only when the selected composite can expand or collapse in this drawing |
| `trace` | The optional list of upstream chains shared with the diagram |
| `groups` | Titled lists of facts in reading order. Empty groups are omitted |

A fact has a `label` and a `value`. It may carry a quieter `note`, such as
a type or a storage role, and a `select` item that the fact names. The
view draws these as given and reads no structure record itself.
