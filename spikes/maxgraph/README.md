# maxGraph canvas spike

A throwaway experiment, not part of Graphion. It tests whether the mxGraph
lineage (through [maxGraph](https://github.com/maxGraph/maxGraph) 0.25.2) can
be the diagram canvas for a live, inspect-first Graphion UI, with layout done
separately by [ELK](https://github.com/kieler/elkjs), and whether
[uPlot](https://github.com/leeoniya/uPlot) 1.6.32 can be its interactive
scope.

## Run it

From the repository root, with Node 20+ and uv:

```bash
npm --prefix spikes/maxgraph install
```

```bash
npm --prefix spikes/maxgraph run build
```

```bash
uv run --locked python -m spikes.inspection.server --model ddc
```

Open <http://127.0.0.1:8765/>. `--model ber` serves the BER testbench instead;
`--port` changes the port. The DDC testbench is the better demonstration
because it has three levels of hierarchy, two ADC channels, and an output
assembled from three branches. `--model my_module:build` serves any set-up
model of your own. The server and everything behind it live in
[`../inspection`](../inspection/README.md).

## What to try

- Click a block, port or wire: the inspector shows its declared facts and, for
  blocks, what the last run observed. The `source` row is a link that opens
  the defining class in VS Code.
- A wire that carries part of a port says which channels: `ch 2–3` for a
  selected range of its source, `→ ch 2–3` for the range of an assembled
  output it fills. The label and inspector show the shape the wire carries. Opening a
  scope on a sliced multichannel wire selects its first source channel.
- A port that is not its own producer says where its samples come from, one
  line per channel range for an assembled output (try `dut`). Each name is a
  link to that block.
- **Run** lets the model free-run on its own thread while the page watches.
  The tick rate appears after a quarter second of running observations.
  **Step** runs one root iteration.
- **Call tracing** switches observation of block calls on or off. Off costs
  the model nothing; on gives the call-order badges, timings and call strip.
- **Step call** pauses before each block's call. The block about to run is
  outlined and plots whose data is from the previous tick are dimmed.
- **Record** saves every tick for replay; a served recording gets a scrubber.
- Unrated ports offer an `array` scope by index and a normalized spectrum.
  Complex arrays show magnitude, with `time` available for real and imaginary parts.
- In the inspector, the `time` / `spectrum` / `constellation` buttons add a
  scope for that port. In a scope: drag to zoom, scroll to zoom about the
  cursor, Shift-drag or middle-drag to pan, double-click to reset, click to
  place a marker (two at most; the readout shows their difference). **Peak**
  moves the marker to the largest value in view, and **Auto** switches
  autoscale. None of this talks to the server.
- A scope on a port with several channels has a channel selector; zoom and
  markers stay when the channel changes. Try `bands` on `dut`: six channels,
  two from each branch.
- With **Auto** on, the range holds still under noise: it widens at once when
  data passes it and narrows after the data has stayed smaller for two to
  four seconds. Reset zoom or a double-click fits it afresh.
- **pop out** on a scope moves it into its own window: the card in the page
  becomes a one-line placeholder, and the scope returns, with its zoom and
  markers, when the window closes or on **bring back**. Ctrl-click opens a tab
  instead and leaves the scope in the page as well. The address names the port
  and view, so it can be bookmarked or opened by hand:
  `scope.html?path=root/dut&port=bands&view=spectrum&channel=2`.
- `in block` draws the port inside the block. On a free-running model these
  plots follow the display rate (up to 30 updates/s) until you open a scope.
  Click a plot to open its scope.
- Open the page in two windows: a step or a run in one shows in the other.
- `plot` beside an array parameter fetches it on demand (try FIR taps).
- Edit a Control value in the inspector; it is assigned between iterations.
- The chevron on a composite collapses or expands it. Double-click a composite
  to open it; the breadcrumb leads back.
- Drag blocks, scroll to zoom, drag the background to pan.

## What is in here

| File | Role |
| --- | --- |
| `src/layout.ts` | Description to ELK graph and back. No canvas code. |
| `src/main.ts` | maxGraph cells, labels, overlays, inspector, scope cards, polling. |
| `src/client.ts`, `src/wire.ts` | The page's side of the protocol: what it watches, its cursor (attachment and serial), rebinding when the attachment changes, refused changes and tagged values, waiting for a first attachment, and decoding of binary frames. |
| `src/dsp.ts` | FFT of any length, Hann window, spectrum, statistics and min/max decimation, checked against NumPy. |
| `src/scope.ts` | The interactive scope: uPlot for time, array and spectrum, a canvas for the constellation, and the marker layer. |
| `src/hold.ts` | The autoscale rule shared by scopes and thumbnails: round limits, widen at once, narrow after a while. |
| `src/popout.ts`, `scope.html` | A scope alone in a window, as its own client. |
| `src/frames.ts`, `src/plots.ts` | Text and freshness for a frame, and the rules for rebinding probes and in-block plots to a replaced model; thumbnails and parameter plots. |
| `check.mjs` | Drives the page in headless Chrome with real mouse input. |
| `scope.check.mjs`, `scope-demo.html` | The scope alone, on synthetic signals. |
| `dsp.check.mjs` | The page's transforms against NumPy, in Node. |
| `frames.check.mjs`, `client.check.mjs` | Freshness and rebinding, and the client's attachment cursor, refused changes and start-up against scripted replies, in Node. |
| `sweep.check.mjs` | The page and pop-outs against the BER sweep, read-only, from before the first root to after a failed start. It starts its own servers. |

`node check.mjs http://127.0.0.1:8765/ screenshots` (from this folder, server
running) repeats the checks and writes `screenshots/`. Add `replay` when the
server is serving a recording, or `unbound` for `--model unbound`.
`bash spikes/inspection/verify.sh` from the repository root runs every check
with its own servers.

## Results

The browser checks exercise live BER and DDC, replay, an unbound model, a
host-driven sweep, a feature classifier in live and script-owned modes, and scopes on both ends of a one-axis vector slice.
A scope whose bookmarked channel is missing offers the current channels.
Choosing one resumes plotting. The diagram and standalone scope also show
when another inspected model has taken over call observation.

- **Ports, wires, containers**: ports are child cells; ELK supplies positions
  and orthogonal bend points; composites are swimlane containers.
- **Drill-down**: the native `enterGroup` works and shows a composite's own
  ports at the edges of the view.
- **Badges**: cell overlays carry observed call order and a collapse toggle.
- **Live plot in a block**: a DOM node label hosts a canvas that survives
  redraws. Per-update values are written straight to that DOM. With four
  in-block plots and one scope, an update costs the page about 1 to 2 ms.
- **Locked topology**: delete, connect, clone and rename are all off; blocks
  can still be moved.
- **Channel ranges** (description schema 3): the three wires into the DDC's
  assembled `bands` and the three out of it each name their range, and the
  inspector lists the producer of each range. A scope on `bands` offers its
  six channels; in the check, channel 4 draws the first channel of the third
  branch, with its peak in the bin NumPy finds for that branch, and a
  different bin from channel 0.

### Scopes

- **Whole frames, reduced in the page.** The server sends each probed channel
  as raw bytes. The FFT, window, statistics and thumbnails are computed here.
  With the transform included, a 4096-point spectrum scope updates in about
  0.4 ms, so no worker was needed.
- **Markers read the data, not the picture.** In the browser check a marker's
  readout equals NumPy's value for that bin of the same frame to within
  1e-6 dB, and peak search lands on NumPy's largest bin in view.
- **Zoom survives updates**, and a marker keeps its sample index and reads the
  new data each update.
- **Interaction is local.** While the check zooms, places a marker and runs a
  peak search, the only requests the page sends are its unchanged idle poll.
- **A popped-out scope is another client.** It shows the same tick as the main
  page, follows a step or a seek made there, and works on a recording.
- **Popping out moves the scope.** Before, a signal shown in a block, in the
  side panel and in a window was fetched twice and drawn three times. Now the
  page stops asking for a popped-out signal and stops drawing it. The page
  cannot follow a tab opened with Ctrl-click, so that still copies.
- **The plot you watch sets the pace.** On first Run the BER diagram's
  constellation is the only plot. It follows the model's snapshots at up to
  30 updates/s. When a scope opens, it takes that rate and the diagram plots
  become 5 Hz previews. Moving the last scope to a pop-out lets the diagram
  poll at 5 Hz too. A host-driven model follows the same rule: with no scope
  open, a plot inside a block redraws on each of the host's publications,
  about 10 a second in the BER sweep.
- **Automatic ranges hold still.** Fitting the range to every frame made the
  axes follow that frame's outermost noise sample, and the picture shook at
  the update rate. The range now sits on round values, widens at once and
  narrows at most once every two seconds, only when the data has stayed
  clearly smaller. The constellation is centred on the origin, so a signal
  with a large offset sits off-centre until the user pans. In the check the
  axes are identical across 20 noisy frames, in both a constellation and a
  time view.
- **Update cost** of one scope, transform and draw together, median in
  headless Chrome: 0.4 ms for a 4096-point spectrum, 0.5 ms for 4096 complex
  points in time, 0.3 ms for a 1024-point constellation.

### What uPlot could not do

[`SCOPE-NOTES.md`](SCOPE-NOTES.md) has the detail, read from uPlot's source.

- **No wheel zoom and no pan.** Both are written here, on top of its x scale.
- **No markers or annotations.** Placement, drawing, peak search, delta and
  readout are all written here, in its draw hook.
- **No scatter plot worth using.** Its mode 2 has no default path builder and
  no equal aspect ratio, so the constellation is a plain canvas with its own
  zoom and pan. Markers on the constellation are not done.
- **It does not resize itself**; a ResizeObserver does it.
- **`setData` resets the zoom by default**, and with the reset off it does not
  redraw. Each update sets the data and the x range together in one batch.
- It did not need explicit decimation: its line builder already draws minimum
  and maximum per pixel column once there are four points per pixel. The
  decimation written here is used only by the thumbnails.

### What did not work as assumed

- **Native folding hides a composite's own ports** (0 of 4 stayed drawn).
  Collapse is therefore a rebuild with a new layout, not a fold.
- **HTML labels assume `content-box`**. A global `box-sizing: border-box`
  reset shifts every label by half its height.
- **Tooltips moved to a plugin** (`TooltipHandler`), so mxGraph examples do not
  port unchanged; DOM-node labels work but are not in the typings.
- **Wire labels are separate cells** placed by ELK. A wire rerouted after a
  drag leaves its label behind.
- **maxGraph cancels mouse events inside labels.** It works in pointer events,
  so a `mousedown` listener on a canvas in a label never fires; `pointerdown`
  and `click` do.
- **Dragged positions are lost** on any rebuild; layout pins are not done.

### What the description was missing

`describe()` was enough for structure. The inspection layer's document adds
what the UI needed:

- Source file and line, and the class's own docstring.
- Per-port rate. It comes from the DSP `stream_ports` convention, so a block
  outside that convention (the DDC `Stimulus`) shows "rate unknown".
- Bytes per buffer, worked out from the description's resolved shape and
  dtype.
- Whether an output holds data yet. Output storage is unspecified before the
  first run and after reset, so the spike shows "not run yet" from its own
  tick count; the framework does not track this.
- A display hint. A registry in the layer says that `Spectrum.psd` and
  `ConstellationViewer.points` are worth drawing inside the block.

## Not covered

Large models (the biggest here has 23 blocks), a VS Code webview, dark theme,
keyboard access, touch input, Firefox and Safari. For the scopes: a time
history longer than one frame, cursors shared between windows, a channel
selector for the plots inside blocks (they draw channel 0), several channels
overlaid in one scope, screens with a pixel ratio above 1, and frames holding
NaN.
