# Workbench

The Workbench shows the structure of a configured Graphion model in a browser
tab and exports it as JSON. It reads the model after setup and never runs a
frame. It lives in this checkout and uses the repository's Python development
environment. The page also needs Node 22 to build.

## Open an example

Run from the repository root with [uv](../README.md#development). Build the
page once, and again after changing anything under `workbench/web`.

```sh
uv run --locked just workbench-sync
uv run --locked just workbench-build
```

Then name a configured example.

```sh
uv run --locked python -m workbench ddc
```

| Name | Configured model |
| --- | --- |
| `time-domain` | [Time domain](../examples/time_domain.py), one channel, 256 samples at 1,024 Hz |
| `ddc` | [DDC testbench](../examples/ddc/README.md), two input channels, 4,096 samples at 1.024 MHz |
| `ber-bpsk`, `ber-qpsk` | [BER testbenches](../examples/ber/README.md) with the constellation viewer disabled |
| `ber-bpsk-viewer`, `ber-qpsk-viewer` | The same testbenches with the [constellation viewer](../examples/ber/README.md#live-constellations) enabled |

Both BER pairs use the live example's default 10 dB Es/N0 and 4,096-bit frames.

The command prints a loopback address, opens it in the default browser and
serves until Ctrl+C. The tab shows the model's top level, laid out
automatically with signal flow from left to right.

- Each block shows its name, its class and its ports in declaration order,
  inputs on the left and outputs on the right. A standalone leaf appears as
  one block labelled `root` with its class and ports.
- Click a block, a port or a wire to see its facts in the inspector beside
  the diagram. A block shows its class, context, Params, Controls, ports
  and State. A port shows its dtype, shape, rate and storage role. A wire
  shows both ends and their channel ranges. Click anywhere in a linked
  row to inspect the item it names. Press Escape or click the empty canvas
  to clear the selection.
- Click the boxed **+** on a double-outlined block to expand it in place.
  Click **−** to collapse it. The button stays put at the current zoom.
  Press **Fit** to see the whole drawing again. You can also select the
  block and use **Expand** or **Collapse** in the inspector.
- Click the chevron after the name to open the block on its own, or select the
  block and use Open in the inspector. The block's own ports appear at the
  edges of the diagram. Use an ancestor breadcrumb to return to that
  scope. Click the current breadcrumb to inspect the scope itself, including
  the root. The browser's Back and Forward buttons also work. The tab
  title shows the path to the current scope.
- The inspector keeps the same item as you navigate, expand or collapse. A dashed blue outline
  marks the composite that contains it when the item is hidden inside.
  For example, select `fir` inside `dut/ddc1` and return to `root`. Follow
  the dashed outlines on `dut` and then `ddc1` to find `fir` again.
  If an item or expansion fails, use **Back to diagram** to return
  to the last working view.
- Tab reaches the block, then the expand or collapse button, then the
  chevron. Enter acts on the one in focus.
  Use a block's inspector rows to reach its ports and a port's rows to
  reach its connections. Clearing from the inspector focuses the current
  breadcrumb.
- Each wire is one recorded connection. A range such as `[2:4]` selects
  source rows. An arrow shows placement at the destination, as in
  `→ [2:4]` for a whole source or `[0:2] → [2:4]` for selected rows.
  A vertical bar marks the final join of two or more contributions to
  an output. Earlier joins form a plain T or, where four arms meet,
  a dot. Dots also mark fan-out. Wires crossing without a dot or bar
  are unrelated. Click the bar to inspect that output,
  or a label to inspect one wire. Follow the row ranges through the bar
  even when a different pair of wires lines up.
- Select a port or wire to see its **Upstream trace**. The selection stays
  blue. Teal marks the visible path back to the source. Click a step in
  the inspector to reveal the connection without changing the selection.
- Drag anywhere in the diagram to pan and scroll to zoom. The page
  remembers each scope's pan and zoom while you explore. The lower left
  Fit button makes the current scope follow the window size again.
  Fit can enlarge a small diagram up to 125%. The diagram is read-only.

In the DDC example, expand `dut` and then `ddc1` to see the middle branch
alongside the other two. Collapse and expand `dut` again. The page remembers
that `ddc1` was expanded, even when you open `dut` on its own. Reloading
clears the selection and collapses every block.

Select the `bands` port of `dut` to compare its
declared shape `(3 * C, N / 16)` with the resolved `(6, 256)`. Open `dut`
to see how three branches fill `bands`.
Open `ddc1` to see the tuner and filters in the middle branch. The address
now ends in `#root/dut/ddc1`. Reloading opens that scope fitted to the page.
The link works while the server is running. Pass `--port PORT` for a fixed
port and `--no-browser` to open the address yourself, for example through
a forwarded port.

## Trace a signal

At the DDC root, select the input `x` of `scope1`. Read the trace from
top to bottom. The whole input comes from rows `[2:4]` of `dut.bands`,
which come from the whole `y` output of `ddc1`. Its producer is `fir.y`.
The trace stops there. The filter's input carries a different signal.

Choose the `fir.y` step to see the wire. If that wire is already drawn,
the diagram pans as needed at the current zoom. Otherwise the page opens
the block that owns it. Back returns to the previous scope.

Select `dut.bands` to see all three contributing paths. Select a wire to
follow just the rows it carries. A wire that reads from two producers shows
two paths, with the rows given separately at each step.

## Open your own model

Call `show` after setup, from a script run at the repository root.

```python
from examples.ddc.ddc_tb import ADC_RATE, Testbench
from graphion import Ctx
from workbench import show

model = Testbench()
model.setup(Ctx(rate=ADC_RATE, n=4096, channels=2))
show(model)  # returns after Ctrl+C
```

`show` takes the structure once. Changing the model afterwards does not change
an open tab. See the [launch contract](CONTRACTS.md#launch) for what the
server does and refuses.

## Export the examples

```sh
uv run --locked python -m workbench --export dist/workbench
```

The command creates the directory and writes or replaces one JSON file per
name in the table above, such as `ddc.json`. Each file carries Workbench
version 1 and Graphion description schema 3. Regenerate older unversioned
exports and rebuild the page from the same checkout.

## Inspect a model in Python

Call `structure_document` after setup. For example, the following prints the
terminal producer of the middle DDC spectrum's input.

```python
from examples.ddc.ddc_tb import ADC_RATE, Testbench
from graphion import Ctx
from workbench import structure_document

model = Testbench()
model.setup(Ctx(rate=ADC_RATE, n=4096, channels=2))
document = structure_document(model)
(source,) = document["sources"]["ports"]["root/scope1"]["x"]
print(source["path"], source["port"])  # root/dut/ddc1/fir y
```

See the [structure document contract](CONTRACTS.md#structure-document) for
channel coordinates, rates and the distinction between declarations and
current values.

## Check the Workbench

```sh
uv run --locked just check
uv run --locked just workbench-check
```

`just check` covers the Python side, including the exporter and the server.
`just workbench-check` covers the page. It needs the packages from
`just workbench-sync` and an installed Google Chrome. It exports the examples
and additional test models to `workbench/web/tests/fixtures`, type-checks the
TypeScript, runs the headless tests under Node, builds the page and then
drives Chrome. The extra models check an external input and a wire that
spans two producers. The tests also export unusual block names, banks of
contributors and a reader of just the middle band.

The Chrome checks include the [readability rules](CONTRACTS.md#readability)
for the four example topologies and for the DDC expanded and entered. Each
of those 23 scenes leaves a screenshot in
`workbench/web/tests/browser/results/review`. Compare them after changing
a size, a spacing or a style.

## Work on the page

The page's source is in `workbench/web`.

| Directory | Holds |
| --- | --- |
| `src/core` | Structure types, scene projection, the [workspace](CONTRACTS.md#workspace-and-inspection) reducer, inspection facts and [backward tracing](CONTRACTS.md#backward-tracing). No browser API. |
| `src/layout` | Sizing rules and the ELK Layered adapter. No browser API. |
| `src/views` | The [view host](CONTRACTS.md#view-host), the React Flow diagram and the inspector. |
| `tests/core` | Tests that run under Node without a DOM. |
| `tests/browser` | Playwright checks of the diagram inside a frame and of the served page with its inspector. |

For quick iteration, serve one model on port 8765 and start the development
server in another terminal. It reads the model from that port.

```sh
uv run --locked python -m workbench ddc --port 8765 --no-browser
npm --prefix workbench/web run dev
```
