# Inspection layer spike

A throwaway experiment, not part of Graphion. It tests a layer between a model
and its user interfaces: one protocol, a session behind it, and one adapter per
kind of target. The page in [`../maxgraph`](../maxgraph/README.md) is its only
client so far. It was built without changing `src/graphion`; it uses the
core's `walk_blocks()` and `resolve_sources()` instead of its own walk and
connection-following, so a port wired to a channel range, or assembled from
several producers, shows the samples the model reads there.

## Run it

From the repository root, with the page built (see the maxGraph README):

```bash
uv run --locked python -m spikes.inspection.server --model ddc
```

Open <http://127.0.0.1:8765/>. `--model ber` serves the BER testbench,
`--model unbound` a model that cannot run, `--trace` starts with call tracing
on, and `--port` changes the port.

Any set-up model can be served by reference, as `module:attribute` or
`path/to/file.py:attribute`. The attribute is the block, or a function that
takes no arguments and returns it:

```bash
uv run --locked python -m spikes.inspection.server --model my_package.my_module:build
```

The layer never chooses a context: the model arrives set up, as its own host
script would run it. A script that already holds one can serve it directly:

```python
from spikes.inspection.server import serve

serve(testbench)  # blocks; the page then runs the model with Run and Step
```

### Feature vectors and a script-owned loop

To step a classifier from the page, run
`uv run --locked python -m spikes.inspection.server --model spikes.inspection.feature_scores:build`.
Step once and inspect the rectifier's input. The source link leads to the
linear scorer. Its three input features give class scores of `[7, -3]`.
The rectified output is `[7, 0]`. The **array** scope reads each value by
index. Spectrum uses cycles per sample for ports with an unknown rate.

To run the same model under its own loop, use
`uv run --locked python -m spikes.inspection.feature_scores`. This script
uses `with inspect_host(name) as host` from `spikes.inspection.server`.
It calls `host.progress(root, label, completed, None)` before the first
iteration and after each run. The browser watches alternating score vectors
from safe copies. The first observed production can be stamped. Later
publications report unknown freshness because this host leaves continuous
call observation off. The iteration count identifies the safe copy point.
The `review` stage computes a decision margin on odd iterations and retains
its previous output on even ones. Open an array scope on `root/review.margin`.
With live tracing enabled, tick 2 retains tick 1's margin and tick 3 stamps a
new production. Both values are 7. In the host loop both readouts say
“tick unknown”. The stage's `evaluations` state counts actual productions,
so the browser check can independently verify which iteration ran it.
A generic scope lacks that model-specific evidence in the default host mode.

Run `uv run --locked python -m spikes.inspection.feature_scores --observe-calls`
to keep the observer armed. Equivalently, pass `observe_calls=True` to
`inspect_host()`. Each outer `root.run()` is one iteration. The review margin's
stamps are 1, 1, 3, 3 on the first four ticks; the call strip explains the skips.
A progress callback may span several runs. Its snapshot shows the last run's
calls and each output's own production tick, including a production between
callbacks. Run, pause, step and trace settings remain under script control.

If another model takes observation, the existing publication retains its
evidence. Before copying signals again, the host drops the old stamps. If a
producer raises during a write, the host can call `host.fail(error)` and keep
serving the context. The fault publication retains the previous safe samples,
state, stamps and calls.

With `observe_calls=True` the observer also sees the script's own
`root.reset()`, or a reset of one child, and retires the evidence of each
block as the reset reaches it. A stamp earned before a reset is never shown
after it, whether or not the script says anything. A reset can raise
part-way, so each block reports what happened to it:

- a block whose reset returned is "unrun";
- a block whose reset started and raised is "production unverified";
- a block the reset never reached keeps its samples and stamp.

A failure in the second child therefore leaves the first "unrun", the second
and their parent "production unverified", and a third untouched. That watch
sits on the reset entry, so ordinary runs emit no additional monitoring
events.

`host.note_reset()`, called on the host thread right after a `root.reset()`
that returned, is still worth calling. It publishes the cleared state at once
instead of at the next progress callback, and `frame=0` tells the inspector
that the script restarted its counter. Without `observe_calls` it is the only way the
inspector learns of a reset. A failed attempt consumes no completed tick. A
child that runs in the first successful iteration after the reset earns that
iteration's stamp; a skipped child remains unrun.
Split root phases or a differing progress count publish unknown stamps and
discard unattributable calls. The host count becomes the baseline for the
next successful root run.

The inspector and footer report “not observed” when call records are
unavailable. An absent block is reported as “not called” only for a complete
root call trace. The model uses the same importable block definitions in
both modes so bookmarked scopes can rebind.

### Replay and the BER sweep

To replay a recording with no model loaded:

```bash
uv run --locked python -m spikes.inspection.server --replay spikes/inspection/recordings/<name>
```

Recordings are made with the page's **Record** button and land in
`spikes/inspection/recordings/` (not tracked).

To watch the BER sweep while it runs, read-only:

```bash
uv run --locked python -m spikes.inspection.server --sweep --stop 4 --bit-cap 200000
```

The sweep starts with the server, on a thread of its own, and runs the
example's `sweep()` with its own loop and timing. `--start`, `--stop` and
`--step` choose the Eb/N0 points in dB; `--error-target`, `--bit-cap`,
`--frame-size` and `--seed` are passed to `sweep()`, and `--delay` waits that
many seconds before starting it. When it ends, the server prints the results
and keeps serving the final snapshot.

## Parts

| File | Role |
| --- | --- |
| `document.py` | Composes the model document: `describe()` plus facts from named providers, with each kind of fact's origin stated, and the sources map: every port address to the terminals `resolve_sources()` reported at attachment, with the channel ranges each supplies. The session, recorder and replay read signals through that map, so every alias of a signal selects the same samples with or without a model. |
| `snapshots.py` | A snapshot: one moment of a target, copied once, immutable, shared by every client. |
| `adapter.py` | The live adapter for the Python/NumPy frame profile. The only code that touches block objects. Runs the model on its own thread, publishes snapshots, and decides which ports may be shown. Also loads a model by name or reference. |
| `observer.py` | Observes run entry points with `sys.monitoring` and keeps each producer's production evidence: whether it has produced since reset, and the tick of its last observed production. |
| `recording.py` | Writes the session's stream to disk, and a replay adapter that serves it back through the same snapshot contract. |
| `host.py` | A read-only adapter for a model whose host owns setup, execution and timing, fed only from the host's progress callback. `ber_progress()` adapts the BER sweep's callback to it. |
| `session.py` | One protocol over any adapter, for any number of clients. Never touches a block. |
| `wire.py` | The binary form of an observation: a JSON header, then every frame's raw bytes. |
| `views.py` | Summaries of live values, and NumPy reference reductions the page's own are checked against. |
| `server.py` | HTTP transport: URLs mapped to session calls, connections kept alive. `serve(root)` for a script's own model. Also starts the BER sweep in `--sweep` mode. |
| `check.py`, `fixtures.py`, `bench.py`, `bench_client.py`, `dsp_fixture.py`, `verify.sh` | Checks and the small models they use, speed measurements, and the full run of both. |

The adapter contract is small: `capabilities`, `document()`, `position()`,
`publication()` (a document and its position, read together),
`snapshot(ports, blocks, since, attachment)`, `safe()`,
`read(path, name, attachment)`, `advance()`, `reset()`, and the optional
`run()`, `set_trace()`, `write_control()` and `seek()`. `attachment` names the
document the request was resolved against. A client offers only what the
adapter advertises.

## How a client is served

A client sends the probes it shows, the block it inspects, and its cursor:
the attachment and serial of the last snapshot it was given. The server keeps
nothing per client. Execution
state belongs to the adapter and is shared, so a step taken in one window is
seen by every other.

- **A probe names a port and a channel; the document says which signal that
  is.** The session resolves it to a terminal (a producer's output or an
  external input) and a row of it. A forwarded port is the whole of its
  producer. An input wired to channels 2 to 3 of an output reads those rows.
  An assembled output reads each range from the branch that produces it:
  channel 3 of the DDC's six-channel `bands` is channel 1 of `ddc1/fir.y`.
  Presence and stamps are the producer's. A channel the port does not have is
  refused with the reason, and the adapter is not asked.
- **Publishing is armed by demand.** A request arms the next publish. The
  model thread copies at the next tick boundary only if armed and at most 30
  times a second. A running model nobody asks copies nothing; the cost to it is
  one attribute read per tick.
- **Watched ports have a lease.** The watched set is the union across clients,
  and a port drops out three seconds after the last request that named it. A
  hidden browser tab stops asking, so it stops costing.
- **A stopped model is read on request.** At idle, at a call-step pause or
  after a fault no tick boundary is coming, so the asking thread copies under
  `safe()`. Staleness marking at a pause works as before.
- **Stamps are captured with the data.** Each frame carries the stamp that
  was true when its bytes were copied, and the snapshot is swapped in by
  reference, so a slow client can still be sending one while the next is made.
- **A serial is ordered only within one attachment.** Every document carries
  an opaque attachment id, minted when the adapter attaches a root, and every
  snapshot carries the id of the document it was resolved against. A request
  whose attachment is not the current one is answered in full, even when the
  serials happen to coincide. The client never applies an answer about another
  attachment: it fetches the current document, and if the attachment really
  changed it rebinds and starts a new cursor at serial zero. The same covers
  a restarted server, whose serials start again, so the page needs no reload.
  Late answers, document requests included, cannot undo a newer state.
- **A change names its attachment too.** A step, run, reset, trace switch,
  control write, recording or seek that names another attachment, or none, is
  refused with `409` before it takes effect. The page fetches the current
  document and says nothing was done; the user issues the change again if
  they still mean it.
- **`since` makes an unchanged model cheap.** A request naming the current
  serial gets an empty 204. While the model runs, such a request is held until
  the publish it armed, for at most one period, so a client asking in a loop
  sleeps instead of spinning.
- **Frames travel whole and binary.** One channel per probe, as raw
  little-endian bytes with dtype, full shape and stamp. A channel over 65,536
  samples is cut and marked `truncated`. Two probes on one signal share one
  copy in the snapshot and on the wire, whichever alias each named. A port
  with two axes or more has channels on its leading axis, and what follows is
  sent flat. A port with one axis or none is sent whole.
- **The page reduces.** Decimation, the windowed FFT and statistics run in the
  browser. `views.reference` keeps the NumPy version for the checks.

## Presence and freshness

A frame carries samples or a reason in `missing`. Samples come with a stamp:
the tick that last produced them, or `null` when that is not known.

| Situation | Frame |
| --- | --- |
| External input with a value bound, also where it is forwarded | The host's samples, even at tick zero; stamp `null`. |
| External input with nothing bound | `missing: "unbound"`. |
| Output whose producer has not run since attachment or reset, every tick of that observed | `missing: "unrun"`. |
| Output whose producer was seen completing `run()` or `run_output()` | Samples, stamped with that tick, even before the root returns. A forwarded alias has the same evidence. While a later producing call is open, for example at a pause inside it, the stamp is `null`, since the buffer may be half rewritten. |
| `run_update()`, or a child skipped while observed | The previous presence and stamp are kept. |
| After a tick nobody observed | Outputs seen before keep showing, stamp `null`. Others are `missing: "production unverified"`. |
| A call raises part-way | Calls still open lose their stamp; their bytes are shown only if they were shown before. A producer that raised before ever completing is `missing: "production unverified"`: from outside, a rejection before the hook looks the same as a raise after a partial write. A caller that catches the error gets credit for its own return, and a retry it makes keeps its own depth and stamp; the raising call is marked `raised` in the trace. |

The first root iteration after attachment and after every reset is observed
even with tracing off and nobody watching, so a probe added later can show an
output produced once. After it, calls are observed only while tracing is on.
The trace setting the user sees is not changed by that first observation.

The page derives freshness from the stamp and the tick being shown: **fresh**
when equal, **stale** when earlier, **unknown** without a stamp. A position's
`tick` counts completed ticks; its `attempt` names the tick being shown when
that differs: the one in progress at a call-step pause, or the one that
faulted. Its `time` says when `tick` was true, on the server's monotonic
clock. The server reports no tick rate: each client measures one from the
positions it accepted, so a late answer, or one about another attachment,
cannot disturb what a page shows. Recordings store the same
decision per frame (format `graphion.inspection.recording/1`; older ones are
refused), so replay and seek show what the live view showed. A recording
holds each terminal once, whole, with the document that maps ports to them
(`graphion.inspection.document/2`; a recording with an older document is
refused).

`since` is a snapshot serial, not a tick: at a call-step pause the data changes
while the tick does not.

## A host-driven model: the BER sweep

The sweep builds a new root for every point and runs its own loop. Its only
hook is `progress(tb, name, frame, frames)`, called with `frame` 0 before the
first iteration and then about ten times a second. `host.py` is fed from that
hook and nothing else.

**The host's thread is the only one that copies model state.** The host session's lifecycle is
small, and every transition is made by the host's thread; a transition from
any other thread, or one the table lacks, is refused.

| State | Event | Result |
| --- | --- | --- |
| Waiting for a first root | First callback for A | Publish A running, under a new attachment id |
| Running A | Callback for A | Publish A's next snapshot |
| Running A | First callback for B | Publish B running, under a new attachment id |
| Waiting or running | Host finishes or fails | Publish the terminal state once, with any error |
| Ended or faulted | A late probe | Answered from the final publication; state and serial stay |

Each publication is one reference to an attachment and a snapshot of it.
Request threads read publications and never make one, so a document and its
position, or a snapshot and its frames, always come from one root.

- **A new root's document** is composed when its first callback arrives: the
  core resolves its endpoints and a new attachment id is minted. The shared
  observer is armed for the root's first iteration, and that observation ends
  when the root's first `run()` returns, since the next callback may come many
  iterations later. Later iterations run unobserved, so their stamps are
  unknown; the outputs stay displayable.
- **Each attachment has its own leases.** A request is resolved against one
  attachment's document and renews leases in that attachment only, so a late
  request about an earlier root cannot make the current one copy a signal it
  would not resolve to. A root's first publication therefore has no frames;
  a client rebinding to it is copied from the next callback.
- **Snapshots are made on the host's thread**, in the callback, with the same
  frame copy as the live adapter. Polling and socket writes stay on request
  threads, and the host never waits for a client. A long poll wakes on a new
  root as well as a new serial.
- **A request is resolved against one attachment.** The session takes the
  published document, resolves every probe against it, and takes a snapshot.
  If the snapshot's attachment differs, because the host replaced its root in
  between, it resolves again. Separate requests may straddle a root change;
  each answer is consistent in itself, and a page applies it only to the
  attachment it shows.
- **Each window rebinds on its own.** The diagram page and a popped-out scope
  each clear their frames, trace and stamps, and rebind a probe by path, block
  definition, port and channel. A pop-out gets the definition from the page
  that opened it, so one that opens after a replacement still rebinds by what
  was clicked. Zoom and markers are reset when the probe's dtype, shape or rate
  changed, kept otherwise; plots drawn inside a block, and defaults the user
  hid, stay with a block of the same definition. A probe the new root cannot
  show is marked unavailable and no longer asked for.
- **When the sweep ends** that is published once, as the next serial. A probe
  added after it is answered at that same serial, from the final frames if its
  signal was captured, alias or not, and as
  `missing: "not captured before host ended"` otherwise. If the sweep fails,
  the position says why.
- **Before the first root** a document request is answered `503` and pages
  ask again, saying they are waiting. A host that fails before attaching
  anything is reported with its error, and one that ends without attaching
  anything (an empty range of points) says so; neither is waited for.
  `--delay` holds the sweep back so a page can be opened first.
- **It is read-only.** The adapter advertises no execution, trace, write or
  record capability and refuses those calls; the page hides those controls.
  A configuration value is read from the attachment the client names and
  tagged with it, and the page draws it only if it still shows that one. A
  plot already on screen is redrawn from the new root's value when the root
  changes. A value that cannot be plotted, such as one over 65,536 elements,
  is refused with the reason.
- **A short history** (`GET /api/history`) keeps the last 64 attachments,
  terminal states and refused stale changes, each with attachment and serial,
  for example `control rejected: requested A, current B, serial 42`. It says
  why a page refreshed without interleaved thread logs, and costs nothing per
  block call.

## What was checked

```bash
bash spikes/inspection/verify.sh
```

runs the Python layer checks, client and scope checks, NumPy comparisons,
and browser checks against live models, replay, and a host-driven sweep.
The browser exercises recovery from a missing bookmarked channel and compares
the plotted samples of a vector slice and its full source.

- **Every alias of a signal shows the same samples.** On the DDC testbench a
  forwarded output, a forwarded input, a channel of the assembled `bands` and
  a channel of an input wired to a range of `bands` each match their producer
  byte for byte, with the same stamp, live and in replay with no model, and
  match what the model itself reads at that port. Each of the six channels of
  `bands` resolves to the branch and row that the core's `resolve_sources()`
  names; channel 6 is refused.
- **A row range without a channel axis.** A one-axis input wired to elements
  2 to 3 of a four-element output shows those two values, and a scalar input
  shows its one value. Replay shows the same.
- **Any set-up model can be served.** A model is loaded from
  `module:function`, `file.py:function` or `file.py:instance` and stepped. An
  unknown name, a model that is not set up, a missing attribute and an object
  that is not a block are each refused with what is wrong.
- **Call tracing is switchable.** Off removes the instrumentation after the
  first tick; on gives call spans and a stamp for every production.
- **Call-level pause and step.** The model thread blocks inside the tracing
  callback before a block's call. Stepping visits every call in traced order.
  While paused, data from blocks that have not yet run this tick is marked
  stale.
- **Nobody watching costs no copies**, two clients on one port cost one copy
  per snapshot, the rate cap holds, and a port nobody asks for any more drops
  out after its lease.
- **A client asking in a tight loop does not starve the model.** Before
  requests were held, such a loop took the interpreter from the model thread
  and left it at 1% of its speed.
- **Reset from a paused tick** finishes the tick first; a hook is never
  abandoned part-way.
- **Replay is exact.** Five recorded ticks replayed through the same session
  code give every frame back byte for byte.
- **Replay needs no model.** The page works from a recording: plots, call
  strip, inspector, new probes, a scrubber and popped-out scopes.
- **A model with an unbound external input** attaches, describes itself,
  reports `unbound` for that port and for the ports it is forwarded to, and
  reports the failed run as a fault that reset clears. This is the first check
  that injects a fault.
- **NaN, infinity, complex and enum values** in State or Controls summarize to
  strict JSON.
- **A host replacing its root under an open pop-out.** With prbs.y popped out
  and mapper.y in the page, each window holds an answer about one sweep point,
  waits until both show the next, and is then handed the held answer. Both
  discard it and keep the newer point's frames. From BPSK to QPSK, prbs.y keeps
  4,096 samples and goes from 1 to 2 MHz, mapper.y stays at 1 MHz and goes
  from 4,096 to 2,048 samples, and zoom and markers are reset; between two
  BPSK points they are kept, as is a plot chosen inside a block. A pop-out
  whose first document request is held until the next point rebinds by the
  definition that was clicked. After a server restart both windows follow the
  new attachment at a lower serial without reloading.
- **A stale change takes no effect.** Each of advance, run, reset, trace,
  control, record and seek, sent with another attachment or none, is refused
  and its side effect checked absent: the tick, the running state, the trace
  setting, the Control's value, the recording directory and the replay cursor.
  Each refusal is in the history.
- **The host session stops once.** For both finish and failure, a long poll in
  flight wakes with the terminal state at the next serial; a reader paused
  after taking the running publication answers from it and publishes nothing;
  every later reader, and late probes, see the terminal state at that serial;
  and a callback after it is refused.
- **The sweep's results are unchanged by inspection**: identical with the
  adapter off, attached and unwatched, and watched, for one seed and budget.
  An unwatched sweep copies nothing; probes on two signals cost one copy per
  signal per published snapshot, aliases included.

## Model speed

Run `uv run --locked python -m spikes.inspection.bench --models ber ddc --rounds 5 --seconds 1`.
Each round measures the inspected model first. It reads the completed tick
and monotonic clock together at the start and end of the interval. After
resetting the same model, the same worker thread replays the exact warmup
prefix and times a plain `root.run()` loop over the same ticks. Each probe's
final buffer must match byte for byte before the pair contributes a ratio.
These examples have repeatable resets, including their random generators.

The table printed by the command gives median inspected throughput as a
percentage of its paired bare throughput, the range across rounds, and
client update rates and sizes. Clients poll the HTTP server from separate
processes. System load and the order of the two runs can still affect timing.

In one five-round run on a single machine, unwatched throughput was 97.3%
of bare for BER (96.2–99.0%) and 99.6% for two-channel DDC (97.7–101.5%).
Every pair reproduced the final probe buffers. DDC with one polling client
reached 103.4% of bare, and three clients reached 102.5%. The timing
experiment leaves the cause of those above-bare ratios open.

### Historical measurements

The tables below used the previous wall-time harness. Its bare loop ran on
the main thread, and its two sides could measure different tick intervals.
Both tables used a single ADC channel on DDC.

"Before" is the layer as it was at commit `168f089`, measured with the same
harness (five rounds; "after" is seven): reduction under the lock, JSON, a new
connection per poll. One run of each on one machine. Bare speed was 1289
ticks/s for BER (10 blocks) and 1622 for DDC (23 blocks).

| Condition | BER before | BER after | DDC before | DDC after |
| --- | --- | --- | --- | --- |
| Attached, nobody watching | 103% (98–105) | 99.5% (99–101) | 99% (97–101) | 99.6% (98–102) |
| 4 probes at 30 Hz, one client | 97% (95–98) | 98.0% (97–99) | 96% (92–99) | 97.5% (97–99) |
| 4 probes at 30 Hz, three clients | 84% (84–87) | 96.5% (96–98) | 88% (86–90) | 96.6% (94–97) |
| Call tracing on, nobody watching | 99.5% (96–100) | 95.7% (94–99) | 91% (85–103) | 90.1% (89–93) |
| Call tracing on, 4 probes at 30 Hz, one client | 93% (90–100) | 93.8% (93–95) | 83% (77–86) | 87.4% (77–89) |
| One client asks for one tick at a time | 29% (28–30) | 56.7% (51–57) | 37% (37–38) | 57.1% (55–64) |
| Recording every output | 53% (47–65) | 61.3% (45–63) | 52% (38–55) | 53.9% (51–57) |

"Before" and "after" both predate the step 1 observer rewrite (production
evidence, first-iteration observation, open-call tracking). The same harness,
seven rounds, after that rewrite and after merging the DDC stimulus fix from
`main` (bare speed now 1380 ticks/s for BER and 1765 for DDC):

| Condition | BER | DDC |
| --- | --- | --- |
| Attached, nobody watching | 98.9% (96–102) | 98.8% (95–101) |
| 4 probes at 30 Hz, one client | 98.4% (97–100) | 98.8% (96–100) |
| 4 probes at 30 Hz, three clients | 98.3% (95–99) | 96.6% (96–99) |
| Call tracing on, nobody watching | 95.7% (89–97) | 87.9% (86–91) |
| Call tracing on, 4 probes at 30 Hz, one client | 93.6% (92–97) | 86.0% (84–88) |
| One client asks for one tick at a time | 56.9% (56–57) | 59.4% (58–60) |
| Recording every output | 54.9% (52–57) | 46.6% (46–48) |

Untraced cost is unchanged. Traced DDC is about two points slower than the
90.1% above, from the per-call bookkeeping that tracks open calls and
reconciles calls that raised. Recording DDC is lower too; part of that is the
faster bare model, and this run does not separate the two.

**The DDC columns above are of the DDC with one ADC channel.** The example
now runs two, with its three bands assembled into one output, and the spike
serves it that way. Its speed under inspection was measured again after the
sources map went in, and the result is not usable: two runs of the same
harness on one afternoon put "attached, nobody watching" at 96.1% (87–100)
and at 109.6% (109–122) of bare, with bare itself at 1106 and 881 ticks/s.
The results varied with other work on the machine. Those measurements did
not isolate the cause of the discrepancy. Two other measurements were reported:

- BER, same harness, five rounds: 100.1% (99–102) attached and unwatched,
  98.4% (98–99) with four probes and one client, 95.6% (94–99) with three
  clients, 95.2% (92–97) traced and unwatched. All within the spread of the
  table above.
- A scratch DDC measurement used the adapter's own
  loop with tracing off, then on, for five alternating one-second rounds: 89.0%
  (87–90) with one ADC channel and 92.5% (91–94) with two, which is 69 and
  83 µs a tick. The measurement script is outside this repo. A separate
  scratch run of an observed classifier host on one machine, three rounds,
  reported about 8 µs extra per iteration. These figures describe those runs.

Each client received 29.2 updates a second in every polled row, before and
after. An update is 549 kB for BER and 45 kB for DDC now; it was 19 kB and
14 kB of reduced JSON before.

What the table shows:

- **Three clients no longer cost three times one.** Before, each poll reduced
  every probe while holding the model; now a snapshot is copied once and
  handed to all of them.
- **The target was 100% on BER and 95% on DDC** (the old in-process 15 Hz row)
  for four probes at 30 Hz with one and with three clients. DDC meets it, at
  97.5% and 96.6%. BER does not: 98.0% with one client and 96.5% with three.
  That 100% was measured in-process with no transport, once; with real HTTP
  clients the old layer gave 97% and 84%.
- **The old "96% with nobody watching" on DDC was not the adapter.** Before
  `fe16789`, the DDC testbench itself slowed down as it ran, by about 30% over
  its first 24,000 ticks with nothing attached, because its stimulus took
  cosines of an ever-growing time. The old bench compared two different stretches of that
  curve. Measured on one instance reset to the same state, the adapter loop
  costs about 1% or less.
- **Where a client's cost goes.** Copying four frames takes 20 to 170 µs per
  snapshot and one request about 0.2 ms from send to answer, yet one client
  first cost about 3%, which is about 1 ms of model time per update.
  Publishing and observing in-process at 30 Hz, with no HTTP, cost about 1%
  or less. The difference is consistent with hand-overs of the interpreter
  lock: every separate write to the socket releases the lock, and the handler
  then has to win it back from the model thread. Sending each response in one
  system call brought one client from about 97% to about 98%.
- **BER sends 549 kB per update** to each client, because two of its four
  probed signals are 16,384 complex samples. Whole frames are what make zoom
  and markers local.
- **Call tracing did not change between "before" and "after".** The BER
  "tracing on, nobody watching" figures differ by less than the spread of the
  earlier run. The later observer rewrite did change it; see the second table.
- **Stepping from a client roughly doubled in speed**, since a step no longer
  reduces anything on the server.
- **Recording is unchanged in design**: it still copies every signal every
  tick and summarizes every block's State, and its rounds vary the most. Since
  step 1 it also stores each frame's stamp or missing reason.

## What did not work, or was not done

- **Preallocated buffers** were dropped on purpose. A buffer shared with
  request threads would be overwritten while a slow client is still sending
  it. Each snapshot allocates fresh arrays instead. For BER's 549 kB a
  snapshot takes 100 to 170 µs although each frame alone copies in 2 to 6 µs;
  the extra appears only when several large arrays are allocated together,
  which points at page faults on fresh memory. That was not confirmed, and a
  pool that reuses a buffer once nothing refers to it was not built.
- **One write per frame**, to avoid joining the frames into one buffer, made
  things slower, not faster; see the hand-over cost above.
- **`cProfile` could not run in a process with a live adapter** while the
  adapter held `sys.monitoring`'s profiler id. The observer now reserves a free
  id instead, so `cProfile` runs alongside a live adapter and starts after one
  closes; `check.py` covers both.
- **Timing a check with the wall clock** gave rates up to 2.7 times too high,
  now and then: a model "faster than bare", a scope drawing 72 times a second.
  On the machine used (WSL2) the wall clock is stepped back about a second
  every half minute. The browser checks now time everything with a clock that
  only moves forward; the bench and the adapter already did.
- **Push** was not needed and not built. A held request already delivers a
  snapshot as soon as it is published.
- **Not built:** a browser-side ring buffer for history longer than one
  frame, cursors shared between windows, a held request for the idle state
  (idle pages poll every 150 ms and get empty 204s), and a transport in a
  process of its own, which is what would remove the hand-over cost.

## What the spike wanted from the core

Nothing was changed under `src/graphion`. These are the places the layer had
to work around something the core does not offer.

- **Whether an input is bound.** Reading an unbound port raises
  `UnavailablePortError`; the description gives its storage role
  (`external_input`) but not whether a value is bound. The layer catches the
  error.
- **Whether an output holds data, and from which tick.** Output storage is
  unspecified before the first run and after reset, and no block records when
  it last ran. The layer observes calls for it, and says "unknown" or
  "production unverified" for any interval it did not observe.
- **A plain-data summary of live values.** `describe()` covers declared and
  configured values. For live Control and State values the layer wrote its
  own summary, including NaN, complex and enum.
- **Rate for every port.** It comes from the DSP `stream_ports` convention, so
  a port outside it has none and its spectrum is drawn in cycles per sample.
- **Which axis is the channel.** The core now answers this: connections
  select ranges of a port's leading axis, so the layer treats that axis as
  the channels of any port with a second axis. For a port with one axis the
  leading axis is the only one, and the layer shows it whole.
- **A place to stand at a tick boundary.** The live adapter owns its loop.
  The BER sweep happens to offer a progress callback, which was enough for a
  read-only view; a host script without one has no hook to publish from, and
  nothing tells the layer that a host's iteration began or failed.
- **What state a model is in after a hook raises.** The layer reports the
  fault and offers only reset.
- **Display hints and source locations** still come from the layer's own
  registry and from Python's source lookup.

One finding was about an example, not the core: before `fe16789`,
`examples/ddc/ddc_tb.py` computed its stimulus from absolute time, which is why
it slowed down. That commit bounds the oscillator phase, and the spike branch
includes it.

## Known limits

- **Recording is all or nothing**: every signal's terminal, every tick.
  There is no selection, decimation or size cap.
- **Call stepping follows the traced order**; there are no breakpoints on a
  chosen block or condition.
- **One observer at a time in the spike.** Graphion reserves one CPython
  monitoring tool and gives its callbacks to the newest observer. An older one stops
  observing; closing it leaves its successor untouched. Graphion reserves a
  free tool id (3 or 4 first), never one a profiler or debugger already holds,
  and fails to attach if none is free. The last observer to close releases it.
- **Sessions and observation.** Each HTTP listener has its own document,
  cursor sequence and execution state. A live or host-driven attachment can
  take call observation from an earlier one. The diagram and standalone scope
  report the takeover even between ticks. Existing stamps survive until
  execution resumes. Closing the successor leaves the predecessor superseded.
  Replay uses recorded evidence and can coexist with a live observer.
- **Facts beyond the description cover only what the examples use.** Rates
  come from the DSP `stream_ports` convention, and the default plot inside a
  block from a registry that knows two definitions. A model of other blocks
  shows "rate unknown" and no default plots; every port can still be probed.
- **A one-axis port assembled from several producers** is not shown as one
  signal; the probe says so and names nothing. Its contributions can be
  probed one at a time.
- **Freshness with tracing off is unknown** after the first tick, and says so.
- **A recording started or stopped in one window** shows in another only at
  its next change of state.
