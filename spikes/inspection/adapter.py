"""The live adapter for the Python/NumPy frame Implementation Profile.

An adapter is the only code that touches block objects. It runs the model on
its own thread, lets readers in only at safe points (between calls), and
observes run entry points from outside with sys.monitoring (see observer.py),
so the framework's run path is unchanged. Only the first iteration after
attachment or reset is observed while tracing is off; later ones cost nothing.

Adapter contract used by the session (the replay adapter implements the same):

    capabilities, document(), position(), snapshot(ports, blocks, since),
    safe(), read(path, name), advance(mode, n), reset(),
    plus the optional run(), set_trace(), write_control(), seek().

Clients are served from snapshots (see snapshots.py). While the model runs,
the model thread makes one at a tick boundary, and only when a client has asked
since the last one and the rate cap has passed; a model nobody watches copies
nothing. While the model is stopped, the asking thread makes one under safe().
"""

import importlib
import importlib.util
import inspect
import os
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import quote

import numpy as np

from spikes.inspection import document, views
from spikes.inspection.observer import UNBOUND, Observer
from spikes.inspection.snapshots import Frame, Snapshot, take

REPO = Path(__file__).resolve().parents[2]

# At most this many snapshots a second while running, however many clients ask.
PUBLISH_HZ = 30.0
# A port or block stays watched this long after the last request that named it.
LEASE_SECONDS = 3.0
# A published snapshot older than this is not handed out; the asker waits for a safe point instead.
FRESH_SECONDS = 0.5


class Unsupported(Exception):
    """The adapter does not offer the requested operation."""


class Pending(Exception):
    """Nothing is attached yet, but something will be: ask again."""


class Stale(Exception):
    """A request named an attachment that is no longer the attached one; nothing was done."""

    def __init__(self, asked, current):
        super().__init__(f"the request was about attachment {asked!r}, but {current!r} is attached; nothing was done")
        self.asked = asked
        self.current = current


def load_model(reference):
    """Load a set-up model named ``module:attribute`` or ``path/to/file.py:attribute``.

    The attribute is a set-up block, or something called with no arguments
    that returns one. The layer never chooses a context for a model: whoever
    wrote the model sets it up, as its own host script would.
    """
    from graphion import Block

    target, _, attribute = reference.rpartition(":")
    if not target or not attribute:
        raise ValueError(f"{reference!r} names no model; give module:attribute or path/to/file.py:attribute")
    if target.endswith(".py"):
        path = Path(target).resolve()
        spec = importlib.util.spec_from_file_location(path.stem, path)
        if spec is None or spec.loader is None:
            raise ValueError(f"{target} cannot be loaded as a Python file")
        module = importlib.util.module_from_spec(spec)
        # As when the file is run as a script: its folder is importable, and the module is
        # registered so the classes it defines can be found again by name.
        sys.path.insert(0, str(path.parent))
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    else:
        module = importlib.import_module(target)
    if not hasattr(module, attribute):
        raise ValueError(f"{target} has no attribute {attribute!r}")
    value = getattr(module, attribute)
    root = value if isinstance(value, Block) else value() if callable(value) else value
    if not isinstance(root, Block):
        raise ValueError(f"{reference} gave a {type(root).__name__}, not a graphion Block")
    # Storage is reported only once root setup has succeeded.
    if root.describe()["blocks"][0]["storage"] is None:
        raise ValueError(f"{reference} gave a model that is not set up; call setup(ctx) on it first")
    return root


def build_model(name):
    """Build and set up a model: an example testbench by its short name, or any model by reference.

    See ``load_model`` for the reference form.
    """
    from fractions import Fraction

    from graphion import Ctx

    if ":" in name:
        return load_model(name)
    if name == "ber":
        from examples.ber.ber_tb import BerTestbench
        from graphion.dsp.communications import qpsk

        root = BerTestbench(constellation=qpsk(), ebn0_db=8.0, viewer_depth=1024)
        root.setup(Ctx(n=4096, channels=1, rate=Fraction(2_000_000)))
    elif name == "ddc":
        from examples.ddc.ddc_tb import ADC_RATE, Testbench

        # Two ADC channels, as the example's own main() runs it: every band is two rows of ``dut.bands``.
        root = Testbench()
        root.setup(Ctx(rate=ADC_RATE, n=4096, channels=2))
    elif name == "unbound":
        # A composite whose external input nobody binds: it describes and sets up, but cannot run.
        from examples.blocks.ddc import DDC
        from examples.ddc.ddc_tb import ADC_RATE

        root = DDC(freq=1.0e6)
        root.setup(Ctx(rate=ADC_RATE, n=4096, channels=1))
    else:
        raise ValueError(
            f"unknown model {name!r}; give ber, ddc or unbound, or a model of your own as "
            "module:attribute or path/to/file.py:attribute"
        )
    return root


def _span(rows):
    return None if rows is None else [int(rows[0]), int(rows[1])]


def source_map(root, blocks):
    """Map every In and Out address to the signals it shows, resolved once by the core.

    ``blocks`` is ``dict(walk_blocks(root))``. Each entry gives the port's
    number of axes and, in row order, the terminals its rows come from, as
    ``graphion.resolve_sources()`` reports them: a producer's output or an
    external input of ``root``'s scope, the rows of the port it supplies
    (``channels``) and the rows of the terminal they are (``source_channels``).
    Either range is ``None`` when it is the whole port. Every alias of a
    signal names the same terminal, so a probe on any of them reads it.
    """
    from graphion import resolve_sources

    paths = {id(block): path for path, block in blocks.items()}
    out = {}
    for path, block in blocks.items():
        for name, field in type(block).schema.items():
            if field.kind in ("In", "Out"):
                out[document.address(path, name)] = {
                    "axes": len(field.axes),
                    "from": [
                        {
                            "terminal": document.address(paths[id(source.block)], source.port),
                            "channels": _span(source.channels),
                            "source_channels": _span(source.source_channels),
                        }
                        for source in resolve_sources(root, block, name)
                    ],
                }
    return out


def _source(cls):
    try:
        file = inspect.getsourcefile(cls)
        line = inspect.getsourcelines(cls)[1]
    except (OSError, TypeError):
        return None
    if file is None:
        return None
    path = Path(file).resolve()
    # VS Code opens file:line from a URI; under WSL the file lives behind the remote authority.
    distro = os.environ.get("WSL_DISTRO_NAME")
    authority = f"vscode-remote/wsl+{quote(distro)}" if distro else "file"
    return {
        "text": f"{path.relative_to(REPO) if path.is_relative_to(REPO) else path}:{line}",
        "uri": f"vscode://{authority}{quote(path.as_posix())}:{line}",
    }


def _port_rate(block, port):
    """Per-port rate through the DSP stream convention; None when the port is outside it."""
    from graphion import SetupError
    from graphion.dsp.streams import stream_ctx

    try:
        rate = stream_ctx(block, port).rate
    except SetupError:
        return None
    return {"text": str(rate), "hz": float(rate)}


def _nbytes(declaration):
    """Bytes of one buffer from its resolved shape and dtype; None when either is not resolved."""
    dtype, shape = declaration["dtype"], declaration["shape"]
    if dtype is None or dtype["kind"] != "resolved" or shape is None:
        return None
    count = 1
    for dim in shape:
        if dim["kind"] != "resolved":
            return None
        count *= dim["value"]
    return int(count) * np.dtype(dtype["value"]).itemsize


def gather_facts(blocks, description):
    """Collect the provider facts for every block of a set-up model; ``blocks`` maps path to block."""
    out = {}
    for record in description["blocks"]:
        path, block = record["path"], blocks[record["path"]]
        cls = type(block)
        ports = {}
        for declaration in record["declarations"]:
            if declaration["shape"] is None:
                continue
            # Sized from the description, not the live array: an unbound input has no array to ask.
            entry = {"nbytes": _nbytes(declaration)}
            if declaration["kind"] in ("In", "Out"):
                entry["rate"] = _port_rate(block, declaration["name"])
            ports[declaration["name"]] = entry
        # Own docstring only: an inherited Block docstring says nothing about this definition.
        doc = inspect.cleandoc(cls.__doc__) if cls.__dict__.get("__doc__") else None
        out[path] = {
            "source": _source(cls),
            "doc": doc.splitlines()[0] if doc else None,
            "display": document.DISPLAY_HINTS.get((cls.__module__, cls.__qualname__)),
            "ports": ports,
        }
    return out


def presence(blocks, observer, terminal):
    """Decide whether a terminal's samples may be shown: (array, stamp, None) or (None, None, reason).

    Every live adapter decides here, at a point where the model is between
    calls. ``blocks`` maps path to block, ``terminal`` is an address from the
    document's sources, and ``observer`` holds the production evidence.
    """
    from graphion import UnavailablePortError

    path, name = document.split_address(terminal)
    block = blocks.get(path)
    if block is None:
        return None, None, "no such block"
    field = type(block).schema.get(name)
    if field is None or field.kind not in ("In", "Out"):
        return None, None, "no such port"
    if field.kind == "In":
        try:
            return getattr(block, name), None, None
        except UnavailablePortError:
            return None, None, UNBOUND
    shown, stamp, missing = observer.evidence(path)
    return (getattr(block, name), stamp, None) if shown else (None, None, missing)


def copy_values(block):
    """Copy a block's Control and State values, so they can be summarized on another thread."""
    out = {"controls": {}, "state": {}}
    if block is None:
        return out
    kinds = {"Control": "controls", "State": "state"}
    for name, record in type(block).schema.items():
        if record.kind in kinds:
            value = getattr(block, name)
            out[kinds[record.kind]][name] = value.copy() if isinstance(value, np.ndarray) else value
    return out


class NumpyFrameAdapter:
    """Drive and observe one set-up Python/NumPy frame model."""

    capabilities = frozenset(
        {
            "execution.tick",
            "execution.free_run",
            "execution.call_step",
            "trace.calls",
            "trace.toggle",
            "values.write",
            "values.fetch",
            "record",
        }
    )

    def __init__(self, root, name="model"):
        from graphion import walk_blocks

        self.root = root
        self.name = name
        self.blocks = dict(walk_blocks(root))
        description = root.describe()
        # Resolved once per attachment: topology is fixed once a model is built.
        sources = source_map(root, self.blocks)
        self._document = document.compose(
            description, sources, gather_facts(self.blocks, description), self.capabilities, name, document.mint()
        )

        # One condition guards every field below. The model thread holds "busy"
        # while hooks run; readers wait for it to clear and take priority over the next tick.
        self._cv = threading.Condition()
        self._busy = False
        self._waiters = 0
        self._model_turn = False
        self._closed = False
        self._pending = 0
        self._free = False
        self._period = 0.0
        self._resume = False
        self._stops = 0
        self._state = "idle"
        self._at = None
        self._error = None
        self._ticks = 0
        self.on_tick = None

        self._trace = False
        self._step_calls = False
        self._spans_last = []
        self._observer = Observer(root, {id(block): path for path, block in self.blocks.items()})

        # Snapshots. Leases are touched by request threads and read by whoever
        # captures, so they have their own small lock; the condition is not needed for them.
        self._watch_lock = threading.Lock()
        self._watch_ports = {}
        self._watch_blocks = {}
        self._armed = False
        self._publish_period = 1.0 / PUBLISH_HZ
        self._publish_due = 0.0
        self._latest = None
        self._news = threading.Condition()
        self._serial = 0
        self._edits = 0
        self.copies = 0

        self._thread = threading.Thread(target=self._loop, name="graphion-model", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------ model thread

    def _loop(self):
        while True:
            with self._cv:
                self._cv.wait_for(
                    lambda: self._closed or (self._has_work() and self._may_run() and self._state != "faulted")
                )
                if self._closed:
                    return
                self._model_turn = False
                if self._pending > 0:
                    self._pending -= 1
                self._busy = True
                self._state = "running"
            started = time.perf_counter()
            error = None
            try:
                self._run_tick()
            except Exception as failure:  # The model's own failure is reported as session state, not raised here.
                error = f"{type(failure).__name__}: {failure}"
            with self._cv:
                self._busy = False
                self._at = None
                if error is None:
                    self._ticks += 1
                    self._state = "running" if (self._free or self._pending) else "idle"
                else:
                    self._state, self._error = "faulted", error
                    self._free, self._pending = False, 0
                if self._state != "running":
                    self._stops += 1
                self._cv.notify_all()
                period = self._period if self._free else 0.0
            if period:
                time.sleep(max(0.0, period - (time.perf_counter() - started)))

    def _has_work(self):
        return self._pending > 0 or self._free or self._resume

    def _may_run(self):
        """Readers go first, but after each read the model is owed one step so polling cannot starve it."""
        return self._waiters == 0 or self._model_turn

    def _run_tick(self):
        observer = self._observer
        observer.begin(self._ticks + 1)
        try:
            self.root.run()
        except BaseException:
            observer.fault()
            raise
        if self._trace:
            self._spans_last = observer.spans
        if self.on_tick is not None:
            # Still "busy": this is a safe point on the model thread, before readers are let in.
            self.on_tick(self._ticks + 1)
        # One attribute read per tick is all an unwatched model pays.
        if self._armed:
            self._publish()

    def _publish(self):
        """Make a snapshot at this tick boundary if the rate cap allows; runs on the model thread."""
        now = time.monotonic()
        if now < self._publish_due:
            return
        self._armed = False
        self._publish_due = now + self._publish_period
        tick = self._ticks + 1
        position = {**self.position(), "tick": tick, "attempt": None, "state": "running", "at": None}
        self._capture(position, self._mark(position))

    def _pause(self, path, entry):
        """Block the model thread before a call until a client resumes it; the observer calls this."""
        with self._cv:
            self._busy = False
            self._state = "paused"
            self._at = {"path": path, "entry": entry}
            self._stops += 1
            self._cv.notify_all()
            self._cv.wait_for(lambda: self._resume and self._may_run())
            self._model_turn = False
            self._resume = False
            self._busy = True
            self._state = "running"
            self._at = None

    # ---------------------------------------------------------------- reading

    @contextmanager
    def safe(self):
        """Hold the model at a safe point (between calls) for the duration of a read."""
        with self._cv:
            self._waiters += 1
            try:
                self._cv.wait_for(lambda: not self._busy and not (self._model_turn and self._has_work()))
                yield
            finally:
                self._waiters -= 1
                self._model_turn = True
                self._cv.notify_all()

    def document(self):
        """Return the composed model document."""
        return self._document

    @property
    def serial(self):
        """The serial of the newest snapshot."""
        return self._serial

    def publication(self):
        """Return the document and the current position; this adapter has one attachment for its life."""
        return self._document, self.position()

    def position(self):
        """Return where execution stands.

        ``tick`` counts completed ticks, for progress. ``attempt`` is the tick
        a client compares stamps with when it is not the completed one: the
        tick in progress at a call-step pause, or the one that faulted. ``time``
        is when ``tick`` was read, in seconds on this process's monotonic clock.
        """
        return {
            "tick": self._ticks,
            "attempt": self._ticks + 1 if self._state in ("paused", "faulted") else None,
            "state": self._state,
            "at": self._at,
            "error": self._error,
            "trace": self._trace,
            "observation": self._observer.status,
            "total": None,
            # When this tick count was read. Clients measure the tick rate from accepted positions.
            "time": time.monotonic(),
        }

    def read(self, path, name, attachment=None):
        """Return the live array or value of a named member; call inside safe()."""
        if attachment is not None and attachment != self._document["attachment"]:
            raise Stale(attachment, self._document["attachment"])
        return getattr(self.blocks[path], name)

    def _values(self, path):
        """Copy one block's Control and State values; summarizing is left to the reader's thread."""
        return copy_values(self.blocks.get(path))

    def live(self, path):
        """Return summarized Control and State values of one block; call inside safe()."""
        return {kind: views.summarize_all(members) for kind, members in self._values(path).items()}

    def evidence(self, terminal):
        """Decide whether a terminal's samples may be shown: (array, stamp, None) or (None, None, reason).

        Probes and the recorder both ask here before copying any bytes, so a
        live view, a recording and its replay agree on presence and stamp.
        ``terminal`` is where a signal comes from, as the document's sources
        name it: an external input, whose samples are the host's and carry no
        stamp, or a producer's output, which is shown only once a production
        was seen. Call at a safe point.
        """
        return presence(self.blocks, self._observer, terminal)

    def _frame(self, terminal, row):
        array, stamp, missing = self.evidence(terminal)
        if missing is not None:
            return Frame(missing=missing)
        frame = take(array, row, stamp)
        if frame.data is not None:
            self.copies += 1
        return frame

    def _mark(self, position):
        return (position["tick"], self._stops, self._edits, position["state"], position["observation"])

    def _capture(self, position, mark):
        """Copy everything under lease into a new snapshot and swap it in by reference.

        Runs where the model cannot be mid-call: on the model thread at a tick
        boundary, or on a request thread inside safe().
        """
        now = time.monotonic()
        with self._watch_lock:
            for table in (self._watch_ports, self._watch_blocks):
                for key in [key for key, expiry in table.items() if expiry < now]:
                    del table[key]
            ports, blocks = tuple(self._watch_ports), tuple(self._watch_blocks)
        frames = {key: self._frame(*key) for key in ports}
        values = {path: self._values(path) for path in blocks}
        spans, partial = self.spans()
        self._serial += 1
        self._latest = Snapshot(
            self._serial, mark, now, position, spans, partial, frames, values, attachment=self._document["attachment"]
        )
        with self._news:
            self._news.notify_all()
        return self._latest

    def snapshot(self, ports=(), blocks=(), since=None, attachment=None):
        """Return the current snapshot, or None when ``since`` already names it.

        ``attachment`` is the document ``ports`` were resolved against; this
        adapter has only one, so it is not consulted.

        ``ports`` are ``(terminal, row)`` keys from ``document.signal()`` and ``blocks`` are paths; each
        request renews their lease, and the watched set is the union of every
        client's. While the model runs this takes no lock the model thread
        uses: it arms the next publish and hands out the latest one, which may
        not yet hold a port that was only just asked for.
        """
        ports, blocks = tuple(ports), tuple(blocks)
        now = time.monotonic()
        with self._watch_lock:
            for key in ports:
                self._watch_ports[key] = now + LEASE_SECONDS
            for path in blocks:
                self._watch_blocks[path] = now + LEASE_SECONDS
        latest = self._latest
        published = latest is not None and latest.position["state"] == "running"
        if self._state == "running" and published and now - latest.made < FRESH_SECONDS:
            self._armed = True
            if since is not None and latest.serial <= since:
                # Nothing newer yet. Hold the request until the publish it just armed, at most one
                # period, so a client asking in a loop sleeps here instead of spinning.
                with self._news:
                    self._news.wait_for(lambda: self._latest.serial > since, self._publish_period)
                latest = self._latest
            else:
                # The model thread shares the interpreter with this one; step aside for it
                # before answering, or a caller in a tight loop would keep it from running.
                time.sleep(0)
        else:
            # Stopped, paused, just started or running slowly: no publish is due soon, so read at a safe point.
            with self.safe():
                latest = self._latest
                position = self.position()
                mark = self._mark(position)
                if latest is None or latest.mark != mark or not latest.covers(ports, blocks):
                    latest = self._capture(position, mark)
                # A model running faster than the freshness window publishes from here on.
                self._armed = self._state == "running"
        return None if since is not None and latest.serial <= since else latest

    def spans(self):
        """Return call spans: the tick in progress when paused, else the last complete tick."""
        if self._state == "paused":
            return [dict(span) for span in self._observer.spans], True
        return self._spans_last, False

    # ------------------------------------------------------------- execution

    def _wait_for_stop(self, before):
        self._cv.wait_for(lambda: self._stops != before)

    def advance(self, mode="tick", n=1):
        """Run to the next stop: the end of n ticks, or the next call boundary."""
        with self._cv:
            if self._state == "faulted":
                return
            if mode == "call" and not self._trace:
                raise Unsupported("call stepping needs call tracing switched on")
            self._free = False
            self._step(mode == "call")
            before = self._stops
            if self._state == "paused":
                self._resume = True
            else:
                self._pending = 1 if mode == "call" else max(1, int(n))
            self._cv.notify_all()
            self._wait_for_stop(before)

    def run(self, on, ticks_per_second=None):
        """Start or stop free running; the model does not wait for any client."""
        with self._cv:
            self._free = bool(on) and self._state != "faulted"
            self._period = 1.0 / ticks_per_second if ticks_per_second else 0.0
            self._step(False)
            if self._state == "paused":
                self._resume = True
            elif self._free:
                # Say so now; the loop needs a turn before it would, and a client asking in between must not see idle.
                self._state = "running"
            self._cv.notify_all()
            if not on:
                self._cv.wait_for(lambda: not self._busy and self._state != "paused")
                # Stopped between ticks: the loop is idle but has not had a turn to say so.
                if self._state == "running":
                    self._state = "idle"

    def reset(self):
        """Reset the model. A tick paused part-way is finished first; hooks must not be abandoned mid-call."""
        with self._cv:
            self._free = False
            self._step(False)
            self._pending = 0
            if self._state == "paused":
                before = self._stops
                self._resume = True
                self._cv.notify_all()
                self._wait_for_stop(before)
            self._cv.wait_for(lambda: not self._busy)
            self.root.reset()
            self._observer.reset()
            self._edits += 1
            self._ticks = 0
            self._spans_last = []
            self._state, self._error, self._at = "idle", None, None
            self._cv.notify_all()

    def _step(self, on):
        """Pause before each call, or not; the observer calls back into _pause while this is on."""
        self._step_calls = on
        self._observer.pause = self._pause if on else None

    def set_trace(self, on):
        """Switch call tracing on or off.

        Off removes the instrumentation, except during a first iteration still
        owed observation. The setting is the user's; first-iteration
        observation does not change what it reports.
        """
        with self.safe():
            self._observer.set_trace(on)
            self._trace = bool(on)
            self._edits += 1
            if not on:
                # Without tracing nothing keeps the call strip current, so drop it rather than show a stale one.
                self._step(False)
                self._spans_last = []

    def write_control(self, path, name, value):
        """Assign a Control between calls; the framework's own errors propagate."""
        block = self.blocks[path]
        if type(block).schema[name].kind != "Control":
            raise Unsupported("only Controls can change while running")
        with self.safe():
            current = getattr(block, name)
            setattr(block, name, type(current)(value) if isinstance(current, (int, float)) else value)
            self._edits += 1

    def seek(self, tick):
        """Live models cannot move in time."""
        raise Unsupported("a live model cannot seek")

    def close(self):
        """Stop the model thread and remove the instrumentation."""
        self.run(False)
        with self.safe():
            self._observer.close()
        with self._cv:
            self._closed = True
            self._cv.notify_all()
        self._thread.join(timeout=2)
