"""Production evidence for a live model, observed from outside with sys.monitoring.

Every live adapter shares this observer. It watches the framework's three run
entry points and decides, per producer, whether its outputs may be shown and
which iteration last produced them. Nothing here touches a block's storage.

Evidence is kept in two parts, because they answer different questions:

- ``verified``: producers seen completing ``run()`` or ``run_output()`` since
  the last reset. Their buffers hold something a producer wrote, so they may
  be shown even when nobody knows how recent it is.
- ``stamps``: the iteration of the last observed production. A stamp is
  dropped whenever execution passes through an interval nobody watched, or
  when a call raises part-way, because the bytes may have changed since.
  While a producing call is open its stamp is withheld, since its buffer may
  hold a mix of this iteration's bytes and the last one's.

A producer that has never completed but did raise part-way, or that may have
run while nobody watched, is "production unverified" rather than "unrun".

The first root iteration after attachment and after every reset is observed
even with tracing off, so a probe added later can show an output that was
produced once. After that, calls are observed only while tracing is on.

A live adapter performs every reset itself and reports it with ``reset()``. A
script that owns its loop resets its own model, and may not say so. An
observer that counts root runs therefore also watches the framework's reset
entry, so a stamp earned before a reset is never shown after it. Evidence is
withdrawn block by block as the reset reaches each one, and a block reads
"unrun" only once its own reset has returned, and keeps reading it until it
runs or an unwatched interval passes. A block whose reset started and raised
is "production unverified". A block the reset never reached keeps what it
had.
"""

import sys
import time

UNRUN = "unrun"
UNBOUND = "unbound"
UNVERIFIED = "production unverified"

# Successful returns from these entries produce outputs; run_update only advances State.
_PRODUCING = frozenset({"run", "run_output"})

# Not a run entry: seen only to withdraw evidence, never traced or stamped.
_RESET = "reset"

# Callbacks and event masks on Block's run entries belong to the interpreter, not
# to an observer. Only the observer named here may change them, so closing one
# that has been superseded cannot silence the observer that replaced it.
_owner = None

# The monitoring tool id Graphion has reserved, shared by every observer in turn and released when
# the last one closes. Ids 3 and 4 have no conventional user, so they are tried first; a host
# profiler (cProfile takes PROFILER_ID) or debugger keeps its own id and never sees our callbacks.
TOOL_NAME = "graphion-inspection-spike"
_TOOL_PREFERENCE = (3, 4, 2, 1, 0, 5)
_tool = None


def _acquire_tool():
    """Return Graphion's reserved tool id, reserving a free one first if needed; never take a used id."""
    global _tool
    monitoring = sys.monitoring
    if _tool is not None and monitoring.get_tool(_tool) == TOOL_NAME:
        return _tool
    for candidate in _TOOL_PREFERENCE:
        if monitoring.get_tool(candidate) is None:
            monitoring.use_tool_id(candidate, TOOL_NAME)
            _tool = candidate
            return candidate
    raise RuntimeError("every sys.monitoring tool id is in use; close a profiler or debugger to attach")


class Observer:
    """Track calls into Block run entries and the production evidence they leave.

    Constructing an observer makes it the owner of the interpreter's
    monitoring callbacks and masks; an earlier observer is superseded and
    stops observing.
    """

    def __init__(self, root, paths, on_superseded=None, *, count_root_runs=False):
        global _owner
        from graphion.profile.numpy_frame.block import Block

        # First, so a failure leaves every callback and mask in the interpreter as it was.
        self._tool = _acquire_tool()
        self.on_superseded = on_superseded
        self.root = root
        self._paths = paths
        # For a continuously observed host, tick counts completed outer root.run calls.
        self._count_root_runs = count_root_runs
        self.tick = 0
        self.trace = False
        self.pause = None
        self.spans = []
        self.verified = set()
        self.stamps = {}
        # Producers that raised part-way without ever completing: they may have written bytes.
        self.uncertain = set()
        self.blind = False
        # Blocks whose own reset was seen to return since the last unwatched interval: known
        # unrun even while ``blind`` says the rest of the model may have run unseen.
        self.cleared = set()
        self.first = True
        self.watching = False
        self._stack = []
        # Open producing calls per path; their stamps are withheld until they finish.
        self._open = {}
        self._origin = 0
        self._paused_ns = 0

        monitoring = sys.monitoring
        self._entries = {
            Block.run.__code__: "run",
            Block.run_output.__code__: "run_output",
            Block.run_update.__code__: "run_update",
        }
        if count_root_runs:
            # Every reset of a node passes through here once, whether or not its class has a reset
            # hook; the public ``reset`` is a different function on each class that defines one.
            self._entries[Block._reset.__code__] = _RESET
        if _owner is not None:
            _owner._superseded()
        _owner = self
        monitoring.register_callback(self._tool, monitoring.events.PY_START, self._call_start)
        monitoring.register_callback(self._tool, monitoring.events.PY_RETURN, self._call_return)
        # A predecessor may have left events switched on; start from this observer's own state.
        self._set_events(False)

    # ------------------------------------------------------------ instrumentation

    @property
    def owner(self):
        """Say whether this observer currently owns the interpreter's monitoring."""
        return _owner is self

    @property
    def status(self):
        """Report ownership independently of whether tracing is enabled."""
        return "owner" if self.owner else "superseded"

    def _set_events(self, on):
        monitoring = sys.monitoring
        events = monitoring.events.PY_START | monitoring.events.PY_RETURN if on else monitoring.events.NO_EVENTS
        for code in self._entries:
            monitoring.set_local_events(self._tool, code, events)

    def _watch(self, on):
        on = on and self.owner
        if on == self.watching:
            return
        if self.owner:
            self._set_events(on)
        self.watching = on
        if not on and self._stack:
            # Calls still open will finish unseen, so nothing produced from here on is known.
            self.unobserved()

    def _superseded(self):
        """Give up observing; a newer observer owns the interpreter's callbacks and masks now."""
        global _owner
        # While this observer still owns them. Its successor clears only the entries it watches
        # itself, and would be handed events for any other entry left switched on here.
        self._set_events(False)
        _owner = None
        self._watch(False)
        if self.on_superseded is not None:
            self.on_superseded()

    def set_trace(self, on):
        """Follow the user's trace setting; a pending first iteration stays observed regardless."""
        self.trace = bool(on)
        self._watch(self.trace or self.first)

    def begin(self, tick):
        """Start an iteration the caller is about to run; call between iterations."""
        self.tick = tick
        self.spans = []
        self._paused_ns = 0
        self._watch(self.trace or self.first)
        if not self.watching:
            self.unobserved()

    def align_host_tick(self, frame):
        """Reconcile evidence at a host safe point against the host's completed count."""
        if self._stack:
            # The script is between calls. Any remaining entries unwound without returning.
            self._discard_above(-1)
        if not self.owner or self.tick != frame:
            self.unobserved()
            self.spans = []
            self.tick = frame

    def unobserved(self):
        """Record that execution passed through an interval nobody watched."""
        self.blind = True
        self.stamps.clear()
        self.cleared.clear()
        self._release()

    def fault(self):
        """Note that the root call raised: every call still open may have written part of its outputs."""
        for entry in self._stack:
            self._raised(entry[1])
        self._release()
        self._root_done()

    def reset(self):
        """Note that the model was reset, which clears every output's production evidence."""
        self.verified.clear()
        self.stamps.clear()
        self.uncertain.clear()
        self.cleared.clear()
        self.blind = False
        self.first = True
        self.spans = []
        self._release()

    def _reset_began(self, path):
        """Withdraw one block's evidence as a reset the script performed reaches it.

        Only this block: the framework resets its children through the same
        entry, so each is seen in turn, and one the reset never reaches keeps
        what it had. Until the reset returns nobody can say how far it got.
        The count of completed root runs is the host's and is left alone.
        """
        self.verified.discard(path)
        self.stamps.pop(path, None)
        self.cleared.discard(path)
        self.uncertain.add(path)

    def _reset_returned(self, path):
        """Record that one block's reset completed, so the absence of a stamp means unrun again."""
        self.uncertain.discard(path)
        if path == "root":
            # Every block below returned first, and nothing ran unseen since the reset began.
            self.blind = False
            self.cleared.clear()
            self.spans = []
        elif self.blind:
            # The rest of the model may still have run unseen; this block is known not to have.
            self.cleared.add(path)

    def close(self):
        """Release this observer; the interpreter's monitoring is touched only if it is still the owner.

        The owner is the last observer standing, so closing it also gives back
        the reserved tool id, after clearing its masks and callbacks.
        """
        global _owner, _tool
        self.trace = self.first = False
        self._watch(False)
        if self.owner:
            monitoring = sys.monitoring
            monitoring.register_callback(self._tool, monitoring.events.PY_START, None)
            monitoring.register_callback(self._tool, monitoring.events.PY_RETURN, None)
            monitoring.free_tool_id(self._tool)
            _owner = _tool = None
        self._release()

    def _release(self):
        # Entries hold Python frames; dropping them releases each frame's locals.
        self._stack.clear()
        self._open.clear()

    def _root_done(self):
        if self.first:
            self.first = False
            self._watch(self.trace)

    def _raised(self, path):
        """Record that a call on this path raised: its bytes may be part-written, so it loses its stamp."""
        self.stamps.pop(path, None)
        if path not in self.verified:
            self.uncertain.add(path)

    def _pop(self):
        entry = self._stack.pop()
        if entry[2] in _PRODUCING:
            path = entry[1]
            if self._open[path] == 1:
                del self._open[path]
            else:
                self._open[path] -= 1
        return entry

    def _discard_above(self, depth):
        """Drop entries above ``depth``: they raised and their caller caught it."""
        if self._count_root_runs and depth == -1 and self._stack:
            # The entire attempt unwound. A child that returned before the fault can
            # contain new bytes, but its provisional stamp belongs to no completed tick.
            self.stamps = {path: stamp for path, stamp in self.stamps.items() if stamp <= self.tick}
            self.spans = []
        while len(self._stack) > depth + 1:
            _, path, _, span, *_ = self._pop()
            self._raised(path)
            span["raised"] = True

    # ---------------------------------------------------------------- evidence

    def evidence(self, path):
        """Return (displayable, stamp, missing reason) for the outputs of one producer."""
        if path in self.verified:
            return True, None if path in self._open else self.stamps.get(path), None
        # An open first call may already have written part of its outputs.
        unseen = self.blind and path not in self.cleared
        unverified = unseen or path in self.uncertain or path in self._open
        return False, None, UNVERIFIED if unverified else UNRUN

    # --------------------------------------------------------------- callbacks

    def _clock(self):
        """Model time in nanoseconds, excluding time spent paused at a call."""
        return time.perf_counter_ns() - self._paused_ns

    def _reconcile(self, frame):
        """Drop open entries that are no longer on the Python call chain of ``frame``.

        A call that raised never reports a return, so its entry stays until
        something notices. Its caller may catch the error and call again
        before returning itself; the new call must not stack on the dead one.
        """
        stack = self._stack
        if not stack:
            return
        # Usually the newest entry is a caller a frame or two up, and nothing is dead.
        top, oldest = stack[-1][0], stack[0][0]
        caller = frame.f_back
        while caller is not None:
            if caller is top:
                return
            if caller is oldest:
                break
            caller = caller.f_back
        # The live entries are the stack frames found on the caller chain, up to the oldest.
        chain = set()
        caller = frame.f_back
        while caller is not None:
            chain.add(id(caller))
            if caller is oldest:
                break
            caller = caller.f_back
        depth = len(stack) - 1
        while depth >= 0 and id(stack[depth][0]) not in chain:
            depth -= 1
        self._discard_above(depth)

    def _call_start(self, code, offset):
        frame = sys._getframe(1)
        path = self._paths.get(id(frame.f_locals.get("self")))
        if path is None:
            # A block outside the attached tree; its calls are not this model's.
            return
        entry = self._entries[code]
        self._reconcile(frame)
        if entry is _RESET:
            self._reset_began(path)
            return
        if self._count_root_runs and not self._stack:
            self.spans = []
        # The root's own call is the iteration itself; pausing there would stop before anything ran.
        if self.pause is not None and self._stack:
            started = time.perf_counter_ns()
            self.pause(path, entry)
            self._paused_ns += time.perf_counter_ns() - started
            # Tracing may have been switched off, or this observer superseded, during the pause.
            # Return events are then off and the stack already cleared: record nothing more.
            if not self.watching:
                return
        now = self._clock()
        if not self.spans:
            self._origin = now
        span = {
            "path": path,
            "entry": entry,
            "depth": len(self._stack),
            "order": len(self.spans),
            "t0_us": round((now - self._origin) / 1000, 1),
        }
        self.spans.append(span)
        self._stack.append([frame, path, entry, span, now, 0])
        if entry in _PRODUCING:
            self._open[path] = self._open.get(path, 0) + 1

    def _call_return(self, code, offset, retval):
        frame = sys._getframe(1)
        if self._entries[code] is _RESET:
            # A reset that raises reports no return, so its block stays unverified.
            path = self._paths.get(id(frame.f_locals.get("self")))
            if path is not None:
                self._reset_returned(path)
            return
        stack = self._stack
        for depth in range(len(stack) - 1, -1, -1):
            if stack[depth][0] is frame:
                break
        else:
            # Started before observation began; there is nothing to finish.
            return
        self._discard_above(depth)
        _, path, entry, span, started, children = self._pop()
        elapsed = self._clock() - started
        span["us"] = round(elapsed / 1000, 1)
        span["self_us"] = round((elapsed - children) / 1000, 1)
        if stack:
            stack[-1][5] += elapsed
        if entry in _PRODUCING:
            self.verified.add(path)
            self.uncertain.discard(path)
            self.stamps[path] = self.tick + 1 if self._count_root_runs else self.tick
        if not stack and self._count_root_runs:
            if path == "root" and entry == "run":
                self.tick += 1
            else:
                # Standalone phases and child calls do not identify a host iteration.
                self.unobserved()
                self.spans = []
        if not stack and path == "root":
            self._root_done()
