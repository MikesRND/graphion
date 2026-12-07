"""A read-only adapter for a model whose host owns setup, execution and timing.

The live adapter runs its model on its own thread. A host script such as the
BER sweep runs its own loop instead, builds a new root for every point, and
offers one hook: a progress callback between iterations. This adapter is fed
from that hook and nothing else:

- A callback naming a root it has not seen attaches it: the core resolves its
  sources, a new document is composed under a freshly minted attachment id,
  and the shared observer is armed for the root's first iteration. That
  observation ends when the root's first ``run()`` returns, since the next
  callback may come many iterations later. With observe_calls enabled each
  root.run starts a new trace and advances the observer's iteration count.
- Every callback publishes a snapshot, copied on the host's thread with the
  same frame-copy routine and watched set as the live adapter. Request threads
  only ever read published snapshots, so polling and socket writes stay off
  the host's thread, and the host never waits for a client.
- When the host finishes, or fails, that is published once, as the next
  serial with the last frames copied. A probe added after that is answered at
  the same serial: from those frames if its signal was captured, alias or
  not, and otherwise as not captured.

Clients can watch but not drive: the adapter advertises no execution, trace-control,
write or record capability, and refuses those calls.
"""

import dataclasses
import threading
import time
from collections import deque
from contextlib import contextmanager

from spikes.inspection import document
from spikes.inspection.adapter import (
    LEASE_SECONDS,
    Pending,
    Stale,
    Unsupported,
    copy_values,
    gather_facts,
    presence,
    source_map,
)
from spikes.inspection.observer import Observer
from spikes.inspection.snapshots import Frame, Snapshot, take

NOT_CAPTURED = "not captured before host ended"

# A client that already has the newest snapshot waits this long for another before an empty answer;
# the BER sweep calls back about ten times a second.
HOLD_SECONDS = 0.1

# The host session's lifecycle. Every transition is made by the host's thread; request threads only
# read publications. "waiting" is never published: before the first root there is nothing to show.
TRANSITIONS = {
    ("waiting", "progress"): "running",
    ("running", "progress"): "running",
    ("waiting", "finish"): "ended",
    ("running", "reset"): "running",
    ("running", "finish"): "ended",
    ("waiting", "fail"): "faulted",
    ("running", "fail"): "faulted",
}
# Ended and faulted are final: a late probe is answered from the final publication, at its serial.

HISTORY = 64


class _Attachment:
    """One attached root: its document is fixed once attached, and it has its own leases.

    Leases are keyed by signals resolved against this attachment's document.
    A request resolved against an earlier root therefore never renews a lease
    here, so it cannot make the current root copy a signal under a key that
    root would not resolve to. A client rebinding to a new root is copied from
    the callback after its first request about it.
    """

    def __init__(self, root, label, capabilities, name):
        from graphion import walk_blocks

        self.root = root
        self.label = label
        self.superseded = False
        self.blocks = dict(walk_blocks(root))
        description = root.describe()
        self.document = document.compose(
            description,
            source_map(root, self.blocks),
            gather_facts(self.blocks, description),
            capabilities,
            name,
            document.mint(),
        )
        self.id = self.document["attachment"]
        # Request threads renew and the host thread reads; the lock keeps the tables whole for both.
        self._lock = threading.Lock()
        self._ports = {}
        self._blocks = {}

    def lease(self, ports, blocks):
        """Renew the lease of each resolved signal and inspected block."""
        expiry = time.monotonic() + LEASE_SECONDS
        with self._lock:
            for key in ports:
                self._ports[key] = expiry
            for path in blocks:
                self._blocks[path] = expiry

    def watched(self):
        """Drop lapsed leases; return the signals and blocks still watched."""
        now = time.monotonic()
        with self._lock:
            for table in (self._ports, self._blocks):
                for key in [key for key, expiry in table.items() if expiry < now]:
                    del table[key]
            return tuple(self._ports), tuple(self._blocks)


class HostAdapter:
    """Observe a host-driven model through its progress callback; read-only.

    The host's thread alone copies samples and moves the
    lifecycle in ``TRANSITIONS``. Each publication is one reference to an
    attachment and a snapshot of it, so a request thread reads the document,
    position and frames of one root, never a mix of two.

    ``history`` keeps the last few lifecycle events, and the session adds the
    stale changes it refuses, each with attachment and serial. It says why a
    page refreshed without interleaved thread logs, and costs nothing per
    block call.
    """

    capabilities = frozenset({"host", "values.fetch"})

    def __init__(self, name="host", *, observe_calls=False):
        self.name = name
        self.observe_calls = observe_calls
        if observe_calls:
            self.capabilities = self.capabilities | {"trace.calls"}
        # Host-thread state: the root being driven, and its observer.
        self._attached = None
        self._observer = None
        # What request threads read: (attachment, snapshot of it), swapped as one reference.
        self._published = None
        self._serial = 0
        self._news = threading.Condition()
        self._state = "waiting"
        self._error = None
        self._host_thread = None
        self._previous = None
        self.history = deque(maxlen=HISTORY)
        self.copies = 0
        self.publishes = 0

    @property
    def serial(self):
        """The serial of the newest publication."""
        return self._serial

    def _transition(self, event):
        """Move the lifecycle; refuse a move it does not have, or one made off the host's thread."""
        thread = threading.get_ident()
        if self._host_thread is None:
            self._host_thread = thread
        elif thread != self._host_thread:
            raise RuntimeError(f"host session: {event} came from a thread other than the host's")
        state = TRANSITIONS.get((self._state, event))
        if state is None:
            raise RuntimeError(f"host session: {event} is not allowed once {self._state}")
        self._state = state

    # ------------------------------------------------------------ host thread

    def progress(self, root, label, frame, frames):
        """Take one progress callback from the host: attach a new root if needed, then publish.

        ``frame`` is the number of iterations the host has completed on
        ``root``; zero is the callback before the first one.
        """
        self._transition("progress")
        attached = self._attached
        if attached is None or attached.root is not root:
            attached = self._attach(root, label, frame)
        elif self.observe_calls:
            self._observer.align_host_tick(frame)
        elif not self._observer.blind and (
            frame > self._observer.tick
            or (frame == self._observer.tick and attached.superseded and self._observer.first)
        ):
            # Later iterations run unwatched. A takeover can also leave the first iteration unseen.
            self._observer.unobserved()
        self._publish(attached, frame, frames)
        if attached is not self._previous:
            self._previous = attached
            self.history.append(
                {"event": "attached", "attachment": attached.id, "label": label, "serial": self._serial}
            )

    def _attach(self, root, label, frame):
        attached = _Attachment(root, label, self.capabilities, self.name)
        if self._observer is not None:
            self._observer.close()
        self._observer = Observer(
            root,
            {id(block): path for path, block in attached.blocks.items()},
            lambda: self._lost_observation(attached),
            count_root_runs=self.observe_calls,
        )
        if self.observe_calls:
            if frame:
                self._observer.unobserved()
            self._observer.tick = frame
            self._observer.set_trace(True)
        else:
            self._observer.begin(frame + 1)
        self._attached = attached
        return attached

    def _lost_observation(self, attached):
        # A takeover can occur between progress callbacks. Publish only the changed status,
        # reusing the last safe copies without touching the root from the new observer's thread.
        with self._news:
            attached.superseded = True
            if self._published and self._published[0] is attached:
                latest = self._published[1]
                self._swap(attached, latest.frames, latest.values, latest.position, latest.spans)

    def note_reset(self, frame=None):
        """Report a script-performed reset at a safe point; pass frame if the host changed its count.

        An observed host has already retired the evidence, since its observer saw
        the reset itself. Reporting publishes that now, not at the next progress
        callback, and is the only notice an unobserved host gets. Report only a
        reset that returned: this clears every block, including one a failed
        reset never reached.
        """
        self._transition("reset")
        latest = self._published[1]
        observer = self._observer
        if frame is None:
            frame = observer.tick if self.observe_calls and observer.owner else latest.position["tick"]
        observer.reset()
        if self.observe_calls:
            observer.tick = frame
        else:
            observer.begin(frame + 1)
        self._publish(self._attached, frame, latest.position["total"])

    def finish(self):
        """Note that the host is done with its last root; publish that once and keep serving it."""
        self._end("finish", None)

    def fail(self, error):
        """Note that the host stopped on an error; publish that once, with the last frames copied."""
        self._end("fail", f"{type(error).__name__}: {error}")

    def _end(self, event, error):
        self._transition(event)
        if self._observer is not None:
            self._observer.close()
            self._observer = None
        self._error = error
        attachment = None
        if self._published is not None:
            attached, latest = self._published
            attachment = attached.id
            # The one terminal publication: same frames, a new position, the next serial. A client
            # waiting on the previous serial wakes with it; nothing is published after it.
            self._swap(
                attached,
                latest.frames,
                latest.values,
                {**latest.position, "state": self._state, "error": error},
                latest.spans,
            )
        self.history.append({"event": self._state, "attachment": attachment, "serial": self._serial, "error": error})

    def _position(self, attached, frame, frames):
        return {
            "tick": frame,
            "attempt": None,
            "state": self._state,
            "at": None,
            "error": self._error,
            "trace": self.observe_calls and self._observer.owner,
            "total": frames,
            "index": frame,
            "label": attached.label,
            # When the host reported this frame; the terminal publication keeps the last one's time.
            "time": time.monotonic(),
        }

    def _publish(self, attached, frame, frames):
        ports, blocks = attached.watched()
        frames_out = {key: self._frame(attached, *key) for key in ports}
        values = {path: copy_values(attached.blocks.get(path)) for path in blocks}
        self.publishes += 1
        position = self._position(attached, frame, frames)
        spans = [dict(span) for span in self._observer.spans] if position["trace"] else []
        self._swap(attached, frames_out, values, position, spans)

    def _swap(self, attached, frames, values, position, spans):
        with self._news:
            # A concurrent takeover can publish between capture and swap. Its status is
            # permanent for this attachment, including the final publication.
            status = "released" if position["state"] in ("ended", "faulted") else "owner"
            position = {**position, "observation": "superseded" if attached.superseded else status}
            self._serial += 1
            snapshot = Snapshot(
                self._serial,
                self._serial,
                time.monotonic(),
                position,
                spans,
                False,
                frames,
                values,
                attachment=attached.id,
            )
            self._published = (attached, snapshot)
            self._news.notify_all()

    def _frame(self, attached, terminal, row):
        array, stamp, missing = presence(attached.blocks, self._observer, terminal)
        if missing is not None:
            return Frame(missing=missing)
        frame = take(array, row, stamp)
        if frame.data is not None:
            self.copies += 1
        return frame

    # ---------------------------------------------------------- request threads

    @property
    def _latest(self):
        published = self._published
        return None if published is None else published[1]

    def _current(self):
        """Return the newest publication, or say why there is none yet."""
        published = self._published
        if published is None:
            # Waiting is the only state with a root still to come; the others are final.
            if self._state == "faulted":
                raise Unsupported(f"the host failed before attaching a model: {self._error}")
            if self._state == "ended":
                raise Unsupported("the host ended without attaching a model")
            raise Pending("the host has not attached a model yet")
        return published

    @contextmanager
    def safe(self):
        """Nothing can be paused here; reads are limited to what cannot change while the host runs."""
        yield

    def document(self):
        """Return the document of the newest publication."""
        return self._current()[0].document

    def publication(self):
        """Return the document and position of one publication."""
        attached, latest = self._current()
        return attached.document, latest.position

    def position(self):
        """Return the newest snapshot's position."""
        latest = self._latest
        if latest is None:
            return {
                "tick": 0,
                "attempt": None,
                "state": self._state,
                "at": None,
                "error": self._error,
                "trace": False,
                "time": time.monotonic(),
            }
        return latest.position

    def read(self, path, name, attachment=None):
        """Return a Param of the attached root; nothing else is safe to read while the host runs.

        ``attachment`` names the root the client means; a Param of another root is never returned.
        """
        attached, _ = self._current()
        if attachment is not None and attachment != attached.id:
            raise Stale(attachment, attached.id)
        block = attached.blocks.get(path)
        field = type(block).schema.get(name) if block is not None else None
        if field is None or field.kind != "Param":
            raise Unsupported("only configuration can be read from a host-driven model")
        return getattr(block, name)

    def snapshot(self, ports=(), blocks=(), since=None, attachment=None):
        """Return the newest snapshot, or None when ``since`` already names it.

        ``ports`` were resolved against ``attachment``'s document. Asking renews
        their leases in that attachment only; the host copies its current
        root's leases at the next callback. A request about an earlier root
        renews nothing and gets the newest snapshot, which names the root it
        is of. Request threads never publish: after the host has stopped, a
        port the terminal snapshot lacks is answered at that same serial, as
        not captured.
        """
        ports, blocks = tuple(ports), tuple(blocks)
        published = self._published
        if published is None:
            return None
        attached, latest = published
        attachment = attached.id if attachment is None else attachment
        if attachment == attached.id:
            attached.lease(ports, blocks)
        if since is not None and attachment == attached.id and latest.serial <= since and self._running(latest):
            with self._news:
                # A new root wakes the wait too; it is compared by attachment as well as serial.
                self._news.wait_for(
                    lambda: self._published[0].id != attachment or self._published[1].serial > since, HOLD_SECONDS
                )
            attached, latest = self._published
        if since is not None and latest.attachment == attachment and latest.serial <= since:
            return None
        if not self._running(latest) and attachment == attached.id and not latest.covers(ports, ()):
            missing = {key: Frame(missing=NOT_CAPTURED) for key in ports if key not in latest.frames}
            latest = dataclasses.replace(latest, frames={**latest.frames, **missing})
        return latest

    @staticmethod
    def _running(snapshot):
        return snapshot.position["state"] not in ("ended", "faulted")

    # ------------------------------------------------------------- refused

    def advance(self, mode="tick", n=1):
        """Refuse: the host drives execution."""
        raise Unsupported("a host-driven model is read-only")

    def run(self, on, ticks_per_second=None):
        """Refuse: the host drives execution."""
        raise Unsupported("a host-driven model is read-only")

    def reset(self):
        """Refuse: the host drives execution."""
        raise Unsupported("a host-driven model is read-only")

    def set_trace(self, on):
        """Refuse: tracing would change what the host's loop costs."""
        raise Unsupported("a host-driven model is read-only")

    def write_control(self, path, name, value):
        """Refuse: the host owns its model's values."""
        raise Unsupported("a host-driven model is read-only")

    def seek(self, tick):
        """Refuse: a live host cannot move in time."""
        raise Unsupported("a host-driven model is read-only")

    def close(self):
        """Remove the instrumentation."""
        if self._observer is not None:
            self._observer.close()
            self._observer = None


def ber_progress(adapter):
    """Adapt the BER sweep's ``progress(tb, name, frame, frames)`` callback to a host adapter."""

    def progress(tb, name, frame, frames):
        adapter.progress(tb, f"{name} {tb.ebn0_db:g} dB", frame, frames)

    return progress
