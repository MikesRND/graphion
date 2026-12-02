"""The session: one protocol over any adapter, for any number of clients.

Nothing here touches a block. Every operation goes through the adapter
contract, so the same session serves a live model and a recording.

A client keeps its own state and sends it with each request: the probes it
shows, the block it inspects, and its cursor: the attachment and serial of
the last snapshot it was given. A serial means nothing across attachments,
so a request naming another attachment is always answered. Execution state
is the adapter's and is shared, so a step taken in one window is seen by
every other.

A request that changes anything must name the attachment the client is
showing. One that names another, or none, is refused before it takes effect:
a step, a write or a recording meant for one model never reaches another.
The client fetches the current document and leaves the action to its user.
"""

import time
from collections import deque
from datetime import datetime
from pathlib import Path

from spikes.inspection import document, views
from spikes.inspection.adapter import Stale
from spikes.inspection.recording import Recorder


class Observation:
    """One answer to a client: plain facts in ``header`` and whole frames in ``arrays``.

    ``arrays`` is keyed like the snapshot's frames, so two probes on one
    signal share one array, and one copy on the wire.
    """

    def __init__(self, header, arrays):
        self.header = header
        self.arrays = arrays

    def __getitem__(self, key):
        """Read a header field, so callers can treat an observation as its facts."""
        return self.header[key]

    def array(self, probe):
        """Return the samples a probe id refers to, or None when it has none."""
        key = self.header["frames"].get(probe, {}).get("key")
        return None if key is None else self.arrays[key]


def describe_event(event):
    """One line for a history event, such as ``control rejected: requested A, current B, serial 42``."""
    if event["event"] == "rejected":
        return f"{event['action']} rejected: requested {event['requested']}, current {event['current']}, serial {event['serial']}"
    if event["event"] == "attached":
        return f"attached {event['attachment']} ({event['label']}) at serial {event['serial']}"
    error = f": {event['error']}" if event.get("error") else ""
    return f"{event['event']} {event['attachment']} at serial {event['serial']}{error}"


class Session:
    """Answer client requests against one adapter."""

    def __init__(self, adapter, record_root=None):
        self.adapter = adapter
        self.record_root = Path(record_root) if record_root else None
        self.recorder = None
        self._rate_mark = (time.perf_counter(), 0)
        self._rate = None
        # One bounded record of why clients refreshed: shared with an adapter that keeps its own
        # lifecycle events, so the two read in order.
        history = getattr(adapter, "history", None)
        self.history = history if history is not None else deque(maxlen=64)

    def document(self):
        """Return the model document with its position, both from one publication."""
        doc, position = self.adapter.publication()
        return {**doc, "position": self._position(position)}

    def _position(self, position):
        position = dict(position)
        now = time.perf_counter()
        then, ticks = self._rate_mark
        if position["tick"] < ticks:
            # A reset or a new root started counting again.
            self._rate_mark = (now, position["tick"])
        # A rate over at least a quarter second, so a single poll does not make it jump.
        elif now - then >= 0.25:
            self._rate = (position["tick"] - ticks) / (now - then)
            self._rate_mark = (now, position["tick"])
        position["ticks_per_s"] = self._rate
        recorder = self.recorder
        position["recording"] = {"path": str(recorder.directory), "ticks": recorder.ticks} if recorder else None
        return position

    def _key(self, probe, doc=None):
        """Resolve a probe to the signal it shows: its terminal's address, from the document, and a channel."""
        address = document.address(probe["path"], probe["port"])
        return (document.terminal(doc or self.adapter.document(), address), int(probe.get("channel", 0)))

    def observe(self, request):
        """Answer from the current snapshot; None when the client's cursor already names it.

        Every probe is resolved against one attachment's document, and the
        answer is a snapshot of that same attachment. A host may replace its
        root between the two steps; the request is then resolved again
        against the new document.
        """
        inspected = request.get("inspect")
        for _ in range(3):
            doc = self.adapter.document()
            attachment = doc["attachment"]
            since = request.get("since") if request.get("attachment") == attachment else None
            probes = {probe["id"]: self._key(probe, doc) for probe in request.get("probes", [])}
            snapshot = self.adapter.snapshot(probes.values(), [inspected] if inspected else [], since, attachment)
            if snapshot is None:
                return None
            if snapshot.attachment == attachment:
                break
        else:
            raise RuntimeError("the root kept changing while a request was being answered")
        frames, arrays = {}, {}
        for probe, key in probes.items():
            frame = snapshot.frames.get(key)
            # A port asked for after this snapshot was made is in the next one; say nothing about it yet.
            if frame is None:
                continue
            frames[probe] = frame.meta()
            if frame.data is not None:
                frames[probe]["key"] = name = f"{key[0]}#{key[1]}"
                arrays[name] = frame.data
        header = {
            "attachment": snapshot.attachment,
            "serial": snapshot.serial,
            "position": self._position(snapshot.position),
            "frames": frames,
            "live": snapshot.live(inspected) if inspected else None,
            "trace": snapshot.spans,
            "trace_partial": snapshot.partial,
        }
        return Observation(header, arrays)

    def _guard(self, request, action):
        """Refuse a change meant for another attachment, before it takes effect, and note it."""
        current = self.adapter.document()["attachment"]
        asked = request.get("attachment")
        if asked != current:
            self.history.append(
                {
                    "event": "rejected",
                    "action": action,
                    "requested": asked,
                    "current": current,
                    "serial": getattr(self.adapter, "serial", None),
                }
            )
            raise Stale(asked, current)

    def events(self):
        """Return the recent history, oldest first, each event with a line saying what happened."""
        return [{**event, "text": describe_event(event)} for event in list(self.history)]

    def _after(self, request):
        """Observe after an action: the client always gets the new state, whatever it had before."""
        return self.observe({**request, "since": None})

    def advance(self, request):
        """Run to the next stop, then observe."""
        self._guard(request, "advance")
        self.adapter.advance(request.get("mode", "tick"), request.get("n", 1))
        return self._after(request)

    def run(self, request):
        """Start or stop free running."""
        self._guard(request, "run")
        self.adapter.run(bool(request.get("on")), request.get("ticks_per_second"))
        return self._after(request)

    def reset(self, request):
        """Reset the model, or rewind a recording."""
        self._guard(request, "reset")
        self.adapter.reset()
        return self._after(request)

    def seek(self, request):
        """Move a recording's cursor."""
        self._guard(request, "seek")
        self.adapter.seek(request["index"])
        return self._after(request)

    def trace(self, request):
        """Switch call tracing."""
        self._guard(request, "trace")
        self.adapter.set_trace(bool(request.get("on")))
        return self._after(request)

    def control(self, request):
        """Write a Control and log it as an input to the stream."""
        self._guard(request, "control")
        self.adapter.write_control(request["path"], request["name"], request["value"])
        if self.recorder:
            self.recorder.note_input(request["path"], request["name"], request["value"])
        return self._after(request)

    def value(self, path, name, attachment=None):
        """Fetch a configuration array on demand, tagged with the attachment it was read from.

        A client names the attachment it shows; a value of any other is
        refused rather than drawn against the wrong model.
        """
        # An empty name is a client that has not read a document yet; it gets the current attachment's.
        attachment = attachment or self.adapter.document()["attachment"]
        with self.adapter.safe():
            payload = views.value_payload(self.adapter.read(path, name, attachment))
        return {**payload, "attachment": attachment}

    def reference(self, probe, view):
        """Reduce a probe in NumPy from the same snapshot path the clients use.

        Nothing in the page calls this. The checks compare the page's own
        reductions with it.
        """
        observation = self.observe({"probes": [{**probe, "id": "reference"}]})
        meta = observation["frames"].get("reference", {})
        data = observation.array("reference")
        if data is None:
            return meta
        rate = self.adapter.document()["facts"].get(probe["path"], {}).get("ports", {}).get(probe["port"], {})
        rate = rate.get("rate") or {}
        return {**meta, **views.reference(data, view, rate.get("hz")), "tick": observation["position"]["tick"]}

    def record(self, request):
        """Start or stop recording every completed tick."""
        self._guard(request, "record")
        if "record" not in self.adapter.capabilities:
            raise ValueError("this adapter cannot record")
        with self.adapter.safe():
            if request.get("on") and self.recorder is None:
                stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
                directory = Path(
                    request.get("path") or (self.record_root or Path.cwd()) / f"{self.adapter.name}-{stamp}"
                )
                self.recorder = Recorder(directory, self.adapter)
                self.adapter.on_tick = self.recorder.capture
            elif not request.get("on") and self.recorder is not None:
                self.adapter.on_tick = None
                self.recorder.close()
                self.recorder = None
        return self._after(request)
