"""Recording a session's stream, and an adapter that replays it with no model.

A recording is a directory:

    manifest.json   the model document and the configuration arrays
    ticks.jsonl     one line per completed tick: spans, live values, frame index
    frames.bin      raw array bytes, appended in order

Each tick records every signal once, at the terminal it comes from: a direct
producer's output or an external input. A frame entry is either a full copy
with its nullable stamp, ``{"at": [offset, dtype, shape], "stamp": tick}``, or
the reason it could not be shown, ``{"missing": reason}``; the live adapter's
presence decision chooses which, so replay shows what the live view showed.
Any view can be recomputed on replay. The replay adapter answers the same
calls as a live one; the session and the user interface cannot tell them apart
except by capability.
"""

import json
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from spikes.inspection import document
from spikes.inspection.adapter import Stale, Unsupported
from spikes.inspection.snapshots import Frame, Snapshot, take

# Version 1 added per-frame presence and nullable stamps; version 0 recordings assumed every output was fresh.
FORMAT = "graphion.inspection.recording/1"


class Recorder:
    """Append one record per completed tick; called on the model thread at a safe point."""

    def __init__(self, directory, adapter):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.adapter = adapter
        self.ticks = 0
        self._inputs = []
        self._frames = (self.directory / "frames.bin").open("wb")
        self._lines = (self.directory / "ticks.jsonl").open("w")
        self._offset = 0
        doc = adapter.document()
        # Record each signal once, whole, at the terminal it comes from; aliases and row ranges read it on replay.
        self._addresses = document.terminals(doc)
        values = {}
        for block in doc["description"]["blocks"]:
            for name, value in block["parameters"].items():
                if value["kind"] == "summary":
                    values[document.address(block["path"], name)] = self._write(adapter.read(block["path"], name))
        manifest = {"format": FORMAT, "document": doc, "values": values}
        (self.directory / "manifest.json").write_text(json.dumps(manifest, default=str))

    def _write(self, array):
        # The shape comes from the source: ascontiguousarray makes a zero-dimensional array one-dimensional.
        shape = list(np.shape(array))
        data = np.ascontiguousarray(array)
        entry = [self._offset, data.dtype.str, shape]
        self._frames.write(data.tobytes())
        self._offset += data.nbytes
        return entry

    def note_input(self, path, name, value):
        """Log a Control write so a replay shows what was changed and when."""
        self._inputs.append({"path": path, "name": name, "value": value})

    def _entry(self, address):
        array, stamp, missing = self.adapter.evidence(address)
        return {"missing": missing} if missing is not None else {"at": self._write(array), "stamp": stamp}

    def capture(self, tick):
        """Copy this tick's signals, spans and live values into the recording."""
        adapter = self.adapter
        frames = {address: self._entry(address) for address in self._addresses}
        record = {
            "tick": tick,
            "spans": adapter.spans()[0],
            "live": {path: adapter.live(path) for path in adapter.blocks},
            "frames": frames,
            "inputs": self._inputs,
        }
        self._inputs = []
        self._lines.write(json.dumps(record, allow_nan=False) + "\n")
        self.ticks += 1

    def close(self):
        """Flush and close the recording's files."""
        self._frames.close()
        self._lines.close()


class ReplayAdapter:
    """Serve a recording through the adapter contract; no model is loaded."""

    capabilities = frozenset({"execution.tick", "execution.seek", "trace.calls", "values.fetch"})

    def __init__(self, directory):
        self.directory = Path(directory)
        manifest = json.loads((self.directory / "manifest.json").read_text())
        if manifest.get("format") != FORMAT:
            raise ValueError(f"unsupported recording format {manifest.get('format')!r}")
        schema = manifest.get("document", {}).get("schema")
        if schema != document.SCHEMA:
            # Replay reads signals through the document's sources, which older documents lack.
            raise ValueError(f"unsupported document schema {schema!r} in recording")
        self._values = manifest["values"]
        self._ticks = [json.loads(line) for line in (self.directory / "ticks.jsonl").read_text().splitlines() if line]
        payload = self.directory / "frames.bin"
        # A recording whose every frame was missing has no bytes, and np.memmap refuses an empty file.
        empty = payload.stat().st_size == 0
        self._frames = np.empty(0, dtype=np.uint8) if empty else np.memmap(payload, dtype=np.uint8, mode="r")
        # A replay is its own attachment, distinct from the live session it was recorded from.
        self._document = {
            **manifest["document"],
            "capabilities": sorted(self.capabilities),
            "attachment": document.mint(),
        }
        self.name = self._document["model"]
        self._cursor = 0
        self._moves = 0
        self._serial = 0
        self._latest = None

    def _record(self):
        return self._ticks[self._cursor - 1] if self._cursor else None

    def _array(self, entry):
        offset, dtype, shape = entry
        count = int(np.prod(shape, dtype=np.int64)) * np.dtype(dtype).itemsize
        return np.frombuffer(self._frames[offset : offset + count], dtype=dtype).reshape(shape)

    @contextmanager
    def safe(self):
        """Nothing runs during replay, so every moment is a safe point."""
        yield

    def document(self):
        """Return the recorded document with this adapter's capabilities."""
        return self._document

    @property
    def serial(self):
        """The serial of the newest snapshot."""
        return self._serial

    def publication(self):
        """Return the document and the cursor's position; a replay is one attachment."""
        return self._document, self.position()

    def position(self):
        """Return the cursor as an execution position."""
        record = self._record()
        return {
            "tick": record["tick"] if record else 0,
            "state": "ended" if self._cursor == len(self._ticks) else "idle",
            "at": None,
            "error": None,
            "attempt": None,
            "trace": bool(record and record["spans"]),
            "total": len(self._ticks),
            "index": self._cursor,
            "time": time.monotonic(),
        }

    def read(self, path, name, attachment=None):
        """Return a recorded array; KeyError means it was not recorded."""
        if attachment is not None and attachment != self._document["attachment"]:
            raise Stale(attachment, self._document["attachment"])
        address = document.address(path, name)
        if address in self._values:
            return self._array(self._values[address])
        record = self._record()
        if record is None:
            raise KeyError("before the first recorded tick")
        # A port is recorded at its terminals; only one that is the whole of one terminal reads back as an array.
        sources = self._document["sources"].get(address, {"from": []})["from"]
        whole = len(sources) == 1 and sources[0]["channels"] is None and sources[0]["source_channels"] is None
        if not whole:
            raise KeyError("not recorded as one signal")
        entry = record["frames"][sources[0]["terminal"]]
        if "missing" in entry:
            raise KeyError(entry["missing"])
        return self._array(entry["at"])

    def _frame(self, terminal, row, record):
        if record is None:
            return Frame(missing="before the first recorded tick")
        entry = record["frames"].get(terminal)
        if entry is None:
            return Frame(missing="not recorded")
        if "missing" in entry:
            return Frame(missing=entry["missing"])
        return take(self._array(entry["at"]), row, entry["stamp"])

    def snapshot(self, ports=(), blocks=(), since=None, attachment=None):
        """Return the snapshot at the cursor, or None when ``since`` already names it.

        The same contract as a live adapter's. Nothing runs here, so a snapshot
        is made on request and kept until the cursor moves or more is asked for.
        """
        ports, blocks = tuple(ports), tuple(blocks)
        latest = self._latest
        if latest is None or latest.mark != self._moves or not latest.covers(ports, blocks):
            record = self._record()
            if latest is not None and latest.mark == self._moves:
                # Same moment, more asked of it: keep what other clients already watch.
                ports = tuple({*latest.frames, *ports})
                blocks = tuple({*latest.values, *blocks})
            empty = {"controls": {}, "state": {}}
            summaries = {path: record["live"].get(path, empty) if record else empty for path in blocks}
            self._serial += 1
            latest = self._latest = Snapshot(
                self._serial,
                self._moves,
                0.0,
                self.position(),
                record["spans"] if record else [],
                False,
                {key: self._frame(*key, record) for key in ports},
                # Recorded values are already summaries, so they go straight to where summaries are kept.
                dict.fromkeys(blocks),
                summaries,
                attachment=self._document["attachment"],
            )
        return None if since is not None and latest.serial <= since else latest

    def _move(self, cursor):
        self._cursor = max(0, min(len(self._ticks), int(cursor)))
        self._moves += 1

    def advance(self, mode="tick", n=1):
        """Move the cursor forward; a recording has no call boundaries to stop at."""
        if mode != "tick":
            raise Unsupported("a recording can only step by whole ticks")
        self._move(self._cursor + max(1, int(n)))

    def seek(self, index):
        """Move the cursor to the given recorded tick, counted from one; zero is before the first."""
        self._move(index)

    def reset(self):
        """Return to the start of the recording."""
        self._move(0)

    def run(self, on, ticks_per_second=None):
        """Replay has no thread of its own; the client steps it."""
        raise Unsupported("a recording does not free-run; step or seek it")

    def set_trace(self, on):
        """Spans are either in the recording or not."""
        raise Unsupported("tracing cannot change during replay")

    def write_control(self, path, name, value):
        """Refuse: a recording is read-only."""
        raise Unsupported("a recording is read-only")
