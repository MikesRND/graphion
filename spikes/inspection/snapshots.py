"""Snapshots: one moment of a target, copied once and shared by every client.

An adapter hands the session a snapshot instead of letting it read the target.
A snapshot is immutable and is replaced by reference, so a slow client can
still be sending one while the next is being made. Each frame carries the
stamp that was true when its bytes were copied: the iteration that last
produced them, or None when that is not known. Whether bytes may be shown at
all is decided before take() is called (see NumpyFrameAdapter.evidence).
"""

from dataclasses import dataclass, field

import numpy as np

from spikes.inspection import views

# Samples sent per channel. A longer channel is cut and says so; whole frames
# of any size would make one probe cost megabytes per update.
MAX_SAMPLES = 1 << 16


@dataclass(frozen=True)
class Frame:
    """One row of one signal with its nullable stamp, or the reason there is no data for it."""

    data: np.ndarray | None = None
    dtype: str | None = None
    shape: tuple = ()
    channel: int = 0
    total: int = 0
    stamp: int | None = None
    missing: str | None = None

    def meta(self):
        """Return the frame's facts as plain data, without its samples."""
        if self.missing is not None:
            return {"missing": self.missing}
        return {
            "dtype": self.dtype,
            "shape": list(self.shape),
            "channel": self.channel,
            "total": self.total,
            "count": int(self.data.size),
            "truncated": self.data.size < self.total,
            "stamp": self.stamp,
        }


def take(array, row, stamp, limit=MAX_SAMPLES):
    """Copy one row of a terminal's array into a frame; this is the only copy a probe costs the target.

    ``row`` is the second half of a key from ``document.signal()``: an index
    on the leading axis of an array with a channel axis, or, for an array
    without one, ``None`` for all of it or the ``(start, stop)`` range of its
    elements. Whatever follows the leading axis is sent flat.
    """
    array = np.asarray(array)
    channel = 0
    if isinstance(row, tuple):
        part = array[row[0] : row[1]].reshape(-1)
    elif array.ndim >= 2:
        channel = 0 if row is None else row
        if not 0 <= channel < array.shape[0]:
            return Frame(missing=f"no channel {channel}; the port has {array.shape[0]}")
        part = array[channel].reshape(-1)
    else:
        part = array.reshape(-1)
    facts = {"dtype": part.dtype.newbyteorder("<").str, "shape": tuple(array.shape), "channel": channel}
    # A plain copy, so the frame never aliases the target's buffer. The wire format is
    # little-endian; converting is left to the rare big-endian array, because asking
    # NumPy for a conversion it does not need is many times slower than a copy.
    data = part[:limit].copy()
    if data.dtype.byteorder == ">":
        data = data.astype(data.dtype.newbyteorder("<"))
    return Frame(data=data, **facts, total=int(part.size), stamp=stamp)


@dataclass(frozen=True)
class Snapshot:
    """Everything a client may ask about one moment.

    ``frames`` is keyed by ``(terminal, row)`` as ``document.signal()`` gives it, and ``values`` by block path;
    ``mark`` identifies the moment, so an adapter can tell whether a snapshot
    it already made is still current, and ``made`` is when it was copied.
    ``attachment`` names the root it was copied from, as the document does;
    serials are ordered only within one attachment.
    """

    serial: int
    mark: tuple
    made: float
    position: dict
    spans: list
    partial: bool
    frames: dict
    values: dict
    _summaries: dict = field(default_factory=dict, compare=False, repr=False)
    attachment: str = ""

    def live(self, path):
        """Summarize one block's copied Control and State values, on the caller's thread."""
        if path not in self._summaries:
            raw = self.values.get(path)
            # Two clients may race here; both compute the same summary, so the last write is harmless.
            self._summaries[path] = (
                None if raw is None else {kind: views.summarize_all(members) for kind, members in raw.items()}
            )
        return self._summaries[path]

    def covers(self, ports, blocks):
        """Say whether this snapshot already holds everything a request wants."""
        return all(key in self.frames for key in ports) and all(path in self.values for path in blocks)
