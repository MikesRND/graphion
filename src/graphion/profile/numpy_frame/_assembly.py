"""Setup-time placement of whole child outputs in a shared assembly buffer."""

from dataclasses import dataclass

import numpy as np

from graphion.errors import DtypeError, ShapeError, StorageError, WiringError

from . import _storage, _wiring


@dataclass(slots=True)
class Buffer:
    width: int
    array: np.ndarray | None = None


@dataclass(slots=True)
class Layout:
    buffer: Buffer
    start: int
    stop: int

    def contribution(self, edge):
        start, stop = edge._rows()
        return Layout(self.buffer, self.start + start, self.start + stop)

    def check_width(self, width, label):
        if self.stop - self.start != width:
            raise ShapeError(f"{label}: leading size {width} differs from assembled range [{self.start}:{self.stop}]")

    def writer(self, shape, dtype, label):
        if not shape:
            raise ShapeError(f"{label}: placed producer needs a leading axis")
        self.check_width(shape[0], label)
        if self.buffer.array is None:
            self.buffer.array = _storage.allocate((self.buffer.width, *shape[1:]), dtype)
        array = self.buffer.array
        if array.shape[1:] != shape[1:]:
            raise ShapeError(f"{label}: assembled trailing shapes differ: {array.shape[1:]} != {shape[1:]}")
        if array.dtype != dtype:
            raise DtypeError(f"{label}: assembled dtypes differ: {array.dtype} != {dtype}")
        return array[self.start : self.stop]

    def export(self):
        # Successful child setup has placed at least one producer in this buffer.
        assert self.buffer.array is not None
        view = self.buffer.array[self.start : self.stop]
        view.flags.writeable = False
        return view


def placements(root):
    placements = {}
    for node in root._walk():
        for edge in node._connections:
            if edge.destination_channels is None:
                continue
            source, port = edge.source_block, edge.source_port
            for forward in _wiring.path(root, source, port):
                if forward.source_channels is not None:
                    raise WiringError(f"{edge._label()}: assembly requires whole output forwarding")
                source, port = forward.source_block, forward.source_port
            key = (id(source), port)
            if key in placements:
                raise WiringError(f"{source._identity()}.{port}: output placed twice")
            if port in source._supplied:
                raise StorageError(f"{edge._label()}: placed output already has supplied storage")
            placements[key] = (source, port, edge)
    return placements.values()
