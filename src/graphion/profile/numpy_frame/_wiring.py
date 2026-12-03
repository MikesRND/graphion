"""Walk recorded connections to shared storage or to the producers of individual rows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from graphion.errors import SetupError, ShapeError, WiringError

from . import _channels

if TYPE_CHECKING:
    from .block import Block


@dataclass(frozen=True, slots=True, eq=False)
class Connection:
    source_block: Block
    source_port: str
    destination_block: Block
    destination_port: str
    source_channels: slice | None = None
    destination_channels: slice | None = None

    @property
    def _owner(self):
        if self.destination_block.schema[self.destination_port].kind == "Out":
            return self.destination_block
        assert self.destination_block._parent is not None
        return self.destination_block._parent

    def _label(self):
        return (
            f"{self.source_block._identity()}.{self.source_port} -> "
            f"{self.destination_block._identity()}.{self.destination_port}"
        )

    @property
    def _channels(self):
        return self.source_channels or self.destination_channels

    def _rows(self) -> _channels.Rows | None:
        channels = self._channels
        if channels is None:
            return None
        if self in self._owner._resolved_ranges:
            return self._owner._resolved_ranges[self]
        if _channels.symbolic(channels):
            raise SetupError(f"{self._label()}: unresolved channel range")
        return int(channels.start), int(channels.stop)


@dataclass(frozen=True, slots=True)
class PortSource:
    """A terminal and its contribution in queried-port and terminal coordinates."""

    block: Block
    port: str
    channels: _channels.Rows | None
    source_channels: _channels.Rows | None


def path(root, block, port):
    # The selected root's inputs are external to this scope.
    while port in block._incoming and not (block is root and block.schema[port].kind == "In"):
        if block._contributions(port):
            break
        (edge,) = block._incoming[port]
        yield edge
        block, port = edge.source_block, edge.source_port


def follow_endpoint(root: Block, block: Block, port: str) -> tuple[Block, str]:
    for edge in path(root, block, port):
        block, port = edge.source_block, edge.source_port
    if block._contributions(port):
        raise WiringError(f"{block._identity()}.{port} reads an assembled output; use resolve_sources()")
    return block, port


def _extent(root, block, port):
    # Declarations and local specs come first. Otherwise a whole-output
    # placement recorded inside the selected subtree fixes the width at its
    # slot's width, which setup verifies. An owner above root is outside the
    # queried topology, so its placements prove nothing here.
    width = _channels.extent(block, port)
    if width is not None:
        return width
    if block._tree.built:
        # Build traced each placement to its direct producer and rejected
        # duplicates, so one lookup replaces a scan of the owner's records.
        edge = block._placements.get(port)
        if edge is None or not _within(root, edge._owner):
            return None
        try:
            start, stop = edge._rows()
        except SetupError:
            return None
        return stop - start
    return _scan_placements(root, block, port)


def _within(root, block):
    while block is not None and block is not root:
        block = block._parent
    return block is root


def _scan_placements(root, block, port):
    # An open model has no traced placements yet. Walk up through whole
    # forwarding to the slot that places this output.
    widths = set()
    pending = [(block, port)]
    while pending:
        block, port = pending.pop()
        owner = block._parent
        if block is root or owner is None:
            continue
        for edge in owner._connections:
            if edge.source_block is not block or edge.source_port != port or edge.source_channels is not None:
                continue
            if edge.destination_channels is not None:
                try:
                    start, stop = edge._rows()
                except SetupError:
                    continue
                widths.add(stop - start)
            elif edge.destination_block is owner:
                pending.append((owner, edge.destination_port))
    # Build rejects a producer placed twice; until then conflicting slots prove nothing.
    return widths.pop() if len(widths) == 1 else None


def _check_extents(root, block, port, edges, query, expected_width):
    # Work from the storage towards the reader. A proven selection, an assembly's
    # tiling or an in-scope whole-output placement establishes a width even when
    # the declaration is symbolic. Setup checks each such width against the
    # resolved declaration, so a tree that sets up gives the same answer.
    assembly = block._contributions(port)
    if query is None and expected_width is None and not assembly and all(e.source_channels is None for e in edges):
        return None, None
    width = _extent(root, block, port)
    label = f"{block._identity()}.{port}"
    if assembly:
        assembled = _channels.tiled_width((edge._rows() for edge in assembly), label, SetupError)
        if width is None:
            width = assembled
        elif assembled != width:
            raise ShapeError(f"{label}: assembled width {assembled} differs from leading extent {width}")
    terminal_width = None
    for edge in reversed(edges):
        label = edge._label()
        selected = edge._rows()
        if selected is not None:
            _channels.check_bounds(selected, width, label)
            # Whole-port forwarding can prove the terminal's width before the first selection.
            if terminal_width is None:
                terminal_width = width
            width = selected[1] - selected[0]
        declared = _channels.extent(edge.destination_block, edge.destination_port)
        if declared is not None:
            if width is not None and width != declared:
                raise ShapeError(f"{label}: incompatible leading extents {width} and {declared}")
            width = declared
    if expected_width is not None:
        _channels.check_bounds((0, expected_width), width, label)
        if expected_width != width:
            raise ShapeError(f"{label}: contribution width {expected_width} differs from leading extent {width}")
    return width, width if terminal_width is None else terminal_width


def _storage_path(root, block, port):
    edges = tuple(path(root, block, port))
    if edges:
        block, port = edges[-1].source_block, edges[-1].source_port
    return block, port, edges


def _selected_rows(edges, query):
    rows = query
    for edge in edges:
        selected = edge._rows()
        if selected is not None:
            rows = selected if rows is None else (selected[0] + rows[0], selected[0] + rows[1])
    return rows


def storage_endpoint(root, block, port):
    """Compose selections from reader to terminal, stopping at the first assembled export."""
    terminal, name, edges = _storage_path(root, block, port)
    return terminal, name, _selected_rows(edges, None)


def sources(root, block, port, query=None, coordinates=None, *, expected_width=None, queried_width=None):
    # Binding stops at the nearest export. Inspection continues through each
    # overlapping contribution, translating back to the queried rows.
    terminal, name, edges = _storage_path(root, block, port)
    width, terminal_width = _check_extents(root, terminal, name, edges, query, expected_width)
    # The outermost interval is a caller argument. Inner intervals come from recorded contributions.
    if expected_width is None:
        queried_width = width
        coordinates = query
    if query is not None:
        _channels.check_bounds(
            query, width, f"{block._identity()}.{port}", error=WiringError if expected_width is None else ShapeError
        )
    rows = _selected_rows(edges, query)
    contributions = terminal._contributions(name)
    if not contributions:
        if coordinates == (0, queried_width):
            coordinates = None
        if rows == (0, terminal_width):
            rows = None
        yield PortSource(terminal, name, coordinates, rows)
        return
    origin = (coordinates[0] if coordinates else 0) - (rows[0] if rows else 0)
    for (start, stop), edge in sorted(((edge._rows(), edge) for edge in contributions), key=lambda item: item[0]):
        first, last = (start, stop) if rows is None else (max(start, rows[0]), min(stop, rows[1]))
        if first >= last:
            continue
        clipped = None if (first, last) == (start, stop) else (first - start, last - start)
        yield from sources(
            root,
            edge.source_block,
            edge.source_port,
            clipped,
            (origin + first, origin + last),
            expected_width=stop - start,
            queried_width=queried_width,
        )


def _bounded_rows(edges, rows, exact):
    # Compose rows from the reader towards the storage. ``exact`` rows are the
    # rows read, with None for the whole port. Otherwise the read lies somewhere
    # inside ``rows``, with None for anywhere in the port. An unresolved
    # selection loses the exact rows, but a literal selection nearer the
    # storage still bounds them.
    for edge in edges:
        try:
            selected = edge._rows()
        except SetupError:
            rows, exact = None, False
            continue
        if selected is not None:
            rows = selected if rows is None else (selected[0] + rows[0], selected[0] + rows[1])
    return rows, exact


def certain_producers(root, block, port, query=None, exact=True):
    """Yield ``(block, port)`` for producers that every valid resolution of the ranges reads.

    Before setup a symbolic range leaves rows unknown. Every valid range is
    nonempty and in bounds, so a path without assembly still reaches one
    producer, and a literal selection still bounds the rows an unresolved one
    selects. Across an assembly, a contribution is certain when it holds every
    row the read could reach. A contribution whose range is unknown or overlaps
    those rows is possible, and the read reaches at least one of them. When the
    possible contributions lead to one output, that output is certain. When
    they lead to several outputs of one block, the block is certain and the
    record carries ``None`` as its port. Once setup has resolved every range,
    the result is exact. These records stay internal to self-wiring checks: a
    public ``PortSource`` uses ``None`` for whole-port coverage, not for an
    unproven port.
    """
    terminal, name, edges = _storage_path(root, block, port)
    contributions = terminal._contributions(name)
    if not contributions:
        yield terminal, name
        return
    rows, exact = _bounded_rows(edges, query, exact)
    possible = []
    for edge in contributions:
        try:
            start, stop = edge._rows()
        except SetupError:
            possible.append(edge)
            if exact and rows is None:
                # Reading the whole port reads every contribution in full, whatever its bounds.
                yield from certain_producers(root, edge.source_block, edge.source_port)
            continue
        first, last = (start, stop) if rows is None else (max(start, rows[0]), min(stop, rows[1]))
        if first >= last:
            continue
        possible.append(edge)
        clipped = None if (first, last) == (start, stop) else (first - start, last - start)
        if exact:
            yield from certain_producers(root, edge.source_block, edge.source_port, clipped)
        elif (first, last) == rows:
            # Every row the read could reach lies inside this contribution.
            yield from certain_producers(root, edge.source_block, edge.source_port, clipped, exact=False)
    outputs = {
        (id(producer), output): (producer, output) for edge in possible for producer, output in _placed(root, edge)
    }
    if len(outputs) == 1:
        yield from outputs.values()
    elif len({producer for producer, _ in outputs}) == 1:
        (producer, _), *_ = outputs.values()
        yield producer, None


def _placed(root, edge):
    terminal, name, _ = _storage_path(root, edge.source_block, edge.source_port)
    contributions = terminal._contributions(name)
    if not contributions:
        yield terminal, name
    for nested in contributions:
        yield from _placed(root, nested)
