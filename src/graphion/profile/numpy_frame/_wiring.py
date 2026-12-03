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


def _check_extents(block, port, edges, query, expected_width):
    # Work from the storage towards the reader. A proven selection establishes
    # the width available to the next edge even when its declaration is symbolic.
    assembly = block._contributions(port)
    if query is None and expected_width is None and not assembly and all(e.source_channels is None for e in edges):
        return None, None
    width = _channels.extent(block, port)
    label = f"{block._identity()}.{port}"
    if assembly:
        assembled = _channels.tiled_width((edge._rows() for edge in assembly), label, SetupError)
        _channels.check_bounds((0, assembled), width, label)
        if assembled != width:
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


def sources(
    root,
    block,
    port,
    query=None,
    coordinates=None,
    *,
    prove_bounds=False,
    building=False,
    expected_width=None,
    queried_width=None,
):
    # Binding stops at the nearest export. Inspection and self-wiring continue
    # through each overlapping contribution, translating back to the queried rows.
    terminal, name, edges = _storage_path(root, block, port)
    if prove_bounds:
        width, terminal_width = _check_extents(terminal, name, edges, query, expected_width)
        # The outermost interval is a caller argument. Inner intervals come from recorded contributions.
        if expected_width is None:
            queried_width = width
            coordinates = query
        if query is not None:
            _channels.check_bounds(
                query, width, f"{block._identity()}.{port}", error=WiringError if expected_width is None else ShapeError
            )
    else:
        terminal_width = None
    try:
        rows = _selected_rows(edges, query)
    except SetupError:
        if building:
            return
        raise
    contributions = terminal._contributions(name)
    if not contributions:
        if coordinates == (0, queried_width):
            coordinates = None
        if rows == (0, terminal_width):
            rows = None
        yield PortSource(terminal, name, coordinates, rows)
        return
    origin = (coordinates[0] if coordinates else 0) - (rows[0] if rows else 0)
    ordered = []
    for edge in contributions:
        if building and _channels.symbolic(edge.destination_channels):
            continue
        ordered.append((edge._rows(), edge))
    for (start, stop), edge in sorted(ordered, key=lambda item: item[0]):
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
            prove_bounds=prove_bounds,
            building=building,
            expected_width=stop - start,
            queried_width=queried_width,
        )
