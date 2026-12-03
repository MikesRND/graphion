"""Leading-axis intervals on recorded NumPy frame connections."""

from fractions import Fraction

import numpy as np

from graphion.errors import SetupError, ShapeError, WiringError

from . import _dimensions
from ._dimensions import C, Expression, N

type Rows = tuple[int, int]


def _context_operand(node):
    if isinstance(node, Expression):
        return _context_operand(node.left) and _context_operand(node.right)
    return node is C or node is N or isinstance(node, Fraction)


def _integer(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def validate(channels, *, literal=False):
    if not isinstance(channels, slice) or channels.step is not None:
        raise WiringError("channels must be a slice with two bounds and no step")
    for bound in (channels.start, channels.stop):
        if _integer(bound) and bound >= 0:
            continue
        if not literal and (bound is C or bound is N or (isinstance(bound, Expression) and _context_operand(bound))):
            continue
        raise WiringError("channel bounds must be non-negative integers or exact expressions over C and N")
    if not symbolic(channels) and channels.start >= channels.stop:
        raise WiringError("channel range must be nonempty")


def symbolic(channels):
    return channels is not None and not (_integer(channels.start) and _integer(channels.stop))


def resolve(channels, ctx, label) -> Rows:
    def bound(value):
        if _integer(value):
            return int(value)
        return _dimensions.resolve(value, {}, ctx.channels, ctx.n, label)

    start, stop = bound(channels.start), bound(channels.stop)
    if start >= stop:
        raise SetupError(f"{label}: channel range [{start}:{stop}] must be nonempty")
    return start, stop


def extent(block, port):
    if block._local_setup_complete:
        shape = block._specs[port][0]
        return shape[0] if shape else None
    axes = block.schema[port].axes
    return int(axes[0]) if axes and _integer(axes[0]) else None


def check_bounds(rows, width, label, *, error=ShapeError):
    if width is None:
        raise SetupError(f"{label}: unresolved leading extent for channel range {rows}")
    if rows[1] > width:
        raise error(f"{label}: channel range [{rows[0]}:{rows[1]}] exceeds leading extent {width}")


def select(view, rows, cache):
    if rows is None or rows == (0, view.shape[0]):
        return view
    # Cache by export identity as well as interval: a cache can serve several ports.
    key = (id(view), rows)
    if key not in cache:
        cache[key] = view[slice(*rows)]
    return cache[key]


def tiled_width(intervals, name, error):
    width = 0
    for start, stop in sorted(intervals):
        if start != width:
            raise error(f"{name}: assembled channel ranges must tile from zero without gaps or overlaps")
        width = stop
    return width


def check_disjoint(intervals, name, error):
    end = 0
    for start, stop in sorted(intervals):
        if start < end:
            raise error(f"{name}: assembled channel ranges must not overlap")
        end = stop
