"""Small models that exercise production evidence: skipped, split, rejected and faulting calls.

The example testbenches run every child every tick, so they cannot show an
output that was skipped, held over by a split block, or left part-written by a
fault. Each model here isolates one of those cases for the checks.
"""

from contextlib import suppress
from fractions import Fraction

import numpy as np

from graphion import Array, Block, C, Control, Ctx, ExecutionError, In, N, Out, State
from graphion.dsp.blocks.frame_delay import FrameDelay

CTX = Ctx(n=2, channels=1, rate=Fraction(1000))


class Count(Block):
    """Fill the output with how many times this block has run, so a frame names the call that wrote it."""

    y: Array = Out(C, N)
    calls: int = State(default=0)

    def process(self):
        """Count this call and write the count."""
        self.calls += 1
        self.y[...] = self.calls


class Ones(Block):
    """Fill the output with ones; when poisoned, write 9 into element zero and then raise."""

    y: Array = Out(C, N)
    poison: bool = Control(default=False)

    def process(self):
        """Write ones, or fault after writing part of the frame."""
        if self.poison:
            self.y[..., 0] = 9
            raise RuntimeError("deliberate fault after a partial write")
        self.y[...] = 1


class Pick(Block):
    """Run one of two children each tick; ``pick`` chooses which."""

    pick: int = Control(default=0)

    def build(self):
        """Register both candidates."""
        self.a = self.child("a", Count())
        self.b = self.child("b", Count())

    def process(self):
        """Run the chosen child only."""
        (self.a, self.b)[self.pick].run()


class FalliblePick(Pick):
    """Run the selected child before a producer that can fail partway through its write."""

    def build(self):
        """Register both selectable children and the final producer."""
        super().build()
        self.writer = self.child("writer", Ones())

    def process(self):
        """Leave one child's completed write behind even when the enclosing iteration fails."""
        super().process()
        self.writer.run()


class Brittle(Count):
    """Count calls like ``Count``; while ``refuse`` is set, the reset hook raises."""

    refuse: bool = Control(default=False)

    def reset(self):
        """Fail on request, after the framework has already restored this block's State."""
        if self.refuse:
            raise RuntimeError("deliberate fault in a reset hook")


class BrittlePair(Block):
    """Run ``a`` then ``b``; a reset reaches ``a`` first, so a failure there leaves ``b`` untouched."""

    def build(self):
        """Register the child whose reset can fail ahead of its sibling."""
        self.a = self.child("a", Brittle())
        self.b = self.child("b", Count())

    def process(self):
        """Run both children."""
        self.a.run()
        self.b.run()


class Schedule(Block):
    """Schedule a FrameDelay's output and update in different ticks, and run other children unevenly.

    Tick 1 runs the delay's output, tick 2 its update, and so on. ``rare``
    runs only in tick 2, and ``src`` runs twice in tick 3.
    """

    n: int = State(default=0)

    def build(self):
        """Register the children and feed the delay from ``src``."""
        self.src = self.child("src", Count())
        self.delay = self.child("delay", FrameDelay())
        self.rare = self.child("rare", Count())
        self.connect(self.src, "y", self.delay, "x")

    def process(self):
        """Follow the schedule in the class docstring."""
        self.n += 1
        self.src.run()
        if self.n % 2:
            self.delay.run_output()
        else:
            self.delay.run_update()
        if self.n == 2:
            self.rare.run()
        if self.n == 3:
            self.src.run()


class Rewired(Block):
    """Schedule's shape with the delay fed from ``alt``: ``delay.x`` shows another signal, and ``src.y`` still exists."""

    def build(self):
        """Register the children and feed the delay from ``alt``."""
        self.src = self.child("src", Count())
        self.alt = self.child("alt", Count())
        self.delay = self.child("delay", FrameDelay())
        self.connect(self.alt, "y", self.delay, "x")

    def process(self):
        """Run every child once."""
        self.src.run()
        self.alt.run()
        self.delay.run()


class Atomic(Block):
    """A process-only block: asking for its output phase is rejected before any hook runs."""

    y: Array = Out(C, N)

    def process(self):
        """Write ones."""
        self.y[...] = 1


class Catch(Block):
    """Call an atomic child's run_output(), catch the rejection, and return normally."""

    def build(self):
        """Register the atomic child."""
        self.atomic = self.child("atomic", Atomic())

    def process(self):
        """Ask for the child's output phase and swallow the rejection."""
        with suppress(ExecutionError):
            self.atomic.run_output()


class Retry(Block):
    """Catch an atomic child's rejected run_output(), then run it properly in the same tick."""

    def build(self):
        """Register the atomic child."""
        self.atomic = self.child("atomic", Atomic())

    def process(self):
        """Ask for the wrong phase, then retry with run()."""
        with suppress(ExecutionError):
            self.atomic.run_output()
        self.atomic.run()


class Halves(Block):
    """Write the tick into element zero, run a child, then write element one, so a pause sees mixed bytes."""

    y: Array = Out(C, N)
    calls: int = State(default=0)

    def build(self):
        """Register the child that runs between the two writes."""
        self.inner = self.child("inner", Count())

    def process(self):
        """Write half, run the child, write the rest."""
        self.calls += 1
        self.y[..., 0] = self.calls
        self.inner.run()
        self.y[..., 1] = self.calls


class Partial(Block):
    """Run a Halves child, then a sibling that stays untouched while Halves is paused inside."""

    def build(self):
        """Register the Halves child and its sibling."""
        self.halves = self.child("halves", Halves())
        self.other = self.child("other", Count())

    def process(self):
        """Run both children in order."""
        self.halves.run()
        self.other.run()


class Siblings(Block):
    """Run ``a`` every tick, ``c`` only in tick 1, then ``b``, which can fault; ``idle`` never runs."""

    n: int = State(default=0)

    def build(self):
        """Register the siblings."""
        self.a = self.child("a", Count())
        self.b = self.child("b", Ones())
        self.c = self.child("c", Count())
        self.idle = self.child("idle", Count())

    def process(self):
        """Run the siblings in their fixed order."""
        self.n += 1
        self.a.run()
        if self.n == 1:
            self.c.run()
        self.b.run()


class Scalar(Block):
    """Take a zero-dimensional external input and do nothing with it."""

    x: Array = In()

    def process(self):
        """Leave the input alone; the checks only probe it."""


class Poison(Block):
    """Run one Ones child, which can be told to fault part-way through its write."""

    def build(self):
        """Register the Ones child."""
        self.ones = self.child("ones", Ones())

    def process(self):
        """Run the child."""
        self.ones.run()


class Rows(Block):
    """Write its row number into each of four rows, and ten times its index into each of four elements."""

    y: Array = Out(4, N)
    v: Array = Out(4)

    def process(self):
        """Write the row numbers and the scaled indices."""
        self.y[...] = np.arange(4)[:, None]
        self.v[...] = 10 * np.arange(4)


class Reader(Block):
    """Declare two rows, two elements and a scalar, and do nothing with them."""

    x: Array = In(2, N)
    v: Array = In(2)
    s: Array = In()

    def process(self):
        """Leave the inputs alone; the checks only probe them."""


class Selections(Block):
    """Wire a reader to a row range of a producer, on a port with a channel axis and on one without."""

    s: Array = In()

    def build(self):
        """Feed the reader rows 1 to 2 of ``y``, elements 2 to 3 of ``v`` and the root's scalar."""
        self.src = self.child("src", Rows())
        self.sink = self.child("sink", Reader())
        self.connect(self.src, "y", self.sink, "x", channels=slice(1, 3))
        self.connect(self.src, "v", self.sink, "v", channels=slice(2, 4))
        self.connect(self, "s", self.sink, "s")

    def process(self):
        """Run both children."""
        self.src.run()
        self.sink.run()


def build(cls):
    """Construct and set up one fixture model."""
    root = cls()
    root.setup(CTX)
    if cls is Selections:
        root.s = np.array(3.5)
    return root


def selections():
    """Build the Selections model; a factory a model reference can name."""
    return build(Selections)


def bound_ddc():
    """Build the example DDC with its external input bound to host samples."""
    from examples.blocks.ddc import DDC
    from examples.ddc.ddc_tb import ADC_RATE

    root = DDC(freq=1.0e6)
    root.setup(Ctx(rate=ADC_RATE, n=4096, channels=1))
    samples = np.arange(4096, dtype=np.float64).reshape(1, -1)
    root.x = samples
    return root, samples


def bound_scalar():
    """Build the Scalar model with its zero-dimensional input bound."""
    root = build(Scalar)
    value = np.array(3.5)
    root.x = value
    return root, value
