"""Additional test models shared by the Python and Workbench checks."""

import json
from pathlib import Path

import numpy as np

from examples.blocks import MultiChannelDDC, Spectrum
from examples.ddc.ddc_tb import ADC_RATE, Stimulus
from examples.ddc.ddc_tb import Testbench as DdcTestbench
from graphion import Array, Block, C, Ctx, In, Out, Param
from workbench import structure_document


def extra_models():
    class Crossing(Block):
        x: Array = In(2, 256, dtype=np.complex128)

    ctx = Ctx(rate=ADC_RATE, n=4096, channels=2)
    standalone = MultiChannelDDC()
    standalone.setup(ctx)
    crossing = DdcTestbench()
    reader = crossing.child("reader", Crossing())
    crossing.connect(crossing.dut, "bands", reader, "x", channels=slice(1, 3))
    crossing.setup(ctx)
    return {"standalone": standalone, "crossing": crossing}


class Producer(Block):
    y: Array = Out(1, 64)


class Reader(Block):
    x: Array = In(1, 64)


class Stage(Block):
    x: Array = In(1, 64)
    y: Array = Out(1, 64)


class ChainedBank(Block):
    """The four-way join is intermediate when expanded and final when entered."""

    bands: Array = Out(4, 64)

    def build(self):
        w0 = self.child("w0", Producer())
        w1 = self.child("w1", Stage())
        w2 = self.child("w2", Stage())
        w3 = self.child("w3", Producer())
        self.connect(w0, "y", w1, "x")
        self.connect(w1, "y", w2, "x")
        self.assemble_output("bands", [(w, "y", slice(i, i + 1)) for i, w in enumerate((w0, w1, w2, w3))])
        self.connect(w3, "y", self.child("reader", Reader()), "x")


class Bank(Block):
    count: int = Param()
    mixed: bool = Param(default=False)
    bands: Array = Out(C, 64)

    def build(self):
        writers = [self.child(f"source{i}", Producer()) for i in range(self.count)]
        self.assemble_output("bands", [(writer, "y", slice(i, i + 1)) for i, writer in enumerate(writers)])
        if self.mixed:
            self.connect(writers[0], "y", self.child("reader", Reader()), "x")


class MiddleBand(Block):
    """Only the second band has a reader, so a straight line can suggest the wrong source."""

    def build(self):
        self.stim = self.child("stim", Stimulus())
        self.dut = self.child("dut", MultiChannelDDC())
        self.scope1 = self.child("scope1", Spectrum())
        self.connect(self.stim, "y", self.dut, "x")
        self.connect(self.dut, "bands", self.scope1, "x", channels=slice(C, 2 * C))

    def setup(self, ctx: Ctx):
        self.stim.setup(ctx)
        self.dut.setup(ctx)
        self.scope1.setup(self.dut.output_ctx)


def review_models():
    for count in (1, 2, 5, 8):
        model = Block()
        model.child("bank", Bank(count=count, mixed=count == 8))
        model.setup(Ctx(rate=1024, n=64, channels=count))
        yield f"bank-{count}", model

    chained = Block()
    bank = chained.child("bank", ChainedBank())
    for row in (0, 3):
        chained.connect(bank, "bands", chained.child(f"read{row}", Reader()), "x", channels=slice(row, row + 1))
    chained.setup(Ctx(rate=1024, n=64, channels=1))
    yield "chained-bank", chained

    names = Block()
    for name in ("line\nbreak\t A  B", r"line\nbreak\t A  B", "A B", "A  B"):
        names.child(name, Bank(count=1))
    names.setup(Ctx(rate=1024, n=64, channels=1))
    yield "names", names

    monitor = MiddleBand()
    monitor.setup(Ctx(rate=ADC_RATE, n=4096, channels=2))
    yield "middle-band", monitor


if __name__ == "__main__":
    directory = Path("workbench/web/tests/fixtures")
    directory.mkdir(parents=True, exist_ok=True)
    for name, model in [*extra_models().items(), *review_models()]:
        document = json.dumps(structure_document(model), allow_nan=False, indent=2)
        (directory / f"{name}.json").write_text(document + "\n", encoding="utf-8")
