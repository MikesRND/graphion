"""Additional test models shared by the Python and browser-independent tracing checks."""

import json
from pathlib import Path

import numpy as np

from examples.blocks import MultiChannelDDC
from examples.ddc.ddc_tb import ADC_RATE
from examples.ddc.ddc_tb import Testbench as DdcTestbench
from graphion import Array, Block, Ctx, In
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


if __name__ == "__main__":
    directory = Path("workbench/web/tests/fixtures")
    directory.mkdir(parents=True, exist_ok=True)
    for name, model in extra_models().items():
        document = json.dumps(structure_document(model), allow_nan=False, indent=2)
        (directory / f"{name}.json").write_text(document + "\n", encoding="utf-8")
