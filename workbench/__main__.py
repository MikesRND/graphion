"""Export the configured Graphion examples as Workbench structure documents."""

import argparse
import json
from collections.abc import Iterator
from pathlib import Path

from examples.ber.live import make_models
from examples.ddc.ddc_tb import ADC_RATE, Testbench
from examples.time_domain import FRAME_LENGTH, RATE, TimeDomain
from graphion import Block, Ctx
from workbench import structure_document


def example_models() -> Iterator[tuple[str, Block]]:
    """Yield named examples after setup and before their first frame."""
    time_domain = TimeDomain()
    time_domain.setup(Ctx(rate=RATE, n=FRAME_LENGTH, channels=1))
    yield "time-domain", time_domain

    ddc = Testbench()
    ddc.setup(Ctx(rate=ADC_RATE, n=4096, channels=2))
    yield "ddc", ddc

    for modulation, model in make_models(depth=0).items():
        yield f"ber-{modulation.lower()}", model
    for modulation, model in make_models().items():
        yield f"ber-{modulation.lower()}-viewer", model


def main(argv=None) -> int:
    """Write one strict JSON document per example configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, metavar="DIR", required=True, help="write example documents to DIR")
    directory = parser.parse_args(argv).export
    try:
        directory.mkdir(parents=True, exist_ok=True)
        for name, model in example_models():
            document = json.dumps(structure_document(model), allow_nan=False, indent=2)
            (directory / f"{name}.json").write_text(document + "\n", encoding="utf-8")
    except OSError as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
