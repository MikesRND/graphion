"""Open a configured Graphion example in the Workbench, or export every example's structure."""

import argparse
import json
from collections.abc import Iterator
from pathlib import Path

from examples.ber.live import make_models
from examples.ddc.ddc_tb import ADC_RATE, Testbench
from examples.time_domain import FRAME_LENGTH, RATE, TimeDomain
from graphion import Block, Ctx
from workbench import show, structure_document

EXAMPLES = ("time-domain", "ddc", "ber-bpsk", "ber-qpsk", "ber-bpsk-viewer", "ber-qpsk-viewer")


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
    """Serve one example to the browser, or write one strict JSON document per example."""
    parser = argparse.ArgumentParser(prog="python -m workbench", description=__doc__)
    parser.add_argument("example", nargs="?", choices=EXAMPLES, help="show this example in the browser")
    parser.add_argument("--export", type=Path, metavar="DIR", help="write every example's document to DIR instead")
    parser.add_argument("--port", type=int, metavar="PORT", help="serve on PORT instead of a free port")
    parser.add_argument("--no-browser", action="store_true", help="serve without opening a browser tab")
    args = parser.parse_args(argv)
    if (args.example is None) == (args.export is None):
        parser.error("give one example to show, or --export DIR")
    if args.export is not None and (args.port is not None or args.no_browser):
        parser.error("--port and --no-browser apply only when showing an example")
    if args.port is not None and not 0 <= args.port <= 65535:
        parser.error("PORT must be between 0 and 65535")

    try:
        if args.example is not None:
            # The generator stops at the chosen example, so later ones are never built.
            model = next(model for name, model in example_models() if name == args.example)
            show(model, port=args.port or 0, open_browser=not args.no_browser)
            return 0
        args.export.mkdir(parents=True, exist_ok=True)
        for name, model in example_models():
            document = json.dumps(structure_document(model), allow_nan=False, indent=2)
            (args.export / f"{name}.json").write_text(document + "\n", encoding="utf-8")
    except OSError as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
