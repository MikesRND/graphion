# Workbench structure export

The Workbench exports the structure of a configured Graphion model without
running a frame. It lives in this checkout and uses the repository's Python
development environment.

## Export the examples

Run from the repository root with [uv](../README.md#development).

```sh
uv run --locked python -m workbench --export dist/workbench
```

The command creates the directory and writes or replaces six JSON files.

| Files | Configured model |
| --- | --- |
| `time-domain.json` | [Time domain](../examples/time_domain.py), one channel, 256 samples at 1,024 Hz |
| `ddc.json` | [DDC testbench](../examples/ddc/README.md), two input channels, 4,096 samples at 1.024 MHz |
| `ber-bpsk.json`, `ber-qpsk.json` | [BER testbenches](../examples/ber/README.md) with the constellation viewer disabled |
| `ber-bpsk-viewer.json`, `ber-qpsk-viewer.json` | The same testbenches with the [constellation viewer](../examples/ber/README.md#live-constellations) enabled |

Both BER pairs use the live example's default 10 dB Es/N0 and 4,096-bit frames.

## Inspect a model in Python

Call `structure_document` after setup. For example, the following prints the
terminal producer of the middle DDC spectrum's input.

```python
from examples.ddc.ddc_tb import ADC_RATE, Testbench
from graphion import Ctx
from workbench import structure_document

model = Testbench()
model.setup(Ctx(rate=ADC_RATE, n=4096, channels=2))
document = structure_document(model)
(source,) = document["sources"]["ports"]["root/scope1"]["x"]
print(source["path"], source["port"])  # root/dut/ddc1/fir y
```

See the [structure document contract](CONTRACTS.md#structure-document) for
channel coordinates, rates and the distinction between declarations and
current values.

## Check the exporter

```sh
uv run --locked just test tests/test_workbench_structure.py
uv run --locked just check
```
