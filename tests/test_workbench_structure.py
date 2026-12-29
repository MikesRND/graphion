"""Check Workbench documents against the configured models behind them."""

import json
from fractions import Fraction

import numpy as np
import pytest

from examples.blocks import MultiChannelDDC
from examples.ddc.ddc_tb import ADC_RATE
from examples.ddc.ddc_tb import Testbench as DdcTestbench
from graphion import Array, Block, Ctx, In, Out, Param, SetupError, resolve_sources, walk_blocks
from graphion.dsp.blocks import FirDecimate
from graphion.dsp.streams import stream_ctx
from workbench import structure_document
from workbench.__main__ import example_models, main

# Direct children, channels, frame length and rate at the root.
EXAMPLES = {
    "time-domain": (4, 1, 256, 1024),
    "ddc": (7, 2, 4096, 1_024_000),
    "ber-bpsk": (8, 1, 4096, 1_000_000),
    "ber-qpsk": (8, 1, 4096, 2_000_000),
    "ber-bpsk-viewer": (9, 1, 4096, 1_000_000),
    "ber-qpsk-viewer": (9, 1, 4096, 2_000_000),
}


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


@pytest.fixture(scope="module")
def models():
    return {**dict(example_models()), **extra_models()}


@pytest.fixture(params=[*EXAMPLES, "standalone", "crossing"])
def model(models, request):
    return models[request.param]


def state_and_outputs(model):
    data = {}
    for path, block in walk_blocks(model):
        for name, field in block.schema.items():
            if field.kind in ("State", "Out"):
                value = getattr(block, name)
                # Compare even unproduced buffers and NaN-filled histories bit for bit.
                data[path, name] = value.tobytes() if isinstance(value, np.ndarray) else value
    return data


def test_document_is_detached_strict_json_and_omits_current_controls(model, monkeypatch):
    before = state_and_outputs(model)
    document = structure_document(model)
    assert state_and_outputs(model) == before
    assert json.loads(json.dumps(document, allow_nan=False)) == document
    assert set(document) == {"description", "sources", "rates"}

    expected = model.describe()
    for record in expected["blocks"]:
        record["controls"] = {}
    assert document["description"] == expected

    block, name = next(
        (block, name)
        for _, block in walk_blocks(model)
        for name, field in block.schema.items()
        if field.kind == "Control"
    )
    original = getattr(block, name)
    monkeypatch.setattr(block, name, 0.25)
    assert getattr(block, name) != original
    assert structure_document(model) == document


def test_all_sources_agree_with_the_model(model):
    sources = structure_document(model)["sources"]
    assert sources["origin"] == "graphion.resolve_sources"
    blocks = dict(walk_blocks(model))
    ports = sources["ports"]
    assert set(ports) <= blocks.keys()
    for path, block in blocks.items():
        names = {name for name, field in block.schema.items() if field.kind in ("In", "Out")}
        assert set(ports.get(path, {})) == names
        for name in names:
            expected = resolve_sources(model, block, name)
            for actual, source in zip(ports[path][name], expected, strict=True):
                assert blocks[actual["path"]] is source.block
                assert actual["port"] == source.port
                for key in ("channels", "source_channels"):
                    rows = actual[key]
                    assert (None if rows is None else tuple(rows)) == getattr(source, key)


def test_ddc_source_coordinates(models):
    ports = structure_document(models["ddc"])["sources"]["ports"]
    bands = ports["root/dut"]["bands"]
    assert [s["channels"] for s in bands] == [[0, 2], [2, 4], [4, 6]]
    assert ports["root/scope1"]["x"] == [
        {"path": "root/dut/ddc1/fir", "port": "y", "channels": None, "source_channels": None}
    ]
    standalone = structure_document(models["standalone"])["sources"]["ports"]
    assert standalone["root/ddc1/tune"]["x"] == [
        {"path": "root", "port": "x", "channels": None, "source_channels": None}
    ]
    crossing = structure_document(models["crossing"])["sources"]["ports"]
    assert crossing["root/reader"]["x"] == [
        {"path": "root/dut/ddc0/fir", "port": "y", "channels": [0, 1], "source_channels": [1, 2]},
        {"path": "root/dut/ddc1/fir", "port": "y", "channels": [1, 2], "source_channels": [0, 1]},
    ]


def test_only_stream_ports_have_rates(model):
    document = structure_document(model)
    assert document["rates"]["origin"] == "graphion.dsp.streams.stream_ctx"
    rates = document["rates"]["ports"]
    contexts = {record["path"]: record["context"] for record in document["description"]["blocks"]}
    assert set(rates) <= contexts.keys()
    for path, block in walk_blocks(model):
        names = getattr(block, "stream_ports", ())
        assert set(rates.get(path, {})) == set(names)
        if names:
            assert rates[path][names[0]] == {key: contexts[path][key] for key in ("rate", "rate_exact")}
        for name in names:
            expected = stream_ctx(block, name).rate
            actual = rates[path][name]
            assert actual["rate"] == float(expected)
            exact = actual["rate_exact"]
            if isinstance(expected, (int, Fraction)):
                assert exact is not None
                assert Fraction(exact["numerator"], exact["denominator"]) == expected
            else:
                assert exact is None


@pytest.mark.parametrize(
    "rate, exact",
    [(1001, (1001, 4)), (Fraction(1001, 3), (1001, 12)), (1000.0, None)],
)
def test_rate_exact_follows_context_arithmetic(rate, exact):
    block = FirDecimate(taps=np.ones(3), factor=4)
    block.setup(Ctx(rate=rate, n=16, channels=1))
    output = structure_document(block)["rates"]["ports"]["root"]["y"]
    assert output["rate"] == float(rate / 4)
    assert output["rate_exact"] == (None if exact is None else {"numerator": exact[0], "denominator": exact[1]})


def test_invalid_stream_reference_reports_block_path_and_port():
    class ShortFrame(Block):
        y: Array = Out(1, 8)
        stream_ports = ("y",)

    root = Block()
    branch = root.child("branch", Block())
    branch.child("short", ShortFrame())
    root.setup(Ctx(rate=1, n=16, channels=1))
    with pytest.raises(SetupError, match=r"root/branch/short\.y: reference stream shape must match") as error:
        structure_document(root)
    assert isinstance(error.value.__cause__, SetupError)


def test_build_alone_does_not_permit_export():
    model = DdcTestbench()
    model.build()
    with pytest.raises(SetupError, match="successful setup"):
        structure_document(model)


def test_unbound_input_named_stream_ports_is_never_read():
    class Measurements(Block):
        stream_ports: Array = In(1)

    model = Measurements()
    model.setup(Ctx(rate=1, n=1, channels=1))
    document = structure_document(model)
    assert document["rates"]["ports"] == {}
    assert "stream_ports" in document["sources"]["ports"]["root"]


def test_root_with_empty_storage_preserves_escaped_paths_and_unresolved_facts():
    class Measurements(Block):
        labels: list[str] = Param(default=[])
        x: Array = In(1)

    root = Block()
    root.child("a/b~c", Measurements())
    root.setup(Ctx(rate=1, n=1, channels=1))
    document = structure_document(root)
    assert document["description"]["blocks"][0]["storage"] == {}
    assert document["sources"]["ports"]["root/a~1b~0c"]["x"][0]["path"] == "root/a~1b~0c"
    (fact,) = document["description"]["unresolved"]
    assert fact["declaration"] == "labels"
    assert [fact] == root.describe()["unresolved"]


def test_export_writes_only_the_six_examples_without_running(tmp_path, models, monkeypatch):
    def unexpected_run(*args, **kwargs):
        pytest.fail("export ran a block")

    for entry in ("run", "run_output", "run_update"):
        monkeypatch.setattr(Block, entry, unexpected_run)
    directory = tmp_path / "documents"
    assert main(["--export", str(directory)]) == 0
    assert {file.name for file in directory.iterdir()} == {f"{name}.json" for name in EXAMPLES}
    for name, configuration in EXAMPLES.items():
        root = models[name]
        assert (len(root.children), root.ctx.channels, root.ctx.n, root.ctx.rate) == configuration
        assert json.loads((directory / f"{name}.json").read_bytes()) == structure_document(root)
