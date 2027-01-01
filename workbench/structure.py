"""Build a Workbench structure document from public Graphion queries."""

from fractions import Fraction
from inspect import getattr_static

from graphion import Block, PortSource, SetupError, resolve_sources, walk_blocks
from graphion.dsp.streams import stream_ctx


def _source_record(source: PortSource, paths: dict[int, str]):
    return {
        "path": paths[id(source.block)],
        "port": source.port,
        "channels": None if source.channels is None else list(source.channels),
        "source_channels": None if source.source_channels is None else list(source.source_channels),
    }


def _rate_record(block: Block, path: str, name: str):
    try:
        rate = stream_ctx(block, name).rate
    except SetupError as error:
        raise SetupError(f"{path}.{name}: {error}") from error

    exact = None
    if isinstance(rate, (int, Fraction)):
        exact = {"numerator": rate.numerator, "denominator": rate.denominator}
    return {"rate": float(rate), "rate_exact": exact}


def structure_document(root: Block):
    """Describe a configured subtree, its terminal sources and its stream rates.

    Return detached JSON data without running the model or reading its buffers.
    Raise SetupError for incomplete setup or an invalid declared stream.
    """
    description = root.describe()
    if description["schema_version"] != 3:
        raise ValueError("Workbench requires Graphion description schema 3")
    # Build alone closes topology. A configured root with no storage of its own reports {}.
    if description["blocks"][0]["storage"] is None:
        raise SetupError("Workbench requires successful setup() before export")

    blocks = dict(walk_blocks(root))
    paths = {id(block): path for path, block in blocks.items()}
    sources = {}
    rates = {}
    for record in description["blocks"]:
        record["controls"] = {}
        path = record["path"]
        block = blocks[path]
        for name, field in block.schema.items():
            if field.kind in ("In", "Out"):
                sources.setdefault(path, {})[name] = [
                    _source_record(source, paths) for source in resolve_sources(root, block, name)
                ]

        # The stream convention is a plain tuple. A same-named descriptor could read model data.
        ports = getattr_static(block, "stream_ports", ())
        if isinstance(ports, tuple) and ports:
            rates[path] = {name: _rate_record(block, path, name) for name in ports}

    return {
        "workbench_version": 1,
        "description": description,
        "sources": {"origin": "graphion.resolve_sources", "ports": sources},
        "rates": {"origin": "graphion.dsp.streams.stream_ctx", "ports": rates},
    }
