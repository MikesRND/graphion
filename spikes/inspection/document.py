"""The model document: a certified description plus facts from named providers.

describe() stays the authority for structure. Everything the user interface
needed beyond it is added here, and ``origins`` says where each kind of fact
came from so a reader can tell declared structure from tooling and convention.

``attachment`` is an opaque id minted for each root an adapter attaches. A
snapshot carries the same id, so a client can tell an answer about a replaced
root from one about the root it is showing, whatever the serials say.

``sources`` maps every port address to the signals it shows, as
graphion.resolve_sources() reported them when the adapter attached: how many
axes the port has and, in row order, each terminal its rows come from. A
terminal is a direct producer's output or an external input. A forwarded
port has one source, the whole of its producer; an input wired to a channel
range has one source and names the producer's rows; an assembled output has
one source per contribution. The session, the recorder and replay all read
signals through it, so every alias of a signal selects the same samples with
or without a live model.
"""

import secrets

# Version 1 added ``endpoints``, one terminal per port, resolved by the core. Version 2 replaced it with
# ``sources``: a port may show a range of its producer's rows, or rows of several producers.
SCHEMA = "graphion.inspection.document/2"

ORIGINS = {
    "source": "tooling: Python source lookup on the definition",
    "doc": "tooling: the definition's own docstring",
    "nbytes": "derived: resolved shape and dtype in the description",
    "rate": "library: graphion.dsp stream_ports convention",
    "display": "tooling: hint registry keyed by definition",
    "sources": "core: graphion.resolve_sources() within the attached root",
}

# Which port a display block shows by default, keyed by definition identity.
# The core has no annotation registry, so the tooling layer keeps this one.
DISPLAY_HINTS = {
    ("graphion.dsp.blocks.constellation_viewer", "ConstellationViewer"): {"port": "points", "view": "constellation"},
    ("examples.blocks.spectrum", "Spectrum"): {"port": "psd", "view": "array"},
}


def address(path, name):
    """Spell the address of a named member of a block."""
    return f"{path}::{name}"


def split_address(text):
    """Return (path, name) for an address."""
    path, _, name = text.rpartition("::")
    return path, name


def signal(doc, text, channel=0):
    """Resolve one channel of a port address to the signal it shows: ``(key, None)`` or ``(None, reason)``.

    A key is ``(terminal address, row)``. For a port with a channel axis
    (two axes or more) the row is an index on the terminal's leading axis.
    A port without one is shown whole, so its row is ``None``, or the
    ``(start, stop)`` range of the terminal's elements it was wired to.
    An address the document does not know stands for itself.
    """
    entry = doc["sources"].get(text)
    if entry is None:
        return (text, channel), None
    if channel < 0:
        return None, f"no channel {channel}"
    records = entry["from"]
    if entry["axes"] < 2:
        if channel != 0:
            return None, f"no channel {channel}; the port has no channel axis"
        if len(records) != 1 or records[0]["channels"] is not None:
            return None, "assembled from several sources; probe one of them"
        rows = records[0]["source_channels"]
        return (records[0]["terminal"], None if rows is None else tuple(rows)), None
    extent = 0
    for record in records:
        start, stop = record["channels"] or (0, None)
        rows = record["source_channels"]
        if stop is None and rows is not None:
            stop = start + rows[1] - rows[0]
        # A whole port fed by a whole terminal states no extent; the terminal's own shape decides.
        if start <= channel and (stop is None or channel < stop):
            return (record["terminal"], (rows[0] if rows else 0) + channel - start), None
        extent = max(extent, stop or 0)
    return None, f"no channel {channel}; the port has {extent}"


def terminals(doc):
    """Return the address of every signal the document's ports show, each once, sorted."""
    return sorted({record["terminal"] for entry in doc["sources"].values() for record in entry["from"]})


def mint():
    """Return a new opaque attachment id."""
    return secrets.token_hex(8)


def compose(description, sources, facts, capabilities, name, attachment):
    """Assemble the document served to clients."""
    return {
        "schema": SCHEMA,
        "attachment": attachment,
        "model": name,
        "description": description,
        "sources": sources,
        "facts": facts,
        "origins": ORIGINS,
        "capabilities": sorted(capabilities),
    }
