"""The model document: a certified description plus facts from named providers.

describe() stays the authority for structure. Everything the user interface
needed beyond it is added here, and ``origins`` says where each kind of fact
came from so a reader can tell declared structure from tooling and convention.

``attachment`` is an opaque id minted for each root an adapter attaches. A
snapshot carries the same id, so a client can tell an answer about a replaced
root from one about the root it is showing, whatever the serials say.

``endpoints`` maps every port address to the address of its terminal, as
graphion.resolve_endpoint() reported it when the adapter attached. The
session, the recorder and replay all read signals through it, so a forwarded
port and its producer select the same signal with or without a live model.
"""

import secrets

# Version 1 added ``endpoints``, resolved by the core, in place of following connection records here.
SCHEMA = "graphion.inspection.document/1"

ORIGINS = {
    "source": "tooling: Python source lookup on the definition",
    "doc": "tooling: the definition's own docstring",
    "nbytes": "derived: resolved shape and dtype in the description",
    "rate": "library: graphion.dsp stream_ports convention",
    "display": "tooling: hint registry keyed by definition",
    "producer": "core: graphion.resolve_endpoint() within the attached root",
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


def terminal(doc, text):
    """Return the address of the signal a port address shows; an unknown address stands for itself."""
    return doc["endpoints"].get(text, text)


def mint():
    """Return a new opaque attachment id."""
    return secrets.token_hex(8)


def compose(description, endpoints, facts, capabilities, name, attachment):
    """Assemble the document served to clients."""
    for path, entry in facts.items():
        for port, port_facts in entry["ports"].items():
            port_facts["producer"] = endpoints.get(address(path, port))
    return {
        "schema": SCHEMA,
        "attachment": attachment,
        "model": name,
        "description": description,
        "endpoints": endpoints,
        "facts": facts,
        "origins": ORIGINS,
        "capabilities": sorted(capabilities),
    }
