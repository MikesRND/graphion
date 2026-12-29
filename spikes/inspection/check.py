"""Checks for the inspection layer, run without a browser.

    python -m spikes.inspection.check

Each check prints PASS or FAIL; the process exits nonzero on any failure.
"""

import contextlib
import enum
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from spikes.inspection import adapter as live
from spikes.inspection import document, fixtures, snapshots, views, wire
from spikes.inspection.adapter import NumpyFrameAdapter, Unsupported, build_model
from spikes.inspection.recording import ReplayAdapter
from spikes.inspection.session import Session

RESULTS = []


def report(name, ok, detail=""):
    """Print one result line and remember it."""
    RESULTS.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}{f'  ({detail})' if detail else ''}")


def probes_for(session, limit=None):
    """One probe per display hint plus one more stream port, so several signals are exercised."""
    doc = session.adapter.document()
    out = []
    for path, facts in doc["facts"].items():
        if facts["display"]:
            out.append({"id": f"hint:{path}", "path": path, "port": facts["display"]["port"]})
    first = next(path for path, facts in doc["facts"].items() if any(f.get("rate") for f in facts["ports"].values()))
    port = next(name for name, f in doc["facts"][first]["ports"].items() if f.get("rate"))
    out.append({"id": "stream", "path": first, "port": port})
    return out[:limit]


def comparable(observation):
    """Keep what a replay must reproduce: bytes, missing reasons, stamps, live values and calls."""
    frames = {}
    for probe, meta in observation["frames"].items():
        data = observation.array(probe)
        frames[probe] = (meta, None if data is None else (data.dtype.str, data.tobytes()))
    spans = [(s["path"], s["entry"], s["depth"]) for s in observation["trace"]]
    return frames, observation["live"], spans


def stamps(observation):
    """Return the stamp of every frame that has samples; None is an unknown stamp."""
    return [meta["stamp"] for meta in observation["frames"].values() if "missing" not in meta]


def frame(observation, probe):
    """Return (missing reason, stamp, samples as a list) for one probe."""
    meta = observation["frames"][probe]
    data = observation.array(probe)
    return meta.get("missing"), meta.get("stamp"), None if data is None else data.tolist()


def cursor(observation):
    """Return the request fields that say which snapshot a client already has."""
    return {"attachment": observation["attachment"], "since": observation["serial"]}


class Client:
    """A session as seen by a client that has read the current document.

    Every change it asks for names that document's attachment, as the page
    does. The session refuses a change naming another attachment, or none;
    ``check_stale_changes`` calls the session directly to show that.
    """

    CHANGES = ("advance", "run", "reset", "seek", "trace", "control", "record")

    def __init__(self, session):
        self.session = session

    def __getattr__(self, name):
        """Forward to the session, naming the current attachment in each change."""
        target = getattr(self.session, name)
        if name not in self.CHANGES:
            return target

        def change(request=None):
            request = dict(request or {})
            request.setdefault("attachment", self.session.adapter.document()["attachment"])
            return target(request)

        return change


def attach(root, name):
    """Serve one model through a fresh adapter and session."""
    return Client(Session(NumpyFrameAdapter(root, name)))


def ticks_per_second(adapter, seconds, action):
    """Measure the model's speed while ``action`` is called back to back on this thread."""
    first = adapter.position()["tick"]
    started = time.perf_counter()
    while time.perf_counter() - started < seconds:
        action()
    return (adapter.position()["tick"] - first) / (time.perf_counter() - started)


def check_position_time():
    """Positions carry the server time of their tick and no rate; each client measures its own."""
    from fractions import Fraction

    from examples.ber.ber_tb import BerTestbench, bpsk
    from graphion import Ctx
    from spikes.inspection.host import HostAdapter

    adapter = NumpyFrameAdapter(build_model("ber"), "ber")
    session = Session(adapter)
    before = session.document()["position"]
    adapter.advance("tick", 1)
    after = session.document()["position"]

    tb = BerTestbench(constellation=bpsk(), ebn0_db=1.0, seed=0)
    tb.setup(Ctx(n=64, channels=1, rate=Fraction(1_000_000)))
    host = HostAdapter("time")
    hosted = Session(host)
    host.progress(tb, "BPSK", 0, 2)
    first = hosted.document()["position"]
    tb.run()
    host.progress(tb, "BPSK", 1, 2)
    second = hosted.document()["position"]
    report(
        "positions carry the server time of their tick, and no rate shared by every request",
        all("ticks_per_s" not in p for p in (before, after, first, second))
        and after["tick"] == before["tick"] + 1
        and before["time"] < after["time"] <= time.monotonic()
        and first["time"] < second["time"] <= time.monotonic(),
    )


def check_model(name):
    """Exercise tracing, call stepping, staleness, recording and replay on one model."""
    session = Client(Session(NumpyFrameAdapter(build_model(name), name)))
    adapter = session.adapter
    probes = probes_for(session)
    inspect_path = probes[0]["path"]
    request = {"probes": probes, "inspect": inspect_path}

    first = session.observe(request)
    report(
        f"{name}: outputs are unrun before the first tick, and no samples are sent",
        all(meta.get("missing") == "unrun" for meta in first["frames"].values()) and not first.arrays,
    )

    untraced = session.advance({"n": 3, **request})
    report(
        f"{name}: tracing off gives no spans; outputs seen in tick 1 show with unknown stamps",
        untraced["trace"] == [] and len(stamps(untraced)) == len(probes) and set(stamps(untraced)) == {None},
        f"tick {untraced['position']['tick']}",
    )
    whole = all(
        meta["count"] == meta["total"] and not meta["truncated"] and untraced.array(probe).size == meta["count"]
        for probe, meta in untraced["frames"].items()
    )
    report(f"{name}: each frame arrives whole, with its dtype, shape and stamp", whole)

    report(
        f"{name}: asking again with the same serial returns nothing",
        session.observe({**request, **cursor(untraced)}) is None,
    )
    stepped = session.advance(request)
    newer = session.observe({**request, **cursor(untraced)})
    report(
        f"{name}: a client behind by one step is given the newer snapshot",
        newer is not None and newer["serial"] == stepped["serial"] and newer["position"]["tick"] == 4,
    )

    try:
        adapter.advance("call")
        refused = False
    except Unsupported:
        refused = True
    report(f"{name}: call stepping is refused while tracing is off", refused)

    session.trace({"on": True})
    traced = session.advance(request)
    order = [(s["path"], s["entry"]) for s in traced["trace"]]
    report(
        f"{name}: tracing on gives spans, and every stamp names the tick just run",
        len(order) > 3 and set(stamps(traced)) == {traced["position"]["tick"]},
        f"{len(order)} calls",
    )

    # Step through one whole tick a call at a time and compare with the traced order.
    stops = []
    stale_seen = fresh_seen = False
    tick_before = traced["position"]["tick"]
    for _ in range(len(order) + 2):
        stop = session.advance({"mode": "call", **request})
        if stop["position"]["state"] != "paused":
            break
        at = stop["position"]["at"]
        stops.append((at["path"], at["entry"]))
        for stamp in stamps(stop):
            stale_seen |= stamp == tick_before
            fresh_seen |= stamp == tick_before + 1
    report(f"{name}: call stepping stops before each call in traced order", stops == order[1:], f"{len(stops)} stops")
    report(f"{name}: a paused tick shows both stale and fresh outputs", stale_seen and fresh_seen)
    report(
        f"{name}: stepping past the last call completes the tick",
        stop["position"]["state"] == "idle" and stop["position"]["tick"] == tick_before + 1,
    )

    # Pause part-way, then reset: the tick must be finished before the reset.
    session.advance({"mode": "call"})
    session.advance({"mode": "call"})
    after_reset = session.reset(request)
    report(
        f"{name}: reset from a paused tick returns to tick zero",
        after_reset["position"]["tick"] == 0 and after_reset["position"]["state"] == "idle",
    )

    # Record a few ticks, then replay them through the same session code.
    with tempfile.TemporaryDirectory() as directory:
        session.record({"on": True, "path": directory})
        recorded = [comparable(session.advance(request)) for _ in range(5)]
        session.record({"on": False})
        replay = Client(Session(ReplayAdapter(directory)))
        replayed = [comparable(replay.advance(request)) for _ in range(5)]
        report(
            f"{name}: replay gives every frame back byte for byte, with its stamp",
            replayed == recorded,
            f"{len(recorded)} ticks, {len(probes)} probes",
        )
        replay.seek({"index": 2})
        report(f"{name}: seeking a recording returns that tick", comparable(replay.observe(request)) == recorded[1])
        seen = cursor(replay.observe(request))
        report(
            f"{name}: a recording answers nothing new until its cursor moves",
            replay.observe({**request, **seen}) is None
            and replay.advance(request)["serial"] > seen["since"]
            and replay.observe({**request, **seen}) is not None,
        )
        ended = replay.advance({"n": 99})["position"]
        report(f"{name}: a recording ends where it was stopped", ended["state"] == "ended" and ended["index"] == 5)
        try:
            replay.control({"path": inspect_path, "name": "x", "value": 1})
            read_only = False
        except Unsupported:
            read_only = True
        report(f"{name}: a recording refuses writes", read_only)
        params = [
            (b["path"], n)
            for b in adapter.document()["description"]["blocks"]
            for n, v in b["parameters"].items()
            if v["kind"] == "summary"
        ]
        if params:
            path, param = params[0]
            replayed, live = replay.value(path, param), session.value(path, param)
            # Each answer names the attachment it was read from; a replay is an attachment of its own.
            tagged = (replayed.pop("attachment"), live.pop("attachment")) == (
                replay.adapter.document()["attachment"],
                session.adapter.document()["attachment"],
            )
            report(
                f"{name}: configuration arrays replay too, each tagged with its attachment",
                tagged and replayed == live,
                f"{path}.{param}",
            )

    # Free running: the model keeps going while readers ask as fast as they can.
    session.trace({"on": False})
    session.run({"on": True})
    time.sleep(0.3)
    unpolled = ticks_per_second(adapter, 0.4, lambda: time.sleep(0.01))
    blind = ticks_per_second(adapter, 0.4, lambda: session.observe(request))
    seen = [{}]

    def follow():
        observation = session.observe({**request, **seen[0]})
        if observation is not None:
            seen[0] = cursor(observation)

    following = ticks_per_second(adapter, 0.4, follow)
    session.run({"on": False})
    stopped = session.observe(request)["position"]
    report(
        f"{name}: a client asking in a tight loop does not starve the model",
        min(blind, following) > 0.5 * unpolled and stopped["state"] == "idle",
        f"{100 * blind / unpolled:.0f}% of unpolled speed without since, {100 * following / unpolled:.0f}% with",
    )
    check_publishing(name, session, probes)
    adapter.close()


def check_publishing(name, session, probes):
    """Check what a running model is asked to copy, and when."""
    adapter = session.adapter
    one = {"probes": probes[:1]}
    key = session._key(probes[0])[0]

    # Nobody watching: a running model copies nothing at all.
    session.observe(one)
    time.sleep(live.LEASE_SECONDS + 0.2)
    session.run({"on": True, "probes": []})
    # The request that started the run is itself an ask, and is owed one snapshot; let that pass.
    time.sleep(0.2)
    before = (adapter.copies, adapter._serial)
    time.sleep(0.5)
    idle_cost = (adapter.copies - before[0], adapter._serial - before[1])
    report(f"{name}: a running model nobody asks makes no snapshots and no copies", idle_cost == (0, 0), str(idle_cost))

    # Two clients on one port, polling as fast as they can: the rate cap bounds the copies.
    serials = set()
    unknown = set()
    before, started = adapter.copies, time.perf_counter()
    while time.perf_counter() - started < 1.0:
        for _client in range(2):
            observation = session.observe(one)
            serials.add(observation["serial"])
            unknown.update(stamps(observation))
    copied = adapter.copies - before
    cap = live.PUBLISH_HZ + 3
    report(
        f"{name}: two clients on one port cost one copy per published snapshot, at most the rate cap",
        10 <= len(serials) <= cap and copied <= cap,
        f"{len(serials)} snapshots and {copied} copies in one second",
    )
    report(f"{name}: an untraced running frame has an unknown stamp", unknown == {None}, str(unknown))

    # With tracing on, every running frame's stamp names the tick its snapshot was made at.
    session.trace({"on": True})
    tagged = set()
    started = time.perf_counter()
    while time.perf_counter() - started < 0.5:
        observation = session.observe(one)
        tagged.update((stamp, observation["position"]["tick"]) for stamp in stamps(observation))
    session.trace({"on": False})
    # Snapshots made before the first traced tick finished legitimately carry no stamp.
    bad = sorted((stamp, tick) for stamp, tick in tagged if stamp is not None and stamp != tick)
    report(
        f"{name}: a traced running frame's stamp names the tick its snapshot was made at",
        any(stamp is not None for stamp, _ in tagged) and not bad,
        f"{len(tagged)} snapshots, mismatched {bad[:3]}",
    )

    # A second port, watched by another client, joins the same snapshots.
    if len(probes) > 1:
        both = {"probes": probes[:2]}
        other = session._key(probes[1])[0]
        deadline = time.perf_counter() + 1.0
        joined = False
        while time.perf_counter() < deadline and not joined:
            joined = len(session.observe(both)["frames"]) == 2
            time.sleep(0.01)
        report(f"{name}: a port asked for mid-run appears in a later snapshot", joined)
        # Stop asking for the first; keep asking for the second.
        deadline = time.perf_counter() + live.LEASE_SECONDS + 1.0
        while time.perf_counter() < deadline:
            session.observe({"probes": probes[1:2]})
            time.sleep(0.02)
        watched = set(adapter._latest.frames)
        report(
            f"{name}: a port nobody asks for any more drops out after its lease",
            key not in watched and other in watched,
            f"{len(watched)} still watched",
        )
    session.run({"on": False})


def check_unbound():
    """Attach a model whose external input nobody binds; it must be described, probed and reported as faulted."""
    try:
        session = Client(Session(NumpyFrameAdapter(build_model("unbound"), "unbound")))
    except Exception as error:
        report("unbound: a model with an unbound input can be attached", False, f"{type(error).__name__}: {error}")
        return
    adapter = session.adapter
    facts = adapter.document()["facts"]["root"]["ports"]["x"]
    report(
        "unbound: an unbound input still has its size, from the description",
        facts["nbytes"] == 4096 * 8,
        f"{facts['nbytes']} bytes",
    )
    probes = [{"id": "in", "path": "root", "port": "x"}, {"id": "inner", "path": "root/tune", "port": "x"}]
    request = {"probes": probes, "inspect": "root/tune"}
    seen = session.observe(request)
    report(
        "unbound: probing the unbound input says it is unbound, here and where it is forwarded",
        all(seen["frames"][p["id"]].get("missing") == "unbound" for p in probes) and not seen.arrays,
        seen["frames"]["in"].get("missing", ""),
    )
    after = session.advance(request)
    position = after["position"]
    report(
        "unbound: running it is reported as a fault, not raised",
        position["state"] == "faulted" and "unset inputs" in (position["error"] or ""),
        position["error"] or "",
    )
    body = wire.encode(session.observe(request))
    report(
        "unbound: a faulted model still answers observations", wire.decode(body)[0]["position"]["state"] == "faulted"
    )
    cleared = session.reset(request)["position"]
    report("unbound: reset clears the fault", cleared["state"] == "idle" and cleared["error"] is None)
    adapter.close()


def check_bound():
    """Check that a bound external input shows host samples before any call, unstamped, here and forwarded."""
    root, samples = fixtures.bound_ddc()
    session = attach(root, "bound")
    probes = [{"id": "in", "path": "root", "port": "x"}, {"id": "alias", "path": "root/tune", "port": "x"}]
    seen = session.observe({"probes": probes})
    for probe in probes:
        missing, stamp, data = frame(seen, probe["id"])
        report(
            f"bound: {probe['path']}.x shows the host samples at tick zero, stamp unknown",
            missing is None and stamp is None and data == samples[0].tolist() and seen["position"]["tick"] == 0,
            f"missing {missing}, stamp {stamp}",
        )
    session.adapter.close()


def check_skipped():
    """Check that a child skipped in the first iteration is unrun, and unverified after an unobserved one."""
    session = attach(fixtures.build(fixtures.Pick), "pick")
    probes = [{"id": "a", "path": "root/a", "port": "y"}, {"id": "b", "path": "root/b", "port": "y"}]
    request = {"probes": probes}
    for ran, skipped, label in (("a", "b", "first attachment"), ("b", "a", "reset with roles swapped")):
        first = session.advance(request)
        report(
            f"skipped: after the {label}, the child that ran shows tick 1 and the skipped one is unrun",
            frame(first, ran) == (None, 1, [[1.0, 1.0]][0]) and frame(first, skipped)[0] == "unrun",
            f"{frame(first, ran)} / {frame(first, skipped)}",
        )
        later = session.advance(request)
        report(
            f"skipped: after an unobserved tick ({label}), the one that ran has an unknown stamp "
            "and the skipped one is unverified",
            frame(later, ran)[:2] == (None, None) and frame(later, skipped)[0] == "production unverified",
            f"{frame(later, ran)} / {frame(later, skipped)}",
        )
        session.control({"path": "root", "name": "pick", "value": 1})
        session.reset(request)
    session.adapter.close()


def check_stopped():
    """Check that a first probe on a stopped untraced model shows a tick-1 producer's current samples."""
    session = attach(fixtures.build(fixtures.Pick), "pick")
    adapter = session.adapter
    session.advance({"n": 5})
    before = adapter.copies
    seen = session.observe({"probes": [{"id": "a", "path": "root/a", "port": "y"}]})
    report(
        "stopped: the first probe at tick 5 returns the current samples with an unknown stamp",
        frame(seen, "a") == (None, None, [5.0, 5.0]) and seen["position"]["tick"] == 5,
        str(frame(seen, "a")),
    )
    report(
        "stopped: probing copied once and did not move the model",
        adapter.copies == before + 1 and adapter.position()["tick"] == 5,
    )
    adapter.close()


def check_caught():
    """Check that a parent catching a child's pre-hook rejection gets the credit and the child none."""
    for trace in (False, True):
        session = attach(fixtures.build(fixtures.Catch), "catch")
        adapter = session.adapter
        session.trace({"on": trace})
        seen = session.advance({"probes": [{"id": "y", "path": "root/atomic", "port": "y"}]})
        observer = adapter._observer
        label = "traced" if trace else "untraced first tick"
        # A raise is indistinguishable from outside whether it came before the hook or after a partial
        # write, so a never-completed producer that raised is unverified rather than unrun.
        report(
            f"caught ({label}): the rejected child is unverified, the parent is credited and the stack ends empty",
            frame(seen, "y")[0] == "production unverified"
            and "root/atomic" not in observer.verified
            and observer.stamps.get("root") == 1
            and not observer._stack
            and seen["position"]["state"] == "idle",
            f"{frame(seen, 'y')}, stamps {observer.stamps}",
        )
        if trace:
            raised = [(s["path"], s.get("raised")) for s in seen["trace"]]
            report(
                "caught: the rejected call is marked raised in the trace", ("root/atomic", True) in raised, str(raised)
            )
        adapter.close()


def check_schedule():
    """With tracing on, a split block's update keeps its output's stamp; skips and repeats are traced."""
    session = attach(fixtures.build(fixtures.Schedule), "schedule")
    probes = [
        {"id": "delay", "path": "root/delay", "port": "y"},
        {"id": "rare", "path": "root/rare", "port": "y"},
        {"id": "src", "path": "root/src", "port": "y"},
    ]
    request = {"probes": probes}
    session.trace({"on": True})
    one = session.advance(request)
    two = session.advance(request)
    three = session.advance(request)
    report(
        "schedule: the delay output from tick 1 still carries tick 1 after its update in tick 2",
        frame(one, "delay")[1] == 1 and frame(two, "delay")[1] == 1 and frame(three, "delay")[1] == 3,
        f"{frame(one, 'delay')[1]}, {frame(two, 'delay')[1]}, {frame(three, 'delay')[1]}",
    )
    report(
        "schedule: a child skipped in tick 1 is unrun, then keeps its tick-2 stamp while skipped in tick 3",
        frame(one, "rare")[0] == "unrun" and frame(two, "rare")[1] == 2 and frame(three, "rare")[1] == 2,
    )
    calls = [(s["path"], s["entry"]) for s in three["trace"]]
    report(
        "schedule: two calls to one child within a tick both appear in the trace",
        calls.count(("root/src", "run")) == 2 and frame(three, "src")[2] == [4.0, 4.0],
        str(calls),
    )
    session.trace({"on": False})
    four = session.advance(request)
    report(
        "schedule: after a trace-off tick every shown output has an unknown stamp",
        [frame(four, p)[:2] for p in ("delay", "rare", "src")] == [(None, None)] * 3,
    )
    session.reset(request)
    again = session.advance(request)
    report(
        "schedule: the first tick after reset is observed with tracing off; the skipped child is unrun",
        frame(again, "delay")[1] == 1
        and frame(again, "src")[1] == 1
        and frame(again, "rare")[0] == "unrun"
        and again["trace"] == []
        and not again["position"]["trace"],
    )
    session.adapter.close()


def check_poison():
    """Check that a fault after a partial write leaves unknown freshness live, and a held snapshot intact."""
    session = attach(fixtures.build(fixtures.Poison), "poison")
    adapter = session.adapter
    probe = {"id": "y", "path": "root/ones", "port": "y"}
    session.trace({"on": True})
    published = session.advance({"probes": [probe]})
    held = adapter._latest
    session.control({"path": "root/ones", "name": "poison", "value": True})
    faulted = session.advance({"probes": [probe]})
    report(
        "poison: the published frame was [1, 1] at tick 1",
        frame(published, "y") == (None, 1, [1.0, 1.0]),
        str(frame(published, "y")),
    )
    report(
        "poison: after the fault the live [9, 1] has unknown freshness",
        faulted["position"]["state"] == "faulted" and frame(faulted, "y") == (None, None, [9.0, 1.0]),
        str(frame(faulted, "y")),
    )
    old = held.frames[session._key(probe)[0]]
    report(
        "poison: a client holding the old snapshot still sees [1, 1] with tick 1",
        old.data.tolist() == [1.0, 1.0] and old.stamp == 1,
    )
    adapter.close()


def check_evidence_replay():
    """Live, replay and seek agree on bytes, missing reasons and stamps, including skipped producers."""
    for cls, actions in (
        (fixtures.Pick, ["tick", "tick", "trace", "tick", "tick"]),
        (fixtures.Schedule, ["trace", "tick", "tick", "tick", "untrace", "tick"]),
    ):
        name = cls.__name__.lower()
        session = attach(fixtures.build(cls), name)
        root = session.adapter.root
        probes = [
            {"id": child, "path": f"root/{child}", "port": "y"}
            for child in root.children
            if "y" in type(root.children[child]).schema
        ]
        request = {"probes": probes}
        recorded = []
        with tempfile.TemporaryDirectory() as directory:
            session.record({"on": True, "path": directory})
            for action in actions:
                if action == "tick":
                    recorded.append(comparable(session.advance(request)))
                else:
                    session.trace({"on": action == "trace"})
            session.record({"on": False})
            replay = Client(Session(ReplayAdapter(directory)))
            replayed = [comparable(replay.advance(request)) for _ in recorded]
            reasons = {meta.get("missing") for frames, _, _ in recorded for meta, _ in frames.values()}
            report(
                f"{name}: replay reproduces bytes, missing reasons and stamps",
                replayed == recorded,
                f"{len(recorded)} ticks, reasons {sorted(r for r in reasons if r)}",
            )
            sought = []
            for index in range(len(recorded), 0, -1):
                replay.seek({"index": index})
                sought.append(comparable(replay.observe(request)))
            report(f"{name}: seeking backwards reproduces each tick", sought[::-1] == recorded)
        session.adapter.close()


def check_retry():
    """Check that a retry after a caught rejection keeps its depth and stamp once the parent returns."""
    for trace in (False, True):
        session = attach(fixtures.build(fixtures.Retry), "retry")
        adapter = session.adapter
        session.trace({"on": trace})
        seen = session.advance({"probes": [{"id": "y", "path": "root/atomic", "port": "y"}]})
        observer = adapter._observer
        label = "traced" if trace else "untraced first tick"
        report(
            f"retry ({label}): the successful retry keeps stamp 1 after the parent returns; the stack ends empty",
            frame(seen, "y") == (None, 1, [1.0, 1.0]) and not observer._stack and not observer._open,
            str(frame(seen, "y")),
        )
        if trace:
            calls = [(s["path"], s["entry"], s["depth"], s.get("raised", False)) for s in seen["trace"]]
            report(
                "retry: the rejected call and the retry both have depth 1",
                calls[1:] == [("root/atomic", "run_output", 1, True), ("root/atomic", "run", 1, False)],
                str(calls),
            )
        adapter.close()


def check_paused_partial():
    """Check that a paused producer's half-written buffer shows with unknown freshness."""
    session = attach(fixtures.build(fixtures.Partial), "partial")
    adapter = session.adapter
    request = {"probes": [{"id": "y", "path": "root/halves", "port": "y"}]}
    session.trace({"on": True})
    published = session.advance(request)
    held = adapter._latest
    session.advance({"mode": "call", **request})
    paused = session.advance({"mode": "call", **request})
    position = paused["position"]
    report(
        "partial: paused inside tick 2 before the child, the live [2, 1] has unknown freshness",
        position["state"] == "paused"
        and position["at"]["path"] == "root/halves/inner"
        and position["attempt"] == 2
        and frame(published, "y") == (None, 1, [1.0, 1.0])
        and frame(paused, "y") == (None, None, [2.0, 1.0]),
        f"{frame(paused, 'y')} at {position['at']}",
    )
    old = held.frames[session._key(request["probes"][0])[0]]
    report("partial: the held snapshot keeps [1, 1] at tick 1", old.data.tolist() == [1.0, 1.0] and old.stamp == 1)
    done = session.advance(request)
    report(
        "partial: completing the call stamps the finished [2, 2] with tick 2",
        frame(done, "y") == (None, 2, [2.0, 2.0]) and done["position"]["attempt"] is None,
        str(frame(done, "y")),
    )
    adapter.close()


def check_first_fault():
    """Check that a producer faulting on its first call is unverified, not unrun, and sends no bytes."""
    session = attach(fixtures.build(fixtures.Siblings), "siblings")
    adapter = session.adapter
    session.control({"path": "root/b", "name": "poison", "value": True})
    probes = [{"id": name, "path": f"root/{name}", "port": "y"} for name in ("a", "b", "c", "idle")]
    seen = session.advance({"probes": probes})
    report(
        "first fault: the producer that wrote part-way and raised is unverified, with no sample bytes",
        seen["position"]["state"] == "faulted"
        and frame(seen, "b") == ("production unverified", None, None)
        and seen.array("b") is None,
        str(frame(seen, "b")),
    )
    report(
        "first fault: a sibling known to have been skipped stays unrun; completed siblings keep tick 1",
        frame(seen, "idle")[0] == "unrun" and frame(seen, "a")[1] == 1 and frame(seen, "c")[1] == 1,
        f"{frame(seen, 'idle')}, {frame(seen, 'a')[:2]}, {frame(seen, 'c')[:2]}",
    )
    adapter.close()


def check_sibling_fault():
    """Check that after a fault in tick 2, siblings are judged against the attempted tick."""
    session = attach(fixtures.build(fixtures.Siblings), "siblings")
    adapter = session.adapter
    probes = [{"id": name, "path": f"root/{name}", "port": "y"} for name in ("a", "b", "c")]
    session.trace({"on": True})
    session.advance({"probes": probes})
    session.control({"path": "root/b", "name": "poison", "value": True})
    seen = session.advance({"probes": probes})
    position = seen["position"]
    report(
        "sibling fault: one tick completed and tick 2 attempted",
        position["state"] == "faulted" and position["tick"] == 1 and position["attempt"] == 2,
        f"tick {position['tick']}, attempt {position['attempt']}",
    )
    report(
        "sibling fault: A carries tick 2, B (verified before) has no stamp, C keeps tick 1",
        frame(seen, "a")[:2] == (None, 2)
        and frame(seen, "b")[:2] == (None, None)
        and frame(seen, "c")[:2] == (None, 1),
        f"{frame(seen, 'a')[:2]}, {frame(seen, 'b')[:2]}, {frame(seen, 'c')[:2]}",
    )
    adapter.close()


def check_empty_recording():
    """Check that a recording whose every frame is missing, with no payload bytes, replays."""
    session = attach(fixtures.build(fixtures.Catch), "catch")
    request = {"probes": [{"id": "y", "path": "root/atomic", "port": "y"}]}
    with tempfile.TemporaryDirectory() as directory:
        session.record({"on": True, "path": directory})
        live = comparable(session.advance(request))
        session.record({"on": False})
        size = (Path(directory) / "frames.bin").stat().st_size
        try:
            replay = Client(Session(ReplayAdapter(directory)))
            stepped = comparable(replay.advance(request))
            replay.seek({"index": 1})
            sought = comparable(replay.observe(request))
            ok, detail = stepped == live and sought == live, str(stepped[0])
        except Exception as error:
            ok, detail = False, f"{type(error).__name__}: {error}"
    report(
        "recording: an all-missing recording with an empty payload opens, steps and seeks",
        size == 0 and ok and live[0]["y"][0] == {"missing": "production unverified"},
        detail,
    )
    session.adapter.close()


def check_scalar_recording():
    """Check that a zero-dimensional port keeps shape [] through recording, replay and seek."""
    root, value = fixtures.bound_scalar()
    session = attach(root, "scalar")
    request = {"probes": [{"id": "x", "path": "root", "port": "x"}]}
    with tempfile.TemporaryDirectory() as directory:
        session.record({"on": True, "path": directory})
        live = [comparable(session.advance(request)) for _ in range(2)]
        session.record({"on": False})
        replay = Client(Session(ReplayAdapter(directory)))
        replayed = [comparable(replay.advance(request)) for _ in live]
        replay.seek({"index": 1})
        sought = comparable(replay.observe(request))
    meta = live[0][0]["x"][0]
    report(
        "recording: a bound zero-dimensional input keeps shape [] and its samples live, replayed and sought",
        meta["shape"] == []
        and meta["stamp"] is None
        and replayed == live
        and sought == live[0]
        and live[0][0]["x"][1] == (np.dtype(np.float64).str, value.tobytes()),
        f"live {meta['shape']}, replay {replayed[0][0]['x'][0].get('shape')}",
    )
    session.adapter.close()


def check_ownership():
    """Check that closing a superseded observer cannot silence the one that replaced it, in either order."""
    from graphion.profile.numpy_frame.block import Block

    request = {"probes": [{"id": "a", "path": "root/a", "port": "y"}]}
    for b_trace in (True, False):
        first = attach(fixtures.build(fixtures.Pick), "a")
        first.trace({"on": True})
        first.advance({})
        second = attach(fixtures.build(fixtures.Pick), "b")
        second.trace({"on": b_trace})
        first.adapter.close()
        seen = second.advance(request)
        label = "traced" if b_trace else "untraced, its automatic first observation"
        report(
            f"ownership: closing the superseded observer leaves its successor working ({label})",
            frame(seen, "a") == (None, 1, [1.0, 1.0]) and bool(seen["trace"]) == b_trace,
            f"{frame(seen, 'a')}, {len(seen['trace'])} spans",
        )
        second.adapter.close()
    first = attach(fixtures.build(fixtures.Pick), "a")
    second = attach(fixtures.build(fixtures.Pick), "b")
    tool = second.adapter._observer._tool
    masks = []
    second.adapter.close()
    first.adapter.close()
    for code in (Block.run.__code__, Block.run_output.__code__, Block.run_update.__code__):
        try:
            masks.append(sys.monitoring.get_local_events(tool, code))
        except ValueError:
            # A released id has no masks to read.
            masks.append(0)
    report(
        "ownership: closing the owner first, then the superseded one, leaves no events armed and releases the id",
        masks == [0, 0, 0] and sys.monitoring.get_tool(tool) is None,
        f"id {tool}, masks {masks}",
    )
    third = attach(fixtures.build(fixtures.Pick), "c")
    seen = third.advance(request)
    report("ownership: a new observer after both closed observes its first tick", frame(seen, "a")[:2] == (None, 1))
    third.adapter.close()


def check_servers():
    """Two HTTP listeners keep separate sessions while only the newest model observes calls."""
    from contextlib import ExitStack
    from threading import Thread
    from urllib.request import urlopen

    from spikes.inspection.server import InspectionServer

    with ExitStack() as resources:

        def listen(name):
            client = attach(fixtures.build(fixtures.Pick), name)
            resources.callback(client.adapter.close)
            server = resources.enter_context(InspectionServer(0, client.session))
            thread = Thread(target=server.serve_forever)
            thread.start()
            resources.callback(thread.join)
            resources.callback(server.shutdown)

            def request(action, body=None):
                data = None if body is None else json.dumps(body).encode()
                with urlopen(f"http://127.0.0.1:{server.server_port}/api/{action}", data, timeout=5) as response:
                    if response.status == 204:
                        return None
                    if data is None:
                        return json.load(response)
                    return wire.decode(response.read())[0]

            return request

        first = listen("first")
        idle = first("observe", {})
        second = listen("second")
        lost = first("observe", cursor(idle))
        first_doc, second_doc = first("document"), second("document")
        second("trace", {"attachment": second_doc["attachment"], "on": True})
        stepped = second("advance", {"attachment": second_doc["attachment"]})
        report(
            "servers: an idle cursor sees takeover, and each socket keeps its document and execution state",
            first_doc["model"] == "first"
            and second_doc["model"] == "second"
            and first_doc["attachment"] != second_doc["attachment"]
            and lost is not None
            and lost["position"]["observation"] == "superseded"
            and first("observe", cursor(lost)) is None
            and first("document")["position"]["tick"] == 0
            and stepped["position"]["tick"] == 1
            and stepped["position"]["observation"] == "owner"
            and stepped["trace"],
        )


def check_mixed_ownership():
    """Exercise ownership on both sides of a host attachment and alongside recording replay."""
    from spikes.inspection.host import HostAdapter

    request = {"probes": [{"id": "y", "path": "root", "port": "y"}]}
    first = attach(fixtures.build(fixtures.Count), "live")
    first.trace({"on": True})
    with tempfile.TemporaryDirectory() as directory:
        first.record({"on": True, "path": directory})
        first.advance(request)
        first.record({"on": False})
        replay = Client(Session(ReplayAdapter(directory)))
        replayed = replay.advance(request)
        live = first.advance(request)
        report(
            "a live model keeps tracing and stamping beside replay",
            replayed["frames"]["y"]["stamp"] == 1
            and live["position"]["observation"] == "owner"
            and live["trace"]
            and live["frames"]["y"]["stamp"] == 2,
        )
    host = HostAdapter()
    root = fixtures.build(fixtures.Count)
    host.progress(root, "count", 0, 10)
    takeover = first.observe({**request, **cursor(live)})
    host.close()
    after = first.advance(request)
    report(
        "a host supersedes an idle live model permanently, preserving the already observed stamp",
        takeover is not None
        and takeover["position"]["observation"] == "superseded"
        and takeover["frames"]["y"]["stamp"] == 2
        and after["position"]["observation"] == "superseded"
        and not after["trace"]
        and after["frames"]["y"]["stamp"] is None,
    )
    first.adapter.close()

    host = HostAdapter()
    hosted = Session(host)
    host.progress(root, "count", 0, 10)
    idle = hosted.observe(request)
    second = attach(fixtures.build(fixtures.Count), "live")
    lost = hosted.observe({**request, **cursor(idle)})
    second.adapter.close()
    root.run()
    host.progress(root, "count", 1, 10)
    host.finish()
    report(
        "a waiting host cursor sees takeover before another callback and stays superseded after close",
        lost is not None
        and lost["position"]["tick"] == 0
        and lost["position"]["observation"] == "superseded"
        and hosted.observe(cursor(lost))["position"]["observation"] == "superseded"
        and hosted.observe(request)["frames"]["y"].get("missing") == "production unverified",
    )


def check_observed_host():
    """Check production stamps and call records across publication gaps, takeover and replacement."""
    from spikes.inspection.feature_scores import build
    from spikes.inspection.host import HostAdapter

    host = HostAdapter(observe_calls=True)
    session = Session(host)
    root = build()
    request = {
        "probes": [
            {"id": "margin", "path": "root/review", "port": "margin"},
            {"id": "scores", "path": "root/linear", "port": "scores"},
        ]
    }
    host.progress(root, "classifier", 0, None)
    session.observe(request)
    history = []
    for tick in range(1, 5):
        root.run()
        host.progress(root, "classifier", tick, None)
        seen = session.observe(request)
        history.append((seen["frames"]["margin"]["stamp"], any(s["path"] == "root/review" for s in seen["trace"])))
    report(
        "an observed host distinguishes held and recomputed margins",
        history == [(1, True), (1, False), (3, True), (3, False)],
    )

    root.run()
    root.run()
    host.progress(root, "classifier", 6, None)
    sparse = session.observe(request)
    report(
        "sparse progress keeps tick 5's margin and publishes only tick 6's calls",
        frame(sparse, "margin") == (None, 5, [7.0])
        and sparse["frames"]["scores"]["stamp"] == 6
        and [s["path"] for s in sparse["trace"]] == ["root", "root/linear", "root/rectifier"],
    )

    other = attach(fixtures.build(fixtures.Count), "successor")
    lost = session.observe({**request, **cursor(sparse)})
    other.adapter.close()
    root.features = np.array([2.0, 3.0, 4.0])
    root.run()
    host.progress(root, "classifier", 7, None)
    next_tick = session.observe(request)
    report(
        "takeover preserves the last safe copy and drops evidence before copying rewritten outputs",
        lost["position"]["observation"] == "superseded"
        and comparable(lost) == comparable(sparse)
        and frame(next_tick, "scores") == (None, None, [7.0, 1.0])
        and frame(next_tick, "margin") == (None, None, [6.0])
        and not next_tick["trace"]
        and not next_tick["position"]["trace"],
    )

    root = build()
    host.progress(root, "next classifier", 0, None)
    session.observe(request)
    root.run()
    host.progress(root, "next classifier", 1, None)
    rebound = session.observe(request)
    report(
        "a replacement root starts its own observed tick sequence",
        rebound["attachment"] != lost["attachment"] and stamps(rebound) == [1, 1] and bool(rebound["trace"]),
    )
    host.finish()


def check_observed_host_fault():
    """Check that a partial write leaves the last published samples, stamp and trace intact."""
    from spikes.inspection.host import HostAdapter

    root = fixtures.build(fixtures.Poison)
    host = HostAdapter(observe_calls=True)
    session = Session(host)
    request = {"probes": [{"id": "y", "path": "root/ones", "port": "y"}], "inspect": "root/ones"}
    host.progress(root, "poison", 0, 3)
    session.observe(request)
    for tick in (1, 2):
        root.run()
        host.progress(root, "poison", tick, 3)
    before = session.observe(request)
    root.ones.poison = True
    try:
        root.run()
    except RuntimeError as error:
        host.fail(error)
    terminal = session.observe(request)
    report(
        "a faulted observed host keeps its completed tick even after the producer changed its first sample",
        root.ones.y.ravel().tolist() == [9.0, 1.0]
        and terminal["position"]["state"] == "faulted"
        and terminal["position"]["tick"] == 2
        and frame(terminal, "y") == (None, 2, [1.0, 1.0])
        and terminal["trace"] == before["trace"]
        and terminal["live"] == before["live"],
    )
    host.close()


def check_host_recovery():
    """Exercise both schedules immediately after a caught fault and a host-performed reset."""
    from concurrent.futures import ThreadPoolExecutor

    from spikes.inspection.host import HostAdapter

    for notify, first_pick in ((True, 0), (True, 1), (False, 0)):
        root = fixtures.build(fixtures.FalliblePick)
        host = HostAdapter(observe_calls=True)
        session = Session(host)
        request = {"probes": [{"id": name, "path": f"root/{name}", "port": "y"} for name in ("a", "b")]}
        host.progress(root, "pick", 0, None)
        session.observe(request)
        for tick in (1, 2):
            root.pick = tick - 1
            root.run()
            host.progress(root, "pick", tick, None)
        before = session.observe(request)
        root.writer.poison = True
        try:
            root.run()
        except RuntimeError as error:
            report("the recovery starts with a partial write", root.writer.y.ravel().tolist() == [9.0, 1.0], str(error))
            root.writer.poison = False
            root.reset()
        else:
            raise AssertionError("the fixture must fault before the recovery")
        if notify:
            with ThreadPoolExecutor(max_workers=1) as pool:
                refused = pool.submit(host.note_reset).exception()
            host.note_reset()
            cleared = session.observe({**request, **cursor(before)})
            report(
                "only the host thread can report reset; it clears both outputs immediately",
                isinstance(refused, RuntimeError)
                and cleared["position"]["tick"] == 2
                and not cleared["trace"]
                and all(frame(cleared, name)[0] == "unrun" for name in ("a", "b")),
            )
        root.pick = first_pick
        root.run()
        host.progress(root, "pick", 3, None)
        after = session.observe(request)
        produced, skipped = ("a", "b") if first_pick == 0 else ("b", "a")
        report(
            f"the first recovered iteration stamps {produced} exactly (reset reported: {notify})",
            frame(after, produced) == (None, 3, [1.0, 1.0])
            and frame(after, skipped)[1] is None
            and (not notify or frame(after, skipped)[0] == "unrun")
            and bool(after["trace"]),
        )
        root.pick = 1 - first_pick
        root.run()
        host.progress(root, "pick", 4, None)
        after = session.observe(request)
        report(
            "the previously skipped child earns its own stamp",
            frame(after, skipped)[1] == 4 and frame(after, produced)[1] == 3,
        )
        host.close()


def check_host_unreported_reset():
    """Check that a reset the script never reports still retires every stamp earned before it."""
    from spikes.inspection.host import HostAdapter

    root = fixtures.build(fixtures.Pick)
    host = HostAdapter(observe_calls=True)
    session = Session(host)
    request = {"probes": [{"id": name, "path": f"root/{name}", "port": "y"} for name in ("a", "b")]}
    host.progress(root, "pick", 0, None)
    session.observe(request)
    for tick in (1, 2):
        root.pick = tick - 1
        root.run()
        host.progress(root, "pick", tick, None)
    before = session.observe(request)
    # No fault and no note_reset(): b neither runs again nor unwinds, so only the reset itself can retire its stamp.
    root.reset()
    root.pick = 0
    root.run()
    host.progress(root, "pick", 3, None)
    after = session.observe(request)
    report(
        "an unreported reset retires the stamp of a child that is then skipped",
        (frame(before, "a")[1], frame(before, "b")[1]) == (1, 2)
        and frame(after, "a")[:2] == (None, 3)
        and frame(after, "b")[:2] == ("unrun", None)
        and [span["path"] for span in after["trace"]] == ["root", "root/a"],
        f"b after the reset: {frame(after, 'b')[:2]}",
    )
    root.pick = 1
    root.run()
    host.progress(root, "pick", 4, None)
    # A script may reset one branch on its own; its sibling's evidence is untouched.
    root.a.reset()
    host.progress(root, "pick", 4, None)
    branch = session.observe(request)
    report(
        "a reset of one child retires that child's evidence only",
        frame(branch, "a")[:2] == ("unrun", None) and frame(branch, "b")[:2] == (None, 4),
        f"a {frame(branch, 'a')[:2]}, b {frame(branch, 'b')[:2]}",
    )
    host.close()


def check_host_reset_edges():
    """Check a script reset that fails part-way, and a live model's reset after it supersedes an observed host."""
    from graphion.profile.numpy_frame.block import Block
    from spikes.inspection.host import HostAdapter

    root = fixtures.build(fixtures.BrittlePair)
    host = HostAdapter(observe_calls=True)
    session = Session(host)
    request = {"probes": [{"id": name, "path": f"root/{name}", "port": "y"} for name in ("a", "b")]}
    host.progress(root, "pair", 0, None)
    session.observe(request)
    root.run()
    host.progress(root, "pair", 1, None)
    root.a.refuse = True
    with contextlib.suppress(RuntimeError):
        root.reset()
    host.progress(root, "pair", 1, None)
    failed = session.observe(request)
    report(
        "a reset that fails in one child leaves it unverified and its unreached sibling stamped",
        frame(failed, "a")[:2] == ("production unverified", None) and frame(failed, "b") == (None, 1, [1.0, 1.0]),
        f"a {frame(failed, 'a')[:2]}, b {frame(failed, 'b')}",
    )
    root.a.refuse = False
    root.reset()
    host.progress(root, "pair", 1, None)
    healed = session.observe(request)
    report(
        "the reset that then succeeds leaves both children unrun",
        frame(healed, "a")[:2] == ("unrun", None) and frame(healed, "b")[:2] == ("unrun", None),
        f"a {frame(healed, 'a')[:2]}, b {frame(healed, 'b')[:2]}",
    )

    # A count the observer cannot match leaves it unsure what ran, which one child's reset then settles for that child.
    host.progress(root, "pair", 10, None)
    root.run()
    host.progress(root, "pair", 11, None)
    root.a.reset()
    host.progress(root, "pair", 11, None)
    branch = session.observe(request)
    host.progress(root, "pair", 20, None)
    unseen = session.observe(request)
    report(
        "after a count mismatch, a child whose reset returned is unrun until the next unwatched interval",
        frame(branch, "a")[:2] == ("unrun", None)
        and frame(branch, "b")[:2] == (None, 11)
        and frame(unseen, "a")[:2] == ("production unverified", None),
        f"a {frame(branch, 'a')[:2]}, b {frame(branch, 'b')[:2]}, then a {frame(unseen, 'a')[:2]}",
    )

    # The host's observer watched the reset entry; a live observer has no use for it and must not be handed it.
    tool = host._observer._tool
    live = attach(fixtures.build(fixtures.Count), "live")
    mask = sys.monitoring.get_local_events(tool, Block._reset.__code__)
    error = None
    try:
        live.reset()
    except KeyError as raised:
        error = raised
    seen = live.advance({"probes": [{"id": "y", "path": "root", "port": "y"}]})
    report(
        "a live model that supersedes an observed host resets and runs",
        mask == 0 and error is None and frame(seen, "y")[:2] == (None, 1),
        f"reset entry mask {mask}, reset raised {error!r}, y {frame(seen, 'y')[:2]}",
    )
    live.adapter.close()
    host.close()


def check_host_count_alignment():
    """Degrade conservatively for split phases and align subsequent ordinary runs to host numbering."""
    from graphion.dsp.blocks.frame_delay import FrameDelay
    from spikes.inspection.host import HostAdapter

    root = fixtures.build(FrameDelay)
    root.x = np.ones((1, 2))
    host = HostAdapter(observe_calls=True)
    session = Session(host)
    request = {"probes": [{"id": "y", "path": "root", "port": "y"}]}
    host.progress(root, "delay", 0, None)
    session.observe(request)
    root.run_output()
    root.run_update()
    host.progress(root, "delay", 10, None)
    split = session.observe(request)
    root.run()
    host.progress(root, "delay", 11, None)
    aligned = session.observe(request)
    root.run()
    host.progress(root, "delay", 20, None)
    different = session.observe(request)
    root.run()
    host.progress(root, "delay", 21, None)
    report(
        "split phases and custom host counts publish unknown stamps, then recover exact evidence",
        split["position"]["tick"] == 10
        and frame(split, "y")[1] is None
        and not split["trace"]
        and frame(aligned, "y")[1] == 11
        and different["position"]["tick"] == 20
        and frame(different, "y")[1] is None
        and not different["trace"]
        and frame(session.observe(request), "y")[1] == 21,
    )
    host.close()

    for observe in (False, True):
        host = HostAdapter(observe_calls=observe)
        session = Session(host)
        host.progress(root, "delay", 0, None)
        session.observe(request)
        root.run()
        host.progress(root, "delay", 1, None)
        root.reset()
        host.note_reset(frame=0)
        reset = session.observe(request)
        root.run()
        host.progress(root, "delay", 1, None)
        first = session.observe(request)
        root.run()
        host.progress(root, "delay", 2, None)
        report(
            f"a reset can restart the host clock at zero (observe_calls={observe})",
            reset["position"]["tick"] == 0
            and frame(reset, "y")[0] == "unrun"
            and frame(first, "y")[1] == 1
            and frame(session.observe(request), "y")[1] == (2 if observe else None),
        )
        host.close()


def check_old_recording():
    """Check that a recording in the previous format is refused when its manifest loads."""
    with tempfile.TemporaryDirectory() as directory:
        (Path(directory) / "manifest.json").write_text(json.dumps({"format": "graphion.inspection.recording/0"}))
        try:
            ReplayAdapter(directory)
            refused = ""
        except ValueError as error:
            refused = str(error)
    report("recording: a version 0 recording is refused at manifest load", "recording/0" in refused, refused)


def check_host_profiler():
    """Check that a profiler already holding a monitoring id keeps it, and keeps receiving its events."""
    from spikes.inspection import observer

    monitoring = sys.monitoring
    host = monitoring.PROFILER_ID
    seen = []

    def host_target():
        return None

    def host_start(code, offset):
        if code is host_target.__code__:
            seen.append(code)

    monitoring.use_tool_id(host, "host profiler")
    monitoring.register_callback(host, monitoring.events.PY_START, host_start)
    monitoring.set_local_events(host, host_target.__code__, monitoring.events.PY_START)
    try:
        host_target()
        session = attach(fixtures.build(fixtures.Pick), "hosted")
        tool = session.adapter._observer._tool
        session.trace({"on": True})
        traced = session.advance({"probes": [{"id": "a", "path": "root/a", "port": "y"}]})
        host_target()
        session.adapter.close()
        host_target()
        report(
            "host profiler: Graphion takes another id and the host's callback fires before, during and after",
            tool != host
            and monitoring.get_tool(host) == "host profiler"
            and len(seen) == 3
            and frame(traced, "a")[:2] == (None, 1),
            f"Graphion on id {tool}, {len(seen)} host events",
        )

        # Every id taken: attaching fails before any foreign callback or mask changes.
        taken = [i for i in range(6) if monitoring.get_tool(i) is None]
        for i in taken:
            monitoring.use_tool_id(i, "filler")
        try:
            try:
                attach(fixtures.build(fixtures.Pick), "crowded")
                refused = ""
            except RuntimeError as error:
                refused = str(error)
        finally:
            for i in taken:
                monitoring.free_tool_id(i)
        host_target()
        report(
            "host profiler: with no free id, attaching fails cleanly and the host keeps its callback",
            "tool id" in refused and len(seen) == 4 and observer._owner is None and observer._tool is None,
            refused,
        )
    finally:
        monitoring.set_local_events(host, host_target.__code__, monitoring.events.NO_EVENTS)
        monitoring.register_callback(host, monitoring.events.PY_START, None)
        monitoring.free_tool_id(host)

    # A fresh process: cProfile must be able to start once Graphion has attached and closed, and a
    # profile already running must survive Graphion attaching beside it.
    script = """
import cProfile
from spikes.inspection import fixtures
from spikes.inspection.adapter import NumpyFrameAdapter
adapter = NumpyFrameAdapter(fixtures.build(fixtures.Pick), "a")
adapter.advance()
adapter.close()
profile = cProfile.Profile()
profile.enable()
running = cProfile.Profile()
adapter = NumpyFrameAdapter(fixtures.build(fixtures.Pick), "b")
profile.disable()
running.enable()
adapter.advance()
adapter.close()
running.disable()
print("ok")
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60)
    report(
        "host profiler: cProfile starts after Graphion closes, and runs while Graphion is attached",
        result.returncode == 0 and result.stdout.strip() == "ok",
        (result.stderr.strip().splitlines() or ["ok"])[-1],
    )


def check_trace_off_paused():
    """Check that switching tracing off during a call-step pause leaves no open calls behind."""
    session = attach(fixtures.build(fixtures.Partial), "partial")
    adapter = session.adapter
    session.trace({"on": True})
    session.advance({})
    session.advance({"mode": "call"})
    paused = session.advance({"mode": "call"})["position"]
    session.trace({"on": False})
    done = session.advance({"probes": [{"id": "y", "path": "root/halves", "port": "y"}]})
    observer = adapter._observer
    report(
        "trace off at a pause: after the tick completes, the trace stack and open-call map are empty",
        paused["state"] == "paused"
        and done["position"]["state"] == "idle"
        and done["position"]["tick"] == 2
        and not observer._stack
        and not observer._open,
        f"stack {len(observer._stack)}, open {observer._open}",
    )
    report(
        "trace off at a pause: the producer finished unobserved shows with an unknown stamp",
        frame(done, "y") == (None, None, [2.0, 2.0]),
        str(frame(done, "y")),
    )
    adapter.close()


def check_first_call_paused():
    """Check that a producer paused inside its first call withholds samples as unverified."""
    session = attach(fixtures.build(fixtures.Partial), "partial")
    adapter = session.adapter
    probes = [{"id": name, "path": f"root/{name}", "port": "y"} for name in ("halves", "other", "halves/inner")]
    session.trace({"on": True})
    session.advance({"mode": "call", "probes": probes})
    paused = session.advance({"mode": "call", "probes": probes})
    report(
        "first call paused: the half-written producer is unverified with no sample payload",
        paused["position"]["at"]["path"] == "root/halves/inner"
        and paused["position"]["tick"] == 0
        and frame(paused, "halves") == ("production unverified", None, None)
        and paused.array("halves") is None,
        str(frame(paused, "halves")),
    )
    report(
        "first call paused: an untouched sibling and the pending child are still unrun",
        frame(paused, "other")[0] == "unrun" and frame(paused, "halves/inner")[0] == "unrun",
        f"{frame(paused, 'other')[0]}, {frame(paused, 'halves/inner')[0]}",
    )
    done = session.advance({"probes": probes})
    report(
        "first call paused: completing the tick stamps the producer with tick 1",
        frame(done, "halves") == (None, 1, [1.0, 1.0]),
        str(frame(done, "halves")),
    )
    adapter.close()


def check_sources():
    """Check that the document's sources come from the core and agree with every connection record."""
    from graphion import resolve_sources

    def span(rows):
        return None if rows is None else [rows[0], rows[1]]

    for name in ("ber", "ddc", "unbound"):
        adapter = NumpyFrameAdapter(build_model(name), name)
        doc = adapter.document()
        sources = doc["sources"]
        paths = {id(block): path for path, block in adapter.blocks.items()}
        resolved = all(
            sources[f"{path}::{port}"]
            == {
                "axes": len(field.axes),
                "from": [
                    {
                        "terminal": f"{paths[id(source.block)]}::{source.port}",
                        "channels": span(source.channels),
                        "source_channels": span(source.source_channels),
                    }
                    for source in resolve_sources(adapter.root, block, port)
                ],
            }
            for path, block in adapter.blocks.items()
            for port, field in type(block).schema.items()
            if field.kind in ("In", "Out")
        )

        def terminals(end, sources=sources):
            return {record["terminal"] for record in sources[f"{end['path']}::{end['port']}"]["from"]}

        # A connection narrows or forwards its source, so the destination shows nothing else; a
        # placement into an assembled output adds its source to what the destination shows.
        consistent = all(
            terminals(c["source"]) <= terminals(c["destination"])
            if c["destination"]["channels"]
            else terminals(c["destination"]) <= terminals(c["source"])
            for c in doc["description"]["connections"]
        )
        kinds = {
            terminal: type(adapter.blocks[terminal.rpartition("::")[0]]).schema[terminal.rpartition("::")[2]].kind
            for terminal in document.terminals(doc)
        }
        report(
            f"{name}: every port's sources are the core's, and each connection's destination shows its source's",
            resolved and consistent and set(kinds.values()) <= {"In", "Out"},
            f"{len(sources)} ports, {len(kinds)} signals",
        )
        if name == "unbound":
            report(
                "unbound: the forwarded input resolves to the root's own external input",
                document.signal(doc, "root/tune::x") == (("root::x", 0), None) and kinds["root::x"] == "In",
            )
        if name == "ddc":
            rows = [document.signal(doc, "root/dut::bands", row) for row in range(7)]
            report(
                "ddc: each row of the assembled output is a row of the branch that produces it",
                rows[:6] == [((f"root/dut/ddc{band}/fir::y", row), None) for band in range(3) for row in range(2)]
                and rows[6] == (None, "no channel 6; the port has 6")
                and document.signal(doc, "root/scope2::x", 1) == (("root/dut/ddc2/fir::y", 1), None),
                str(rows[6]),
            )
        adapter.close()


def check_selections():
    """Check a row range of a producer, with and without a channel axis, live and in replay with no model."""
    session = attach(fixtures.build(fixtures.Selections), "selections")
    doc = session.document()
    keys = {
        "rows": document.signal(doc, "root/sink::x", 1),
        "past": document.signal(doc, "root/sink::x", 2),
        "vector": document.signal(doc, "root/sink::v"),
        "channel of a vector": document.signal(doc, "root/sink::v", 1),
        "scalar": document.signal(doc, "root/sink::s"),
    }
    report(
        "selections: a port wired to a row range names its producer's rows, and no row beyond its own",
        keys
        == {
            "rows": (("root/src::y", 2), None),
            "past": (None, "no channel 2; the port has 2"),
            "vector": (("root/src::v", (2, 4)), None),
            "channel of a vector": (None, "no channel 1; the port has no channel axis"),
            "scalar": (("root::s", None), None),
        },
        str(keys["past"]),
    )
    probes = [
        {"id": "row", "path": "root/sink", "port": "x", "channel": 1},
        {"id": "producer row", "path": "root/src", "port": "y", "channel": 2},
        {"id": "past", "path": "root/sink", "port": "x", "channel": 2},
        {"id": "vector", "path": "root/sink", "port": "v"},
        {"id": "whole vector", "path": "root/src", "port": "v"},
        {"id": "scalar", "path": "root/sink", "port": "s"},
    ]
    request = {"probes": probes}
    with tempfile.TemporaryDirectory() as directory:
        session.record({"on": True, "path": directory})
        live = session.advance(request)
        session.record({"on": False})
        replayed = Client(Session(ReplayAdapter(directory))).advance(request)
    shown = {probe["id"]: frame(live, probe["id"]) for probe in probes}
    report(
        "selections: each probe shows the rows its port was wired to, and a row it lacks is refused with the reason",
        shown
        == {
            # The producer was observed in tick 1; the scalar is the host's own value and has no stamp.
            "row": (None, 1, [2.0, 2.0]),
            "producer row": (None, 1, [2.0, 2.0]),
            "past": ("no channel 2; the port has 2", None, None),
            "vector": (None, 1, [20.0, 30.0]),
            "whole vector": (None, 1, [0.0, 10.0, 20.0, 30.0]),
            "scalar": (None, None, [3.5]),
        }
        and live["frames"]["row"]["key"] == live["frames"]["producer row"]["key"],
        str(shown["vector"]),
    )
    report("selections: replay with no model shows the same rows", comparable(replayed) == comparable(live))
    session.adapter.close()


def check_aliases():
    """Check that every alias of a signal selects the same samples, live and in replay with no model."""
    pairs = {
        "forwarded output": (("root/dut/ddc0", "y", 0), ("root/dut/ddc0/fir", "y", 0)),
        "forwarded input": (("root/dut/ddc0/tune", "x", 1), ("root/stim", "y", 1)),
        "row of an assembled output": (("root/dut", "bands", 3), ("root/dut/ddc1/fir", "y", 1)),
        "input wired to rows of an assembled output": (("root/scope2", "x", 1), ("root/dut", "bands", 5)),
    }
    probes = [
        {"id": f"{label}:{end}", "path": path, "port": port, "channel": channel}
        for label, ends in pairs.items()
        for end, (path, port, channel) in zip(("alias", "producer"), ends, strict=True)
    ]
    request = {"probes": probes}

    def same(observation, label):
        alias, producer = f"{label}:alias", f"{label}:producer"
        meta = observation["frames"]
        return (
            "missing" not in meta[alias]
            and meta[alias] == meta[producer]
            and observation.array(alias).tobytes() == observation.array(producer).tobytes()
        )

    root = build_model("ddc")
    session = attach(root, "ddc")
    with tempfile.TemporaryDirectory() as directory:
        session.record({"on": True, "path": directory})
        live = [session.advance(request) for _ in range(2)]
        session.record({"on": False})
        replay = Client(Session(ReplayAdapter(directory)))
        replayed = [replay.advance(request) for _ in live]
        for label in pairs:
            report(
                f"aliases: a {label} and its producer select the same signal live and in replay",
                all(same(o, label) for o in live + replayed)
                and [comparable(o) for o in replayed] == [comparable(o) for o in live],
                pairs[label][1][0],
            )
    # The rows a probe shows are the ones the model itself reads there.
    last = live[-1]
    report(
        "aliases: a probed row holds the samples the model reads at that port",
        last.array("row of an assembled output:alias").tobytes() == root.dut.bands[3].tobytes()
        and last.array("input wired to rows of an assembled output:alias").tobytes() == root.scope2.x[1].tobytes(),
    )
    session.adapter.close()


MODEL_FILE = '''
from fractions import Fraction

from graphion import Array, Block, C, Ctx, N, Out, State


class Ramp(Block):
    """Count upward, one step a tick."""

    y: Array = Out(C, N)
    count: int = State(default=0)

    def process(self):
        self.count += 1
        self.y[...] = self.count


def make():
    root = Ramp()
    root.setup(Ctx(n=4, channels=2, rate=Fraction(8)))
    return root


built = make()
'''


def check_loading():
    """Check that any set-up model can be served by reference, and that an unusable reference says why."""
    by_module = build_model("spikes.inspection.fixtures:selections")
    with tempfile.TemporaryDirectory() as directory:
        file = Path(directory) / "my_model.py"
        file.write_text(MODEL_FILE)
        session = attach(build_model(f"{file}:make"), "ramp")
        instance = build_model(f"{file}:built")
        observation = session.advance({"probes": [{"id": "y", "path": "root", "port": "y", "channel": 1}], "n": 3})
        doc = session.document()
        report(
            "loading: a model is served from module:function, file.py:function or file.py:instance",
            type(by_module).__qualname__ == "Selections"
            and type(instance).__qualname__ == "Ramp"
            and doc["description"]["blocks"][0]["definition"]["qualname"] == "Ramp"
            and doc["facts"]["root"]["doc"] == "Count upward, one step a tick."
            and frame(observation, "y") == (None, None, [3.0] * 4),
            str(frame(observation, "y")),
        )
        session.adapter.close()
    refused = {}
    for reference in (
        "nothing",
        "spikes.inspection.fixtures:Count",
        "spikes.inspection.fixtures:missing",
        "spikes.inspection.fixtures:CTX",
        ":build",
    ):
        try:
            build_model(reference)
            refused[reference] = ""
        except ValueError as error:
            refused[reference] = str(error)
    report(
        "loading: an unknown name, a model not set up, a missing attribute and a non-block each say what is wrong",
        "unknown model 'nothing'" in refused["nothing"]
        and "not set up" in refused["spikes.inspection.fixtures:Count"]
        and "no attribute 'missing'" in refused["spikes.inspection.fixtures:missing"]
        and "not a graphion Block" in refused["spikes.inspection.fixtures:CTX"]
        and "names no model" in refused[":build"],
        " | ".join(refused.values()),
    )


def check_old_document():
    """Check that a recording whose document predates the sources map is refused."""
    with tempfile.TemporaryDirectory() as directory:
        manifest = {
            "format": "graphion.inspection.recording/1",
            "document": {"schema": "graphion.inspection.document/1"},
        }
        (Path(directory) / "manifest.json").write_text(json.dumps(manifest))
        try:
            ReplayAdapter(directory)
            refused = ""
        except ValueError as error:
            refused = str(error)
    report("recording: a document without a sources map is refused at load", "document/1" in refused, refused)


SWEEP = {"points": [0.0, 4.0], "error_target": 50, "bit_cap": 60_000, "frame_size": 4096, "seed": 3}


def run_sweep(adapter=None, hook=None):
    """Run a small BER sweep; with an adapter, feed it every callback and then call ``hook``."""
    from examples.ber.ber_tb import sweep
    from spikes.inspection.host import ber_progress

    progress = None
    if adapter is not None:
        forward = ber_progress(adapter)

        def progress(tb, name, frame, frames):
            forward(tb, name, frame, frames)
            if hook is not None:
                hook(tb, name, frame, frames)

    results = sweep(SWEEP["points"], **{k: v for k, v in SWEEP.items() if k != "points"}, progress=progress)
    if adapter is not None:
        adapter.finish()
    return results


def check_host_sweep():
    """Check the read-only host adapter against the BER sweep."""
    from spikes.inspection.host import NOT_CAPTURED, HostAdapter

    bare = run_sweep()

    # Nobody watching: the sweep publishes but copies nothing, and its results are untouched.
    idle = HostAdapter("ber sweep")
    unwatched = run_sweep(idle)
    report(
        "host: an unwatched sweep publishes at every callback and copies nothing",
        idle.publishes > 0 and idle.copies == 0,
        f"{idle.publishes} publishes, {idle.copies} copies",
    )

    adapter = HostAdapter("ber sweep")
    session = Client(Session(adapter))
    probes = [
        {"id": "scope", "path": "root/prbs", "port": "y"},
        {"id": "thumb", "path": "root/prbs", "port": "y"},
        {"id": "alias", "path": "root/delay", "port": "x"},
        {"id": "mapper", "path": "root/mapper", "port": "y"},
    ]
    request = {"probes": probes}
    seen = {"docs": {}, "snapshots": [], "cursor_ok": [], "held": None, "first": [], "observer_after_first": []}

    def hook(tb, name, frame, frames):
        doc = adapter.document()
        observation = session.observe(request)
        if frame == 0:
            # A new root's leases start empty, so its first publication has no frames. Called back again
            # before its first iteration, the host copies what this request just leased.
            adapter.progress(tb, f"{name} {tb.ebn0_db:g} dB", 0, frames)
            observation = session.observe(request)
        snapshot = adapter._latest
        seen["snapshots"].append(snapshot)
        seen["docs"].setdefault(doc["attachment"], (name, doc, []))[2].append(observation)
        seen["cursor_ok"].append(observation["attachment"] == doc["attachment"] == snapshot.attachment)
        if frame == 0:
            seen["first"].append({probe: meta.get("missing") for probe, meta in observation["frames"].items()})
        elif adapter._observer is not None:
            seen["observer_after_first"].append(adapter._observer.watching)
        if seen["held"] is None and snapshot.frames.get(("root/prbs::y", 0), Frame()).data is not None:
            frame0 = snapshot.frames[("root/prbs::y", 0)]
            seen["held"] = (frame0, frame0.data.copy())

    from spikes.inspection.snapshots import Frame

    inspected = run_sweep(adapter, hook)
    report(
        "host: results are identical with inspection off, unwatched and watched, for one seed and budget",
        repr(bare) == repr(unwatched) == repr(inspected),
        f"{len(bare)} points",
    )
    data_frames = sum(1 for snap in seen["snapshots"] for frame in snap.frames.values() if frame.data is not None)
    widest = max(len(snap.frames) for snap in seen["snapshots"])
    report(
        "host: four probes on two signals cost one copy per signal per published snapshot",
        adapter.copies == data_frames and widest == 2,
        f"{adapter.copies} copies over {len(seen['snapshots'])} snapshots, at most {widest} signals each",
    )
    held, copied = seen["held"]
    report("host: a snapshot held past later publishes keeps its bytes", np.array_equal(held.data, copied))
    report(
        "host: every answer's attachment matches the document it was resolved against",
        all(seen["cursor_ok"]) and len(seen["docs"]) == 2 * len(SWEEP["points"]),
        f"{len(seen['docs'])} attachments",
    )
    report(
        "host: at the frame-zero callback outputs are unrun; the first-iteration observation then stops",
        # The very first callback precedes every lease, so its snapshot has no frames to judge.
        any(seen["first"])
        and all(set(missing.values()) == {"unrun"} for missing in seen["first"] if missing)
        and seen["observer_after_first"]
        and not any(seen["observer_after_first"]),
    )

    # BPSK to QPSK at one 4,096-bit frame: prbs.y keeps its length and doubles its rate; mapper.y keeps
    # its rate and halves its length.
    by_mod = {}
    for name, doc, observations in seen["docs"].values():
        last = observations[-1]
        by_mod[name] = (doc, last)

    def rate(doc, path, port):
        return doc["facts"][path]["ports"][port]["rate"]["hz"]

    (bpsk, b_obs), (qpsk, q_obs) = by_mod["BPSK"], by_mod["QPSK"]
    report(
        "host: from BPSK to QPSK prbs.y keeps 4,096 samples and goes from 1 to 2 MHz",
        b_obs["frames"]["scope"]["total"] == q_obs["frames"]["scope"]["total"] == 4096
        and (rate(bpsk, "root/prbs", "y"), rate(qpsk, "root/prbs", "y")) == (1e6, 2e6),
    )
    report(
        "host: from BPSK to QPSK mapper.y stays at 1 MHz and goes from 4,096 to 2,048 samples",
        (b_obs["frames"]["mapper"]["total"], q_obs["frames"]["mapper"]["total"]) == (4096, 2048)
        and rate(bpsk, "root/mapper", "y") == rate(qpsk, "root/mapper", "y") == 1e6,
    )
    stamps_seen = {
        meta.get("stamp") for _, _, obs in seen["docs"].values() for o in obs for meta in o["frames"].values()
    }
    report("host: later iterations ran unobserved, so stamps are unknown", stamps_seen <= {None, 1}, str(stamps_seen))

    # A client whose cursor names an earlier attachment is answered even if its serial is current.
    final = adapter._latest
    old = next(iter(seen["docs"]))
    answered = session.observe({**request, "attachment": old, "since": final.serial})
    report(
        "host: a changed attachment is answered even when the serials coincide",
        answered is not None and answered["attachment"] == final.attachment,
    )

    # After the sweep: aliases of captured signals answer from the final snapshot; others were not captured.
    late = session.observe(
        {
            "probes": [
                {"id": "late-alias", "path": "root/delay", "port": "x"},
                {"id": "late-other", "path": "root/rx", "port": "y"},
            ]
        }
    )
    frozen = final.frames[("root/prbs::y", 0)]
    report(
        "host: after the sweep a new alias of a captured signal returns its frozen samples",
        late["position"]["state"] == "ended"
        and late.array("late-alias") is not None
        and late.array("late-alias").tobytes() == frozen.data.tobytes(),
    )
    report(
        "host: after the sweep a probe on an uncaptured signal says it was not captured",
        late["frames"]["late-other"] == {"missing": NOT_CAPTURED},
        str(late["frames"]["late-other"]),
    )

    try:
        session.advance({})
        read_only = False
    except Unsupported:
        read_only = True
    capabilities = adapter.document()["capabilities"]
    report(
        "host: the session is read-only and advertises no execution, trace, write or record capability",
        read_only and not any(c.startswith(("execution", "trace", "values.write", "record")) for c in capabilities),
        str(capabilities),
    )
    adapter.close()


def check_host_race():
    """Check that a root replaced between resolving a request and snapshotting it is resolved again."""
    from spikes.inspection.host import HostAdapter

    adapter = HostAdapter("race")
    session = Client(Session(adapter))
    first, second = fixtures.build(fixtures.Pick), fixtures.build(fixtures.Schedule)
    adapter.progress(first, "first", 0, 2)
    old = adapter.document()["attachment"]
    original = adapter.snapshot
    calls = []

    def replacing(*args, **kwargs):
        if not calls:
            adapter.progress(second, "second", 0, 2)
        calls.append(args)
        return original(*args, **kwargs)

    adapter.snapshot = replacing
    # An alias that exists only in the replacing root: it resolves to itself first, then to its producer.
    request = {"probes": [{"id": "src", "path": "root/delay", "port": "x"}]}
    observation = session.observe(request)
    resolved = list(calls)
    new = adapter.document()["attachment"]
    # The replacing root's snapshot was made before this probe was leased; the next one carries it.
    adapter.progress(second, "second", 0, 2)
    later = session.observe(request)
    report(
        "host race: probes are resolved again against the replacing root's document",
        observation["attachment"] == new != old
        and [tuple(call[0]) for call in resolved] == [(("root/delay::x", 0),), (("root/src::y", 0),)]
        and later["frames"].get("src") == {"missing": "unrun"},
        f"{len(resolved)} snapshot calls, then {later['frames'].get('src')}",
    )
    adapter.close()


def check_host_fault():
    """Check that a host failure keeps the last published snapshot and reports the fault."""
    from spikes.inspection.host import HostAdapter

    adapter = HostAdapter("poison")
    session = Client(Session(adapter))
    root = fixtures.build(fixtures.Poison)
    request = {"probes": [{"id": "y", "path": "root/ones", "port": "y"}]}
    adapter.progress(root, "poison", 0, 3)
    session.observe(request)
    root.run()
    adapter.progress(root, "poison", 1, 3)
    published = session.observe(request)
    root.ones.poison = True
    try:
        root.run()
    except RuntimeError as error:
        adapter.fail(error)
    after = session.observe(request)
    report(
        "host fault: the last published frame stays, and the position says the host failed",
        frame(published, "y") == (None, 1, [1.0, 1.0])
        and frame(after, "y") == (None, 1, [1.0, 1.0])
        and after["position"]["state"] == "faulted"
        and "deliberate fault" in after["position"]["error"],
        str(after["position"]["error"]),
    )
    adapter.close()


def check_host_leases():
    """Check that a request resolved against an earlier root renews nothing in the current one."""
    from spikes.inspection.host import HostAdapter

    adapter = HostAdapter("leases")
    session = Session(adapter)
    first, second = fixtures.build(fixtures.Schedule), fixtures.build(fixtures.Rewired)
    probe = {"id": "x", "path": "root/delay", "port": "x"}
    adapter.progress(first, "first", 0, 2)
    old = adapter.document()["attachment"]
    session.observe({"probes": [probe]})
    adapter.progress(second, "second", 0, 2)
    second.run()
    adapter.progress(second, "second", 1, 2)
    # A request resolved against the first root, where delay.x is src.y, arrives after the second attached.
    adapter.snapshot([("root/src::y", 0)], (), None, old)
    session.observe({"probes": [probe]})
    before = adapter.copies
    second.run()
    adapter.progress(second, "second", 2, 2)
    published = adapter._latest
    report(
        "host leases: a late request about an earlier root costs the current one no copy",
        set(published.frames) == {("root/alt::y", 0)} and adapter.copies - before == 1,
        f"{sorted(published.frames)}, {adapter.copies - before} copies",
    )
    adapter.close()


def check_stale_changes():
    """Check that every change naming another attachment, or none, is refused before it takes effect."""
    from spikes.inspection.adapter import Stale

    session = Session(NumpyFrameAdapter(fixtures.build(fixtures.Pick), "pick"))
    adapter = session.adapter
    current = adapter.document()["attachment"]
    session.advance({"attachment": current})
    stale = {"attachment": "0123456789abcdef"}

    def refused(action, request):
        try:
            getattr(session, action)({**stale, **request})
        except Stale:
            return True
        return False

    effects = {}
    effects["advance"] = refused("advance", {}) and adapter.position()["tick"] == 1
    ran = refused("run", {"on": True})
    time.sleep(0.2)
    effects["run"] = ran and adapter.position()["state"] != "running" and adapter.position()["tick"] == 1
    effects["reset"] = refused("reset", {}) and adapter.position()["tick"] == 1
    effects["trace"] = refused("trace", {"on": True}) and not adapter.position()["trace"]
    effects["control"] = (
        refused("control", {"path": "root", "name": "pick", "value": 1}) and adapter.blocks["root"].pick == 0
    )
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / "stale"
        effects["record"] = refused("record", {"on": True, "path": str(target)}) and session.recorder is None
        effects["record"] = effects["record"] and not target.exists()
        # A recording to replay, made by a client that names the attachment.
        Client(session).record({"on": True, "path": str(Path(directory) / "made")})
        for _ in range(3):
            Client(session).advance({})
        Client(session).record({"on": False})
        replay = Session(ReplayAdapter(Path(directory) / "made"))
        Client(replay).seek({"index": 1})
        try:
            replay.seek({**stale, "index": 3})
            effects["seek"] = False
        except Stale:
            effects["seek"] = replay.adapter.position()["index"] == 1
    try:
        session.advance({})
        effects["no attachment"] = False
    except Stale:
        effects["no attachment"] = adapter.position()["tick"] == 4
    report(
        "stale: advance, run, reset, trace, control, record, seek and an unnamed change all take no effect",
        all(effects.values()),
        ", ".join(name for name, ok in effects.items() if not ok) or f"{len(effects)} refused",
    )
    lines = [event["text"] for event in session.events()]
    # The live session's own refusals; the replay's seek is in the replay session's history.
    actions = ["advance", "run", "reset", "trace", "control", "record", "advance"]
    expected = [f"{action} rejected: requested 0123456789abcdef, current {current}, serial " for action in actions]
    expected[-1] = f"advance rejected: requested None, current {current}, serial "
    report(
        "stale: each refusal is in the history, naming the change, both attachments and the serial",
        len(lines) == len(expected)
        and all(line.startswith(prefix) for line, prefix in zip(lines, expected, strict=True)),
        lines[4] if len(lines) > 4 else str(lines),
    )
    adapter.close()


def check_host_lifecycle():
    """Check the host session's lifecycle: one publisher, one terminal publication, fixed after it."""
    import threading

    from spikes.inspection.adapter import Pending, Stale
    from spikes.inspection.host import HostAdapter

    waiting = Session(HostAdapter("waiting"))
    try:
        waiting.document()
        pending = False
    except Pending:
        pending = True
    failed = Session(HostAdapter("failed"))
    failed.adapter.fail(ValueError("no points"))
    try:
        failed.document()
        reported = False
    except Unsupported as error:
        reported = "ValueError: no points" in str(error)
    report(
        "host lifecycle: before the first root a document is pending, or says why the host failed", pending and reported
    )

    for event in ("finish", "fail"):
        _check_host_stop(event)

    # Transitions come from the host's thread only; a document and its position come from one publication.
    adapter = HostAdapter("threads")
    session = Session(adapter)
    first, second = fixtures.build(fixtures.Pick), fixtures.build(fixtures.Schedule)
    adapter.progress(first, "first", 0, 2)
    adapter.progress(second, "second", 0, 2)
    errors = []
    other = threading.Thread(target=lambda: errors.append(_raises(adapter.finish)))
    other.start()
    other.join()
    doc = session.document()
    report(
        "host lifecycle: a transition from another thread is refused; a document and its position are one publication",
        errors == [True]
        and adapter._latest.position["state"] == "running"
        and doc["position"]["label"] == "second"
        and doc["attachment"] == adapter._latest.attachment,
    )
    try:
        session.value("root", "pick", "0123456789abcdef")
        refused = False
    except Stale:
        refused = True
    report("host lifecycle: a configuration read for another attachment is refused", refused)
    adapter.close()


def _check_host_stop(event):
    """Check one way a host stops, with a long poll and a paused reader in flight."""
    import threading

    from spikes.inspection import host
    from spikes.inspection.host import NOT_CAPTURED, HostAdapter

    adapter = HostAdapter(event)
    session = Session(adapter)
    root = fixtures.build(fixtures.Poison)
    request = {"probes": [{"id": "y", "path": "root/ones", "port": "y"}]}
    adapter.progress(root, "poison", 0, 3)
    session.observe(request)
    root.run()
    adapter.progress(root, "poison", 1, 3)
    current = session.observe(request)
    attachment, serial = current["attachment"], current["serial"]

    # A long poll in flight when the host stops wakes with the terminal publication.
    polled = {}
    hold, host.HOLD_SECONDS = host.HOLD_SECONDS, 10.0
    try:
        poller = threading.Thread(
            target=lambda: polled.update(o=session.observe({**request, "attachment": attachment, "since": serial}))
        )
        poller.start()
        waited = until(lambda: len(adapter._news._waiters) == 1)
        # A reader paused after taking the running publication, resumed once the host has stopped.
        paused, resume, read = threading.Event(), threading.Event(), {}
        attached = adapter._published[0]
        lease = attached.lease

        def pausing(ports, blocks):
            if threading.current_thread().name == "paused-reader":
                paused.set()
                resume.wait(5)
            return lease(ports, blocks)

        attached.lease = pausing
        late = {"probes": [{"id": "late", "path": "root/ones", "port": "y"}]}
        reader = threading.Thread(target=lambda: read.update(o=session.observe(late)), name="paused-reader")
        reader.start()
        paused.wait(5)
        if event == "finish":
            adapter.finish()
        else:
            adapter.fail(RuntimeError("host gave up"))
        poller.join(5)
        resume.set()
        reader.join(5)
    finally:
        host.HOLD_SECONDS = hold
    terminal = "ended" if event == "finish" else "faulted"
    woke = polled["o"]
    report(
        f"host lifecycle ({event}): a long poll in flight wakes once, with the terminal state at the next serial",
        waited
        and woke["serial"] == serial + 1
        and woke["position"]["state"] == terminal
        and woke["position"]["observation"] == "released",
        f"serial {woke['serial']}, {woke['position']['state']}",
    )
    resumed = read["o"]
    later = [session.observe(late) for _ in range(3)]
    report(
        f"host lifecycle ({event}): a reader paused across the stop answers from the publication it took, "
        "and publishes nothing",
        resumed["serial"] == serial
        and resumed["position"]["state"] == "running"
        and frame(resumed, "late") == (None, 1, [1.0, 1.0])
        and adapter.serial == serial + 1,
        f"serial {resumed['serial']}, {resumed['position']['state']}",
    )
    report(
        f"host lifecycle ({event}): every later reader sees {terminal} at that one serial",
        all(o["serial"] == serial + 1 and o["position"]["state"] == terminal for o in later)
        and adapter.serial == serial + 1
        and session.document()["position"]["state"] == terminal,
        str([o["serial"] for o in later]),
    )
    uncaptured = session.observe({"probes": [{"id": "rx", "path": "root", "port": "nothing"}]})
    report(
        f"host lifecycle ({event}): a late probe on an uncaptured signal is answered at that serial too",
        uncaptured["serial"] == serial + 1 and uncaptured["frames"]["rx"] == {"missing": NOT_CAPTURED},
        str(uncaptured["frames"]),
    )
    try:
        adapter.progress(root, "poison", 2, 3)
        final = False
    except RuntimeError:
        final = adapter.serial == serial + 1
    events = [e["event"] for e in session.events()]
    report(
        f"host lifecycle ({event}): {terminal} is final, and the history says when the root attached and stopped",
        final and events == ["attached", terminal],
        str(events),
    )
    adapter.close()


def check_host_values():
    """Check that a configuration value is tagged with, and read from, the attachment the client names."""
    from fractions import Fraction

    from examples.ber.ber_tb import BerTestbench, bpsk, qpsk
    from graphion import Ctx
    from spikes.inspection.adapter import Stale
    from spikes.inspection.host import HostAdapter

    def testbench(table):
        tb = BerTestbench(constellation=table, ebn0_db=1.0, seed=0)
        tb.setup(Ctx(n=64, channels=1, rate=Fraction((len(table).bit_length() - 1) * 1_000_000)))
        return tb

    adapter = HostAdapter("values")
    session = Session(adapter)
    adapter.progress(testbench(bpsk()), "BPSK", 0, 1)
    a = adapter.document()["attachment"]
    first = session.value("root", "constellation", a)
    adapter.progress(testbench(qpsk()), "QPSK", 0, 1)
    b = adapter.document()["attachment"]
    second = session.value("root", "constellation", b)
    try:
        session.value("root", "constellation", a)
        late = False
    except Stale:
        late = True
    report(
        "host values: a configuration value names its attachment, and one asked of a replaced root is refused",
        first["attachment"] == a
        and second["attachment"] == b
        and first["shape"] == [2]
        and second["shape"] == [4]
        and late,
        f"{first['shape']} then {second['shape']}",
    )
    adapter.close()


def until(condition, seconds=5.0):
    """Wait until a condition holds, by a clock that only moves forward; say whether it did."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.005)
    return False


def check_host_startup():
    """Check that a host which never attaches a root ends start-up with a reason, not an endless wait."""
    import argparse
    import contextlib
    import io

    from spikes.inspection import server

    def started(**overrides):
        fields = {"start": 0.0, "stop": 0.0, "step": 1.0, "error_target": 1e9, "bit_cap": 8192, "frame_size": 4096}
        args = argparse.Namespace(**{**fields, "seed": 0, "delay": 0.0, **overrides})
        adapter, runner = server.sweep_host(args)
        with contextlib.redirect_stdout(io.StringIO()):
            runner.start()
            runner.join(30)
        try:
            Session(adapter).document()
        except Unsupported as error:
            return str(error)
        except Exception as error:  # Anything else, Pending included, is the failure this check is about.
            return f"not final: {type(error).__name__}: {error}"
        return "attached"

    empty = started(start=1.0, stop=0.0)
    negative = started(delay=-1.0)
    try:
        server._seconds("-1")
        parsed = False
    except argparse.ArgumentTypeError:
        parsed = True
    report(
        "host start-up: an empty sweep ends without attaching, and says so",
        empty == "the host ended without attaching a model",
        empty,
    )
    report(
        "host start-up: a failure before the sweep starts is reported, and a negative delay is refused when parsed",
        negative.startswith("the host failed before attaching a model: ValueError") and parsed,
        negative,
    )


def check_value_errors():
    """Check that a configuration value which cannot be plotted is refused with the reason."""
    import contextlib
    import types

    stub = types.SimpleNamespace(
        document=lambda: {"attachment": "a"},
        read=lambda path, name, attachment: np.zeros(65537),
        safe=contextlib.nullcontext,
    )
    try:
        Session(stub).value("root", "big")
        reason = None
    except ValueError as error:
        reason = str(error)
    try:
        views.value_payload(np.array(["a", "b"]))
        text = None
    except ValueError as error:
        text = str(error)
    report(
        "values: one too large or not numeric to plot is refused, saying why",
        reason == "cannot plot 65,537 elements; a plotted value has at most 65,536"
        and "only numeric arrays" in (text or ""),
        f"{reason} | {text}",
    )


def _raises(call):
    try:
        call()
    except RuntimeError:
        return True
    return False


class _Mode(enum.Enum):
    FAST = 1


def check_values():
    """Values a strict JSON encoder would refuse must still summarize and encode."""
    cases = {
        "NaN": float("nan"),
        "infinity": float("-inf"),
        "NumPy NaN": np.float64("nan"),
        "complex": 1.5 - 2j,
        "NumPy complex": np.complex128(3j),
        "complex NaN": complex(float("nan"), 1.0),
        "enum": _Mode.FAST,
        "NaN array": np.array([np.nan, 1.0, np.inf]),
        "complex array": np.array([1 + 1j, np.nan]),
    }
    for label, value in cases.items():
        summary = views.summarize(value)
        try:
            json.dumps(summary, allow_nan=False)
            ok = summary["kind"] != "opaque"
        except ValueError:
            ok = False
        report(f"values: {label} summarizes to strict JSON", ok, str(summary.get("value", summary.get("head"))))

    long = np.arange(snapshots.MAX_SAMPLES + 10, dtype=np.float32).reshape(1, -1)
    frame = snapshots.take(long, 0, 1)
    meta = frame.meta()
    report(
        "values: a channel over the cap is cut and says so, with its full shape",
        meta["truncated"] and meta["count"] == snapshots.MAX_SAMPLES and meta["shape"] == list(long.shape),
        f"{meta['count']} of {meta['total']}",
    )
    two = np.arange(8, dtype=np.complex128).reshape(2, 4)
    second = snapshots.take(two, 1, None)
    report(
        "values: a frame carries only the channel asked for, as its own copy",
        np.array_equal(second.data, two[1]) and not np.shares_memory(second.data, two),
    )
    report(
        "values: a channel the port does not have is reported missing",
        "channel" in snapshots.take(two, 5, None).missing,
    )


def check_benchmark_pair():
    """Check that bare replay uses the inspected worker and ends at the same model tick."""
    from dataclasses import replace
    from threading import get_ident

    from spikes.inspection.bench import Window, bare, probe_bytes

    threads = set()

    class ThreadCount(fixtures.Count):
        def process(self):
            threads.add(get_ident())
            super().process()

    adapter = NumpyFrameAdapter(fixtures.build(ThreadCount), "count")
    try:
        adapter.advance("tick", 17)
        with adapter.safe():
            samples = {("root", "y"): probe_bytes(adapter, "root", "y")}
        window = Window(7, 17, 1.0, samples)
        bare(adapter, window)
        report(
            "the inspected and bare benchmark loops share a model worker",
            len(threads) == 1 and get_ident() not in threads,
        )
        try:
            bare(adapter, replace(window, last=18))
        except ValueError as error:
            rejected = "root.y differs at tick 18" in str(error)
        else:
            rejected = False
        report("the benchmark rejects a one-tick difference in the replay", rejected)
    finally:
        adapter.close()


def main():
    """Run the checks on both example models and the awkward cases."""
    check_position_time()
    check_benchmark_pair()
    for name in ("ber", "ddc"):
        check_model(name)
    check_unbound()
    check_bound()
    check_skipped()
    check_stopped()
    check_caught()
    check_schedule()
    check_poison()
    check_retry()
    check_paused_partial()
    check_first_fault()
    check_sibling_fault()
    check_evidence_replay()
    check_empty_recording()
    check_scalar_recording()
    check_old_recording()
    check_ownership()
    check_servers()
    check_mixed_ownership()
    check_observed_host()
    check_observed_host_fault()
    check_host_recovery()
    check_host_unreported_reset()
    check_host_reset_edges()
    check_host_count_alignment()
    check_host_profiler()
    check_trace_off_paused()
    check_first_call_paused()
    check_sources()
    check_selections()
    check_loading()
    check_aliases()
    check_old_document()
    check_host_sweep()
    check_host_race()
    check_host_fault()
    check_host_leases()
    check_stale_changes()
    check_host_lifecycle()
    check_host_values()
    check_host_startup()
    check_value_errors()
    check_values()
    print(f"{sum(RESULTS)} of {len(RESULTS)} checks passed")
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
