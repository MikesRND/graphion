"""Checks for the inspection layer, run without a browser.

    python -m spikes.inspection.check

Each check prints PASS or FAIL; the process exits nonzero on any failure.
"""

import enum
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from spikes.inspection import adapter as live
from spikes.inspection import fixtures, snapshots, views, wire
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


def attach(root, name):
    """Serve one model through a fresh adapter and session."""
    return Session(NumpyFrameAdapter(root, name))


def ticks_per_second(adapter, seconds, action):
    """Measure the model's speed while ``action`` is called back to back on this thread."""
    first = adapter.position()["tick"]
    started = time.perf_counter()
    while time.perf_counter() - started < seconds:
        action()
    return (adapter.position()["tick"] - first) / (time.perf_counter() - started)


def check_model(name):
    """Exercise tracing, call stepping, staleness, recording and replay on one model."""
    session = Session(NumpyFrameAdapter(build_model(name), name))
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
        session.observe({**request, "since": untraced["serial"]}) is None,
    )
    stepped = session.advance(request)
    newer = session.observe({**request, "since": untraced["serial"]})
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
        replay = Session(ReplayAdapter(directory))
        replayed = [comparable(replay.advance(request)) for _ in range(5)]
        report(
            f"{name}: replay gives every frame back byte for byte, with its stamp",
            replayed == recorded,
            f"{len(recorded)} ticks, {len(probes)} probes",
        )
        replay.seek({"index": 2})
        report(f"{name}: seeking a recording returns that tick", comparable(replay.observe(request)) == recorded[1])
        seen = replay.observe(request)["serial"]
        report(
            f"{name}: a recording answers nothing new until its cursor moves",
            replay.observe({**request, "since": seen}) is None
            and replay.advance(request)["serial"] > seen
            and replay.observe({**request, "since": seen}) is not None,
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
            report(
                f"{name}: configuration arrays replay too",
                replay.value(path, param) == session.value(path, param),
                f"{path}.{param}",
            )

    # Free running: the model keeps going while readers ask as fast as they can.
    session.trace({"on": False})
    session.run({"on": True})
    time.sleep(0.3)
    unpolled = ticks_per_second(adapter, 0.4, lambda: time.sleep(0.01))
    blind = ticks_per_second(adapter, 0.4, lambda: session.observe(request))
    seen = [None]

    def follow():
        observation = session.observe({**request, "since": seen[0]})
        if observation is not None:
            seen[0] = observation["serial"]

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
    key = session._key(probes[0])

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
        other = session._key(probes[1])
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
        session = Session(NumpyFrameAdapter(build_model("unbound"), "unbound"))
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
    old = held.frames[session._key(probe)]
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
            replay = Session(ReplayAdapter(directory))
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
    old = held.frames[session._key(request["probes"][0])]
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
            replay = Session(ReplayAdapter(directory))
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
        replay = Session(ReplayAdapter(directory))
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


def check_endpoints():
    """Check that the document's endpoint map comes from the core and agrees with every connection record."""
    from graphion import resolve_endpoint

    for name in ("ber", "ddc", "unbound"):
        adapter = NumpyFrameAdapter(build_model(name), name)
        doc = adapter.document()
        endpoints = doc["endpoints"]
        paths = {id(block): path for path, block in adapter.blocks.items()}
        resolved = all(
            endpoints[f"{path}::{port}"] == f"{paths[id(terminal)]}::{terminal_port}"
            for path, block in adapter.blocks.items()
            for port, field in type(block).schema.items()
            if field.kind in ("In", "Out")
            for terminal, terminal_port in [resolve_endpoint(adapter.root, block, port)]
        )
        connections = doc["description"]["connections"]
        consistent = all(
            endpoints[f"{c['destination']['path']}::{c['destination']['port']}"]
            == endpoints[f"{c['source']['path']}::{c['source']['port']}"]
            for c in connections
        )
        terminals = {
            terminal: type(adapter.blocks[terminal.rpartition("::")[0]]).schema[terminal.rpartition("::")[2]].kind
            for terminal in endpoints.values()
        }
        report(
            f"{name}: every port's endpoint is the core's, and both ends of each connection share it",
            resolved and consistent and set(terminals.values()) <= {"In", "Out"},
            f"{len(endpoints)} ports, {len(set(endpoints.values()))} signals",
        )
        if name == "unbound":
            report(
                "unbound: the forwarded input resolves to the root's own external input",
                endpoints["root/tune::x"] == "root::x" and terminals["root::x"] == "In",
            )
        adapter.close()


def check_aliases():
    """Check that a forwarded port and its producer select the same signal, live and in replay with no model."""
    pairs = {
        "forwarded output": (("root/dut", "y0"), ("root/dut/ddc0/fir", "y")),
        "forwarded input": (("root/dut/ddc0/tune", "x"), ("root/stim", "y")),
        "connected input": (("root/scope0", "x"), ("root/dut/ddc0/fir", "y")),
    }
    probes = [
        {"id": f"{label}:{end}", "path": path, "port": port}
        for label, ends in pairs.items()
        for end, (path, port) in zip(("alias", "producer"), ends, strict=True)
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

    session = attach(build_model("ddc"), "ddc")
    with tempfile.TemporaryDirectory() as directory:
        session.record({"on": True, "path": directory})
        live = [session.advance(request) for _ in range(2)]
        session.record({"on": False})
        replay = Session(ReplayAdapter(directory))
        replayed = [replay.advance(request) for _ in live]
        for label in pairs:
            report(
                f"aliases: a {label} and its producer select the same signal live and in replay",
                all(same(o, label) for o in live + replayed)
                and [comparable(o) for o in replayed] == [comparable(o) for o in live],
                pairs[label][1][0],
            )
    session.adapter.close()


def check_old_document():
    """Check that a recording whose document predates the endpoint map is refused."""
    with tempfile.TemporaryDirectory() as directory:
        manifest = {
            "format": "graphion.inspection.recording/1",
            "document": {"schema": "graphion.inspection.document/0"},
        }
        (Path(directory) / "manifest.json").write_text(json.dumps(manifest))
        try:
            ReplayAdapter(directory)
            refused = ""
        except ValueError as error:
            refused = str(error)
    report("recording: a document without an endpoint map is refused at load", "document/0" in refused, refused)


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


def main():
    """Run the checks on both example models and the awkward cases."""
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
    check_host_profiler()
    check_trace_off_paused()
    check_first_call_paused()
    check_endpoints()
    check_aliases()
    check_old_document()
    check_values()
    print(f"{sum(RESULTS)} of {len(RESULTS)} checks passed")
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
