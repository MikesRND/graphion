"""Measure what attaching the inspection layer costs the model.

    python -m spikes.inspection.bench [--seconds 1.0] [--rounds 5]

Each inspected interval is paired with a plain root.run() loop on the same
model object and worker thread. After reset, the bare loop replays the warmup
prefix and times the exact same ticks. The probe buffers must match at the
end of the pair. Clients poll the HTTP server from separate processes.
"""

import argparse
import json
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass

from graphion import UnavailablePortError
from spikes.inspection import document
from spikes.inspection.adapter import NumpyFrameAdapter, build_model
from spikes.inspection.server import InspectionServer
from spikes.inspection.session import Session

WARM_SECONDS = 0.2


def stream_probes(session, count=4):
    """Pick the first ``count`` distinct signals that have a rate: what a page of scopes would watch."""
    doc = session.adapter.document()
    out, seen = [], set()
    for path, facts in doc["facts"].items():
        for port, port_facts in facts["ports"].items():
            # The signal a probe on this port's first row would read.
            producer, _ = document.signal(doc, document.address(path, port))
            if not port_facts.get("rate") or producer in seen:
                continue
            seen.add(producer)
            # ``view`` and ``max`` are what the layer before snapshots needed; today's ignores them.
            view = "spectrum" if len(out) % 2 else "time"
            out.append({"id": f"p{len(out)}", "path": path, "port": port, "view": view, "max": 512})
            if len(out) == count:
                return out
    return out


class Clients:
    """Some polling client processes, started before a measurement and stopped after it."""

    def __init__(self, address, count, hz, path, request):
        command = [sys.executable, "-m", "spikes.inspection.bench_client", address[0], str(address[1]), str(hz), path]
        self.processes = [
            subprocess.Popen([*command, json.dumps(request)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
            for _ in range(count)
        ]
        for process in self.processes:
            process.stdout.readline()

    def stop(self):
        """Stop the clients and return each one's totals."""
        totals = []
        for process in self.processes:
            process.stdin.close()
            totals.append(json.loads(process.stdout.readline()))
            process.wait()
        return totals


def prepare(adapter):
    """Put the model in the same state before every measurement."""
    adapter.reset()
    adapter.advance("tick", 50)


@dataclass
class Window:
    """The completed tick interval and final probe buffers from the inspected run."""

    first: int
    last: int
    elapsed: float
    samples: dict[tuple[str, str], bytes | None]


def probe_bytes(adapter, path, port):
    """Read a probe at a safe point, including an optional input that has no buffer."""
    try:
        return adapter.read(path, port).tobytes()
    except UnavailablePortError:
        return None


def measure_window(adapter, seconds, probes):
    """Read each count and clock together at a completed tick boundary."""
    time.sleep(WARM_SECONDS)
    with adapter.safe():
        start = adapter.position()
    time.sleep(seconds)
    with adapter.safe():
        end = adapter.position()
        if end["error"] or end["tick"] <= start["tick"]:
            raise RuntimeError(end["error"] or "the inspected model completed no ticks during the measurement")
        samples = {(p["path"], p["port"]): probe_bytes(adapter, p["path"], p["port"]) for p in probes}
    return Window(start["tick"], end["tick"], end["time"] - start["time"], samples)


def bare(adapter, window):
    """Replay the inspected tick interval in a plain loop on the model's worker thread."""
    root = adapter.root
    elapsed = 0.0

    def replay(completed):
        nonlocal elapsed
        # The first tick supplied the safe point and disarmed first-iteration observation.
        for _ in range(completed, window.first):
            root.run()
        started = time.perf_counter()
        for _ in range(window.first, window.last):
            root.run()
        elapsed = time.perf_counter() - started

    adapter.reset()
    adapter.on_tick = replay
    try:
        adapter.advance("tick", 1)
    finally:
        adapter.on_tick = None
    with adapter.safe():
        error = adapter.position()["error"]
        if error:
            raise RuntimeError(error)
        for (path, port), expected in window.samples.items():
            if probe_bytes(adapter, path, port) != expected:
                raise ValueError(f"{path}.{port} differs at tick {window.last} after the bare replay")
    return (window.last - window.first) / elapsed


def mine(session, **fields):
    """Return a request that changes the model, naming the attachment the bench is measuring."""
    return {**fields, "attachment": session.adapter.document()["attachment"]}


def attached(session, seconds, probes, clients=None):
    """Measure a free-running interval with the given clients polling."""
    adapter = session.adapter
    prepare(adapter)
    running = Clients(*clients) if clients else None
    adapter.run(True)
    try:
        window = measure_window(adapter, seconds, probes)
    finally:
        adapter.run(False)
        totals = running.stop() if running else []
    return window, totals


def stepped(session, seconds, probes, clients):
    """Measure the interval while an HTTP client asks for one tick at a time."""
    adapter = session.adapter
    prepare(adapter)
    running = Clients(*clients)
    try:
        window = measure_window(adapter, seconds, probes)
    finally:
        totals = running.stop()
    return window, totals


def measure(name, seconds, rounds):
    """Return the labelled ratios for one model: {label: [(ratio, client totals), ...]}."""
    session = Session(NumpyFrameAdapter(build_model(name), name))
    server = InspectionServer(0, session)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    address = server.server_address
    probes = stream_probes(session)
    # Named once: the bench's clients step this attachment, and their polls carry their own cursor.
    watch = mine(session, probes=probes, inspect=probes[0]["path"])

    def polling(count):
        return (address, count, 30, "/api/observe", watch)

    def traced(run):
        def wrapped():
            session.trace(mine(session, on=True))
            try:
                return run()
            finally:
                session.trace(mine(session, on=False))

        return wrapped

    def recording():
        with tempfile.TemporaryDirectory() as directory:
            session.record(mine(session, on=True, path=directory))
            try:
                return attached(session, seconds, probes)
            finally:
                session.record(mine(session, on=False))

    conditions = {
        "Attached, nobody watching": lambda: attached(session, seconds, probes),
        f"{len(probes)} probes at 30 Hz, one client": lambda: attached(session, seconds, probes, polling(1)),
        f"{len(probes)} probes at 30 Hz, three clients": lambda: attached(session, seconds, probes, polling(3)),
        "Call tracing on, nobody watching": traced(lambda: attached(session, seconds, probes)),
        f"Call tracing on, {len(probes)} probes at 30 Hz, one client": traced(
            lambda: attached(session, seconds, probes, polling(1))
        ),
        "One client asks for one tick at a time": lambda: stepped(
            session, seconds, probes, (address, 1, 0, "/api/advance", watch)
        ),
        "Recording every output": recording,
    }
    results = {label: [] for label in conditions}
    baselines = []
    try:
        for _ in range(rounds):
            for label, run in conditions.items():
                window, totals = run()
                baseline = bare(session.adapter, window)
                rate = (window.last - window.first) / window.elapsed
                baselines.append(baseline)
                results[label].append((rate / baseline, totals))
    finally:
        server.shutdown()
        server.server_close()
        session.adapter.close()
    return results, baselines, len(session.adapter.blocks)


def main():
    """Print one table per example model."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seconds", type=float, default=1.0)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--models", nargs="+", default=["ber", "ddc"])
    args = parser.parse_args()
    for name in args.models:
        results, baselines, blocks = measure(name, args.seconds, args.rounds)
        base = statistics.median(baselines)
        print(
            f"\n{name}: {blocks} blocks, bare {base:.0f} ticks/s ({1e6 / base:.0f} µs per tick), "
            f"bare spread {100 * min(baselines) / base:.0f}..{100 * max(baselines) / base:.0f}% of its median; "
            f"median of {args.rounds} rounds of {args.seconds:g} s"
        )
        print(f"  {'condition':<52} {'of bare':>8} {'spread':>14} {'updates/s per client':>22} {'kB/update':>10}")
        for label, samples in results.items():
            ratios = [ratio for ratio, _ in samples]
            totals = [total for _, clients in samples for total in clients]
            updates = statistics.median(t["updates"] / t["seconds"] for t in totals) if totals else None
            size = statistics.median(t["bytes"] / max(1, t["updates"]) / 1024 for t in totals) if totals else None
            print(
                f"  {label:<52} {100 * statistics.median(ratios):7.1f}% "
                f"{100 * min(ratios):6.1f}..{100 * max(ratios):5.1f}% "
                f"{'' if updates is None else f'{updates:.1f}':>22} {'' if size is None else f'{size:.1f}':>10}"
            )


if __name__ == "__main__":
    main()
