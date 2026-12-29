"""HTTP transport for the inspection session, and the spike's command line.

    python -m spikes.inspection.server --model ddc
    python -m spikes.inspection.server --model my_package.my_module:build
    python -m spikes.inspection.server --replay spikes/inspection/recordings/<name>
    python -m spikes.inspection.server --sweep --stop 4 --bit-cap 200000

The transport only maps URLs to session calls. Standard library and NumPy only.
A script that has built and set up its own model serves it with ``serve(root)``.

Observations travel as one binary body (see wire.py); the document, values and
errors are JSON. Connections are kept alive, because a client polls many times
a second and a new connection each time would mean a new thread each time in
the model's own process.
"""

import argparse
import json
import threading
import time
from contextlib import contextmanager, suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from spikes.inspection import wire
from spikes.inspection.adapter import Pending, Stale
from spikes.inspection.session import Session

HERE = Path(__file__).resolve().parent
STATIC = HERE.parent / "maxgraph"
CONTENT_TYPES = {".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".map": "application/json"}


class InspectionServer(ThreadingHTTPServer):
    """Keep the session with the listening socket so embedded servers can coexist."""

    def __init__(self, port, session):
        self.session = session
        super().__init__(("127.0.0.1", port), Handler)


class Handler(BaseHTTPRequestHandler):
    """Static files for the page and a small API over the session."""

    server: InspectionServer
    # HTTP/1.1 keeps the connection open between polls; every response below states its length.
    protocol_version = "HTTP/1.1"
    # Headers and body leave as separate small writes; without this the second waits on the first's ACK.
    disable_nagle_algorithm = True

    def log_message(self, format, *args):
        """Keep the console quiet; polls arrive many times a second."""

    def _json(self, payload, status=200):
        body = json.dumps(payload, allow_nan=False, default=str).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _observation(self, observation):
        if observation is None:
            # Nothing newer than the client's ``since``: no body, and nothing was copied or encoded for it.
            self.send_response(204)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        parts = wire.parts(observation)
        length = sum(len(part) for part in parts)
        head = f"HTTP/1.1 200 OK\r\nContent-Type: {wire.CONTENT_TYPE}\r\nContent-Length: {length}\r\n\r\n"
        # One system call for the whole response, frames taken straight from the snapshot.
        # Every separate write releases the interpreter lock and then has to win it back from
        # the model thread; measured, that hand-over costs the model more than the work itself.
        buffers = [head.encode(), *parts]
        sent = self.connection.sendmsg(buffers)
        if sent < len(head) + length:
            # The socket took only part of it; finish with what is left.
            self.connection.sendall(b"".join(buffers)[sent:])

    def _guarded(self, call, send=None):
        try:
            result = call()
        except Stale as error:
            # The client is showing another attachment: it fetches the current document; nothing was done.
            return self._json({"error": str(error), "stale": True, "attachment": error.current}, 409)
        except Pending as error:
            # Nothing attached yet; the client asks again.
            return self._json({"error": str(error), "pending": True}, 503)
        except Exception as error:  # A spike reports every failure to the page rather than dropping the request.
            return self._json({"error": f"{type(error).__name__}: {error}"}, 400)
        return (send or self._json)(result)

    def do_GET(self):
        """Serve the page, its bundle and read-only queries."""
        url = urlparse(self.path)
        query = {key: values[0] for key, values in parse_qs(url.query).items()}
        if url.path == "/api/document":
            return self._guarded(self.server.session.document)
        if url.path == "/api/history":
            return self._guarded(self.server.session.events)
        if url.path == "/api/value":
            return self._guarded(
                lambda: self.server.session.value(query["path"], query["name"], query.get("attachment"))
            )
        if url.path == "/api/reference":
            probe = {"path": query["path"], "port": query["port"], "channel": int(query.get("channel", 0))}
            return self._guarded(lambda: self.server.session.reference(probe, query.get("view", "time")))
        relative = "index.html" if url.path == "/" else url.path.lstrip("/")
        target = (STATIC / relative).resolve()
        if not target.is_relative_to(STATIC) or not target.is_file() or target.suffix not in CONTENT_TYPES:
            return self._json({"error": "not found"}, 404)
        body = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", CONTENT_TYPES[target.suffix])
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)
        return None

    def do_POST(self):
        """Dispatch one session operation."""
        length = int(self.headers.get("Content-Length") or 0)
        request = json.loads(self.rfile.read(length) or b"{}")
        session = self.server.session
        actions = {
            "/api/observe": session.observe,
            "/api/advance": session.advance,
            "/api/run": session.run,
            "/api/reset": session.reset,
            "/api/seek": session.seek,
            "/api/trace": session.trace,
            "/api/control": session.control,
            "/api/record": session.record,
        }
        action = actions.get(urlparse(self.path).path)
        if action is None:
            return self._json({"error": "not found"}, 404)
        return self._guarded(lambda: action(request), self._observation)


def sweep_host(args):
    """Return a host adapter and the thread that runs the BER sweep into it.

    The sweep keeps its own thread, loop and callback timing; the server only
    reads what the callback published. When the sweep ends, the final
    snapshot keeps being served.
    """
    import numpy as np

    from examples.ber.ber_tb import sweep
    from spikes.inspection.host import HostAdapter, ber_progress

    adapter = HostAdapter("ber sweep")
    points = np.arange(args.start, args.stop + args.step * 1e-9, args.step)

    def run():
        try:
            # Lets a page be opened first, to watch it wait for the host's first root. Inside the
            # try, so even a failure here is reported to clients rather than ending the thread silently.
            time.sleep(args.delay)
            results = sweep(
                points,
                error_target=args.error_target,
                bit_cap=args.bit_cap,
                frame_size=args.frame_size,
                seed=args.seed,
                progress=ber_progress(adapter),
            )
        except Exception as error:  # The sweep's failure is reported to clients; the server keeps serving.
            adapter.fail(error)
            print(f"sweep failed: {type(error).__name__}: {error}", flush=True)
            return
        adapter.finish()
        for row in results:
            print(
                f"{row.modulation} {row.ebn0_db:4.1f} dB  BER {row.ber:.3e}  ({row.errors} in {row.bits})", flush=True
            )
        print("sweep ended; serving its final snapshot", flush=True)

    return adapter, threading.Thread(target=run, name="ber-sweep", daemon=True)


def _seconds(text):
    """Parse a duration that cannot be negative."""
    value = float(text)
    if not value >= 0:
        raise argparse.ArgumentTypeError(f"{text} is not a duration; give zero or more seconds")
    return value


def serve_adapter(adapter, label, port=8765, runner=None):
    """Serve one adapter over HTTP until interrupted; ``runner`` is a host's thread, started once listening."""
    with InspectionServer(port, Session(adapter, record_root=HERE / "recordings")) as server:
        print(f"Graphion inspection spike · {label} · http://127.0.0.1:{server.server_port}/", flush=True)
        if runner is not None:
            runner.start()
        with suppress(KeyboardInterrupt):
            server.serve_forever()


@contextmanager
def inspect_host(name, port=8765, *, observe_calls=False):
    """Serve read-only inspection for the lifetime of a script-owned loop.

    Call host.progress(root, label, completed, total) between iterations,
    starting at zero before the first run. Use None for an unknown total.
    With observe_calls=True, each outer root.run() counts as one iteration;
    progress can publish less often. A differing host count discards that
    interval's stamps and trace. A script-owned reset is seen and retires
    earlier evidence; host.note_reset() publishes that at once, and takes
    frame if the script restarts its iteration numbering.
    Snapshots include stamps and the most
    recent iteration's call records. Execution remains script-owned.
    A finite loop can call host.finish() and keep the context open to inspect
    its final publication. Exiting releases the observer and listening socket.
    """
    from spikes.inspection.host import HostAdapter

    host = HostAdapter(name, observe_calls=observe_calls)
    with InspectionServer(port, Session(host)) as server:
        listener = threading.Thread(target=server.serve_forever, name="inspection-http")
        listener.start()
        try:
            print(f"Inspecting {name} at http://127.0.0.1:{server.server_port}/", flush=True)
            yield host
        finally:
            server.shutdown()
            listener.join()
            host.close()


def serve(root, name=None, port=8765, trace=False):
    """Serve a set-up model to the spike UI until interrupted; for a script that built its own model.

    The model then runs only as the page asks: on its own thread, by Run and
    Step. ``name`` is what the page calls it, by default its class.
    """
    from spikes.inspection.adapter import NumpyFrameAdapter

    name = name or type(root).__qualname__
    adapter = NumpyFrameAdapter(root, name)
    try:
        adapter.set_trace(trace)
        serve_adapter(adapter, f"model {name}", port)
    finally:
        adapter.close()


def main():
    """Parse arguments and serve until interrupted."""
    parser = argparse.ArgumentParser(description="Serve a Graphion model, or a recording of one, to the spike UI.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--model",
        default="ddc",
        metavar="MODEL",
        help="an example by name (ber, ddc, unbound), or any set-up model as module:attribute or "
        "path/to/file.py:attribute, where the attribute is the block or a function returning it",
    )
    source.add_argument("--replay", metavar="DIR", help="serve a recording; no model is built")
    source.add_argument(
        "--sweep", action="store_true", help="run the BER sweep and watch it read-only; the sweep owns its loop"
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--trace", action="store_true", help="start with call tracing on")
    sweep = parser.add_argument_group("sweep", "passed to examples.ber.ber_tb.sweep with --sweep")
    sweep.add_argument("--start", type=float, default=0.0, help="first Eb/N0 in dB")
    sweep.add_argument("--stop", type=float, default=8.0, help="last Eb/N0 in dB")
    sweep.add_argument("--step", type=float, default=1.0, help="Eb/N0 step in dB")
    sweep.add_argument("--error-target", type=float, default=1000)
    sweep.add_argument("--bit-cap", type=int, default=10_000_000)
    sweep.add_argument("--frame-size", type=int, default=4096)
    sweep.add_argument("--seed", type=int, default=0)
    sweep.add_argument("--delay", type=_seconds, default=0.0, help="seconds to wait before the sweep starts")
    args = parser.parse_args()
    runner = None
    if args.sweep:
        adapter, runner = sweep_host(args)
        label = "BER sweep, read-only"
    elif args.replay:
        from spikes.inspection.recording import ReplayAdapter

        adapter = ReplayAdapter(args.replay)
        label = f"replay of {adapter.name}"
    else:
        from spikes.inspection.adapter import NumpyFrameAdapter, build_model

        try:
            root = build_model(args.model)
        except ValueError as error:
            # A model that cannot be named or is not set up is the user's to fix, not a crash to read.
            parser.error(str(error))
        adapter = NumpyFrameAdapter(root, args.model)
        adapter.set_trace(args.trace)
        label = f"model {args.model}"
    serve_adapter(adapter, label, args.port, runner)


if __name__ == "__main__":
    main()
