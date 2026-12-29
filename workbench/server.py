"""Serve one configured model's structure to the Workbench page on loopback."""

import json
import re
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from graphion import Block

from .structure import structure_document

ADDRESS = "127.0.0.1"
ASSETS = Path(__file__).parent / "web" / "dist"

_CONTENT_TYPES = {
    ".css": "text/css; charset=utf-8",
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".json": "application/json",
    ".svg": "image/svg+xml",
    ".woff2": "font/woff2",
}
# The page loads only its own files. React Flow positions elements with inline styles.
_CONTENT_SECURITY_POLICY = (
    "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; font-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'none'"
)
# A page from another site can point its own host name at this address and read the
# replies as same-origin. Its requests still carry that name, so only loopback names pass.
_LOOPBACK_HOST = re.compile(r"(127\.0\.0\.1|localhost)(:\d+)?", re.IGNORECASE)

type Resources = dict[str, tuple[str, bytes]]


def _page_resources(assets: Path) -> Resources:
    """Read the built page into memory, keyed by request path."""
    index = assets / "index.html"
    for path in (assets, index):
        if path.is_symlink():
            raise FileNotFoundError(
                f"Cannot serve the Workbench because {path} is a symbolic link. Replace the link before rebuilding."
            )
    if not index.is_file():
        raise FileNotFoundError(
            f"Cannot find the built Workbench page at {index}. "
            "Run `uv run --locked just workbench-sync` once, then `uv run --locked just workbench-build`."
        )
    resources: Resources = {}
    # rglob skips linked directories, but is_file alone would follow a linked file.
    for path in sorted(assets.rglob("*")):
        if not path.is_symlink() and path.is_file():
            content_type = _CONTENT_TYPES.get(path.suffix, "application/octet-stream")
            resources["/" + path.relative_to(assets).as_posix()] = (content_type, path.read_bytes())
    resources["/"] = resources["/index.html"]
    return resources


def _handler(resources: Resources) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "GraphionWorkbench"

        def do_GET(self):
            if not _LOOPBACK_HOST.fullmatch(self.headers.get("Host", "")):
                self.send_error(HTTPStatus.FORBIDDEN, "Open the Workbench at its loopback address")
                return
            # Requests are matched against the names read at start, never joined to a
            # directory, so no spelling of a path can reach a file outside the page.
            resource = resources.get(self.path.partition("?")[0])
            if resource is None:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            content_type, body = resource
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy", _CONTENT_SECURITY_POLICY)
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _refuse_method(self):
            self.send_response(HTTPStatus.METHOD_NOT_ALLOWED)
            self.send_header("Allow", "GET")
            self.send_header("Content-Length", "0")
            self.end_headers()

        do_DELETE = do_HEAD = do_OPTIONS = do_PATCH = do_POST = do_PUT = _refuse_method

        def log_message(self, format, *args):
            # The script's terminal belongs to the script. Stay quiet about page loads.
            pass

    return Handler


def _bind(root: Block, port: int, assets: Path) -> ThreadingHTTPServer:
    """Snapshot root's structure and the built page, then listen on loopback."""
    document = json.dumps(structure_document(root), allow_nan=False).encode()
    resources = _page_resources(assets)
    resources["/structure.json"] = (_CONTENT_TYPES[".json"], document)
    return ThreadingHTTPServer((ADDRESS, port), _handler(resources))


def show(root: Block, *, port: int = 0, open_browser: bool = True) -> None:
    """Show a configured model's structure in the browser until interrupted.

    Serve the Workbench page and one structure document, taken when this is called,
    on a loopback port. The server only answers GET and never touches the model
    again. Raise SetupError unless setup has completed, and FileNotFoundError
    until the page has been built.
    """
    server = _bind(root, port, ASSETS)
    url = f"http://{ADDRESS}:{server.server_address[1]}/"
    print(f"Workbench is at {url} until you press Ctrl+C.", flush=True)
    # Serve from another thread. Opening a terminal browser blocks until it exits,
    # and it could never load the page if the server only started afterwards.
    serving = threading.Thread(target=server.serve_forever, daemon=True)
    serving.start()
    try:
        if open_browser:
            webbrowser.open(url)
        _wait(serving)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()


def _wait(thread: threading.Thread) -> None:
    # A join without a timeout can hold back Ctrl+C on some platforms.
    while thread.is_alive():
        thread.join(0.5)
