"""Check that the Workbench server is local, read-only and limited to its page."""

import http.client
import json
import threading
import urllib.request

import pytest

from examples.time_domain import FRAME_LENGTH, RATE, TimeDomain
from graphion import Ctx, SetupError
from workbench import server, show, structure_document
from workbench.__main__ import EXAMPLES, example_models, main


@pytest.fixture(scope="module")
def model():
    model = TimeDomain()
    model.setup(Ctx(rate=RATE, n=FRAME_LENGTH, channels=1))
    return model


@pytest.fixture(scope="module")
def page(tmp_path_factory):
    """Stand in for the built page, next to a file the server must never serve."""
    directory = tmp_path_factory.mktemp("workbench")
    (directory / "secret.txt").write_text("outside the page")
    assets = directory / "dist"
    (assets / "assets").mkdir(parents=True)
    (assets / "index.html").write_text("<!doctype html><title>Workbench</title>")
    (assets / "assets" / "page.js").write_text("export {}")
    (assets / "assets" / "notes.bin").write_bytes(b"\x00\x01")
    return assets


@pytest.fixture(scope="module")
def served(model, page):
    # The server keeps no state between requests, so every test can share one.
    bound = server._bind(model, 0, page)
    thread = threading.Thread(target=bound.serve_forever, kwargs={"poll_interval": 0.01})
    thread.start()
    yield bound
    bound.shutdown()
    thread.join()
    bound.server_close()


def request(served, method, target, host=None):
    """Send the request target exactly as written, so the client cannot tidy a path."""
    connection = http.client.HTTPConnection(*served.server_address, timeout=5)
    try:
        connection.putrequest(method, target, skip_host=True)
        connection.putheader("Host", f"127.0.0.1:{served.server_address[1]}" if host is None else host)
        connection.endheaders()
        response = connection.getresponse()
        return response.status, dict(response.getheaders()), response.read()
    finally:
        connection.close()


def test_server_listens_on_loopback_only(served):
    address, port = served.server_address
    assert address == "127.0.0.1"
    assert port > 0


def test_document_is_the_structure_at_bind_time(served, model, monkeypatch):
    expected = structure_document(model)
    # A later change to the model cannot reach a page that is already served.
    monkeypatch.setattr(server, "structure_document", None)
    status, headers, body = request(served, "GET", "/structure.json")
    assert status == 200
    assert headers["Content-Type"] == "application/json"
    assert headers["Cache-Control"] == "no-store"
    assert json.loads(body) == expected


def test_page_and_its_files_are_served_with_their_types(served, page):
    for target, name, content_type in [
        ("/", "index.html", "text/html; charset=utf-8"),
        ("/index.html", "index.html", "text/html; charset=utf-8"),
        ("/assets/page.js", "assets/page.js", "text/javascript; charset=utf-8"),
        ("/assets/page.js?v=1", "assets/page.js", "text/javascript; charset=utf-8"),
        ("/assets/notes.bin", "assets/notes.bin", "application/octet-stream"),
    ]:
        status, headers, body = request(served, "GET", target)
        assert (status, body) == (200, (page / name).read_bytes()), target
        assert headers["Content-Type"] == content_type
        assert headers["Content-Length"] == str(len(body))
        assert headers["X-Content-Type-Options"] == "nosniff"
        assert headers["Cross-Origin-Resource-Policy"] == "same-origin"
        assert "script-src 'self'" in headers["Content-Security-Policy"]


@pytest.mark.parametrize(
    "target",
    [
        "/secret.txt",
        "/../secret.txt",
        "/assets/../../secret.txt",
        "/%2e%2e/secret.txt",
        "/..%2fsecret.txt",
        "/assets/..\\..\\secret.txt",
        "//secret.txt",
        "/assets",
        "/assets/",
        "/structure.json/",
        "/STRUCTURE.JSON",
        "structure.json",
        "http://127.0.0.1/structure.json",
        "*",
    ],
)
def test_paths_outside_the_page_are_not_found(served, target):
    status, _, body = request(served, "GET", target)
    assert status == 404
    assert b"outside the page" not in body


@pytest.mark.parametrize("method", ["HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
def test_other_methods_are_refused(served, method):
    for target in ("/", "/structure.json"):
        status, headers, body = request(served, method, target)
        assert status == 405
        assert headers["Allow"] == "GET"
        assert body == b""


def test_unknown_methods_are_refused(served):
    for method in ("TRACE", "CONNECT", "BREW"):
        status, _, _ = request(served, method, "/structure.json")
        assert status == 501


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost:8000", "LOCALHOST"])
def test_loopback_host_names_are_accepted(served, host):
    assert request(served, "GET", "/structure.json", host=host)[0] == 200


@pytest.mark.parametrize(
    "host", ["example.com", "example.com:80", "127.0.0.1.example.com", "localhost.example.com", ""]
)
def test_other_host_names_are_refused(served, host):
    status, _, body = request(served, "GET", "/structure.json", host=host)
    assert status == 403
    assert b"schema_version" not in body


def test_missing_host_is_refused(served):
    connection = http.client.HTTPConnection(*served.server_address, timeout=5)
    try:
        connection.putrequest("GET", "/structure.json", skip_host=True)
        connection.endheaders()
        assert connection.getresponse().status == 403
    finally:
        connection.close()


def test_unbuilt_page_is_reported_before_listening(model, tmp_path):
    with pytest.raises(FileNotFoundError, match="just workbench-build"):
        server._bind(model, 0, tmp_path)


def test_page_skips_linked_files_and_directories(tmp_path):
    assets = tmp_path / "dist"
    assets.mkdir()
    (assets / "index.html").write_text("<title>Workbench</title>")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "page.js").write_text("outside the page")
    (assets / "linked.js").symlink_to(outside / "page.js")
    (assets / "linked").symlink_to(outside, target_is_directory=True)
    assert set(server._page_resources(assets)) == {"/", "/index.html"}


@pytest.mark.parametrize("linked", ["directory", "index", "dangling index"])
def test_page_identifies_the_symbolic_link(page, tmp_path, linked):
    assets = tmp_path / "dist"
    if linked == "directory":
        link = assets
        link.symlink_to(page, target_is_directory=True)
    else:
        assets.mkdir()
        link = assets / "index.html"
        link.symlink_to(page / "index.html" if linked == "index" else tmp_path / "missing")
    with pytest.raises(FileNotFoundError, match="symbolic link") as error:
        server._page_resources(assets)
    assert f"{link} is a symbolic link" in str(error.value)


def test_show_requires_setup(page, monkeypatch):
    monkeypatch.setattr(server, "ASSETS", page)
    with pytest.raises(SetupError, match="successful setup"):
        show(TimeDomain(), open_browser=False)


def test_show_serves_before_it_opens_the_browser_and_stops_on_interrupt(model, page, monkeypatch, capsys):
    opened = []

    def browse(url):
        # A terminal browser blocks here until it has loaded the page and been closed.
        with urllib.request.urlopen(url + "structure.json", timeout=5) as response:
            opened.append((url, json.load(response)))
        raise KeyboardInterrupt

    monkeypatch.setattr(server, "ASSETS", page)
    monkeypatch.setattr(server.webbrowser, "open", browse)
    show(model)
    ((url, document),) = opened
    assert url.startswith("http://127.0.0.1:")
    assert url in capsys.readouterr().out
    assert document == structure_document(model)
    with pytest.raises(OSError):
        urllib.request.urlopen(url, timeout=5)


def test_show_without_a_browser_waits_for_the_interrupt(model, page, monkeypatch):
    waited = []

    def interrupt(thread):
        waited.append(thread.is_alive())
        raise KeyboardInterrupt

    monkeypatch.setattr(server, "ASSETS", page)
    monkeypatch.setattr(server.webbrowser, "open", lambda url: pytest.fail("opened a browser"))
    monkeypatch.setattr(server, "_wait", interrupt)
    show(model, open_browser=False)
    assert waited == [True]


def test_launcher_names_match_the_exported_examples():
    assert tuple(name for name, _ in example_models()) == EXAMPLES


def test_launcher_shows_the_named_example(monkeypatch):
    calls = []
    monkeypatch.setattr("workbench.__main__.show", lambda root, **options: calls.append((root, options)))
    assert main(["ddc", "--port", "8123", "--no-browser"]) == 0
    assert main(["time-domain"]) == 0
    (ddc, first), (time_domain, second) = calls
    assert type(ddc).__name__ == "Testbench"
    assert first == {"port": 8123, "open_browser": False}
    assert isinstance(time_domain, TimeDomain)
    assert second == {"port": 0, "open_browser": True}


@pytest.mark.parametrize(
    "arguments",
    [
        [],
        ["ddc", "--export", "out"],
        ["unknown"],
        ["ddc", "--port", "70000"],
        ["ddc", "--port", "-1"],
        ["--export", "out", "--port", "8123"],
        ["--export", "out", "--no-browser"],
    ],
)
def test_launcher_needs_exactly_one_action(arguments, capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(arguments)
    assert exit_info.value.code == 2
    assert "usage:" in capsys.readouterr().err


def test_launcher_reports_an_unbuilt_page(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(server, "ASSETS", tmp_path)
    with pytest.raises(SystemExit) as exit_info:
        main(["ddc", "--no-browser"])
    assert exit_info.value.code == 2
    message = capsys.readouterr().err
    assert "Cannot find the built Workbench page" in message
    assert "uv run --locked just workbench-sync" in message
    assert "uv run --locked just workbench-build" in message
    assert "symbolic link" not in message
