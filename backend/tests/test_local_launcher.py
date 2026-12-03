from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
from unittest.mock import Mock

from scripts import start_local


def test_starts_gate_in_background_and_opens_only_after_both_checks(monkeypatch, tmp_path):
    gate = tmp_path / "server" / "tts_gate.py"
    gate.parent.mkdir()
    gate.touch()
    monkeypatch.setattr(start_local, "GATE", gate)
    calls = []
    monkeypatch.setattr(start_local, "listening", lambda port: False)
    monkeypatch.setattr(start_local, "launch", lambda argv, cwd: calls.append(("launch", argv, cwd)))
    monkeypatch.setattr(start_local, "wait_ready", lambda port: calls.append(("ready", port)) or True)
    monkeypatch.setattr(start_local.webbrowser, "open", lambda url: calls.append(("open", url)))
    assert start_local.main() == 0
    assert calls[0][1][-2:] == [str(gate), "--warmup"]
    assert [c[1] for c in calls if c[0] == "ready"] == [8765, 5173]
    assert calls[-1] == ("open", "http://127.0.0.1:5173")


def test_occupied_ports_are_reused_and_unready_backend_does_not_open_browser(monkeypatch, tmp_path):
    gate = tmp_path / "tts_gate.py"
    gate.touch()
    monkeypatch.setattr(start_local, "GATE", gate)
    launch, browser = Mock(), Mock()
    monkeypatch.setattr(start_local, "listening", lambda port: True)
    health = Mock(return_value={"ok": True, "gate": True})
    monkeypatch.setattr(start_local, "read_health", health)
    monkeypatch.setattr(start_local, "wait_ready", lambda port: False)
    monkeypatch.setattr(start_local, "launch", launch)
    monkeypatch.setattr(start_local.webbrowser, "open", browser)
    assert start_local.main() != 0
    health.assert_called_once_with(9880)
    launch.assert_not_called()
    browser.assert_not_called()


def test_ready_wait_checks_presence_health_on_a_temporary_port():
    paths = []
    replies = iter([b"<html></html>", b'{"ok":true,"gate":true}', b'{"ok":true,"mode_epoch":2}'])

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            paths.append(self.path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(next(replies))

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            assert start_local.wait_ready(server.server_port, timeout=4)
            assert paths == ["/health"] * 3
        finally:
            server.shutdown()
            thread.join()
