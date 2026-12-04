"""Launcher tests use mock service ports or a short-lived fixture on an ephemeral port."""
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Thread
from unittest.mock import Mock

import pytest

from scripts import start_local


HEALTH = {"ok": True, "mode": "private", "mode_epoch": 2, "provider_mode": "replay",
          "tts_provider": "synthetic", "tts_host": "offline:synthetic"}
PAGE = b"<html><head><title>Presence Agent \xe2\x80\x94 3D</title></head></html>"


@pytest.fixture
def desktop(monkeypatch, tmp_path):
    root = tmp_path / "project"
    (root / "backend").mkdir(parents=True)
    vite = root / "frontend/node_modules/vite/bin/vite.js"
    vite.parent.mkdir(parents=True)
    vite.touch()
    logs = tmp_path / "os-temp"
    logs.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(logs))
    monkeypatch.setattr(start_local, "ROOT", root)
    for name in ("JINGJING_GATE_PATH", "TTS_PROVIDER", "TTS_BASE_URL", "STT_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(start_local, "listening", lambda port: False)
    monkeypatch.setattr(start_local, "read_health", lambda port: HEALTH.copy())
    monkeypatch.setattr(start_local, "read_body", lambda port, path: PAGE if path == "/" else b"", raising=False)
    child = Mock()
    child.poll.return_value = None
    child.wait.side_effect = subprocess.TimeoutExpired("fixture", 1)
    popen = Mock(return_value=child)
    browser = Mock()
    monkeypatch.setattr(start_local.subprocess, "Popen", popen)
    monkeypatch.setattr(start_local.webbrowser, "open", browser)
    return vite, popen, browser, logs


def test_missing_vite_fails_before_spawning_or_waiting(desktop, monkeypatch, capsys):
    vite, popen, browser, _ = desktop
    vite.unlink()
    wait = Mock(return_value=True)
    monkeypatch.setattr(start_local, "wait_ready", wait)
    assert start_local.main() != 0
    assert "npm ci" in capsys.readouterr().out
    wait.assert_not_called()
    popen.assert_not_called()
    browser.assert_not_called()


@pytest.mark.parametrize("port", [8765, 5173])
def test_foreign_listener_is_reported_without_waiting_or_launching(desktop, monkeypatch, capsys, port):
    _, popen, browser, _ = desktop
    monkeypatch.setattr(start_local, "listening", lambda p: p == port)
    monkeypatch.setattr(start_local, "read_health", lambda p: {"ok": True, "mode_epoch": 1})
    monkeypatch.setattr(start_local, "read_body", lambda p, path: b"<title>Some other app</title>", raising=False)
    wait = Mock(return_value=True)
    monkeypatch.setattr(start_local, "wait_ready", wait)
    assert start_local.main() != 0
    message = capsys.readouterr().out
    assert str(port) in message and "占用" in message
    popen.assert_not_called()
    wait.assert_not_called()
    browser.assert_not_called()


def test_reuses_presence_only_after_checking_both_services(desktop, monkeypatch):
    _, popen, browser, _ = desktop
    monkeypatch.setattr(start_local, "listening", lambda port: port in (8765, 5173))
    page = Mock(return_value=PAGE)
    health = Mock(return_value=HEALTH)
    monkeypatch.setattr(start_local, "read_body", page, raising=False)
    monkeypatch.setattr(start_local, "read_health", health)
    assert start_local.main() == 0
    assert (5173, "/") in [c.args for c in page.call_args_list]
    assert {c.args[0] for c in health.call_args_list} >= {8765, 5173}
    popen.assert_not_called()
    browser.assert_called_once_with("http://127.0.0.1:5173")


@pytest.mark.parametrize("gate_kind", ["unset", "missing", "configured"])
def test_optional_jingjing_gate_uses_environment_path(desktop, monkeypatch, tmp_path, capsys, gate_kind):
    vite, popen, browser, logs = desktop
    gate = tmp_path / "voice app/server/tts_gate.py"
    if gate_kind != "unset":
        monkeypatch.setenv("JINGJING_GATE_PATH", str(gate))
    if gate_kind == "configured":
        gate.parent.mkdir(parents=True)
        gate.touch()
    monkeypatch.setattr(start_local, "read_health", lambda p: {**HEALTH, "tts_provider": "jingjing",
                                                               "tts_host": "127.0.0.1:9880"})
    assert start_local.main() == 0
    calls = popen.call_args_list
    assert any(str(vite) in c.args[0] for c in calls)
    assert any("app.main:app" in c.args[0] for c in calls)
    assert all(Path(c.kwargs["stderr"].name).parent == logs for c in calls)
    gate_calls = [c for c in calls if "--warmup" in c.args[0]]
    if gate_kind == "configured":
        assert len(gate_calls) == 1 and gate_calls[0].args[0][-2:] == [str(gate), "--warmup"]
        assert gate_calls[0].kwargs["cwd"] == gate.parents[1]
    else:
        assert not gate_calls and "JINGJING_GATE_PATH" in capsys.readouterr().out
    browser.assert_called_once()


def test_no_gate_prompt_for_default_replay(desktop, capsys):
    _, popen, _, _ = desktop
    assert start_local.main() == 0
    assert len(popen.call_args_list) == 2
    assert "JINGJING_GATE_PATH" not in capsys.readouterr().out


def test_stt_alone_can_require_the_default_local_gate(desktop, monkeypatch, capsys):
    _, popen, _, _ = desktop
    monkeypatch.setenv("STT_BASE_URL", "http://localhost:9880/v1")
    assert start_local.main() == 0
    assert len(popen.call_args_list) == 2
    assert "JINGJING_GATE_PATH" in capsys.readouterr().out


def test_ready_gate_does_not_require_a_launcher_path(desktop, monkeypatch, capsys):
    _, popen, _, _ = desktop
    monkeypatch.setattr(start_local, "listening", lambda p: p == 9880)
    monkeypatch.setattr(start_local, "read_health", lambda p: {"ok": True, "gate": True} if p == 9880 else
                        {**HEALTH, "tts_provider": "jingjing", "tts_host": "localhost:9880"})
    assert start_local.main() == 0
    assert len(popen.call_args_list) == 2
    assert "JINGJING_GATE_PATH" not in capsys.readouterr().out


def test_existing_page_with_disconnected_proxy_does_not_open(desktop, monkeypatch, capsys):
    _, popen, browser, _ = desktop
    monkeypatch.setattr(start_local, "listening", lambda p: p in (8765, 5173))
    monkeypatch.setattr(start_local, "read_health", lambda p: {} if p == 5173 else HEALTH)
    assert start_local.main() != 0
    assert "代理" in capsys.readouterr().out
    popen.assert_not_called()
    browser.assert_not_called()


def test_occupied_gate_is_not_replaced(desktop, tmp_path, monkeypatch, capsys):
    _, popen, _, _ = desktop
    gate = tmp_path / "server" / "tts_gate.py"
    gate.parent.mkdir()
    gate.touch()
    monkeypatch.setenv("JINGJING_GATE_PATH", str(gate))
    monkeypatch.setattr(start_local, "listening", lambda p: p == 9880)
    monkeypatch.setattr(start_local, "read_health", lambda p: {} if p == 9880 else
                        {**HEALTH, "tts_provider": "jingjing", "tts_host": "127.0.0.1:9880"})
    assert start_local.main() == 0
    assert len(popen.call_args_list) == 2
    message = capsys.readouterr().out
    assert "9880" in message and "占用" in message


@pytest.mark.parametrize("where", ["uvicorn", "vite", "missing_exe"])
def test_early_child_failure_reports_its_system_temp_stderr(desktop, monkeypatch, capsys, where):
    _, popen, browser, logs = desktop
    monkeypatch.setattr(start_local, "listening", lambda p: where == "vite" and p == 8765)
    def fail(argv, **kwargs):
        if where == "missing_exe":
            raise FileNotFoundError("fixture cannot spawn")
        kwargs["stderr"].write(b"fixture child stderr\n")
        child = Mock()
        child.poll.return_value = 7
        return child
    popen.side_effect = fail
    monkeypatch.setattr(start_local.time, "sleep", lambda _: pytest.fail("dead child entered readiness wait"))
    assert start_local.main() != 0
    expected = b"fixture cannot spawn" if where == "missing_exe" else b"fixture child stderr"
    files = list(logs.glob("*.log"))
    assert len(files) == 1 and expected in files[0].read_bytes()
    assert str(files[0]) in capsys.readouterr().out
    browser.assert_not_called()


def test_gate_child_failure_is_nonfatal_and_points_to_log(desktop, monkeypatch, tmp_path, capsys):
    _, popen, browser, logs = desktop
    gate = tmp_path / "server/tts_gate.py"
    gate.parent.mkdir()
    gate.touch()
    monkeypatch.setenv("JINGJING_GATE_PATH", str(gate))
    monkeypatch.setattr(start_local, "listening", lambda p: p in (8765, 5173))
    monkeypatch.setattr(start_local, "read_health", lambda p: {**HEALTH, "tts_provider": "jingjing",
                                                               "tts_host": "127.0.0.1:9880"})
    child = Mock()
    child.poll.return_value = child.wait.return_value = 2
    popen.return_value = child
    assert start_local.main() == 0
    log, = logs.glob("*.log")
    message = capsys.readouterr().out
    assert "门房" in message and str(log) in message
    browser.assert_called_once()


def test_real_stderr_survives_the_child_exiting(tmp_path, monkeypatch):
    work = tmp_path / "project"
    logs = tmp_path / "system-temp"
    work.mkdir()
    logs.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(logs))
    child, log = start_local.launch(8765, [sys.executable, "-I", "-B", "-c",
                                          "import sys; sys.stderr.write('fixture startup error'); sys.exit(7)"], work)
    assert child.wait(timeout=5) == 7
    assert Path(log).parent == logs
    assert Path(log).read_bytes() == b"fixture startup error"
    assert not list(work.iterdir())


def test_wait_reads_presence_health_on_a_temporary_port():
    paths = []
    replies = iter([b"<html></html>", b'{"ok":true,"gate":true}',
                    b'{"ok":true,"mode":"private","mode_epoch":2,"provider_mode":"replay"}'])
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
