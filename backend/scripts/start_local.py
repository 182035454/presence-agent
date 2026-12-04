"""Windows launcher used by start.bat. Only reuse listeners we can identify."""
import http.client
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlsplit
import webbrowser

ROOT = Path(__file__).resolve().parents[2]
HOST = "127.0.0.1"
BACKEND_PORT, FRONTEND_PORT, GATE_PORT = 8765, 5173, 9880
LABELS = {BACKEND_PORT: "对话服务", FRONTEND_PORT: "网页服务", GATE_PORT: "本地语音门房"}


def listening(port):
    try:
        with socket.create_connection((HOST, port), timeout=0.5):
            return True
    except OSError:
        return False


def read_body(port, path):
    conn = http.client.HTTPConnection(HOST, port, timeout=1)
    try:
        conn.request("GET", path)
        response = conn.getresponse()
        if response.status == 200:
            return response.read(8192)
    except (OSError, http.client.HTTPException):
        pass
    finally:
        conn.close()
    return b""


def read_health(port):
    try:
        body = json.loads(read_body(port, "/health"))
        if isinstance(body, dict) and body.get("ok") is True:
            return body
    except (ValueError, RecursionError):
        pass
    return {}


def presence_health(port):
    body = read_health(port)
    return (body.get("ok") is True and body.get("mode") in ("private", "public")
            and type(body.get("mode_epoch")) is int and "provider_mode" in body)


def presence_page(port):
    # Both dev and preview serve the same title, even while the backend is starting.
    return "<title>Presence Agent —".encode() in read_body(port, "/")


def wait_ready(port, child=None, *, timeout=40):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if child is not None and child.poll() is not None:
            return False
        if presence_health(port) and (port != FRONTEND_PORT or presence_page(port)):
            return True
        time.sleep(0.25)
    return False


def launch(port, argv, cwd):
    try:
        with tempfile.NamedTemporaryFile(prefix=f"presence-{port}-", suffix=".log", delete=False) as log:
            try:
                child = subprocess.Popen(argv, cwd=cwd, stderr=log, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            except OSError as exc:
                log.write(f"{exc}\n".encode("utf-8", errors="replace"))
                print(f"{LABELS[port]}启动失败，请查看日志 {log.name}")
                return None
            return child, log.name
    except OSError:
        print(f"无法在系统临时目录创建{LABELS[port]}的启动日志，请检查临时目录的写入权限。")
        return None


def prepare_gate(health):
    # Only inspect public health metadata and the launcher's process environment.
    path = os.environ.get("JINGJING_GATE_PATH", "").strip()
    gate_hosts = ("localhost:9880", "127.0.0.1:9880", "[::1]:9880")
    try:
        stt_host = urlsplit(os.getenv("STT_BASE_URL", "")).netloc.lower()
    except ValueError:
        stt_host = ""
    required = (health.get("tts_provider") == "jingjing" and health.get("tts_host") in gate_hosts
                or stt_host in gate_hosts)
    if not required and not path:
        return
    if listening(GATE_PORT):
        if read_health(GATE_PORT).get("gate") is not True:
            print("9880 端口已被其他服务占用，未启动语音门房。仍可使用文字对话。")
        return
    if not path or not Path(path).is_file():
        print("未找到本地语音门房，请把环境变量 JINGJING_GATE_PATH 设为 tts_gate.py 的完整路径。已跳过预热，仍可使用文字对话。")
        return
    gate = Path(path).resolve()
    gate_root = gate.parent.parent
    gate_python = gate_root / "GPT-SoVITS/.venv/Scripts/python.exe"
    result = launch(GATE_PORT, [str(gate_python) if gate_python.is_file() else sys.executable,
                                "-X", "utf8", str(gate), "--warmup"], gate_root)
    if result is not None:
        child, log = result
        try:
            code = child.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            print(f"语音门房正在后台启动，预热进度或错误可查看日志 {log}")
        else:
            if code:
                print(f"语音门房启动失败（退出码 {code}），仍可使用文字对话。请查看日志 {log}")


def main():
    frontend = ROOT / "frontend"
    vite = frontend / "node_modules/vite/bin/vite.js"
    if not vite.is_file():
        print("缺少 Vite，请先在 frontend 目录运行 npm ci，再重新启动。")
        return 1

    existing = {port: listening(port) for port in (BACKEND_PORT, FRONTEND_PORT)}
    for port, identify in ((BACKEND_PORT, presence_health), (FRONTEND_PORT, presence_page)):
        if existing[port] and not identify(port):
            print(f"{port} 端口已被占用，未识别到 Presence {LABELS[port]}。请检查占用端口的程序后再试。")
            return 1

    services = (
        (BACKEND_PORT, [sys.executable, "-m", "uvicorn", "app.main:app", "--host", HOST,
                        "--port", str(BACKEND_PORT), "--workers", "1"], ROOT / "backend"),
        (FRONTEND_PORT, [shutil.which("node.exe") or "node", str(vite), "--host", HOST,
                         "--port", str(FRONTEND_PORT), "--strictPort"], frontend),
    )
    for port, argv, cwd in services:
        if existing[port]:
            if port == FRONTEND_PORT and not presence_health(port):
                print(f"已找到 Presence 网页，但 {port} 的 /health 没有连到对话服务，请检查 Vite 代理。")
                return 1
            continue
        result = launch(port, argv, cwd)
        if result is None:
            return 1
        child, log = result
        if not wait_ready(port, child):
            print(f"{LABELS[port]}在 {port} 端口启动失败或未能就绪，请查看日志 {log}")
            return 1

    prepare_gate(read_health(BACKEND_PORT))
    webbrowser.open(f"http://{HOST}:{FRONTEND_PORT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
