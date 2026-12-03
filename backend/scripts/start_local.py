"""Windows desktop launcher used by start.bat."""
import http.client
import json
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import webbrowser

ROOT = Path(__file__).resolve().parents[2]
GATE = Path(r"I:\JingjingTTS\server\tts_gate.py")
HOST = "127.0.0.1"


def listening(port):
    try:
        with socket.create_connection((HOST, port), timeout=0.5):
            return True
    except OSError:
        return False


def read_health(port):
    conn = http.client.HTTPConnection(HOST, port, timeout=1)
    try:
        conn.request("GET", "/health")
        response = conn.getresponse()
        if response.status == 200:
            body = json.loads(response.read(8192))
            if isinstance(body, dict) and body.get("ok") is True:
                return body
    except (OSError, ValueError, http.client.HTTPException):
        pass
    finally:
        conn.close()
    return {}


def wait_ready(port, timeout=40):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if "mode_epoch" in read_health(port):
            return True
        time.sleep(0.25)
    return False


def launch(argv, cwd):
    subprocess.Popen(argv, cwd=cwd, creationflags=subprocess.CREATE_NO_WINDOW)


def prepare_gate():
    if not GATE.is_file():
        return
    if listening(9880):
        if read_health(9880).get("gate") is not True:
            print("9880 端口已被占用，未能确认是语音门房。可在「演示与调试」查看语音状态。")
        return
    gate_root = GATE.parents[1]
    gate_python = gate_root / "GPT-SoVITS/.venv/Scripts/python.exe"
    try:
        launch([str(gate_python) if gate_python.is_file() else sys.executable,
                "-X", "utf8", str(GATE), "--warmup"], gate_root)
    except OSError:
        print("本地语音门房未能启动，仍可使用文字对话。")


def main():
    prepare_gate()
    if not listening(8765):
        launch([sys.executable, "-m", "uvicorn", "app.main:app", "--host", HOST, "--port", "8765",
                "--workers", "1"], ROOT / "backend")
    if not wait_ready(8765):
        print("对话服务未就绪，请检查后端依赖和 8765 端口。")
        return 1
    if not listening(5173):
        frontend = ROOT / "frontend"
        launch([shutil.which("node.exe") or "node", str(frontend / "node_modules/vite/bin/vite.js"),
                "--host", HOST, "--port", "5173", "--strictPort"], frontend)
    if not wait_ready(5173):
        print("网页未连接到对话服务，请检查前端依赖和 5173 端口。")
        return 1
    webbrowser.open("http://127.0.0.1:5173")
    return 0


if __name__ == "__main__":
    sys.exit(main())
