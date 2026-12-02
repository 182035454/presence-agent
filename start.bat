@echo off
chcp 65001 >nul
set "PY_CMD=python"
if exist "%~dp0backend\.venv\Scripts\python.exe" set "PY_CMD=%~dp0backend\.venv\Scripts\python.exe"
echo 正在启动 Presence Agent 后端 (127.0.0.1:8765)...
start "Presence Backend" cmd /k "cd /d %~dp0backend && "%PY_CMD%" -m uvicorn app.main:app --host 127.0.0.1 --port 8765 --workers 1"
echo 正在启动 Presence Agent 前端 (127.0.0.1:5173)...
start "Presence Frontend" cmd /k "cd /d %~dp0frontend && npm run dev"
timeout /t 4 /nobreak >nul
start "" "http://127.0.0.1:5173"
