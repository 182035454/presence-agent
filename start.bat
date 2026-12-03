@echo off
setlocal
chcp 65001 >nul
set "PY_CMD=python"
if exist "%~dp0backend\.venv\Scripts\python.exe" set "PY_CMD=%~dp0backend\.venv\Scripts\python.exe"
"%PY_CMD%" -X utf8 "%~dp0backend\scripts\start_local.py"
set "PRESENCE_EXIT=%errorlevel%"
if not "%PRESENCE_EXIT%"=="0" pause
exit /b %PRESENCE_EXIT%
