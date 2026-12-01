@echo off
rem Starts the HTTP API on http://127.0.0.1:8000 (docs: http://127.0.0.1:8000/docs).
setlocal
cd /d "%~dp0\.."
set "VENV_PY=.venv\Scripts\python.exe"
if not exist "%VENV_PY%" (
    echo Run scripts\setup_windows.bat once first.
    pause
    exit /b 1
)
"%VENV_PY%" -m api
exit /b %errorlevel%
