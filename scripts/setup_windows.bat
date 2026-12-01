@echo off
rem One-time setup for the product demo: venv, pinned dependencies, demo model in models\demo.
rem Does not touch the frozen models\classifier.joblib or the frozen final test.
setlocal
cd /d "%~dp0\.."
set "VENV_PY=.venv\Scripts\python.exe"
if not exist "%VENV_PY%" (
    where py >nul 2>nul
    if not errorlevel 1 (
        py -3.11 -m venv .venv
        if errorlevel 1 py -3.13 -m venv .venv
    )
    if not exist "%VENV_PY%" python -m venv .venv
)
if not exist "%VENV_PY%" (
    echo ERROR: Python 3.11 or 3.13 is required.
    pause
    exit /b 1
)
echo [1/3] Installing pinned dependencies...
"%VENV_PY%" -m pip install -r requirements.txt || goto :error
echo [2/3] Building the synthetic demo dataset...
"%VENV_PY%" -m src.build_training_v2 --output data\demo_training_v2_synthetic.csv || goto :error
echo [3/3] Training the demo model in models\demo...
"%VENV_PY%" -m src.train data\demo_training_v2_synthetic.csv --output-dir models\demo --demo || goto :error
echo Setup complete. Start the demo with scripts\run_demo.bat
pause
exit /b 0
:error
echo Setup failed. Read the error above.
pause
exit /b 1
