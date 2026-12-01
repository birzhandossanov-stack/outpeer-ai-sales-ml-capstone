@echo off
setlocal
cd /d "%~dp0"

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
    echo Install Python and run this file again.
    pause
    exit /b 1
)

echo [1/4] Installing pinned project dependencies...
"%VENV_PY%" -m pip install --upgrade pip
if errorlevel 1 goto :error
"%VENV_PY%" -m pip install -r requirements.txt
if errorlevel 1 goto :error

echo [2/4] Building an isolated synthetic demo dataset...
"%VENV_PY%" -m src.build_training_v2 --output data\demo_training_v2_synthetic.csv
if errorlevel 1 goto :error

echo [3/4] Training the demo model in models\demo...
"%VENV_PY%" -m src.train data\demo_training_v2_synthetic.csv --output-dir models\demo --demo
if errorlevel 1 goto :error

echo [4/4] Starting the Streamlit demo...
"%VENV_PY%" -m streamlit run app\streamlit_app.py
if errorlevel 1 goto :error
exit /b 0

:error
echo.
echo Demo setup failed. Read the error above, check internet access and Python installation.
pause
exit /b 1
