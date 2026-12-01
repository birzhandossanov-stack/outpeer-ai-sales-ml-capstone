@echo off
rem Starts the Streamlit demo without reinstalling or retraining (no internet needed).
setlocal
cd /d "%~dp0\.."
set "VENV_PY=.venv\Scripts\python.exe"
if not exist "%VENV_PY%" goto :nosetup
"%VENV_PY%" -c "import streamlit, sklearn, yaml, fastapi, pydantic" >nul 2>nul
if errorlevel 1 goto :nosetup
if not exist "models\demo\classifier.joblib" if not exist "models\classifier.joblib" goto :nosetup
echo Opening http://localhost:8501 ... Close this window to stop the demo.
"%VENV_PY%" -m streamlit run app\streamlit_app.py
exit /b %errorlevel%
:nosetup
echo The environment or the demo model is missing or outdated.
echo Run scripts\setup_windows.bat once (internet needed), then start this file again.
pause
exit /b 1
