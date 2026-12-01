@echo off
rem Starts the Streamlit demo without reinstalling or retraining (no internet needed).
setlocal
cd /d "%~dp0\.."
set "VENV_PY=.venv\Scripts\python.exe"
if not exist "%VENV_PY%" goto :nosetup
if not exist "models\demo\classifier.joblib" if not exist "models\classifier.joblib" goto :nosetup
"%VENV_PY%" -m streamlit run app\streamlit_app.py
exit /b %errorlevel%
:nosetup
echo Run scripts\setup_windows.bat once first.
pause
exit /b 1
