@echo off
REM Orbital Sentinel launcher for Windows. Needs Python 3.9 to 3.12 on PATH.
cd /d "%~dp0"
if not exist .venv (
  python -m venv .venv || goto :err
  call .venv\Scripts\activate.bat
  python -m pip install --upgrade pip
  pip install -r requirements.txt || goto :err
) else (
  call .venv\Scripts\activate.bat
)
python main.py --selfcheck
echo.
echo Press any key to launch the application (Ctrl+C to cancel)
pause >nul
python main.py %*
goto :eof
:err
echo Setup failed. Check that Python 3.9 to 3.12 is installed and you are online for the first install.
pause
