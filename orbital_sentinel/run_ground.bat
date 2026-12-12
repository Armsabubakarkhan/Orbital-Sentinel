@echo off
REM Base station window for the second laptop. Run run_demo.bat once first so the packages are installed.
cd /d "%~dp0"
call .venv\Scripts\activate.bat
python main.py --ground %*
