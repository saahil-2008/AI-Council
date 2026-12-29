@echo off
setlocal
cd /d "%~dp0"
python -B -c "import sys; sys.exit(sys.version_info.major != 3)" >nul 2>&1
if errorlevel 1 (
    py -3 -B serve.py --open
) else (
    python -B serve.py --open
)
if errorlevel 1 pause
