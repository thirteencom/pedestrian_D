@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Python environment missing. Run setup_env.bat first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -u main.py --show
set "PROJECT_EXIT=%ERRORLEVEL%"
if not "%PROJECT_EXIT%"=="0" echo Run failed. Exit code: %PROJECT_EXIT%
pause
exit /b %PROJECT_EXIT%
