@echo off
chcp 65001 >nul
cd /d "%~dp0"

if exist "main.exe" (
    "main.exe" --stop
) else if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" "main.py" --stop
) else (
    python "main.py" --stop
)
exit /b %ERRORLEVEL%
