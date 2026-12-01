@echo off
chcp 65001 >nul
cd /d "%~dp0"

if exist "main.exe" (
    "main.exe" --start %*
) else if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" "main.py" --start %*
) else (
    python "main.py" --start %*
)
exit /b %ERRORLEVEL%
