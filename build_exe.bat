@echo off
chcp 65001 >nul
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" "build_exe.py" %*
) else (
    python "build_exe.py" %*
)
exit /b %ERRORLEVEL%
