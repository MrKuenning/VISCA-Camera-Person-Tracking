@echo off
setlocal
cd /d "%~dp0"

if not exist "venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found.
    echo Please run install.bat first to set up the required libraries.
    pause
    exit /b 1
)

echo Starting VISCA Speaker Tracking...
"venv\Scripts\python.exe" src\app.py

if errorlevel 1 (
    echo.
    echo [ERROR] Application exited with an error.
    pause
)
