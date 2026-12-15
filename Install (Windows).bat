@echo off
setlocal
cd /d "%~dp0"

echo ============================================
echo  VISCA Speaker Tracking - Environment Setup
echo ============================================
echo.

python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python was not found in PATH. Please install Python 3.10+ first.
    pause
    exit /b 1
)

if not exist "venv\Scripts\python.exe" (
    echo Creating virtual environment in "venv"...
    python -m venv venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
) else (
    echo Virtual environment "venv" already exists.
)

echo.
echo Upgrading pip...
"venv\Scripts\python.exe" -m pip install --upgrade pip

echo.
echo Installing required packages from requirements.txt...
"venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo [ERROR] Package installation failed.
    pause
    exit /b 1
)

echo.
echo ============================================
echo  Setup complete! Run launch.bat to start.
echo ============================================
pause
