@echo off
REM ==========================================================================
REM  One-time setup for Windows: creates .venv and installs all packages.
REM  Double-click this file, or run `setup.bat` from a terminal.
REM ==========================================================================
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python not found. Install Python 3.10+ from https://www.python.org and tick "Add to PATH".
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating virtual environment .venv ...
    python -m venv .venv || (echo [ERROR] Could not create venv & pause & exit /b 1)
)

echo [2/3] Installing packages (first time takes 5-10 minutes) ...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt pytest httpx ruff streamlit evidently seaborn ipykernel
if errorlevel 1 (echo [ERROR] pip install failed - see messages above & pause & exit /b 1)

echo [3/3] Checking data and model ...
if not exist "data\raw\telco_churn.csv" ".venv\Scripts\python.exe" -m src.data_ingestion
if not exist "models\model.joblib" (
    echo No trained model found - training now, about 5 minutes ...
    ".venv\Scripts\python.exe" -m src.train --n-trials 10
)

echo.
echo ============================================================
echo  Setup complete!  Now double-click start.bat
echo ============================================================
pause
