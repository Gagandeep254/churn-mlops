@echo off
REM Starts ONLY the Streamlit app in standalone mode (model loaded directly, no API needed).
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] .venv not found. Run setup.bat first.
    pause
    exit /b 1
)
echo Opening http://localhost:8501  -  close this window to stop the app.
".venv\Scripts\python.exe" -m streamlit run app/streamlit_app.py --server.port 8501
pause
