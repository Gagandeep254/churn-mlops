@echo off
REM ==========================================================================
REM  Starts the API, the Streamlit UI and the MLflow dashboard, each in its
REM  own window, then opens them in the browser. Close a window to stop it.
REM ==========================================================================
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] .venv not found. Run setup.bat first.
    pause
    exit /b 1
)

set PY=%~dp0.venv\Scripts\python.exe

start "Churn API  (http://localhost:8000/docs)" cmd /k ""%PY%" -m uvicorn api.main:app --port 8000"
start "Churn UI   (http://localhost:8501)"      cmd /k ""%PY%" -m streamlit run app/streamlit_app.py --server.port 8501 --server.headless true"
start "MLflow     (http://localhost:5000)"      cmd /k ""%PY%" -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000"

echo Waiting for the services to start ...
REM Full path so Git's "timeout" command can't shadow the Windows one.
"%SystemRoot%\System32\timeout.exe" /t 15 /nobreak >nul

start "" http://localhost:8501
start "" http://localhost:8000/docs
start "" http://localhost:5000

echo.
echo  Streamlit UI : http://localhost:8501
echo  API docs     : http://localhost:8000/docs
echo  MLflow       : http://localhost:5000
echo.
echo  Close the three black windows to stop everything.
pause
