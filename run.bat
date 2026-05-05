@echo off
setlocal

cd /d "%~dp0"

if not exist ".venv\Scripts\activate.bat" (
    echo Creating virtual environment...
    python -m venv .venv
)

call ".venv\Scripts\activate.bat"

echo Installing dependencies...
pip install -r requirements.txt
if errorlevel 1 (
    echo Failed to install dependencies.
    exit /b 1
)

echo Training models...
python scripts\train_models.py
if errorlevel 1 (
    echo Model training failed.
    exit /b 1
)

echo Starting FastAPI server in a new window...
start "NEETRankAI API" cmd /k "cd /d %~dp0 && call .venv\Scripts\activate.bat && uvicorn api.main:app --reload"

echo Starting Streamlit app in a new window...
start "NEETRankAI Streamlit" cmd /k "cd /d %~dp0 && call .venv\Scripts\activate.bat && streamlit run frontend\streamlit_app.py"

echo.
echo NEETRankAI is launching...
echo API Docs: http://127.0.0.1:8000/docs
echo Streamlit: http://localhost:8501
echo.
pause
