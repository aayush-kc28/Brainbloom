@echo off
echo.
echo ================================================
echo   BrainBloom -- ML Learning Platform
echo ================================================
echo.

:: Check Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found.
    echo Download from https://www.python.org/downloads/
    echo Make sure to check "Add Python to PATH" during install.
    pause
    exit /b
)

:: Create venv if it doesn't exist
if not exist venv (
    echo [1/4] Creating virtual environment...
    python -m venv venv
) else (
    echo [1/4] Virtual environment already exists.
)

:: Activate venv
echo [2/4] Activating virtual environment...
call venv\Scripts\activate

:: Install dependencies
echo [3/4] Installing dependencies...
pip install -r requirements.txt --quiet

:: Train model if best_model.pkl doesn't exist yet
if not exist ml\models\best_model.pkl (
    echo [4/4] Training ML model on Kaggle dataset...
    echo       (This takes 1-2 minutes the first time)
    echo.
    python ml\train.py
) else (
    echo [4/4] Model already trained. Skipping training.
    echo       Delete ml\models\ to retrain from scratch.
)

echo.
echo ================================================
echo   Starting Flask server...
echo   Open your browser at: http://127.0.0.1:5000
echo   Press Ctrl+C to stop.
echo ================================================
echo.
python app.py

pause
