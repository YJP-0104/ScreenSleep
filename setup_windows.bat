@echo off
REM One-click setup for Windows: creates a virtual environment and installs everything.
REM Run from the repo folder:  setup_windows.bat

echo Creating virtual environment in .venv ...
python -m venv .venv
if errorlevel 1 (
    echo Python was not found. Install it from python.org and tick "Add Python to PATH".
    pause
    exit /b 1
)

echo Installing libraries from requirements.txt ...
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt

echo.
echo Done! Next time, activate the environment with:
echo     .venv\Scripts\activate
echo Then start Jupyter with:
echo     jupyter lab
pause
