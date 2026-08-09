@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo   HE-Medical-Image-Diagnosis  -  Setup
echo ============================================================

echo [1/4] Creating Python virtual environment (.venv) ...
python -m venv .venv
if errorlevel 1 goto :error
call .venv\Scripts\activate.bat

echo [2/4] Installing Python dependencies ...
python -m pip install --upgrade pip
pip install -r requirements.txt
if errorlevel 1 goto :error

echo [3/4] Installing frontend (React) dependencies ...
cd frontend
call npm install
if errorlevel 1 goto :error
cd ..

echo [4/4] Generating report figures ...
call .venv\Scripts\python.exe tools\generate_report.py
if errorlevel 1 goto :error

echo.
echo ============================================================
echo   Setup complete.
echo.
echo   Optional: train the baseline CNN (a few minutes):
echo       python tools\train_model.py
echo
echo   Then start the app:
echo       start.bat
echo ============================================================
goto :eof

:error
echo.
echo ERROR: Setup failed. See the messages above.
cd /d "%~dp0"
exit /b 1
