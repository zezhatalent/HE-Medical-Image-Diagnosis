@echo off
setlocal
cd /d "%~dp0"

echo Starting backend (FastAPI + TenSEAL) on http://localhost:8000 ...
echo (First start generates CKKS keys - this can take ~30s.)
start "HE-Backend" cmd /k "call .venv\Scripts\activate.bat && python -m uvicorn app.main:app --host 0.0.0.0 --port 8000"

echo Starting frontend (React dashboard) on http://localhost:5173 ...
start "HE-Frontend" cmd /k "cd /d %~dp0frontend && call npm run dev"

echo.
echo   Dashboard : http://localhost:5173
echo   API docs  : http://localhost:8000/docs
echo   Private client demo : python tools\client_demo.py --synthetic abnormal
echo.
endlocal
