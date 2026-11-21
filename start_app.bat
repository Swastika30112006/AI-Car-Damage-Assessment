@echo off
cd /d "%~dp0"
title AutoSure AI Car Damage Assessment Platform
color 0A

echo ================================================================
echo    AUTOSURE AI VEHICLE DAMAGE ASSESSMENT PLATFORM LAUNCHER
echo ================================================================
echo.
echo [1/3] Starting Python FastAPI Backend on http://127.0.0.1:8000 ...
start "AutoSure Backend API" cmd /k "cd /d "%~dp0" && .\backend\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000"

echo [2/3] Waiting for backend to initialize...
timeout /t 3 /nobreak >nul

echo [3/3] Starting React Vite Frontend on http://localhost:5173 ...
start "AutoSure Frontend" cmd /k "cd /d "%~dp0" && npm run dev"

echo.
echo Launching your browser at http://localhost:5173 ...
timeout /t 2 /nobreak >nul
start http://localhost:5173

echo.
echo ================================================================
echo    APP IS RUNNING!
echo    You can now upload car photos, select vehicle models,
echo    view AI damage masks, cost predictions, and find workshops.
echo.
echo    (Keep the backend and frontend command windows open)
echo ================================================================
pause
