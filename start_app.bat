@echo off
cd /d "%~dp0"
title AI Car Damage Assessment
color 0A

echo ================================================================
echo    AI CAR DAMAGE ASSESSMENT - EASY LAUNCHER
echo ================================================================
echo.
echo [1/2] Starting Python Backend on http://127.0.0.1:8000 ...
start "AI Car Damage Backend" cmd /k "python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000"

echo.
echo [2/2] Starting Frontend on http://localhost:5173 ...
start "AI Car Damage Frontend" cmd /k "npm.cmd run dev"

echo.
echo Waiting for services to initialize...
ping 127.0.0.1 -n 4 >nul

echo Opening browser at http://localhost:5173 ...
start http://localhost:5173

echo.
echo ================================================================
echo    APPLICATION IS RUNNING!
echo    Web App: http://localhost:5173
echo    API Docs: http://127.0.0.1:8000/docs
echo.
echo    Tip: Keep the two command prompt windows open while using the app.
echo ================================================================
pause
