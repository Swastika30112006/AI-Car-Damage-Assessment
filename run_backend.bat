@echo off
cd /d "%~dp0"
title AI Car Damage Backend
color 0B
echo ================================================================
echo    AI CAR DAMAGE ASSESSMENT - BACKEND SERVER
echo ================================================================
echo.
echo Starting FastAPI on http://127.0.0.1:8000 ...
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
pause
