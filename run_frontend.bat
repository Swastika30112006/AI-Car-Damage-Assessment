@echo off
cd /d "%~dp0"
title AI Car Damage Frontend
color 0E
echo ================================================================
echo    AI CAR DAMAGE ASSESSMENT - FRONTEND (VITE)
echo ================================================================
echo.
echo Starting Vite Frontend on http://localhost:5173 ...
call npm.cmd run dev
pause
