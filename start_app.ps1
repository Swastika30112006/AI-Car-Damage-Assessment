# AutoSure AI Car Damage Assessment Platform Launcher (PowerShell)
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

Write-Host "================================================================" -ForegroundColor Cyan
Write-Host "   AUTOSURE AI VEHICLE DAMAGE ASSESSMENT PLATFORM LAUNCHER" -ForegroundColor Cyan
Write-Host "================================================================" -ForegroundColor Cyan
Write-Host ""

Write-Host "[1/3] Starting Python FastAPI Backend on http://127.0.0.1:8000 ..." -ForegroundColor Yellow
Start-Process cmd.exe -ArgumentList "/k", "cd /d `"$ScriptDir`" && .\backend\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000"

Write-Host "[2/3] Waiting for backend to initialize..." -ForegroundColor Yellow
Start-Sleep -Seconds 3

Write-Host "[3/3] Starting React Vite Frontend on http://localhost:5173 ..." -ForegroundColor Yellow
Start-Process cmd.exe -ArgumentList "/k", "cd /d `"$ScriptDir`" && npm run dev"

Write-Host ""
Write-Host "Launching your browser at http://localhost:5173 ..." -ForegroundColor Green
Start-Sleep -Seconds 2
Start-Process "http://localhost:5173"

Write-Host ""
Write-Host "================================================================" -ForegroundColor Green
Write-Host "   APP IS RUNNING!" -ForegroundColor Green
Write-Host "   Keep the backend and frontend command windows open." -ForegroundColor Green
Write-Host "================================================================" -ForegroundColor Green
