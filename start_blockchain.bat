@echo off
cd /d "%~dp0blockchain"
title AI Car Damage Assessment - Local Blockchain
color 0B

echo ================================================================
echo    AI CAR DAMAGE ASSESSMENT - LOCAL ETHEREUM BLOCKCHAIN (HARDHAT)
echo ================================================================
echo.
echo [1/2] Launching Hardhat local Ethereum JSON-RPC node on http://127.0.0.1:8545 ...
start "Hardhat Ethereum Node" cmd /k "npx.cmd hardhat node"

echo [2/2] Waiting for local Ethereum node to initialize...
ping 127.0.0.1 -n 4 >nul

echo Deploying VehicleDamageClaims smart contract to local network...
cd /d "%~dp0blockchain"
call npx.cmd hardhat run scripts/deploy.js --network localhost

echo.
echo ================================================================
echo    BLOCKCHAIN NODE IS ACTIVE & CONTRACT DEPLOYED!
echo    Contract: 0x5FbDB2315678afecb367f032d93F642f64180aa3
echo    RPC URL:  http://127.0.0.1:8545
echo.
echo    (Keep the Hardhat Ethereum Node command window open)
echo ================================================================
pause
