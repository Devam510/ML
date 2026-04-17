@echo off
title OnchoScan Web Server
cd /d "%~dp0"
echo.
echo  ==========================================
echo   OnchoScan Cancer Detection System
echo   FastAPI + HTML/CSS/JS Web Server
echo  ==========================================
echo.
echo  Starting server at http://localhost:8000
echo  Press Ctrl+C to stop.
echo.
venv\Scripts\uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
pause
