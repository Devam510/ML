@echo off
title OnchoScan - Streamlit (Legacy)
cd /d "%~dp0"
echo.
echo  Starting Streamlit app (legacy) at http://localhost:8501
echo  Press Ctrl+C to stop.
echo.
venv\Scripts\streamlit run app/app.py
pause
