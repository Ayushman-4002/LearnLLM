@echo off
title LearnLLM - Offline Educational Assistant
cd /d "%~dp0"

set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1

echo ========================================
echo          Starting LearnLLM
echo ========================================
echo.
echo Loading local AI model and knowledge base...
echo No internet connection is required.
echo.
echo Your browser will open automatically when ready.
echo Press Ctrl+C to stop the application.
echo.

start "" /B ".venv\Scripts\python.exe" launch_browser.py

".venv\Scripts\python.exe" -m uvicorn server:app --host 127.0.0.1 --port 8000

pause