@echo off
title LearnLLM - Automatic Hardware Selection
cd /d "%~dp0"

echo ========================================
echo          Starting LearnLLM
echo ========================================
echo.
echo Detecting available hardware...

set "MODE="

for /f "delims=" %%i in ('.venv\Scripts\python.exe detect_hardware.py') do set "MODE=%%i"

if /I "%MODE%"=="GPU" (
    echo GPU mode selected.
    call Start_LearnLLM_GPU.bat
) else (
    echo CPU mode selected.
    call Start_LearnLLM_CPU.bat
)