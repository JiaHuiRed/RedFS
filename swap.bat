@echo off
cd /d "%~dp0"
rem deps live in Python 3.11 (AppData); system python is empty 3.10, pin it
set "PY=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" menu.py
if %errorlevel% neq 0 (
    echo.
    echo Error: menu.py failed. Check Python installation.
    pause
)
