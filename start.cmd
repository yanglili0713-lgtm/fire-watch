@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" 05_serve.py
) else (
  python 05_serve.py
)
if errorlevel 1 pause
