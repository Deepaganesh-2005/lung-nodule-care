@echo off
setlocal
cd /d "%~dp0"
".venv\Scripts\python.exe" run.py --stop --stop-db
if errorlevel 1 pause
