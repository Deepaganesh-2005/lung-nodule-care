@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  python -m venv .venv
  if errorlevel 1 goto error
)
if not exist ".venv\portal-ready-v1" (
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 goto error
  ".venv\Scripts\python.exe" scripts\install_pg.py
  if errorlevel 1 goto error
  echo ready>".venv\portal-ready-v1"
)
echo Starting Lung Nodule Care. Keep this window open.
".venv\Scripts\python.exe" run.py
if errorlevel 1 goto error
exit /b 0
:error
echo Startup failed. Read the error above or see README.md.
pause
exit /b 1
