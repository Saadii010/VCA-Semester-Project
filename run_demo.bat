@echo off
cd /d "%~dp0"
echo Starting the demo. Keep this window open; close it to stop.
.venv\Scripts\python.exe demo\app.py --open
pause
