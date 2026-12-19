@echo off
rem Double-click to start the demo, then open http://localhost:7860
cd /d "%~dp0"
start "" /min cmd /c "timeout /t 20 >nul & start http://localhost:7860"
wsl -d Ubuntu-24.04 -u root -- bash scripts/run_demo.sh
pause
