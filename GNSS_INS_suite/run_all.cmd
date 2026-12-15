@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
python -u suite.py --root "%~dp0.." --stage all
if errorlevel 1 echo Experiment failed. Check the logs above.
pause
