@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
python -m PyInstaller --noconfirm --onedir --console --name GINS_Workbench --add-data "robust_update.inc;." --hidden-import matplotlib.backends.backend_qtagg app.py
if errorlevel 1 echo Packaging failed.
pause
