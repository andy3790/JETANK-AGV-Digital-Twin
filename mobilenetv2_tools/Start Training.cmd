@echo off
setlocal
cd /d "%~dp0"
set "JETANK_PYTHON=python"
if exist "..\..\.validation\jetank_ml_venv\Scripts\python.exe" set "JETANK_PYTHON=..\..\.validation\jetank_ml_venv\Scripts\python.exe"
if exist ".venv\Scripts\python.exe" set "JETANK_PYTHON=.venv\Scripts\python.exe"
if exist "..\.venv\Scripts\python.exe" set "JETANK_PYTHON=..\.venv\Scripts\python.exe"
"%JETANK_PYTHON%" open_notebook.py %*
if errorlevel 1 pause
