@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
if exist support\.venv\Scripts\python.exe (
    support\.venv\Scripts\python.exe -I support\start.py
    goto :end
)
py -3.12 -V >nul 2>&1
if not errorlevel 1 (
    py -3.12 -I support\start.py
    goto :end
)
py -3.11 -V >nul 2>&1
if not errorlevel 1 (
    py -3.11 -I support\start.py
    goto :end
)
python -I support\start.py
:end
if errorlevel 1 (
    echo Check Python 3.11 or 3.12 and the internet connection. See support.
    pause
)
