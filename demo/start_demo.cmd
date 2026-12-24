@echo off
setlocal
pushd "%~dp0.." || exit /b 1
set "PYTHONPATH="
set "PYTHONHOME="
set "PYTHONNOUSERSITE=1"
if not exist ".venv-pc\Scripts\python.exe" (
    echo Please install the PC environment first. See START_HERE.md.
    echo python -I -B scripts/setup_pc.py
    popd
    pause
    exit /b 1
)
".venv-pc\Scripts\python.exe" -B -X utf8 -m demo %*
set "rc=%errorlevel%"
popd
if not "%rc%"=="0" pause
exit /b %rc%
