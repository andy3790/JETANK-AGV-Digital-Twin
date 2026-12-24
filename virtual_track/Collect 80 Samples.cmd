@echo off
cd /d "%~dp0"
python launch.py collect --count 80 --seed 42
pause
