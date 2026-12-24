@echo off
cd /d "%~dp0"
python launch.py open
if errorlevel 1 pause
