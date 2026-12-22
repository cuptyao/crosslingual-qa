@echo off
cd /d "%~dp0"
python -X utf8 -B app.py
if errorlevel 1 pause
