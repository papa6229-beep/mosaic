@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Translate Compare
if not exist python\python.exe (
  echo Run the installer first.
  pause
  exit /b 1
)
set PYTHONUTF8=1
set PIP_NO_CACHE_DIR=1
set TEMP=%~dp0tmp
set TMP=%~dp0tmp
if not exist tmp mkdir tmp
echo Checking for updates ...
python\python.exe tools\update.py update
echo Starting ... browser will open.
rem Open in Chrome if installed (even if Edge is the Windows default), else the default browser
set "CHROME="
if exist "%ProgramFiles%\Google\Chrome\Application\chrome.exe" set "CHROME=%ProgramFiles%\Google\Chrome\Application\chrome.exe"
if not defined CHROME if exist "%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe" set "CHROME=%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe"
if not defined CHROME if exist "%LocalAppData%\Google\Chrome\Application\chrome.exe" set "CHROME=%LocalAppData%\Google\Chrome\Application\chrome.exe"
if defined CHROME (start "" "%CHROME%" http://127.0.0.1:7890) else (start "" http://127.0.0.1:7890)
python\python.exe web.py
if errorlevel 1 pause
exit /b 0
