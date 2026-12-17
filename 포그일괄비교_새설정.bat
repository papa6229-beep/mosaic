@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
set PYEXE=venv\Scripts\python.exe
if exist python\python.exe set PYEXE=python\python.exe
if not exist %PYEXE% (
  echo Run start.bat first.
  pause
  exit /b 1
)
set FOG_SET=_new
set FOG_BLUR=0.13
set FOG_FEATHER=0.4
%PYEXE% tools\fog_batch.py %*
