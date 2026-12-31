@echo off
setlocal
cd /d %~dp0
if not exist .venv\Scripts\python.exe py -3 -m venv .venv
if not exist .venv\.deps_installed (
  .venv\Scripts\python.exe -m pip install -r requirements.txt
  if errorlevel 1 exit /b 1
  type nul > .venv\.deps_installed
)
.venv\Scripts\python.exe -m laz2model %*
endlocal
