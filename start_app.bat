@echo off
rem Double-click: installs what is needed (first time only) and opens the app in the browser.
cd /d "%~dp0"
if not exist web_app.py (
  echo Please extract the ZIP first: right click on it, then Extract All.
  pause
  exit /b 1
)
if not exist .venv\ready.txt (
  echo First time: installing. This takes a few minutes...
  py -3 -m venv .venv 2>nul || python -m venv .venv 2>nul
)
if not exist .venv\Scripts\python.exe (
  echo Python is missing. Install it from the page that opens now, and double-click this file again.
  start https://www.python.org/downloads/
  pause
  exit /b 1
)
if not exist .venv\ready.txt (
  .venv\Scripts\python.exe -m pip install -r requirements.txt && echo ok> .venv\ready.txt
)
if not exist .venv\ready.txt (
  echo The installation failed. Check the internet connection and the message above.
  pause
  exit /b 1
)
echo Do not close this window while you use the app.
.venv\Scripts\python.exe web_app.py --open
pause
