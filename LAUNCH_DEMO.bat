@echo off
setlocal EnableDelayedExpansion
title CrownZero - Live Demo
cd /d "%~dp0"

rem ---------------------------------------------------------------------------
rem  CrownZero one-click demo.
rem   * Phone plugged in (USB debugging on)  -> AI plays live on the phone
rem   * No phone                              -> AI plays the built-in simulator
rem  Dashboard opens at http://127.0.0.1:8080 . Close this window (or Ctrl+C) to stop.
rem  Options:  LAUNCH_DEMO.bat sim        force the simulator
rem            LAUNCH_DEMO.bat auto       phone + automatically start ranked Battles
rem ---------------------------------------------------------------------------

set "PY=%~dp0.venv-cuda\Scripts\python.exe"
if not exist "%PY%" set "PY=python"

rem adb: use the one on PATH, else the WinGet / Android SDK install
where adb >nul 2>nul
if errorlevel 1 (
  for /d %%D in ("%LOCALAPPDATA%\Microsoft\WinGet\Packages\Google.PlatformTools*") do set "PATH=%%D\platform-tools;!PATH!"
  if exist "%LOCALAPPDATA%\Android\Sdk\platform-tools\adb.exe" set "PATH=%LOCALAPPDATA%\Android\Sdk\platform-tools;!PATH!"
)
where ffmpeg >nul 2>nul
if errorlevel 1 (
  for /d %%D in ("%LOCALAPPDATA%\Microsoft\WinGet\Packages\Gyan.FFmpeg*") do for /d %%E in ("%%D\ffmpeg-*") do set "PATH=%%E\bin;!PATH!"
)

echo.
echo  [1/4] Stopping any previous demo...
call "%~dp0STOP_DEMO.bat" quiet

echo  [2/4] Looking for the phone...
set "SERIAL="
set "MODE=%~1"
if /i not "%MODE%"=="sim" (
  adb start-server >nul 2>nul
  for /f "skip=1 tokens=1,2" %%a in ('adb devices 2^>nul') do if "%%b"=="device" if not defined SERIAL set "SERIAL=%%a"
)

if not exist runs mkdir runs
if defined SERIAL (
  echo         Phone found: !SERIAL!  - AI will play live on the phone.
  adb -s !SERIAL! shell monkey -p com.supercell.clashroyale -c android.intent.category.LAUNCHER 1 >nul 2>nul
  set "ARGS=--source usb_phone --live-adb --serial !SERIAL! --record-video runs/live_phone_proof.mp4"
) else (
  echo         No phone found - running the simulator demo instead.
  set "ARGS=--source local_sim"
)

echo  [3/4] Starting dashboard + AI (model: stable_release\v4-frozen)...
start "CrownZero decision logger" /min "%PY%" scripts\decision_logger.py runs\live_decisions.jsonl
if /i "%MODE%"=="auto" if defined SERIAL (
  start "CrownZero auto battles" /min "%PY%" -u scripts\auto_match_loop.py --serial !SERIAL! --mode ladder --max-matches 500
)
start "" cmd /c "timeout /t 6 >nul & start http://127.0.0.1:8080"

echo  [4/4] Running. Dashboard: http://127.0.0.1:8080
if defined SERIAL echo         Tap "Battle" on the phone - the AI takes over as soon as the match starts.
echo         Close this window to stop everything.
echo.

rem keep the stack alive: if it ever exits, restart it
:loop
"%PY%" scripts\run_demo.py !ARGS! --no-browser
echo  [demo] stack exited - restarting in 3 s (close the window to stop)
timeout /t 3 >nul
goto loop
