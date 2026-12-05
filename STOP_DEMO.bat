@echo off
rem Stops every CrownZero demo process: launcher windows (and their restart loop), dashboard, AI, logger, auto battles.
rem The window that called this script (when LAUNCH_DEMO.bat calls it on start-up) is left alone.
powershell -NoProfile -Command "$me=$PID; $parent=(Get-CimInstance Win32_Process -Filter ('ProcessId=' + $me)).ParentProcessId; Get-CimInstance Win32_Process | Where-Object { $_.ProcessId -ne $me -and $_.ProcessId -ne $parent -and $_.CommandLine -match 'LAUNCH_DEMO\.bat|LAUNCH_AUTO_BATTLES\.bat|run_demo\.py|league_orchestrator|-m ui\.dashboard|decision_logger\.py|auto_match_loop\.py|demo_supervisor\.ps1' } | ForEach-Object { try { Stop-Process -Id $_.ProcessId -Force -ErrorAction Stop } catch {} }"
if /i not "%~1"=="quiet" echo CrownZero demo stopped.
