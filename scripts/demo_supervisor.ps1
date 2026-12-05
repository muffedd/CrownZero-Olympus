# Restarts the live demo stack (dashboard :8080 + orchestrator :8765, live USB phone, recording) if it dies.
param([string]$Serial = "10BE67147F000HM")
$root = Split-Path -Parent $PSScriptRoot
$env:PATH = "C:\Users\maxil\AppData\Local\Microsoft\WinGet\Packages\Google.PlatformTools_Microsoft.Winget.Source_8wekyb3d8bbwe\platform-tools;" + $env:PATH
while ($true) {
  $up = (netstat -ano | Select-String "127.0.0.1:8765 .*LISTENING") -and (netstat -ano | Select-String "127.0.0.1:8080 .*LISTENING")
  if (-not $up) {
    Get-CimInstance Win32_Process | ? { $_.CommandLine -match 'run_demo.py|league_orchestrator|-m ui.dashboard' } | % { try { Stop-Process -Id $_.ProcessId -Force -ErrorAction Stop } catch {} }
    Start-Sleep 2
    Add-Content "$root\runs\supervisor.log" "$(Get-Date -Format s) restarting demo stack"
    Start-Process -FilePath "$root\.venv-cuda\Scripts\python.exe" -ArgumentList @("scripts/run_demo.py","--source","usb_phone","--live-adb","--serial",$Serial,"--record-video","runs/live_phone_proof.mp4","--no-browser") -WorkingDirectory $root -RedirectStandardOutput "$root\runs\run_demo_out.log" -RedirectStandardError "$root\runs\run_demo_err.log" -WindowStyle Hidden | Out-Null
    Start-Sleep 20
  }
  Start-Sleep 15
}
