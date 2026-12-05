#!/usr/bin/env bash
# Wait until the ladder auto-loop exits or the deadline passes, stop the live state recorder,
# then run ResFiT live calibration + drift check. Never touches stable_release/.
# Usage: bash scripts/calibrate_after_live.sh [HH:MM deadline, default 08:40]
set -u
cd "$(dirname "$0")/.."
DEADLINE="${1:-08:40}"
DATA=data/live_capture/session_20261205_live
OUT=runs/resfit_live
PY=.venv-cuda/Scripts/python.exe
mkdir -p "$OUT"

loop_running() {
  powershell -NoProfile -Command "@(Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | Where-Object { \$_.CommandLine -like '*auto_match_loop*' }).Count" | tr -d '\r'
}
while [ "$(date +%H:%M)" \< "$DEADLINE" ] && [ "$(loop_running)" != "0" ]; do sleep 20; done
echo "[calib] $(date +%T) stopping recorder (loop_running=$(loop_running))"

powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | Where-Object { \$_.CommandLine -like '*live_state_recorder*' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }"
sleep 2
cp "$DATA/states.npz" "$OUT/live_states.npz"

echo "[calib] $(date +%T) ResFiT calibration"
"$PY" ml/finetune_live.py --checkpoint stable_release/v4-frozen/model.pt --data "$OUT/live_states.npz" \
  --out "$OUT/calibrated.pt" --residual-adapter --epochs 8 --device cpu || { echo "[calib] FAILED finetune"; exit 1; }

echo "[calib] $(date +%T) drift check"
"$PY" scripts/calibration_drift.py stable_release/v4-frozen/model.pt "$OUT/calibrated.pt" "$OUT/live_states.npz" \
  --out "$OUT/drift.json" || { echo "[calib] FAILED drift"; exit 1; }
echo "[calib] $(date +%T) DONE"
