#!/usr/bin/env bash
# Starts the Amsterdam test on Kaggle, waits for it and saves the results in the folder "results" beside this file.
# Start:              bash run.sh
# Only wait and save: bash run.sh wait
set -euo pipefail
cd "$(dirname "$0")"
K=tashfiksalehin/rt-amsterdam-transfer
KG=$(command -v kaggle || true); [ -n "$KG" ] || KG="$HOME/.venv-kaggle/bin/kaggle"
if [ ! -x "$KG" ]; then python3 -m venv "$HOME/.venv-kaggle"; "$HOME/.venv-kaggle/bin/pip" -q install kaggle; fi
if [ "${1:-}" != "wait" ]; then "$KG" kernels push -p job; sleep 30; fi
echo "Running on Kaggle, about 2 to 3 hours. You may close this window and later run: bash run.sh wait"
ok=0
while true; do
  s=$("$KG" kernels status "$K" 2>&1 || true); echo "$(date +%H:%M)  $s"
  case "$s" in
    *status*complete*|*status*COMPLETE*) ok=1; break;;
    *status*error*|*status*ERROR*|*status*cancel*|*status*CANCEL*) break;;
  esac
  sleep 120
done
mkdir -p results; "$KG" kernels output "$K" -p results
if [ "$ok" = 1 ]; then echo "DONE. The results are in the folder results."; else echo "The job stopped with an error. The log is in the folder results."; fi
