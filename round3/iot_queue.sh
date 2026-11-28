#!/bin/bash
# CICIoT2023 LOAO runs (main protocol), seeds 0-9, all features and no-shortcut set.
#   source ~/thesis/venv/bin/activate
#   cd ~/thesis/iot_code && nohup bash ~/thesis/audit_code/iot_queue.sh > iot_queue.log 2>&1 &
set -u
cd "$HOME/thesis/iot_code"
for s in 0 1 2 3 4 5 6 7 8 9; do
  python loao.py ciciot2023 --seeds $s --fs all noshortcut --models RF XGB ENS CASCADE IF \
    || echo "[FAIL] ciciot2023 seed $s"
done
echo "=== IOT QUEUE DONE ==="
