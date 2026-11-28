#!/bin/bash
# Audit experiment queue (T1 Hindy, T3 Mchina). Run inside the thesis venv:
#   source ~/thesis/venv/bin/activate
#   cd ~/thesis/audit_code && nohup bash aud_queue.sh > aud_queue.log 2>&1 &
# T2 (Sarhan) needs the UNSW CSVs first -> see aud_sarhan.py header; it is
# queued at the end and skipped automatically if the data folder is missing.
set -u
cd "$(dirname "$0")"
PY=python

echo "=== T1 Hindy: protocol A (as published), seeds 0-2, original 2017 release ==="
for s in 0 1 2; do
  $PY aud_hindy.py A cic2017 $s || echo "[FAIL] hindy A cic2017 s$s"
done

echo "=== T1 Hindy: protocol B (corrected), seeds 0-9, corrected + 2018 ==="
for d in cic2017i cic2018; do
  for s in 0 1 2 3 4 5 6 7 8 9; do
    $PY aud_hindy.py B $d $s || echo "[FAIL] hindy B $d s$s"
  done
done

echo "=== T3 Mchina: adaptive (A) vs frozen (B) thresholds, 2018, seeds 0-9 ==="
for p in A B; do
  for s in 0 1 2 3 4 5 6 7 8 9; do
    $PY aud_mchina.py $p cic2018 $s || echo "[FAIL] mchina $p s$s"
    $PY aud_mchina.py $p cic2018 $s --ae || echo "[FAIL] mchina $p ae s$s"
  done
done

if [ -f "$HOME/thesis/data_unsw/UNSW_NB15_training-set.csv" ]; then
  echo "=== T2 Sarhan: A (default cut) + B (1% FPR), RF + MLP ==="
  for m in RF MLP; do
    for s in 0 1 2; do $PY aud_sarhan.py A unsw $m $s || echo "[FAIL] sarhan A $m s$s"; done
    for s in 0 1 2 3 4 5 6 7 8 9; do $PY aud_sarhan.py B unsw $m $s || echo "[FAIL] sarhan B $m s$s"; done
  done
else
  echo "[SKIP] T2 Sarhan: ~/thesis/data_unsw CSVs not found"
fi
echo "=== QUEUE DONE ==="
