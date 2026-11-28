#!/usr/bin/env bash
# Additional re-evaluations (run in parallel with rev3_queue.sh):
#   CLAD/CLOSR (Wilkie et al., IEEE TNSM 2026) with the authors' code and weights, and
#   the comparative claim of Zoppi et al. (Computers & Security 2023).
# Start:  cd ~/thesis/rev3 && nohup bash extra_queue.sh > ~/thesis/rev3_logs/extra.log 2>&1 &
set -u
source ~/thesis/venv/bin/activate
R=~/thesis/rev3
L=~/thesis/rev3_logs
C=~/thesis/closr
mkdir -p "$L"
step() {
  local name=$1 dir=$2; shift 2
  if [ -f "$L/$name.done" ]; then echo "[skip] $name"; return 0; fi
  echo "[start] $name  $(date '+%F %T')"
  if (cd "$dir" && "$@") > "$L/$name.log" 2>&1; then touch "$L/$name.done"; echo "[done]  $name  $(date '+%F %T')"
  else echo "[FAILED] $name  $(date '+%F %T')  -> $L/$name.log"; fi
}
step x01_deps   $R pip install pyod torch --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
step x02_clone  ~/thesis bash -c "[ -d $C ] || git clone --depth 1 https://github.com/jackwilkie/CLOSR $C"
step x03_setup  $C bash -c "cp $R/closr_reeval.py $R/safe_load.py . && ln -sf ~/thesis/data_lycos/lycos.csv data/lycos.csv"
step x04_closr_A $C python closr_reeval.py A
step x05_lint_lycos $R python nidslint.py data --data ~/thesis/data_lycos/lycos.csv --label-col label --family-col label --benign benign --out ~/thesis/audit/lint_raw_lycos.md --json ~/thesis/audit/lint_raw_lycos.json
while [ ! -f ~/thesis/data_unsw/processed/unsw_clean.parquet ]; do sleep 300; done  # made by rev3_queue step 04
step x06_zoppi  $R python zoppi_reeval.py --datasets unsw cic2017i --seeds 0 1 2 3 4
step x07_closr_B $C python closr_reeval.py B --seeds 0 1 2 --epochs 200
echo "EXTRA_QUEUE_DONE $(date '+%F %T')"
