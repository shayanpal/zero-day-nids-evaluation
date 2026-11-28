#!/usr/bin/env bash
# Round-3 revision queue. Each step runs once (marker files); a failed step is logged and the queue goes on.
# Start:  cd ~/thesis/rev3 && nohup bash rev3_queue.sh > ~/thesis/rev3_logs/queue.log 2>&1 &
# Status: bash rev3_status.sh
set -u
source ~/thesis/venv/bin/activate
R=~/thesis/rev3
L=~/thesis/rev3_logs
mkdir -p "$L" ~/thesis/audit

step() {   # step <name> <dir> <command...>
  local name=$1 dir=$2; shift 2
  if [ -f "$L/$name.done" ]; then echo "[skip] $name"; return 0; fi
  echo "[start] $name  $(date '+%F %T')"
  if (cd "$dir" && "$@") > "$L/$name.log" 2>&1; then
    touch "$L/$name.done"; echo "[done]  $name  $(date '+%F %T')"
  else
    echo "[FAILED] $name  $(date '+%F %T')  -> $L/$name.log"
  fi
}

step 01_patch $R python patch_rev3.py
# Reviewer 1, comment 1: Sarhan et al. with their five-fold protocol
step 02_sarhan_a5_RF  $R python aud_sarhan.py A5 unsw RF 0
step 03_sarhan_a5_MLP $R python aud_sarhan.py A5 unsw MLP 0
# UNSW-NB15 cleaning (non-CIC dataset for LOAO and external nidslint validation)
step 04_prep_unsw $R python prep_unsw.py
# nidslint: JSON reports on cleaned data, raw data, fault injection
step 05_lint_clean_2017i $R python nidslint.py data --data ~/thesis/data_2017_improved/processed/cic2017i_clean.parquet --out ~/thesis/audit/lint_clean_cic2017i.md --json ~/thesis/audit/lint_clean_cic2017i.json
step 05_lint_clean_2018  $R python nidslint.py data --data ~/thesis/data_2018/processed/ids2018_clean.parquet --out ~/thesis/audit/lint_clean_cic2018.md --json ~/thesis/audit/lint_clean_cic2018.json
step 05_lint_clean_iot   $R python nidslint.py data --data ~/thesis/data_iot2023/processed/ciciot2023_clean.parquet --out ~/thesis/audit/lint_clean_ciciot2023.md --json ~/thesis/audit/lint_clean_ciciot2023.json
step 05_lint_clean_unsw  $R python nidslint.py data --data ~/thesis/data_unsw/processed/unsw_clean.parquet --benign Normal --out ~/thesis/audit/lint_clean_unsw.md --json ~/thesis/audit/lint_clean_unsw.json
step 06_lint_raw    $R python lint_raw.py
step 07_lint_inject $R python lint_inject.py
# Reviewer 1, comment 4: new environment (train 2017, test 2018)
step 08_xenv_check $R python xenv.py --check
step 09_xenv       $R python xenv.py --seeds 0 1 2 3 4 5 6 7 8 9
# Reviewer 2, comment 2: LOAO on a non-CIC dataset
step 10_unsw_loao ~/thesis/rev3_code python loao.py unsw --seeds 0 1 2 3 4 5 6 7 8 9 --fs all noshortcut --models RF XGB ENS CASCADE IF
# Reviewer 3, point 12: CICIoT2023 sampling sensitivity (cap 8000, other sampling seed)
step 11_iot_resample $R env IOT_CAP=8000 IOT_SEED=1 IOT_TAG=_b python prep_iot2023.py
step 12_iot_b_loao ~/thesis/rev3_code python loao.py ciciot2023b --seeds 0 1 2 --fs all --models RF ENS
# Reviewer 1, comment 3: ten seeds for P4 and the five-seed checks
step 13_p4_seeds ~/thesis/p4_code python loao.py cic2018 --seeds 5 6 7 8 9 --fs all --models RF ENS
for d in cic2017 cic2017i cic2018; do
  for e in conflict cascade shortcut nontree gaweight; do
    step 14_${e}_$d ~/thesis/loao_code python rev_run.py --exp $e $d --seeds 5 6 7 8 9
  done
done
# Reviewer 3, point 10: random 0.5% perturbations vs conflict removal
step 15_perturb $R python perturb.py
# Reviewer 1 comment 3 / Reviewer 2 comment 3: GA reruns on seeds 5-9 (slow), then their evaluation
for d in cic2017 cic2017i cic2018; do step 16_ga_$d ~/thesis/loao_code python rev_fs.py $d --seeds 5 6 7 8 9 --ga; done
for d in cic2017 cic2017i cic2018; do step 17_ksweep_ga_$d ~/thesis/loao_code python rev_run.py --exp ksweep $d --seeds 5 6 7 8 9; done
echo "REV3_QUEUE_DONE $(date '+%F %T')"
