#!/usr/bin/env bash
# Revision queue: runs every revision experiment in priority order, one after another.
# Start:  cd ~/thesis/loao_code && nohup bash rev_queue.sh > ~/thesis/rev_logs/queue.log 2>&1 &
# Re-running is safe: finished steps are skipped (marker files), and every script resumes where it stopped.
set -u
source ~/thesis/venv/bin/activate
cd ~/thesis/loao_code
L=~/thesis/rev_logs
mkdir -p "$L"

step() {   # step <name> <command...>
  local name=$1; shift
  if [ -f "$L/$name.done" ]; then echo "[skip] $name (done)"; return 0; fi
  echo "[start] $name  $(date '+%F %T')"
  if "$@" > "$L/$name.log" 2>&1; then
    touch "$L/$name.done"; echo "[done]  $name  $(date '+%F %T')"
  else
    echo "[FAILED] $name  $(date '+%F %T')  -> see $L/$name.log"; touch "$L/QUEUE_FAILED"; exit 1
  fi
}

DS="cic2017 cic2017i cic2018"
step 00_patch_pitfalls python rev_patch_pitfalls.py

# Data versions (E2 conflict-kept, P6 corrected with duplicates)
for d in $DS; do step 01_build_$d python rev_build_data.py $d; done
# E5: how duplicates fill the capped pools
for d in $DS; do step 02_dupstats_$d python rev_dupstats.py $d; done
# E2: where label conflicts are removed (highest priority: may change numbers)
for d in $DS; do step 03_conflict_$d python rev_run.py --exp conflict $d; done
# E1: per-seed MI / RFimp rankings (fast), then fixed-k sweep with randomised tie-breaking
for d in $DS; do step 04_rank_$d python rev_fs.py $d --seeds 0 1 2 3 4; done
for d in $DS; do step 05_ksweep_$d python rev_run.py --exp ksweep $d; done
# P5 and P6 on the corrected release
step 06_pitfalls_cic2017i python pitfalls.py cic2017i
# E6: cascade budget shares
for d in $DS; do step 07_cascade_$d python rev_run.py --exp cascade $d; done
# E9: reliance on shortcut fields (permute / benign-like values in unseen test flows)
for d in $DS; do step 07a_shortcut_$d python rev_run.py --exp shortcut $d; done
# E8: non-tree controls (logistic regression, MLP)
for d in $DS; do step 07b_nontree_$d python rev_run.py --exp nontree $d; done
# E10: GA fitness weight 0.0 and 0.2 (seed 0, as in the main study), then evaluation over 5 seeds
for d in $DS; do step 07c_gaw00_$d python rev_fs.py $d --seeds 0 --alpha 0.0; done
for d in $DS; do step 07d_gaw02_$d python rev_fs.py $d --seeds 0 --alpha 0.2; done
for d in $DS; do step 07e_gaweight_$d python rev_run.py --exp gaweight $d; done
# E4: GA per seed (slow), then fill the per-seed GA / MI / RFimp rows of the k-sweep
for d in $DS; do step 08_ga_$d python rev_fs.py $d --seeds 0 1 2 3 4 --ga; done
for d in $DS; do step 09_ksweep_ps_$d python rev_run.py --exp ksweep $d; done
# E3: five more seeds (5-9) for the main tables and the pitfall runs (slowest)
FS="all noshortcut ga mi rfimp ga_global ga_seen mi_seen rfimp_seen"
for d in $DS; do step 10_seeds_$d python loao.py $d --seeds 5 6 7 8 9 --fs $FS; done
for d in $DS; do step 11_pitseeds_$d python pitfalls.py $d --seeds 5 6 7 8 9; done

echo "QUEUE_DONE $(date '+%F %T')"
touch "$L/QUEUE_DONE"
