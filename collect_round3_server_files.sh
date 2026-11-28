#!/usr/bin/env bash
# Round 3 (paper v3): run ONCE on the server from the repository root, inside the venv:
#   cd ~/thesis/release/zero-day-nids-evaluation && source ~/thesis/venv/bin/activate && bash collect_round3_server_files.sh
# Copies the round-3 outputs that exist only on the server into the repository. It only READS from
# ~/thesis; it writes only inside this folder. Large or licensed data (parquet, raw CSVs, model weights)
# are never copied.
set -u
T=~/thesis
OK=0; MISS=0
ok()   { echo "[ok]   $1"; OK=$((OK+1)); }
miss() { echo "[MISS] $1"; MISS=$((MISS+1)); }
cpf()  { [ -f "$1" ] && cp "$1" "$2" && ok "$1" || miss "$1"; }   # cpf <source file> <destination>

mkdir -p results/round3 results/round3/reevaluation results/round3/nidslint results/round3/reports

echo "== server copies of the LOAO and revision code (server copy wins) =="
for f in loao_common.py loao.py fs_per_fold.py pitfalls.py summarize.py; do cpf "$T/loao_code/$f" experiments/; done
for f in rev_common.py rev_run.py rev_fs.py rev_build_data.py rev_dupstats.py rev_stats.py; do cpf "$T/loao_code/$f" revision/; done
cpf "$T/audit_code/aud_hindy.py"  reevaluation/
cpf "$T/audit_code/aud_mchina.py" reevaluation/

echo "== main study: P4 extended to seeds 5-9, UNSW-NB15, CICIoT2023, cross-environment =="
cpf "$T/loao/old_2018_with_infiltration/results_cic2018.csv" results/old_2018_with_infiltration/
for f in results_unsw.csv results_ciciot2023.csv results_ciciot2023b.csv results_xenv.csv; do
  cpf "$T/loao/$f" results/round3/
done
cpf "$T/loao/results_perturb.csv" results/revision/
for ds in cic2017 cic2017i cic2018; do cpf "$T/loao/fs_rev_$ds.json" results/revision/; done   # GA reruns, seeds 0-9
for ds in cic2017 cic2017i cic2018; do
  for exp in cascade conflict gaweight ksweep nontree shortcut; do cpf "$T/loao/rev_${exp}_$ds.csv" results/revision/; done
done

echo "== re-evaluation of published claims (Section 4.5, supplement S7) =="
for pat in "hindy_*.csv" "sarhan_*.csv" "mchina_*.csv" "zoppi.csv" "closr_A.csv" "closr_B.csv"; do
  n=0
  for f in $T/audit/$pat; do [ -f "$f" ] && cp "$f" results/round3/reevaluation/ && n=$((n+1)); done
  [ $n -gt 0 ] && ok "audit/$pat ($n files)" || miss "audit/$pat"
done

echo "== nidslint reports (Section 4.6, Table 8, supplement S7.6, S7.12) =="
for pat in "lint_clean_*.md" "lint_clean_*.json" "lint_raw_*.md" "lint_raw_*.json" "lint_inject.csv"; do
  n=0
  for f in $T/audit/$pat; do [ -f "$f" ] && cp "$f" results/round3/nidslint/ && n=$((n+1)); done
  [ $n -gt 0 ] && ok "audit/$pat ($n files)" || miss "audit/$pat"
done

echo "== cleaning reports for the added datasets (Table 2) =="
cpf "$T/data_unsw/processed/unsw_report.json" results/round3/reports/
for f in $T/data_iot2023/processed/ciciot2023*_report.json; do cpf "$f" results/round3/reports/; done

echo "== safety check: no data files, weights or Persian text =="
find . -type f \( -name "*.parquet" -o -name "*.npy" -o -name "*.pkl" -o -name "*.pt" -o -name "*.pth" \) -not -path "./.git/*" | head
python - <<'PY'
import glob, re
bad = [f for f in glob.glob("**/*.py", recursive=True) + glob.glob("**/*.sh", recursive=True)
       if re.search("[\u0600-\u06FF]", open(f, encoding="utf-8", errors="ignore").read())]
print("files with Persian text (translate before pushing):", bad if bad else "none")
PY
find results -type f -size +50M -exec ls -lh {} \;   # GitHub rejects files over 100 MB
du -sh .
echo "DONE: $OK copied, $MISS missing"
