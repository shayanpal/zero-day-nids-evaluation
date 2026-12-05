# A Tie-Aware, Fixed-Budget Evaluation Framework and Automated Checker for Zero-Day Network Intrusion Detection

Code, per-seed results and figures for the paper of the same title by Shayan Kheirabadi, Shahriar Mohammadi and
Mohammad Hadi Zahedi (K. N. Toosi University of Technology). Corresponding author: Shahriar Mohammadi
(mohammadi@kntu.ac.ir).

Machine-learning network intrusion detection systems (NIDS) are often credited with zero-day detection above 95%, but
such numbers rest on evaluation choices that are rarely controlled or checked. This repository contains a framework
that makes those choices explicit, measurable and automatically testable, and every experiment the paper reports.

## The framework

| Component | What it does | Code |
|---|---|---|
| Tie-aware, fixed-budget calibration | Sets the threshold on benign validation flows and breaks score ties at random (Neyman-Pearson rule), so that the realised false-positive rate (FPR) meets its target | `revision/rev_common.py` (`random_thr`, `random_pred`) |
| Unseen-family evaluation harness | Family-level leave-one-attack-out (LOAO) at a fixed FPR, ten seeds, hierarchical bootstrap statistics, a noise-floor test on perturbed training data and a cross-capture test with local recalibration | `experiments/`, `revision/`, `round3/` |
| **nidslint** | Checks flow tables, benign scores and per-seed results and reports PASS, WARN or FAIL per check | `nidslint/nidslint.py` |

The framework is then used three ways: to re-evaluate five published zero-day claims (2020-2026), to rank seven
evaluation choices by their measured effect, and to test how far same-capture results reach in another network.

## Main findings

- **Published claims.** At a fixed 1% FPR, none of the five re-evaluated claims holds. The framework locates the
  evaluation choice behind four of them: an unreported 8% FPR (88% detection becomes 65% at 1%), a ranking made at
  unequal FPRs that reverses (77% against 17% becomes 9% against 67%), a zero-day test set of 23 flows (AUROC 0.997;
  39% under family hold-out) and a threshold set from test labels. The fifth claim could not be rebuilt.
- **Ties.** Under the usual strict threshold rule, forests realise 0.83% instead of 1% FPR. Tie-aware calibration
  removes almost 40% of the apparent advantage of an ensemble over a random forest.
- **Evaluation choices.** The dataset release, port shortcuts and one label-noisy family move unseen-family detection
  by 12 to 51 points; removing a random 0.5% of training rows flips 6% of runs.
- **Another network.** Trained on CIC-IDS2017 and recalibrated on CSE-CIC-IDS2018 benign traffic, detection falls to
  3% of unseen and 22% of trained-on families: same-capture results are upper bounds on zero-day detection.
- **nidslint.** On injected faults it counts duplicates and label conflicts exactly and raises no flag on fault-free
  controls; on CICIoT2023 it named the four benign-looking families (later detected at 0.20 to 0.26) before their
  detection results existed.

## nidslint quick start

```bash
pip install numpy pandas scikit-learn pyarrow
# 1. Data: duplicates, label conflicts, identifier shortcuts, benign-looking families
python nidslint/nidslint.py data   --data flows.parquet --label-col Label --family-col Family --benign BENIGN \
                                   --out report.md --json report.json
# 2. Scores: realised FPR on benign test flows, tie mass at the threshold, tie-aware detection
python nidslint/nidslint.py scores --val val_scores.csv --test test_scores.csv --col score --fpr 0.01
# 3. Seeds: seed-unstable (bistable) families in per-seed results
python nidslint/nidslint.py seeds  --results per_seed.csv --value-col det_fpr1 --res-family-col heldout
# All checks at once
python nidslint/nidslint.py all --data flows.parquet --val val_scores.csv --test test_scores.csv --results per_seed.csv
```

Input formats: `--data` is a CSV or parquet file with one row per flow, numeric features and a label column;
`--val` holds one column of benign validation scores; `--test` has `score` and `label` columns (0 = benign,
1 = attack, optional family column); `--results` has per-seed, per-family detection values in [0, 1].

Default limits (all can be changed on the command line, except the 1.5x FPR and seed-count rules): duplicates WARN at 5% and FAIL at 30% (`--dup-warn`,
`--dup-fail`); label conflicts WARN at 0.1% and FAIL at 1% (`--conf-warn`, `--conf-fail`); an
identifier-like field (such as a port, address or time stamp) that alone separates attack from benign flows with
AUROC above 0.90, or one family from benign flows above 0.95, fails as a shortcut (`--id-auc`, `--id-fam-auc`); a family whose flows a depth-6 tree takes for benign at more than
20% (WARN) or 40% (FAIL) is flagged as benign-looking (`--bl-warn`, `--bl-fail`, `--bl-depth`). The score check
fails when the realised FPR on benign test flows exceeds 1.5 times the target; the seed check wants at least ten
seeds (WARN from five) and flags families whose detection flips between near 0 and near 1 across seeds.

## Repository layout

| Folder | Contents |
|---|---|
| `preprocessing/` | Cleaning of each release: identifier removal, NaN/Inf rows, label-conflicting vectors, duplicates |
| `experiments/` | Shared splits (`loao_common.py`), per-fold feature selection, the LOAO runs and the pitfall ablation |
| `revision/` | Robustness checks E1-E10 (`rev_*.py`), tie-aware thresholds (`rev_common.py`), the queue that runs them (`rev_queue.sh`) and their statistics (`rev_stats.py`) |
| `round3/` | UNSW-NB15 and CICIoT2023 preparation, patched LOAO code, cross-capture test (`xenv.py`), perturbation test (`perturb.py`) and the queues that ran them |
| `reevaluation/` | Re-evaluation of five published claims (paper Section 4.5): Hindy et al., Sarhan et al., Mchina et al., Zoppi et al., Wilkie et al. (CLAD) |
| `nidslint/` | The nidslint checker and its validation on raw releases and injected faults (paper Section 4.6) |
| `analysis/` | Statistics, ten-seed statistics (`round3b_stats.py`), figures (Figures 1-5) and supplementary tables |
| `results/` | Per-seed result files (seeds 0-9), robustness checks and the perturbation test (`revision/`), round-3 results (`round3/`: UNSW-NB15, CICIoT2023, cross-capture, re-evaluations, nidslint reports), selected features, tables and supplement CSVs |
| `figures/` | Paper figures (PDF and PNG) |

Release keys: `cic2017` = CIC-IDS2017 original, `cic2017i` = CIC-IDS2017 corrected (Liu et al., 2022),
`cic2018` = CSE-CIC-IDS2018 original, `ciciot2023` = CICIoT2023 (sampled; `ciciot2023b` = resampled check),
`unsw` = UNSW-NB15.

## Data

The datasets are not redistributed here. Download them from their authors:

| Release | Source | Expected location |
|---|---|---|
| CIC-IDS2017 (original, MachineLearningCVE CSVs) | <https://www.unb.ca/cic/datasets/ids-2017.html> | `~/thesis/data/*.csv` |
| CIC-IDS2017 (corrected) | <https://intrusion-detection.distrinet-research.be/CNS2022/> | `~/thesis/data_2017_improved/*.csv` |
| CSE-CIC-IDS2018 (original, Processed Traffic Data for ML Algorithms) | <https://www.unb.ca/cic/datasets/ids-2018.html> | `~/thesis/data_2018/*.csv` |
| Edge-IIoTset (DNN-EdgeIIoT-dataset.csv) | <https://ieee-dataport.org/documents/edge-iiotset-new-comprehensive-realistic-cyber-security-dataset-iot-and-iiot-applications> | `~/thesis/data_edge/` |
| CICIoT2023 (CSV files) | <https://www.unb.ca/cic/datasets/iotdataset-2023.html> | `~/thesis/data_iot2023/` |
| UNSW-NB15 (official training and testing sets) | <https://research.unsw.edu.au/projects/unsw-nb15-dataset> | `~/thesis/data_unsw/` |
| LYCOS-IDS2017 (for the CLAD re-evaluation; Rosay et al., 2022) | see the CLAD repository (<https://github.com/jackwilkie/CLOSR>) | `~/thesis/data_lycos/lycos.csv` |

All scripts read and write under `~/thesis/` (results go to `~/thesis/loao/`).

## Environment

Python 3.10 or newer. Exact versions used for the paper are in `results/S4_versions.txt`.

```bash
python -m venv ~/thesis/venv && source ~/thesis/venv/bin/activate
pip install -r requirements.txt
```

## Reproducing the paper

Run from the repository root. Long steps are marked; all are resumable (finished folds are skipped).

```bash
# 1. Clean each release
python preprocessing/check_duplicates.py          # duplicate / conflict audit of original CIC-IDS2017
python preprocessing/preprocess_v2.py             # original CIC-IDS2017 -> ~/thesis/data/processed_v2
python preprocessing/preprocess_2017i.py          # corrected CIC-IDS2017
python preprocessing/preprocess_2018.py           # CSE-CIC-IDS2018 (reads files in chunks)
python preprocessing/preprocess_edge.py           # Edge-IIoTset audit (supplement S2)
python preprocessing/explore_edge.py              # single-field predictiveness (supplement S2.1)

# 2. Data for the pitfall runs
python preprocessing/preprocess_v1_nodedup.py     # original CIC-IDS2017 without de-duplication (P6)
python preprocessing/build_dup_2018.py            # CSE-CIC-IDS2018 without de-duplication (P6)
python preprocessing/balance_v2.py && python experiments/ga_v4.py   # GA feature selector (P3), original CIC-IDS2017 only

# 3. Per-fold feature selection (long: hours per release)
for ds in cic2017 cic2017i cic2018; do python experiments/fs_per_fold.py $ds; done

# 4. LOAO runs and pitfall ablation (long)
for ds in cic2017 cic2017i cic2018; do python experiments/loao.py $ds --seeds 0 1 2 3 4 5 6 7 8 9; done
for ds in cic2017 cic2017i cic2018; do python experiments/pitfalls.py $ds --seeds 0 1 2 3 4 5 6 7 8 9; done
# P4 (label-noisy family): run loao.py cic2018 with Infiltration in MAIN instead of RARE
# (loao_common.py) and keep the output in ~/thesis/loao/old_2018_with_infiltration/

# 5. Tables, figures, supplement
python analysis/stats.py                          # paper Tables 4, 6, 7 -> ~/thesis/loao/tables
python analysis/make_figs.py results figures      # Figures 1-4
python analysis/make_supplement.py results results/supplement   # supplement S1, S3a, S5
python analysis/export_fs.py                      # supplement S3b (feature lists), S4 (versions)
```

### Robustness checks (E1-E10, threshold ties)

The revision scripts import `loao_common.py`, so copy `experiments/*.py` and `revision/*` into one folder
(`~/thesis/loao_code`) and run the queue from there. Every step is resumable and writes
`~/thesis/loao/rev_<check>_<release>.csv`.

```bash
cp experiments/*.py revision/* ~/thesis/loao_code/ && cd ~/thesis/loao_code
nohup bash rev_queue.sh > ~/thesis/rev_logs/queue.log 2>&1 &   # all checks, in priority order
bash rev_status.sh                                              # progress, running step, tracebacks
# threshold ties and fixed-k sweep on seeds 5-9
for d in cic2017 cic2017i cic2018; do python rev_fs.py $d --seeds 5 6 7 8 9; python rev_run.py --exp ksweep $d --seeds 5 6 7 8 9; done
python rev_stats.py                                             # summary tables -> ~/thesis/loao/tables
python analysis/make_s6.py results/revision results/revision results results/tables results/supplement   # supplement S6
python analysis/make_fig5.py results/revision                   # Figure 5
```

| Check | Script call | Paper item |
|---|---|---|
| E1 fixed feature budgets, threshold ties | `rev_fs.py`, `rev_run.py --exp ksweep` | Fig. 5, Section 4.4, Table 5 (tie row), S6.6-S6.7 |
| E2 label-conflict handling | `rev_build_data.py`, `rev_run.py --exp conflict` | Table 5, Section 4.4, S6.2 |
| E4 GA rerun per seed | `rev_fs.py --ga` | Section 4.3, S6.8-S6.9 |
| E5 duplicates in capped pools | `rev_dupstats.py` | Section 4.1, S6.1 |
| E6 cascade budget shares | `rev_run.py --exp cascade` | Section 4.2, Table 5, S6.5 |
| E8 non-tree controls (LR, MLP) | `rev_run.py --exp nontree` | Table 5, Section 4.3, S6.4 |
| E9 shortcut reliance at test time | `rev_run.py --exp shortcut` | Table 5, Section 4.1, S6.3 |
| E10 GA fitness weight | `rev_fs.py --alpha`, `rev_run.py --exp gaweight` | Section 4.3, S6.9 |

### Added datasets, cross-capture test, re-evaluations and nidslint

These runs start from `~/thesis/rev3` (copy `round3/*`, `reevaluation/*` and `nidslint/*` there). `patch_rev3.py`
makes patched copies of the LOAO code (`~/thesis/rev3_code` with UNSW-NB15 and CICIoT2023, `~/thesis/p4_code` for P4
on seeds 5-9) and never edits the originals. The queues are resumable; `rev3_status.sh` and `rev3_progress.py` show
progress.

```bash
mkdir -p ~/thesis/rev3 && cp round3/* reevaluation/* nidslint/* ~/thesis/rev3/ && cd ~/thesis/rev3
nohup bash rev3_queue.sh  > ~/thesis/rev3_logs/queue.log 2>&1 &   # UNSW-NB15, CICIoT2023, xenv, P4 seeds 5-9,
                                                                   # E2/E6/E8/E9/E10 seeds 5-9, perturbation, GA reruns
nohup bash extra_queue.sh > ~/thesis/rev3_logs/extra.log 2>&1 &   # CLAD (Wilkie et al.) and Zoppi et al.
bash aud_queue.sh                                                  # Hindy et al. and Mchina et al.
cd -   # back to the repository root
python analysis/round3b_stats.py          # ten-seed S6 tables -> results/tables/round3b_*
python analysis/round3b_p4_ga.py          # S6.9 vs the seed-0 GA, P4 at ten seeds (after collecting)
python analysis/round3_subset_overlap.py  # S6.8, ten seeds
python analysis/round3_crosscheck.py      # Tables 8 and 10, UNSW-NB15 and CICIoT2023 numbers
```

The CLAD re-evaluation clones the authors' code (<https://github.com/jackwilkie/CLOSR>) and loads their released
checkpoint through `safe_load.py`, a restricted unpickler that admits only tensors and containers.

## Where each paper result comes from

| Paper item | Script | File |
|---|---|---|
| Table 2 (cleaning) | `preprocessing/*`, `round3/prep_*.py` | `results/report_<release>.json`, `results/round3/reports/` |
| Table 4 (pitfalls P1-P7) | `analysis/stats.py` | `results/tables/table1_pitfalls.*` |
| Table 5 (robustness checks, ten seeds) | `analysis/round3b_stats.py` | `results/tables/round3b_E2.csv`, `_E6`, `_E8`, `_E9`; tie row: `results/tables/rev_E1_ksweep.*` |
| Table 6 (cascade) | `analysis/stats.py` | `results/tables/table3_cascade.*` |
| Table 7 (feature selection) | `analysis/stats.py` | `results/tables/table2_feature_selection.*` |
| Section 4.3 GA reruns and fitness weight (E4, E10) | `analysis/round3b_stats.py` | `results/tables/round3b_E410.csv`, `round3b_E1.csv` |
| Section 4.4 perturbation test (noise floor) | `round3/perturb.py`, `analysis/round3b_stats.py` | `results/revision/results_perturb.csv`, `results/tables/round3b_perturb.json` |
| Table 8 (re-evaluation of published claims) | `reevaluation/*` | `results/round3/reevaluation/` |
| Table 9 (nidslint) | `nidslint/*` | `results/round3/nidslint/` |
| Table 10 (cross-capture test) | `round3/xenv.py` | `results/round3/results_xenv.csv` |
| UNSW-NB15 and CICIoT2023 LOAO (Sections 4.2, 4.7) | `round3/patch_rev3.py`, `round3/patch_iot.py`, `experiments/loao.py` | `results/round3/results_unsw.csv`, `results_ciciot2023*.csv` |
| Figures 1-4 | `analysis/make_figs.py` | `figures/` |
| Figure 5 | `analysis/make_fig5.py` | `figures/fig5_ksweep.*` |
| Supplement S1, S3a, S5 | `analysis/make_supplement.py` | `results/supplement/S1_*`, `S3_k`, `S5_*` |
| Supplement S6 (ten seeds) | `analysis/round3b_stats.py`, `analysis/make_s6.py` | `results/tables/round3b_*`, `results/supplement/S6_*` |
| Supplement S7 | `reevaluation/*`, `nidslint/*`, `round3/xenv.py` | `results/round3/` |
| Supplement S3b, S4 | `analysis/export_fs.py` | `results/tables/S3_features.md`, `results/S4_versions.txt` |

Table numbers follow the manuscript (Table 1: closest studies; Table 3: pitfall definitions; Table 11:
evaluation workflow; these three have no script). Some result file names keep their earlier numbering
(`table1_pitfalls`, `table2_feature_selection`, `table3_cascade`).

## Result file format

`results_<release>.csv`: one row per (seed, held-out family, feature set, model, evaluated family) with
`role` (unseen, known, rare), `n` (test flows), `auroc`, `test_fpr1` / `test_fpr01` (measured benign test FPR) and
`det_fpr1` / `det_fpr01` (detection at the 1% / 0.1% threshold). Files from the threshold-tie checks also carry
`det_rt_*`, detection with randomised tie-breaking. `pitfalls_<release>.csv` has the same columns with
`variant` (clean, thr_test, dup) in place of the feature set.

## Earlier versions

Earlier versions of the manuscript were titled "How Much of a Zero-Day Detection Rate Is Measurement? Re-evaluating
Published Claims and Evaluation Choices in Network Intrusion Detection" and "Evaluation Choices and Hidden Measurement
Errors in Zero-Day Network Intrusion Detection". The code and results are the same; the current version reframes the
paper around the framework above.

## License

Code: MIT (see `LICENSE`). Result files and figures: CC BY 4.0.

## Citation

Please cite the paper (reference to be added on publication). See `CITATION.cff`.
