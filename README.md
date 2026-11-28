# How Much of a Zero-Day Detection Rate Is Measurement? Re-evaluating Published Claims and Evaluation Choices in Network Intrusion Detection

Code, per-seed results and figures for the paper of the same title (Shayan Kheirabadi, Shahriar Mohammadi,
Mohammad Hadi Zahedi; submitted to *Computers & Security*). An earlier, narrower version was titled "Evaluation
Choices and Hidden Measurement Errors in Zero-Day Network Intrusion Detection".

The study asks how much of a reported zero-day detection rate is measurement. It (1) re-evaluates five published
zero-day claims (2020-2026) under their authors' protocol and at a fixed 1% false-positive rate with thresholds set on
benign validation flows; (2) tests whether held-out-family results transfer to another network (train on CIC-IDS2017,
test on CSE-CIC-IDS2018); and (3) measures, under a leave-one-attack-family-out (LOAO) protocol over ten seeds, how
seven evaluation choices, threshold ties and bistable detection move unseen-family detection on the original and
corrected CIC-IDS2017 releases, CSE-CIC-IDS2018, CICIoT2023 and UNSW-NB15, plus an audit of Edge-IIoTset. It also
releases **nidslint**, a checker that finds shortcut fields and benign-looking families from the data alone.

## Repository layout

| Folder | Contents |
|---|---|
| `preprocessing/` | Cleaning of each release: identifier removal, NaN/Inf rows, label-conflicting vectors, duplicates |
| `experiments/` | Shared splits (`loao_common.py`), per-fold feature selection, the LOAO runs and the pitfall ablation |
| `revision/` | Robustness checks E1-E10 (`rev_*.py`), the queue that runs them (`rev_queue.sh`) and their statistics (`rev_stats.py`) |
| `round3/` | Round-3 runs: UNSW-NB15 and CICIoT2023 preparation, patched LOAO code, cross-environment test (`xenv.py`), perturbation test (`perturb.py`) and the queues that ran them |
| `reevaluation/` | Re-evaluation of five published claims (Section 4.5): Hindy et al., Sarhan et al., Mchina et al., Zoppi et al., Wilkie et al. (CLAD) |
| `nidslint/` | The nidslint checker and its validation on raw releases and injected faults (Section 4.6) |
| `analysis/` | Statistics (paper Tables 3, 5, 6), ten-seed round-3 statistics (`round3b_stats.py`), figures (Figures 1-5), supplementary tables |
| `results/` | Per-seed result files (`results_<release>.csv`, `pitfalls_<release>.csv`, seeds 0-9), robustness checks and the perturbation test (`revision/`, seeds 0-9), round-3 results (`round3/`: UNSW-NB15, CICIoT2023, cross-environment, re-evaluations, nidslint reports), selected features, tables and supplement CSVs |
| `figures/` | Paper figures (PDF and PNG) |

Release keys: `cic2017` = CIC-IDS2017 original, `cic2017i` = CIC-IDS2017 corrected (Liu et al., CNS 2022),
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
| LYCOS-IDS2017 (for the CLAD re-evaluation; Rosay et al., ICISSP 2022) | see the CLAD repository (<https://github.com/jackwilkie/CLOSR>) | `~/thesis/data_lycos/lycos.csv` |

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
python preprocessing/balance_v2.py && python experiments/ga_v4.py   # thesis GA (P3), original CIC-IDS2017 only

# 3. Per-fold feature selection (long: hours per release)
for ds in cic2017 cic2017i cic2018; do python experiments/fs_per_fold.py $ds; done

# 4. LOAO runs and pitfall ablation (long)
for ds in cic2017 cic2017i cic2018; do python experiments/loao.py $ds --seeds 0 1 2 3 4 5 6 7 8 9; done
for ds in cic2017 cic2017i cic2018; do python experiments/pitfalls.py $ds --seeds 0 1 2 3 4 5 6 7 8 9; done
# P4 (label-noisy family): run loao.py cic2018 with Infiltration in MAIN instead of RARE
# (loao_common.py) and keep the output in ~/thesis/loao/old_2018_with_infiltration/

# 5. Tables, figures, supplement
python analysis/stats.py                          # paper Tables 3, 5, 6 -> ~/thesis/loao/tables
python analysis/make_figs.py results figures      # Figures 1-4
python analysis/make_supplement.py results results/supplement   # supplement S1, S3a, S5
python analysis/export_fs.py                      # supplement S3b (feature lists), S4 (versions)
```

## Robustness checks (E1-E10, threshold ties)

The revision scripts import `loao_common.py`, so copy `experiments/*.py` and `revision/*` into one folder
(`~/thesis/loao_code`) and run the queue from there. Every step is resumable and writes `~/thesis/loao/rev_<check>_<release>.csv`.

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
| E1 fixed feature budgets, threshold ties | `rev_fs.py`, `rev_run.py --exp ksweep` | Fig. 5, Section 4.4, Table 4 (tie row), S6.6-S6.7 |
| E2 label-conflict handling | `rev_build_data.py`, `rev_run.py --exp conflict` | Table 4, Section 4.4, S6.2 |
| E4 GA rerun per seed | `rev_fs.py --ga` | Section 4.3, S6.8-S6.9 |
| E5 duplicates in capped pools | `rev_dupstats.py` | Section 4.1, S6.1 |
| E6 cascade budget shares | `rev_run.py --exp cascade` | Section 4.2, Table 4, S6.5 |
| E8 non-tree controls (LR, MLP) | `rev_run.py --exp nontree` | Table 4, Section 4.3, S6.4 |
| E9 shortcut reliance at test time | `rev_run.py --exp shortcut` | Table 4, Section 4.1, S6.3 |
| E10 GA fitness weight | `rev_fs.py --alpha`, `rev_run.py --exp gaweight` | Section 4.3, S6.9 |

## Round 3: added datasets, cross-environment test, re-evaluations, nidslint (paper v3)

Round 3 runs from `~/thesis/rev3` (copy `round3/*`, `reevaluation/*` and `nidslint/*` there). `patch_rev3.py` makes
patched copies of the LOAO code (`~/thesis/rev3_code` with UNSW-NB15 and CICIoT2023, `~/thesis/p4_code` for P4 on
seeds 5-9) and never edits the originals. The two queues are resumable; `rev3_status.sh` and `rev3_progress.py` show progress.

```bash
mkdir -p ~/thesis/rev3 && cp round3/* reevaluation/* nidslint/* ~/thesis/rev3/ && cd ~/thesis/rev3
nohup bash rev3_queue.sh  > ~/thesis/rev3_logs/queue.log 2>&1 &   # UNSW-NB15, CICIoT2023, xenv, P4 seeds 5-9,
                                                                   # E2/E6/E8/E9/E10 seeds 5-9, perturbation, GA reruns
nohup bash extra_queue.sh > ~/thesis/rev3_logs/extra.log 2>&1 &   # CLAD (Wilkie et al.) and Zoppi et al.
bash aud_queue.sh                                                  # Hindy et al. and Mchina et al. (round 1 audit)
python ../release/zero-day-nids-evaluation/analysis/round3b_stats.py   # ten-seed S6 tables -> results/tables/round3b_*
python ../release/zero-day-nids-evaluation/analysis/round3b_p4_ga.py   # S6.9 vs seed-0 GA, P4 at ten seeds (after collecting)
python ../release/zero-day-nids-evaluation/analysis/round3_subset_overlap.py   # S6.8, ten seeds
python ../release/zero-day-nids-evaluation/analysis/round3_crosscheck.py       # Tables 7 and 9, UNSW-NB15 and CICIoT2023 numbers
```

The CLAD re-evaluation clones the authors' code (<https://github.com/jackwilkie/CLOSR>) and loads their released
checkpoint through `safe_load.py`, a restricted unpickler that admits only tensors and containers.

`nidslint` usage:

```bash
python nidslint/nidslint.py data   --data flows.parquet --benign BENIGN --out report.md --json report.json
python nidslint/nidslint.py scores --val val_scores.csv --test test_scores.csv --col score --fpr 0.01
python nidslint/nidslint.py seeds  --results per_seed.csv --value-col det_fpr1 --res-family-col heldout
```

## Where each paper result comes from

| Paper item | Script | File |
|---|---|---|
| Table 2 (cleaning) | `preprocessing/*`, `round3/prep_*.py` | `results/report_<release>.json`, `results/round3/reports/` |
| Table 3 (pitfalls P1-P7) | `analysis/stats.py` | `results/tables/table1_pitfalls.*` |
| Table 4 (robustness checks, ten seeds) | `analysis/round3b_stats.py` | `results/tables/round3b_E2.csv`, `_E6`, `_E8`, `_E9`; tie row: `results/tables/rev_E1_ksweep.*` |
| Table 5 (cascade) | `analysis/stats.py` | `results/tables/table3_cascade.*` |
| Table 6 (feature selection) | `analysis/stats.py` | `results/tables/table2_feature_selection.*` |
| Section 4.3 GA reruns and fitness weight (E4, E10) | `analysis/round3b_stats.py` | `results/tables/round3b_E410.csv`, `round3b_E1.csv` |
| Section 4.4 perturbation test | `round3/perturb.py`, `analysis/round3b_stats.py` | `results/revision/results_perturb.csv`, `results/tables/round3b_perturb.json` |
| Table 7 (re-evaluation of published claims) | `reevaluation/*` | `results/round3/reevaluation/` |
| Table 8 (nidslint) | `nidslint/*` | `results/round3/nidslint/` |
| Table 9 (cross-environment) | `round3/xenv.py` | `results/round3/results_xenv.csv` |
| UNSW-NB15 and CICIoT2023 LOAO (Sections 4.2, 4.7) | `round3/patch_rev3.py`, `round3/patch_iot.py`, `experiments/loao.py` | `results/round3/results_unsw.csv`, `results_ciciot2023*.csv` |
| Figures 1-4 | `analysis/make_figs.py` | `figures/` |
| Figure 5 | `analysis/make_fig5.py` | `figures/fig5_ksweep.*` |
| Supplement S1, S3a, S5 | `analysis/make_supplement.py` | `results/supplement/S1_*`, `S3_k`, `S5_*` |
| Supplement S6 (ten seeds) | `analysis/round3b_stats.py`, `analysis/make_s6.py` | `results/tables/round3b_*`, `results/supplement/S6_*` |
| Supplement S7 | `reevaluation/*`, `nidslint/*`, `round3/xenv.py` | `results/round3/` |
| Supplement S3b, S4 | `analysis/export_fs.py` | `results/tables/S3_features.md`, `results/S4_versions.txt` |

## Result file format

`results_<release>.csv`: one row per (seed, held-out family, feature set, model, evaluated family) with
`role` (unseen, known, rare), `n` (test flows), `auroc`, `test_fpr1` / `test_fpr01` (measured benign test FPR) and
`det_fpr1` / `det_fpr01` (detection at the 1% / 0.1% threshold). `pitfalls_<release>.csv` has the same columns with
`variant` (clean, thr_test, dup) in place of the feature set.

## License

Code: MIT (see `LICENSE`). Result files and figures: CC BY 4.0.

## Citation

Please cite the paper (reference to be added on acceptance). See `CITATION.cff`.
