"""nidslint: an evaluation linter for zero-day NIDS experiments.

Automates the checkable parts of the reporting checklist from
"Evaluation Choices and Hidden Measurement Errors in Zero-Day Network
Intrusion Detection" (items 1-6). Give it a dataset and, optionally, score
files and per-seed results; it writes a markdown report with PASS/WARN/FAIL
per check.

Usage:
  python nidslint.py data --data flows.parquet --label-col Label \
      [--family-col Family] [--benign BENIGN] [--out report.md]
  python nidslint.py scores --val benign_val_scores.csv --test test_scores.csv \
      [--threshold T] [--fpr 0.01] [--out report.md]
  python nidslint.py seeds --results per_seed.csv --value-col value \
      --res-family-col family [--seed-col seed] [--out report.md]
  python nidslint.py all --data ... --val ... --test ... --results ...

Input formats:
  data: CSV or parquet; one row per flow, numeric features + a label column.
  val:  CSV with one column of benign validation scores (or --col NAME).
  test: CSV with columns score,label (label 0=benign, 1=attack; optional
        family column for per-family detection).
  results: CSV with per-seed per-family detection values in [0,1].
"""
import argparse
import os
import sys
import numpy as np
import pandas as pd

# Known tool/service identifier fields (checklist item 3)
SHORTCUT_NAMES = ["destination port", "dst port", "init_win_bytes_forward",
                  "init_win_bytes_backward", "init fwd win byts", "init bwd win byts",
                  "fwd init win bytes", "bwd init win bytes", "source port", "src port",
                  "protocol", "timestamp", "flow id", "source ip", "destination ip",
                  # testbed host identifiers (e.g. CICIoT2023): TTL encodes sender OS and hop count
                  "time_to_live", "ttl", "protocol type",
                  # UNSW-NB15 TTL fields
                  "sttl", "dttl", "ct_state_ttl"]

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"


def status_line(tag, item, msg):
    return f"- **[{tag}]** (checklist {item}) {msg}"


def read_table(path):
    return pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path, low_memory=False)


# ---------- data checks (checklist items 2, 3, 5) ----------

def check_data(args, lines, R=None):
    """Data checks; appends report lines and fills the dict R with machine-readable results."""
    R = {} if R is None else R
    df = read_table(args.data) if isinstance(args.data, str) else args.data
    lab = args.label_col
    assert lab in df.columns, f"label column '{lab}' not in data"
    feats = [c for c in df.columns
             if c not in (lab, args.family_col) and pd.api.types.is_numeric_dtype(df[c])]
    name = os.path.basename(args.data) if isinstance(args.data, str) else "dataframe"
    lines.append(f"\n## Dataset: {name} ({len(df)} rows, {len(feats)} numeric features)\n")
    X = df[feats].replace([np.inf, -np.inf], np.nan).fillna(0)
    labels = df[lab].astype(str).str.strip()
    benign_mask = labels.str.upper() == args.benign.upper()
    R.update(rows=len(df), n_features=len(feats))

    # item 2: label conflicts and duplicates, counted in the order of Section 3.1 (conflicts first)
    key = pd.util.hash_pandas_object(X, index=False).values
    tmp = pd.DataFrame({"k": key, "benign": benign_mask.values, "lab": labels.values})
    nlab = tmp.groupby("k")["lab"].nunique()
    multi = tmp["k"].isin(nlab.index[nlab > 1]).values
    nb = tmp.groupby("k")["benign"].nunique()
    binary = tmp["k"].isin(nb.index[nb > 1]).values
    rest = tmp[~multi]
    dup_after = int(rest.duplicated(subset=["k", "lab"]).sum())
    R.update(conflict_rows_multilabel=int(multi.sum()), conflict_rows_binary=int(binary.sum()),
             duplicate_rows_after_conflicts=dup_after,
             duplicate_share=float(dup_after / max(1, len(rest))), binary_conflict_share=float(binary.mean()))
    frac_dup = R["duplicate_share"]
    tag = PASS if frac_dup < args.dup_warn else (WARN if frac_dup < args.dup_fail else FAIL)
    lines.append(status_line(tag, 2, f"exact duplicates: {dup_after} rows ({frac_dup:.1%} of the rows left "
                 f"after conflict removal) repeat an earlier row with the same label. Remove duplicates "
                 f"before any split and report the count."))
    frac_conf = R["binary_conflict_share"]
    tag = PASS if frac_conf < args.conf_warn else (WARN if frac_conf < args.conf_fail else FAIL)
    lines.append(status_line(tag, 2, f"label conflicts: {int(multi.sum())} rows share their feature vector "
                 f"with a row of another label; {int(binary.sum())} ({frac_conf:.2%}) with a row of the "
                 f"opposite binary label. Resolve before the split (attack-vs-attack sharing is not a "
                 f"conflict for a binary detector)."))

    # item 3: identifier shortcut screen (behavioural features are listed, not flagged)
    from sklearn.metrics import roc_auc_score
    from sklearn.tree import DecisionTreeClassifier
    y = (~benign_mask).astype(int).values
    ident = [c for c in feats if c.strip().lower() in SHORTCUT_NAMES]
    R["identifier_fields"] = ident
    if ident:
        lines.append(status_line(WARN, 3, f"identifier-like fields present: {ident}. "
                     f"Report results with and without them."))
    rs = np.random.RandomState(args.lint_seed)

    def single_auc(c, rows, yy):
        v = X[c].values[rows]
        if np.all(v == v[0]) or yy.min() == yy.max():
            return 0.5
        h = len(rows) // 2
        dt = DecisionTreeClassifier(max_depth=3, random_state=0)
        dt.fit(v[:h].reshape(-1, 1), yy[:h])
        if yy[h:].min() == yy[h:].max():
            return 0.5
        return float(roc_auc_score(yy[h:], dt.predict_proba(v[h:].reshape(-1, 1))[:, 1]))

    strong_ident, strong_beh = [], []
    if 0 < y.sum() < len(y):
        idx = rs.choice(len(df), min(len(df), 200_000), replace=False)
        for c in feats:
            a = single_auc(c, idx, y[idx])
            if a > args.id_auc:
                (strong_ident if c in ident else strong_beh).append((c, round(a, 3)))
    fam_col0 = args.family_col if args.family_col in df.columns else lab
    ben_rows = np.where(benign_mask.values)[0]
    fams = {f: g for f, g in df.groupby(fam_col0).indices.items()
            if str(f).upper() not in (args.benign.upper(), "BENIGN") and len(g) >= 50}
    fam_ident, fam_ident_all = [], {}
    for fam, gidx in fams.items():
        nf = min(len(gidx), 20_000)
        rows = rs.permutation(np.r_[rs.choice(gidx, nf, replace=False),
                                    rs.choice(ben_rows, min(len(ben_rows), 4 * nf), replace=False)])
        yy = (~benign_mask.values[rows]).astype(int)
        for c in ident:
            a = single_auc(c, rows, yy)
            fam_ident_all[f"{fam}|{c}"] = round(a, 4)
            if a > args.id_fam_auc:
                fam_ident.append((str(fam), c, round(a, 3)))
    R.update(identifier_flags=strong_ident, family_identifier_flags=fam_ident,
             family_identifier_auc=fam_ident_all, behavioural_strong=strong_beh)
    if strong_ident:
        lines.append(status_line(FAIL, 3, f"identifier fields that alone separate attack from "
                     f"benign (depth-3 tree, held-out AUROC > {args.id_auc}): {strong_ident}. Shortcut "
                     f"candidates: report results without them."))
    if fam_ident:
        lines.append(status_line(FAIL, 3, f"identifier fields that alone separate single "
                     f"families from benign (AUROC > {args.id_fam_auc}): {fam_ident[:12]}. A model can "
                     f"learn the family's port or window instead of its behaviour."))
    if not strong_ident and not fam_ident:
        lines.append(status_line(PASS, 3, "no identifier field separates attack traffic or any "
                     "single family from benign on its own."))
    if strong_beh:
        strong_beh.sort(key=lambda t: -t[1])
        lines.append(f"- **[INFO]** (checklist 3) strong single behavioural features "
                     f"(not counted as shortcuts): {strong_beh[:8]}")

    # item 5: benign-looking share per family (identifiers excluded)
    beh = [c for c in feats if c not in ident]
    shares = {}
    for fam, gidx in fams.items():
        nf = min(len(gidx), 20_000)
        rows = rs.permutation(np.r_[rs.choice(gidx, nf, replace=False),
                                    rs.choice(ben_rows, min(len(ben_rows), 4 * nf), replace=False)])
        yy = (~benign_mask.values[rows]).astype(int)
        Xr = X[beh].values[rows]
        h = len(rows) // 2
        dt = DecisionTreeClassifier(max_depth=args.bl_depth, min_samples_leaf=20, random_state=0).fit(Xr[:h], yy[:h])
        p = dt.predict_proba(Xr[h:])[:, 1]
        yt = yy[h:]
        if yt.min() == yt.max():
            continue
        t95 = float(np.quantile(p[yt == 0], 0.95))
        share = float((p[yt == 1] <= t95).mean())
        shares[str(fam)] = round(share, 4)
        if share > args.bl_warn:
            tag = FAIL if share > args.bl_fail else WARN
            lines.append(status_line(tag, 5, f"family '{fam}': {share:.0%} of its held-out rows "
                         f"score no higher than the 95th percentile of benign rows on behavioural "
                         f"features (identifiers excluded) - label-noise suspect; check before "
                         f"training on it."))
    R["benign_like_share"] = shares
    lines.append(status_line(WARN, 2, "release provenance cannot be checked automatically: "
                 "name the dataset release (original or corrected) in the paper."))
    lines.append(status_line(WARN, 4, "fold hygiene cannot be checked from data alone: "
                 "confirm feature selection, model selection and threshold tuning run "
                 "inside each fold without the held-out family."))
    return R


# ---------- score checks (checklist item 1) ----------

def check_scores(args, lines):
    sv = read_table(args.val)
    col = args.col if args.col else sv.columns[0]
    s_val = sv[col].astype(float).values
    st = read_table(args.test)
    assert {"score", "label"} <= set(st.columns), "test file needs columns: score,label"
    s_te, y_te = st["score"].astype(float).values, st["label"].astype(int).values
    lines.append(f"\n## Scores: val n={len(s_val)}, test n={len(s_te)} "
                 f"(attack share {y_te.mean():.1%})\n")
    for fpr in (args.fpr, 0.001):
        t = float(np.quantile(s_val, 1 - fpr))
        n, n_gt, n_eq = len(s_val), int((s_val > t).sum()), int((s_val == t).sum())
        q = 0.0 if n_eq == 0 else float(np.clip((fpr * n - n_gt) / n_eq, 0.0, 1.0))
        strict_fpr = float((s_te[y_te == 0] > t).mean())
        exp_fpr = strict_fpr + q * float((s_te[y_te == 0] == t).mean())
        det_strict = float((s_te[y_te == 1] > t).mean())
        det_rand = det_strict + q * float((s_te[y_te == 1] == t).mean())
        tie_mass = n_eq / n
        tag = PASS if tie_mass < 0.001 else WARN
        lines.append(status_line(tag, 1, f"budget {fpr:.1%}: strict threshold t={t:.6g} "
                     f"spends a realised FPR of {strict_fpr:.3%} (ties at t: {tie_mass:.2%} "
                     f"of validation). Strict detection {det_strict:.1%}; tie-aware "
                     f"(randomised NP, q={q:.3f}) detection {det_rand:.1%}, realised FPR "
                     f"{exp_fpr:.3%}. Report detection at the fixed budget together with "
                     f"the realised rate."))
    if args.threshold is not None:
        t0 = float(args.threshold)
        r_fpr = float((s_te[y_te == 0] > t0).mean())
        det = float((s_te[y_te == 1] > t0).mean())
        tag = PASS if r_fpr <= 1.5 * args.fpr else FAIL
        lines.append(status_line(tag, 1, f"claimed threshold {t0:g}: detection {det:.1%} at a "
                     f"realised FPR of {r_fpr:.2%}. A detection claim is comparable only "
                     f"at its realised FPR."))


# ---------- seed checks (checklist item 6) ----------

def check_seeds(args, lines):
    df = read_table(args.results)
    fam, val = args.res_family_col, args.value_col
    assert {fam, val} <= set(df.columns), f"results file needs columns: {fam},{val}"
    seeds = df[args.seed_col].nunique() if args.seed_col in df.columns else 1
    lines.append(f"\n## Per-seed results: {seeds} seeds, "
                 f"{df[fam].nunique()} families\n")
    tag = PASS if seeds >= 10 else (WARN if seeds >= 5 else FAIL)
    lines.append(status_line(tag, 6, f"{seeds} seeds; ten or more are needed because "
                 f"unseen-family detection is bistable."))
    v = df[val].astype(float)
    bis = float(((v < 0.1) | (v > 0.9)).mean())
    lines.append(status_line(WARN if bis > 0.4 else PASS, 6,
                 f"bistability: {bis:.0%} of per-seed values lie below 0.1 or above 0.9. "
                 f"Report per-family per-seed values, not only means."))
    for f, g in df.groupby(fam)[val]:
        g = g.astype(float)
        if len(g) >= 3 and g.min() < 0.1 and g.max() > 0.9:
            lines.append(status_line(FAIL, 6, f"family '{f}' flips between "
                         f"{g.min():.2f} and {g.max():.2f} across seeds - a mean over "
                         f"seeds misrepresents it."))


def main():
    ap = argparse.ArgumentParser(description="Evaluation linter for zero-day NIDS experiments")
    ap.add_argument("mode", choices=["data", "scores", "seeds", "all"])
    ap.add_argument("--data"); ap.add_argument("--label-col", default="Label")
    ap.add_argument("--family-col", default="Family"); ap.add_argument("--benign", default="BENIGN")
    ap.add_argument("--val"); ap.add_argument("--test"); ap.add_argument("--col")
    ap.add_argument("--threshold", type=float); ap.add_argument("--fpr", type=float, default=0.01)
    ap.add_argument("--results"); ap.add_argument("--value-col", default="value")
    ap.add_argument("--seed-col", default="seed")
    ap.add_argument("--res-family-col", default="family")
    ap.add_argument("--out", default="nidslint_report.md")
    ap.add_argument("--json", default=None, help="also write machine-readable results")
    # thresholds (defaults used for every result in the paper)
    ap.add_argument("--dup-warn", type=float, default=0.05); ap.add_argument("--dup-fail", type=float, default=0.30)
    ap.add_argument("--conf-warn", type=float, default=0.001); ap.add_argument("--conf-fail", type=float, default=0.01)
    ap.add_argument("--id-auc", type=float, default=0.90); ap.add_argument("--id-fam-auc", type=float, default=0.95)
    ap.add_argument("--bl-warn", type=float, default=0.20); ap.add_argument("--bl-fail", type=float, default=0.40)
    ap.add_argument("--bl-depth", type=int, default=6); ap.add_argument("--lint-seed", type=int, default=0)
    args = ap.parse_args()
    lines = ["# nidslint report",
             "Checklist items follow 'Evaluation Choices and Hidden Measurement Errors "
             "in Zero-Day Network Intrusion Detection' (Section 5)."]
    R = {}
    if args.mode in ("data", "all") and args.data:
        check_data(args, lines, R)
    if args.mode in ("scores", "all") and args.val and args.test:
        check_scores(args, lines)
    if args.mode in ("seeds", "all") and args.results:
        check_seeds(args, lines)
    report = "\n".join(lines) + "\n"
    with open(args.out, "w") as f:
        f.write(report)
    print(report)
    if args.json:
        import json
        json.dump(R, open(args.json, "w"), indent=1, default=str)
    print(f"[OK] wrote {args.out}")


if __name__ == "__main__":
    main()
