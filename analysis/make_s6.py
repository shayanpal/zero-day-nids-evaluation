"""Build supplement S6 (revision checks E1, E2, E4, E5, E6, E8, E9, E10, ties) as markdown + csv.

Usage: python make_s6.py <rev_dir_5seeds> <rev_dir_ksweep> <main_results_dir> <tables_dir> <out_dir>
  rev_dir_5seeds : rev_{conflict,shortcut,nontree,cascade,gaweight,dupstats}_<ds>.csv
  rev_dir_ksweep : rev_ksweep_<ds>.csv (seeds 0-9)
  main_results_dir: results_<ds>.csv and pitfalls_<ds>.csv (seeds 0-9)
  tables_dir     : rev_E4_stability.csv (from rev_stats.py)
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

REV, KS, MAIN, TAB, OUT = sys.argv[1:6]
os.makedirs(OUT, exist_ok=True)
REL = [("cic2017", "2017 orig."), ("cic2017i", "2017 corr."), ("cic2018", "2018")]
rng = np.random.default_rng(0)
B = 5000
parts = []


def hboot(d):
    """Hierarchical bootstrap (seeds, then families within seed) of a mean difference; returns pts."""
    per = {s: g.to_numpy() for s, g in d.groupby(level=0)}
    seeds = list(per)
    out = np.empty(B)
    for b in range(B):
        ss = rng.choice(seeds, len(seeds))
        out[b] = np.mean([rng.choice(per[s], len(per[s])).mean() for s in ss])
    return 100 * np.percentile(out, 2.5), 100 * np.percentile(out, 97.5)


def holm(p):
    p = np.asarray(p, float)
    adj = np.full(len(p), np.nan)
    ok = ~np.isnan(p)
    idx = np.flatnonzero(ok)
    order = idx[np.argsort(p[ok])]
    run, m = 0.0, ok.sum()
    for i, j in enumerate(order):
        run = max(run, (m - i) * p[j])
        adj[j] = min(1.0, run)
    return adj


def paired(a, b):
    """a, b: Series indexed by (seed, heldout). Returns delta pts, boot lo, hi, raw p, seeds positive."""
    d = (a - b).dropna()
    sm = d.groupby(level=0).mean()
    lo, hi = hboot(d)
    p = stats.ttest_1samp(sm, 0).pvalue if sm.std() > 0 else np.nan
    return 100 * sm.mean(), lo, hi, p, f"{int((sm > 0).sum())}/{len(sm)}"


def unseen(df, **sel):
    q = df[df.role == "unseen"]
    for k, v in sel.items():
        q = q[q[k] == v]
    return q.set_index(["seed", "heldout"])


def seedmean(s):
    return s.groupby(level=0).mean().mean()


def md(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in r.values) + " |")
    return "\n".join(lines)


def emit(df, name, title, note):
    df.to_csv(os.path.join(OUT, f"{name}.csv"), index=False)
    parts.append(f"### {title}\n\n{note}\n\n{md(df)}\n")
    print(f"[ok] {name}: {len(df)} rows")


def fmt_delta(rows):
    df = pd.DataFrame(rows)
    adj = np.full(len(df), np.nan)
    for _, ix in df.groupby("Release").groups.items():
        ix = np.asarray([df.index.get_loc(i) for i in ix])
        adj[ix] = holm(df["p_raw"].to_numpy()[ix])
    df.pop("p_raw")
    df["p (Holm)"] = adj
    df["Delta (pts)"] = df["Delta (pts)"].map(lambda v: f"{v:+.1f}")
    df["95% bootstrap CI"] = [f"[{a:+.1f}, {b:+.1f}]" for a, b in zip(df.pop("lo"), df.pop("hi"))]
    df["p (Holm)"] = df["p (Holm)"].map(lambda v: "" if np.isnan(v) else ("<0.001" if v < 0.001 else f"{v:.3f}"))
    return df


def load(prefix, ds, d=REV):
    p = os.path.join(d, f"{prefix}_{ds}.csv")
    return pd.read_csv(p) if os.path.exists(p) else None


# ---------- S6.1 E5: redundancy in the capped pools ----------
rows = []
for ds, lab in REL:
    d = load("rev_dupstats", ds)
    g = d.groupby("family")[["n_train", "unique_train", "redundant_share", "test_in_train_share", "n_test"]].mean()
    for fam, r in g.iterrows():
        rows.append({"Release": lab, "Family": fam, "Training flows": int(r.n_train),
                     "Unique training flows": int(r.unique_train), "Copies in training": f"{100 * r.redundant_share:.1f}%",
                     "Test flows also in training": f"{100 * r.test_in_train_share:.1f}%", "Test flows": int(r.n_test)})
emit(pd.DataFrame(rows), "S6_1_E5_duplicates", "S6.1 Duplicates in the capped pools without de-duplication (E5)",
     "Mean over seeds 0-4 of the pools the P6 run draws from; families are capped at 15,000 training and 5,000 test flows, Benign at 80,000 and 40,000.")

# ---------- S6.2 E2: label-conflict handling ----------
rows = []
for ds, lab in REL:
    c = load("rev_conflict", ds)
    for m in ("RF", "ENS"):
        g = unseen(c, model=m, config="global").det_fpr1
        rows.append({"Release": lab, "Model": m, "Variant": "removed before the split (reference)",
                     "Unseen @1%": f"{seedmean(g):.3f}", "Delta (pts)": np.nan, "lo": np.nan, "hi": np.nan, "p_raw": np.nan,
                     "Training rows": int(c[(c.model == m) & (c.config == "global")].n_train.mean())})
        for v, vl in (("trainonly", "removed from training data only"), ("none", "not removed")):
            x = unseen(c, model=m, config=v).det_fpr1
            dlt, lo, hi, p, _ = paired(x, g)
            rows.append({"Release": lab, "Model": m, "Variant": vl, "Unseen @1%": f"{seedmean(x):.3f}",
                         "Delta (pts)": dlt, "lo": lo, "hi": hi, "p_raw": p,
                         "Training rows": int(c[(c.model == m) & (c.config == v)].n_train.mean())})
df = fmt_delta(rows)
df.loc[df.Variant.str.contains("reference"), ["Delta (pts)", "95% bootstrap CI"]] = ""
emit(df, "S6_2_E2_conflicts", "S6.2 Where label-conflicting vectors are removed (E2)",
     "Seeds 0-4, all features, unseen-family detection at 1% FPR. All three variants use the same splits.")

rows = []
for ds, lab in REL:
    c = load("rev_conflict", ds)
    u = c[(c.role == "unseen") & (c.model == "ENS")]
    p = u.pivot_table(index="heldout", columns="config", values="det_fpr1")
    flips = u.pivot_table(index=["seed", "heldout"], columns="config", values="det_fpr1")
    nflip = (abs(flips["global"] - flips["none"]) > 0.5).groupby(level=1).sum()
    for fam, r in p.iterrows():
        rows.append({"Release": lab, "Held-out family (ENS)": fam, "Before split": f"{r['global']:.3f}",
                     "Training only": f"{r['trainonly']:.3f}", "Not removed": f"{r['none']:.3f}",
                     "Seeds where |before split - not removed| > 0.5": int(nflip.get(fam, 0))})
emit(pd.DataFrame(rows), "S6_2b_E2_per_family", "S6.2b E2 per held-out family (ENS)",
     "Mean over seeds 0-4. The last column counts seeds in which the conflict variant flips detection by more than 50 points.")

# ---------- S6.3 E9: shortcut reliance ----------
rows = []
for ds, lab in REL:
    s = load("rev_shortcut", ds)
    for m in ("RF", "ENS"):
        base = unseen(s, model=m, config="intact").det_fpr1
        rows.append({"Release": lab, "Model": m, "Unseen flows": "intact (reference)", "Unseen @1%": f"{seedmean(base):.3f}",
                     "Delta (pts)": np.nan, "lo": np.nan, "hi": np.nan, "p_raw": np.nan})
        for v, vl in (("permuted", "shortcut fields shuffled among unseen flows"),
                      ("benign_values", "shortcut fields replaced by benign values")):
            x = unseen(s, model=m, config=v).det_fpr1
            dlt, lo, hi, p, _ = paired(x, base)
            rows.append({"Release": lab, "Model": m, "Unseen flows": vl, "Unseen @1%": f"{seedmean(x):.3f}",
                         "Delta (pts)": dlt, "lo": lo, "hi": hi, "p_raw": p})
df = fmt_delta(rows)
df.loc[df["Unseen flows"].str.contains("reference"), ["Delta (pts)", "95% bootstrap CI"]] = ""
emit(df, "S6_3_E9_shortcut_reliance", "S6.3 Reliance on the shortcut fields at test time (E9)",
     "Seeds 0-4. Models trained with all features; only the unseen test flows are modified.")

rows = []
for ds, lab in REL:
    s = load("rev_shortcut", ds)
    u = s[(s.role == "unseen")]
    p = u.pivot_table(index=["model", "heldout"], columns="config", values="det_fpr1")
    for (m, fam), r in p.iterrows():
        rows.append({"Release": lab, "Model": m, "Held-out family": fam, "Intact": f"{r['intact']:.3f}",
                     "Shuffled": f"{r['permuted']:.3f}", "Benign values": f"{r['benign_values']:.3f}"})
emit(pd.DataFrame(rows), "S6_3b_E9_per_family", "S6.3b E9 per held-out family", "Mean over seeds 0-4.")

# ---------- S6.4 E8: non-tree controls ----------
rows = []
for ds, lab in REL:
    n = load("rev_nontree", ds)
    for m in ("LR", "MLP"):
        base = unseen(n, model=m, config="all").det_fpr1
        for cfg, cl in (("all", "all features"), ("noshortcut", "no shortcut fields"), ("ga", "GA (seed 0)"),
                        ("mi", "MI"), ("rfimp", "RF importance")):
            x = unseen(n, model=m, config=cfg)
            kn = n[(n.role == "known") & (n.model == m) & (n.config == cfg)].det_fpr1.mean()
            if cfg == "all":
                rows.append({"Release": lab, "Model": m, "Features": cl, "Unseen @1%": f"{seedmean(x.det_fpr1):.3f}",
                             "Known @1%": f"{kn:.3f}", "Test FPR": f"{x.test_fpr1.mean():.4f}", "Comparison": "",
                             "Delta (pts)": np.nan, "lo": np.nan, "hi": np.nan, "p_raw": np.nan})
                continue
            if cfg == "noshortcut":
                dlt, lo, hi, p, _ = paired(base, x.det_fpr1)
                comp = "P1: all minus no-shortcut"
            else:
                dlt, lo, hi, p, _ = paired(x.det_fpr1, base)
                comp = "selected minus all"
            rows.append({"Release": lab, "Model": m, "Features": cl, "Unseen @1%": f"{seedmean(x.det_fpr1):.3f}",
                         "Known @1%": f"{kn:.3f}", "Test FPR": f"{x.test_fpr1.mean():.4f}", "Comparison": comp,
                         "Delta (pts)": dlt, "lo": lo, "hi": hi, "p_raw": p})
df = fmt_delta(rows)
df.loc[df.Comparison == "", ["Delta (pts)", "95% bootstrap CI"]] = ""
emit(df, "S6_4_E8_nontree", "S6.4 Non-tree controls: logistic regression and MLP (E8)",
     "Seeds 0-4; signed-log and standardised features; selected feature sets are those of seed 0 (Table 6).")

# ---------- S6.5 E6: cascade budget shares ----------
rows = []
for ds, lab in REL:
    c = load("rev_cascade", ds)
    r = pd.read_csv(os.path.join(MAIN, f"results_{ds}.csv"))
    r = r[(r.fs == "all") & (r.seed <= 4)]
    for fpr, col in (("1%", "det_fpr1"), ("0.1%", "det_fpr01")):
        base = unseen(r, model="ENS")[col]
        for sh in ("share0.5", "share0.7", "share0.8", "share0.9"):
            x = unseen(c, config=sh)[col]
            dlt, lo, hi, p, _ = paired(x, base)
            hb = c[(c.config == sh) & (c.role == "rare") & (c.eval_family == "Heartbleed")][col]
            rows.append({"Release": lab, "FPR": fpr, "ENS share of budget": sh.replace("share", ""),
                         "CASCADE unseen": f"{seedmean(x):.3f}", "Delta vs ENS (pts)": dlt, "Delta (pts)": dlt,
                         "lo": lo, "hi": hi, "p_raw": p, "Heartbleed": f"{hb.mean():.2f}" if len(hb) else "n/a"})
df = fmt_delta(rows).drop(columns=["Delta vs ENS (pts)"])
emit(df, "S6_5_E6_cascade", "S6.5 Cascade with different shares of the alert budget for ENS (E6)",
     "Seeds 0-4, all features. Delta = CASCADE minus ENS alone at the same total budget; Heartbleed is a rare family (11 flows, original CIC-IDS2017).")

# ---------- S6.6 E1 and ties: fixed-k sweep ----------
rows = []
for ds, lab in REL:
    k = load("rev_ksweep", ds, KS).drop_duplicates(["seed", "heldout", "config", "model", "eval_family"])
    for m in ("RF", "ENS"):
        base = unseen(k, model=m, config="all").det_rt_fpr1
        cfgs = ["all"] + [f"{s}_k{kk}" for s in ("mi", "rfimp") for kk in (5, 10, 20, 30)] + ["ga_ps", "mi_ps", "rfimp_ps"]
        for cfg in cfgs:
            x = unseen(k, model=m, config=cfg)
            if x.empty:
                continue
            kn = k[(k.role == "known") & (k.model == m) & (k.config == cfg)].det_rt_fpr1.mean()
            row = {"Release": lab, "Model": m, "Features": cfg, "k": f"{x.n_feats.mean():.1f}",
                   "Seeds": x.index.get_level_values(0).nunique(),
                   "Unseen strict": f"{seedmean(x.det_fpr1):.3f}", "Unseen randomised": f"{seedmean(x.det_rt_fpr1):.3f}",
                   "Known randomised": f"{kn:.3f}", "Test FPR strict": f"{x.test_fpr1.mean():.4f}",
                   "Test FPR randomised": f"{x.test_rt_fpr1.mean():.4f}"}
            if cfg == "all":
                row.update({"Delta (pts)": np.nan, "lo": np.nan, "hi": np.nan, "p_raw": np.nan})
            else:
                dlt, lo, hi, p, _ = paired(x.det_rt_fpr1, base)
                row.update({"Delta (pts)": dlt, "lo": lo, "hi": hi, "p_raw": p})
            rows.append(row)
df = fmt_delta(rows)
df.loc[df.Features == "all", ["Delta (pts)", "95% bootstrap CI"]] = ""
emit(df, "S6_6_E1_ksweep", "S6.6 Fixed feature budgets and threshold ties (E1)",
     "Per-seed MI and RF-importance rankings cut at k features (seeds 0-9); *_ps rows use the per-seed GA size and seeds 0-4. "
     "Strict = flag scores above the validation quantile; randomised = Neyman-Pearson tie-breaking (Section 3.7). "
     "Delta = randomised detection minus all features (randomised).")

rows = []
for ds, lab in REL:
    k = load("rev_ksweep", ds, KS).drop_duplicates(["seed", "heldout", "config", "model", "eval_family"])
    for m in ("RF", "ENS"):
        x = unseen(k, model=m, config="all")
        dlt, lo, hi, p, pos = paired(x.det_rt_fpr1, x.det_fpr1)
        rows.append({"Release": lab, "Model": m, "Strict": f"{seedmean(x.det_fpr1):.3f}",
                     "Randomised": f"{seedmean(x.det_rt_fpr1):.3f}", "Delta (pts)": dlt, "lo": lo, "hi": hi, "p_raw": p,
                     "Seeds with gain": pos, "Test FPR strict": f"{x.test_fpr1.mean():.4f}",
                     "Test FPR randomised": f"{x.test_rt_fpr1.mean():.4f}",
                     "Median validation ties": int(x.val_ties_fpr1.median())})
emit(fmt_delta(rows), "S6_7_ties", "S6.7 Strict against randomised threshold, all features (seeds 0-9)",
     "Validation ties = validation flows whose score equals the threshold at 1% FPR.")

# ---------- S6.8 E4: GA stability ----------
e4 = pd.read_csv(os.path.join(TAB, "rev_E4_stability.csv"))
e4 = e4.rename(columns={"dataset": "Release", "fold": "Held-out family", "method": "Method", "n_seeds": "Seeds",
                        "k_range": "k range", "mean_jaccard": "Mean pairwise Jaccard"})
e4["Release"] = e4["Release"].map(dict(REL))
e4["Method"] = e4["Method"].map({"ga": "GA", "mi_ps": "MI (same k)", "rfimp_ps": "RF importance (same k)"})
e4["Mean pairwise Jaccard"] = e4["Mean pairwise Jaccard"].map(lambda v: f"{v:.2f}")
emit(e4, "S6_8_E4_stability", "S6.8 Overlap of selected subsets across seeds 0-4 (E4)",
     "Mean pairwise Jaccard index of the feature sets selected on the five seeds' training data for one held-out family.")

# ---------- S6.9 E10 and per-seed GA ----------
rows = []
for ds, lab in REL:
    g = load("rev_gaweight", ds)
    k = load("rev_ksweep", ds, KS).drop_duplicates(["seed", "heldout", "config", "model", "eval_family"])
    r = pd.read_csv(os.path.join(MAIN, f"results_{ds}.csv"))
    r = r[r.seed <= 4]
    for m in ("RF", "ENS"):
        base = unseen(r, model=m, fs="ga").det_fpr1
        allf = unseen(r, model=m, fs="all").det_fpr1
        rows.append({"Release": lab, "Model": m, "GA run": "seed-0 GA, weight 0.1 (Table 6)", "k": f"{unseen(r, model=m, fs='ga').n_feats.mean():.1f}",
                     "Unseen @1%": f"{seedmean(base):.3f}", "All features": f"{seedmean(allf):.3f}",
                     "Delta (pts)": np.nan, "lo": np.nan, "hi": np.nan, "p_raw": np.nan})
        for src, cfg, lbl in ((g, "ga_a0.0", "seed-0 GA, weight 0"), (g, "ga_a0.2", "seed-0 GA, weight 0.2"),
                              (k, "ga_ps", "GA rerun on each seed, weight 0.1")):
            x = unseen(src, model=m, config=cfg)
            col = "det_fpr1"
            dlt, lo, hi, p, _ = paired(x[col], base)
            rows.append({"Release": lab, "Model": m, "GA run": lbl, "k": f"{x.n_feats.mean():.1f}",
                         "Unseen @1%": f"{seedmean(x[col]):.3f}", "All features": f"{seedmean(allf):.3f}",
                         "Delta (pts)": dlt, "lo": lo, "hi": hi, "p_raw": p})
df = fmt_delta(rows)
df.loc[df["GA run"].str.contains("Table 6"), ["Delta (pts)", "95% bootstrap CI"]] = ""
emit(df, "S6_9_E10_E4_ga_runs", "S6.9 GA fitness weight and per-seed reruns (E10, E4)",
     "Seeds 0-4, strict threshold. Delta = this GA run minus the seed-0 GA of Table 6.")

# ---------- S6.10 P6 per family on CSE-CIC-IDS2018 ----------
rows = []
for ds, lab in REL:
    p = pd.read_csv(os.path.join(MAIN, f"pitfalls_{ds}.csv"))
    u = p[p.role == "unseen"]
    pv = u.pivot_table(index=["model", "heldout"], columns="variant", values="det_fpr1")
    for (m, fam), r in pv.iterrows():
        rows.append({"Release": lab, "Model": m, "Held-out family": fam, "De-duplicated": f"{r['clean']:.3f}",
                     "Not de-duplicated": f"{r['dup']:.3f}", "Delta (pts)": f"{100 * (r['dup'] - r['clean']):+.1f}"})
emit(pd.DataFrame(rows), "S6_10_P6_per_family", "S6.10 P6 (no de-duplication) per held-out family",
     "Seeds 0-9, unseen-family detection at 1% FPR.")

with open(os.path.join(OUT, "S6.md"), "w") as f:
    f.write("## S6. Revision checks\n\n"
            "Each check changes one element of the protocol and compares it with the reference on the same seeds and folds. "
            "Bootstrap intervals resample seeds and then held-out families within each seed (5,000 draws); p-values are paired "
            "t-tests over seed means, Holm-adjusted within each table and release.\n\n" + "\n".join(parts))
print("done ->", OUT)
