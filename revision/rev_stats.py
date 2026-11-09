"""Statistics for the revision: hierarchical bootstrap intervals and effect sizes for every paper
comparison, plus summaries of the revision experiments (E1-E6).

Usage: python rev_stats.py [results_dir]      (default ~/thesis/loao)
Writes <results_dir>/tables/rev_*.csv and .md and prints them.
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from scipy import stats

D = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/thesis/loao")
OUT = os.path.join(D, "tables")
os.makedirs(OUT, exist_ok=True)
DS = ["cic2017", "cic2017i", "cic2018"]
NAME = {"cic2017": "2017 orig.", "cic2017i": "2017 corr.", "cic2018": "2018"}
B = 10000
RNG = np.random.default_rng(12345)


def read(name):
    p = os.path.join(D, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    m = int(ok.sum())
    if m:
        pv = p[ok]
        idx = np.argsort(pv)
        adj = np.minimum(np.maximum.accumulate((m - np.arange(m)) * pv[idx]), 1.0)
        tmp = np.empty(m)
        tmp[idx] = adj
        out[ok] = tmp
    return out


def hier_boot(diff):
    """diff: Series indexed by (seed, heldout). Resample seeds, then families within each drawn seed.
    Returns the 2.5% and 97.5% percentiles of the mean difference."""
    by_seed = [g.to_numpy() for _, g in diff.groupby(level=0)]
    ns = len(by_seed)
    means = np.empty(B)
    for b in range(B):
        pick = RNG.integers(0, ns, ns)
        vals = [by_seed[i][RNG.integers(0, len(by_seed[i]), len(by_seed[i]))].mean() for i in pick]
        means[b] = np.mean(vals)
    return np.percentile(means, [2.5, 97.5])


def compare(a, b, metric="det_fpr1"):
    """a, b: frames with seed, heldout, metric (unseen rows). Paired on (seed, heldout)."""
    j = (a.set_index(["seed", "heldout"])[[metric]]
         .join(b.set_index(["seed", "heldout"])[[metric]], lsuffix="_a", rsuffix="_b", how="inner").dropna())
    if j.empty:
        return None
    d = j[f"{metric}_a"] - j[f"{metric}_b"]
    ps = d.groupby(level=0).mean()
    n = len(ps)
    mean = ps.mean()
    hw = stats.t.ppf(0.975, n - 1) * ps.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    p_t = stats.ttest_1samp(ps, 0).pvalue if n > 1 and ps.std() > 0 else np.nan
    lo, hi = hier_boot(d)
    dz = mean / ps.std(ddof=1) if n > 1 and ps.std() > 0 else np.nan
    return dict(A=j[f"{metric}_a"].groupby(level=0).mean().mean(), B=j[f"{metric}_b"].groupby(level=0).mean().mean(),
                delta_pts=100 * mean, t_ci_pts=100 * hw, boot_lo_pts=100 * lo, boot_hi_pts=100 * hi,
                dz=dz, p_t=p_t, n_seeds=n, seeds_positive=int((ps > 0).sum()))


def finish(rows, name, group="dataset"):
    t = pd.DataFrame([r for r in rows if r])
    if t.empty:
        print(f"[{name}] no data")
        return t
    if "p_t" in t:
        t["p_holm"] = np.nan
        for g in t[group].unique():
            m = t[group] == g
            t.loc[m, "p_holm"] = holm(t.loc[m, "p_t"].to_numpy())
    t = t.round(4)
    t.to_csv(os.path.join(OUT, f"{name}.csv"), index=False)
    try:
        open(os.path.join(OUT, f"{name}.md"), "w").write(t.to_markdown(index=False))
    except ImportError:
        pass
    print(f"\n===== {name} =====\n{t.to_string(index=False)}")
    return t


def unseen(df, **flt):
    q = df[df.role == "unseen"]
    for k, v in flt.items():
        q = q[q[k] == v]
    return q


R = {d: read(f"results_{d}.csv") for d in DS}
P = {d: read(f"pitfalls_{d}.csv") for d in DS}
noisy = read(os.path.join("old_2018_with_infiltration", "results_cic2018.csv"))

# ---- 1. paper comparisons with hierarchical bootstrap and effect sizes (all available seeds)
rows = []
for d in DS:
    r, p = R[d], P[d]
    if r is None:
        continue
    for m in ("RF", "ENS"):
        ref = unseen(r, fs="all", model=m)
        pairs = [("P1 shortcuts kept", ref, unseen(r, fs="noshortcut", model=m)),
                 ("P2 GA saw held-out family", unseen(r, fs="ga_seen", model=m), unseen(r, fs="ga", model=m)),
                 ("P3 prior-pipeline GA", unseen(r, fs="ga_global", model=m), unseen(r, fs="ga", model=m))]
        if d == "cic2018" and noisy is not None:
            pairs.append(("P4 label-noisy family", unseen(noisy, fs="all", model=m), ref))
        if p is not None:
            cl = unseen(p, variant="clean", model=m)
            pairs += [("P5 threshold on test", unseen(p, variant="thr_test", model=m), cl),
                      ("P6 no de-duplication", unseen(p, variant="dup", model=m), cl)]
        for name, a, b in pairs:
            c = compare(a, b)
            if c:
                rows.append(dict(dataset=d, comparison=name, model=m, **c))
    for m in ("RF", "XGB", "ENS"):
        for fs in ("ga", "mi", "rfimp"):
            c = compare(unseen(r, fs=fs, model=m), unseen(r, fs="all", model=m))
            if c:
                rows.append(dict(dataset=d, comparison=f"FS {fs} vs all", model=m, **c))
    for k in ("det_fpr1", "det_fpr01"):
        c = compare(unseen(r, fs="all", model="CASCADE"), unseen(r, fs="all", model="ENS"), k)
        if c:
            rows.append(dict(dataset=d, comparison=f"CASCADE vs ENS ({k})", model="-", **c))
finish(rows, "rev_main_comparisons")

# ---- 2. E2: conflict removal
rows = []
for d in DS:
    c = read(f"rev_conflict_{d}.csv")
    if c is None:
        continue
    for m in c.model.unique():
        g = unseen(c, config="global", model=m)
        for v in ("trainonly", "none"):
            x = compare(unseen(c, config=v, model=m), g)
            if x:
                rows.append(dict(dataset=d, comparison=f"{v} - global", model=m, **x))
        kn = c[(c.role == "known") & (c.model == m)].groupby(["config", "seed"]).det_fpr1.mean().groupby(level=0).mean()
        rows.append(dict(dataset=d, comparison="known-family detection", model=m,
                         **{f"known_{k}": v for k, v in kn.items()}))
    u = c[(c.role == "unseen") & (c.config == "global")].groupby("heldout").unseen_conflict_rows.mean()
    rows.append(dict(dataset=d, comparison="unseen test rows on conflicting vectors (per seed)", model="-",
                     **{f"n_{k}": v for k, v in u.items()}))
finish(rows, "rev_E2_conflict")

# ---- 3. E1/E4: k-sweep with strict and randomised thresholds
rows = []
for d in DS:
    k = read(f"rev_ksweep_{d}.csv")
    if k is None:
        continue
    for m in k.model.unique():
        base = unseen(k, config="all", model=m)
        for cfg in sorted(k.config.unique()):
            q = unseen(k, config=cfg, model=m)
            kn = k[(k.role == "known") & (k.config == cfg) & (k.model == m)]
            row = dict(dataset=d, config=cfg, model=m, n_feats=q.n_feats.mean(),
                       unseen_strict=q.groupby("seed").det_fpr1.mean().mean(),
                       unseen_random=q.groupby("seed").det_rt_fpr1.mean().mean(),
                       known_random=kn.groupby("seed").det_rt_fpr1.mean().mean(),
                       testfpr_strict=q.test_fpr1.mean(), testfpr_random=q.test_rt_fpr1.mean())
            if cfg != "all":
                x = compare(q, base, "det_rt_fpr1")
                if x:
                    row.update(delta_vs_all_pts=x["delta_pts"], boot_lo=x["boot_lo_pts"], boot_hi=x["boot_hi_pts"],
                               p_t=x["p_t"], n_seeds=x["n_seeds"])
            rows.append(row)
finish(rows, "rev_E1_ksweep")

# E4: stability of per-seed selections (Jaccard between seeds, per fold)
rows = []
for d in DS:
    p = os.path.join(D, f"fs_rev_{d}.json")
    if not os.path.exists(p):
        continue
    fs = json.load(open(p))
    seeds = sorted(fs, key=int)
    folds = sorted({f for s in seeds for f in fs[s]})
    for f in folds:
        for meth in ("ga", "mi_ps", "rfimp_ps"):
            sets = []
            for s in seeds:
                r = fs[s].get(f, {})
                if "ga" not in r:
                    continue
                k = len(r["ga"])
                sets.append(set(r["ga"]) if meth == "ga" else set(r[meth.replace("_ps", "_rank")][:k]))
            if len(sets) >= 2:
                jac = [len(a & b) / len(a | b) for i, a in enumerate(sets) for b in sets[i + 1:]]
                rows.append(dict(dataset=d, fold=f, method=meth, n_seeds=len(sets),
                                 k_range=f"{min(map(len, sets))}-{max(map(len, sets))}", mean_jaccard=np.mean(jac)))
finish(rows, "rev_E4_stability")

# ---- 4. E6: cascade shares (ENS reference from the main results)
rows = []
for d in DS:
    c, r = read(f"rev_cascade_{d}.csv"), R[d]
    if c is None or r is None:
        continue
    ens = unseen(r, fs="all", model="ENS")
    for cfg in sorted(c.config.unique()):
        for k in ("det_fpr1", "det_fpr01"):
            x = compare(unseen(c, config=cfg), ens, k)
            if x:
                q = c[(c.config == cfg) & (c.role == "rare")]
                rare = q.groupby(["eval_family"])[k].mean().to_dict()
                rows.append(dict(dataset=d, config=cfg, metric=k, **x,
                                 **{f"rare_{a}": v for a, v in rare.items()}))
finish(rows, "rev_E6_cascade")

# ---- 5. E5: duplicate fill of the capped pools
rows = []
for d in DS:
    s = read(f"rev_dupstats_{d}.csv")
    if s is None:
        continue
    g = s.groupby("family")[["n_train", "unique_train", "redundant_share", "test_in_train_share"]].mean()
    for fam, v in g.iterrows():
        rows.append(dict(dataset=d, family=fam, **v.to_dict()))
finish(rows, "rev_E5_dupstats")

# ---- 6. E8: non-tree detectors (P1 and feature selection)
rows = []
for d in DS:
    n = read(f"rev_nontree_{d}.csv")
    if n is None:
        continue
    for m in n.model.unique():
        ref = unseen(n, config="all", model=m)
        for cfg, lab in (("noshortcut", "P1 shortcuts kept (all - noshortcut)"), ("ga", "GA - all"),
                         ("mi", "MI - all"), ("rfimp", "RFimp - all")):
            q = unseen(n, config=cfg, model=m)
            x = compare(ref, q) if cfg == "noshortcut" else compare(q, ref)
            if x:
                kn = n[(n.role == "known") & (n.model == m)].groupby(["config", "seed"]).det_fpr1.mean().groupby(level=0).mean()
                rows.append(dict(dataset=d, model=m, comparison=lab, **x, known_all=kn.get("all"), known_cfg=kn.get(cfg)))
finish(rows, "rev_E8_nontree")

# ---- 7. E9: reliance on shortcut fields
rows = []
for d in DS:
    s9 = read(f"rev_shortcut_{d}.csv")
    if s9 is None:
        continue
    for m in s9.model.unique():
        ref = unseen(s9, config="intact", model=m)
        for cfg in ("permuted", "benign_values"):
            x = compare(unseen(s9, config=cfg, model=m), ref)
            if x:
                rows.append(dict(dataset=d, model=m, comparison=f"{cfg} - intact", **x))
finish(rows, "rev_E9_shortcut_reliance")

# ---- 8. E10: GA fitness weight
rows = []
for d in DS:
    g, r = read(f"rev_gaweight_{d}.csv"), R[d]
    if g is None or r is None:
        continue
    for m in g.model.unique():
        main_ga, allf = unseen(r, fs="ga", model=m), unseen(r, fs="all", model=m)
        rows.append(dict(dataset=d, model=m, config="ga_a0.1 (main)", n_feats=main_ga.n_feats.mean(),
                         unseen=main_ga.groupby("seed").det_fpr1.mean().mean()))
        for cfg in sorted(g.config.unique()):
            q = unseen(g, config=cfg, model=m)
            x = compare(q, main_ga)
            y = compare(q, allf)
            rows.append(dict(dataset=d, model=m, config=cfg, n_feats=q.n_feats.mean(),
                             unseen=q.groupby("seed").det_fpr1.mean().mean(),
                             delta_vs_main_ga=x["delta_pts"] if x else np.nan,
                             delta_vs_all=y["delta_pts"] if y else np.nan, p_t=x["p_t"] if x else np.nan))
finish(rows, "rev_E10_gaweight")
print("\nTables written to", OUT)
