"""Revision experiments under the same LOAO protocol as loao.py. Every row reports detection with the
strict threshold of the main study (det_*) and with randomised tie-breaking (det_rt_*).

  --exp ksweep   E1/E4: per-seed GA, MI and RFimp at the GA's k, and MI/RFimp at fixed k (5, 10, 20, 30)
  --exp conflict E2: label-conflict removal before the split (global) vs. on training data only vs. none
  --exp cascade  E6: cascade with stage-1 budget shares 0.5, 0.7, 0.8, 0.9
  --exp nontree  E8: logistic regression and MLP on all, noshortcut, GA, MI, RFimp (seed-0 selections)
  --exp shortcut E9: models trained on all features; unseen test flows with shortcut fields permuted
                 among themselves, or replaced by values drawn from benign test flows
  --exp gaweight E10: GA selections with fitness weight 0.0 and 0.2 on the removed-feature fraction

Output: ~/thesis/loao/rev_<exp>_<ds>.csv (resumable).
Usage: python rev_run.py --exp ksweep cic2017 --seeds 0 1 2 3 4
"""
import os
import sys
import json
import time
import argparse
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loao_common import load, split, MAIN, RARE, SHORTCUTS, OUT_DIR  # noqa: E402
from rev_common import (REV_DATA, FPRS, fit_score, rows_for, append_rows, done_keys,  # noqa: E402
                        fold_parts, strict_thr)

ap = argparse.ArgumentParser()
ap.add_argument("dataset", choices=["cic2017", "cic2018", "cic2017i"])
ap.add_argument("--exp", required=True, choices=["ksweep", "conflict", "cascade", "nontree", "shortcut", "gaweight"])
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
ap.add_argument("--models", nargs="+", default=None)
ap.add_argument("--ks", type=int, nargs="+", default=[5, 10, 20, 30])
args = ap.parse_args()

out_csv = os.path.join(OUT_DIR, f"rev_{args.exp}_{args.dataset}.csv")
KEY = ["seed", "heldout", "config", "model"]
done = done_keys(out_csv, KEY)
models = args.models or {"cascade": ["ENS"], "nontree": ["LR", "MLP"]}.get(args.exp, ["RF", "ENS"])


def is_done(seed, fold, cfg, model):
    return (str(seed), fold, cfg, model) in done


def base(seed, fold, cfg, model, n_feats, **extra):
    return dict(dataset=args.dataset, exp=args.exp, seed=seed, heldout=fold, config=cfg, model=model,
                n_feats=n_feats, **extra)


# ------------------------------------------------------------------ E1 / E4: k-sweep and per-seed selection
def run_ksweep():
    df, feats = load(args.dataset)
    X_all = df[feats].to_numpy()
    fam_all = df["Family"].to_numpy().astype(object)
    fs_path = os.path.join(OUT_DIR, f"fs_rev_{args.dataset}.json")
    fsr = json.load(open(fs_path)) if os.path.exists(fs_path) else {}
    for seed in args.seeds:
        sp = split(df, args.dataset, seed)
        for fold in MAIN[args.dataset]:
            if fold not in sp["test"]:
                continue
            r = fsr.get(str(seed), {}).get(fold, {})
            configs = {"all": feats}
            if "ga" in r:
                configs["ga_ps"] = r["ga"]
                configs["mi_ps"] = r["mi_rank"][:len(r["ga"])]
                configs["rfimp_ps"] = r["rfimp_rank"][:len(r["ga"])]
            if "mi_rank" in r:
                for k in args.ks:
                    if k < len(feats):
                        configs[f"mi_k{k}"] = r["mi_rank"][:k]
                        configs[f"rfimp_k{k}"] = r["rfimp_rank"][:k]
            else:
                print(f"  [seed {seed} | {fold}] no per-seed ranking yet (run rev_fs.py first)", flush=True)
            tr_idx, y_tr, roles, part_idx = fold_parts(sp, fold, fam_all)
            rows = []
            for cfg, cols in configs.items():
                c = [feats.index(x) for x in cols]
                for model in models:
                    if is_done(seed, fold, cfg, model):
                        continue
                    t0 = time.time()
                    s = fit_score(model, X_all[tr_idx][:, c], y_tr, {k: X_all[v][:, c] for k, v in part_idx.items()})
                    rows += rows_for(base(seed, fold, cfg, model, len(cols)), s, roles, rng_seed=seed * 100 + len(cols))
                    print(f"  [seed {seed} | {fold} | {cfg} ({len(cols)}) | {model}] {time.time()-t0:.0f}s", flush=True)
            append_rows(rows, out_csv)
            summ = ", ".join(f"{x['config']}/{x['model']}={x['det_fpr1']:.3f}|{x['det_rt_fpr1']:.3f}"
                             for x in rows if x["role"] == "unseen")
            if summ:
                print(f"[seed {seed} | held-out {fold}] unseen det@1% strict|random: {summ}", flush=True)


# ------------------------------------------------------------------ E2: where label conflicts are removed
def vec_hash(X):
    return pd.util.hash_pandas_object(pd.DataFrame(X), index=False).to_numpy()


def conflicting(h, labels):
    """Boolean mask of rows whose feature vector occurs with more than one label among the given rows."""
    d = pd.DataFrame({"h": h, "l": labels})
    n = d.groupby("h")["l"].nunique()
    return d["h"].isin(n[n > 1].index).to_numpy()


def run_conflict():
    path = os.path.join(REV_DATA, f"{args.dataset}_confkept.parquet")
    df = pd.read_parquet(path)
    feats = [c for c in df.columns if c not in ("Label", "Family")]
    df[feats] = df[feats].astype(np.float32)
    X_all = df[feats].to_numpy()
    fam_all = df["Family"].to_numpy().astype(object)
    lab_all = df["Label"].to_numpy().astype(object)
    h_all = vec_hash(X_all)
    glob_conf = conflicting(h_all, lab_all)
    print(f"{args.dataset} (conflicts kept): {len(df):,} rows, {int(glob_conf.sum()):,} rows on conflicting vectors",
          flush=True)
    for seed in args.seeds:
        sp = split(df, args.dataset, seed)
        for fold in MAIN[args.dataset]:
            if fold not in sp["test"]:
                continue
            tr_idx, _, roles, part_idx = fold_parts(sp, fold, fam_all)
            local_conf = conflicting(h_all[tr_idx], lab_all[tr_idx])
            n_unseen_conf = int(glob_conf[part_idx[fold]].sum())
            variants = {
                # main study: conflicting vectors dropped everywhere before the split
                "global": (tr_idx[~glob_conf[tr_idx]], {k: v[~glob_conf[v]] for k, v in part_idx.items()}),
                # conflicts resolved with training labels only; validation and test untouched
                "trainonly": (tr_idx[~local_conf], part_idx),
                # no conflict removal at all
                "none": (tr_idx, part_idx),
            }
            rows = []
            for cfg, (tri, parts) in variants.items():
                y_tr = (fam_all[tri] != "Benign").astype(int)
                for model in models:
                    if is_done(seed, fold, cfg, model):
                        continue
                    t0 = time.time()
                    s = fit_score(model, X_all[tri], y_tr, {k: X_all[v] for k, v in parts.items()})
                    rows += rows_for(base(seed, fold, cfg, model, len(feats), n_train=len(tri),
                                          unseen_conflict_rows=n_unseen_conf),
                                     s, roles, rng_seed=seed * 100 + 7)
                    print(f"  [seed {seed} | {fold} | {cfg} | {model}] train {len(tri):,} {time.time()-t0:.0f}s",
                          flush=True)
            append_rows(rows, out_csv)
            summ = ", ".join(f"{x['config']}/{x['model']}={x['det_fpr1']:.3f}" for x in rows if x["role"] == "unseen")
            if summ:
                print(f"[seed {seed} | held-out {fold}] unseen det@1% (conflicting unseen test rows: "
                      f"{n_unseen_conf}): {summ}", flush=True)


# ------------------------------------------------------------------ E6: cascade budget share
SHARES = [0.5, 0.7, 0.8, 0.9]


def cascade_thr(s1_val, s2_val, fpr, share1):
    t1 = np.quantile(s1_val, 1 - fpr * share1)
    flag1 = s1_val > t1
    n2 = int(np.floor(fpr * len(s1_val))) - int(flag1.sum())
    rest = np.sort(s2_val[~flag1])[::-1]
    t2 = np.inf if n2 <= 0 else rest[min(n2, len(rest) - 1)]
    return t1, t2


def run_cascade():
    from sklearn.metrics import roc_auc_score
    df, feats = load(args.dataset)
    X_all = df[feats].to_numpy()
    fam_all = df["Family"].to_numpy().astype(object)
    for seed in args.seeds:
        sp = split(df, args.dataset, seed)
        iso = IsolationForest(n_estimators=200, n_jobs=-1, random_state=seed).fit(X_all[sp["train"]["Benign"]])
        for fold in MAIN[args.dataset]:
            if fold not in sp["test"]:
                continue
            todo = [f"share{s}" for s in SHARES if not is_done(seed, fold, f"share{s}", "CASCADE")]
            if not todo:
                continue
            tr_idx, y_tr, roles, part_idx = fold_parts(sp, fold, fam_all)
            t0 = time.time()
            ens = fit_score("ENS", X_all[tr_idx], y_tr, {k: X_all[v] for k, v in part_idx.items()})
            isos = {k: -iso.score_samples(X_all[v]) for k, v in part_idx.items()}
            ben = ens["benign_test"]
            rows = []
            for share in SHARES:
                cfg = f"share{share}"
                if cfg not in todo:
                    continue
                th = {k: cascade_thr(ens["val"], isos["val"], f, share) for k, f in FPRS.items()}
                pred = {k: {n: (ens[n] > th[k][0]) | (isos[n] > th[k][1]) for n in part_idx} for k in FPRS}
                for name, role in roles.items():
                    r = base(seed, fold, cfg, "CASCADE", len(feats), eval_family=name, role=role, n=len(ens[name]))
                    y = np.r_[np.zeros(len(ben)), np.ones(len(ens[name]))]
                    r["auroc"] = roc_auc_score(y, np.r_[ben, ens[name]]) if len(ens[name]) else np.nan
                    for k in FPRS:
                        r[f"test_{k}"] = float(pred[k]["benign_test"].mean())
                        r[f"det_{k}"] = float(pred[k][name].mean()) if len(ens[name]) else np.nan
                        # share of the cascade's detections that came from stage 2
                        hit = pred[k][name]
                        st2 = (~(ens[name] > th[k][0])) & (isos[name] > th[k][1])
                        r[f"stage2_frac_{k}"] = float(st2.sum() / hit.sum()) if hit.sum() else np.nan
                    rows.append(r)
            append_rows(rows, out_csv)
            summ = ", ".join(f"{x['config']}={x['det_fpr1']:.3f}" for x in rows if x["role"] == "unseen")
            print(f"[seed {seed} | held-out {fold}] cascade unseen det@1%: {summ} ({time.time()-t0:.0f}s)", flush=True)


# ------------------------------------------------------------------ E8: non-tree detectors
def run_nontree():
    df, feats = load(args.dataset)
    X_all = df[feats].to_numpy()
    fam_all = df["Family"].to_numpy().astype(object)
    p = os.path.join(OUT_DIR, f"fs_{args.dataset}.json")
    fs_sel = json.load(open(p)) if os.path.exists(p) else {}
    for seed in args.seeds:
        sp = split(df, args.dataset, seed)
        for fold in MAIN[args.dataset]:
            if fold not in sp["test"]:
                continue
            configs = {"all": feats, "noshortcut": [c for c in feats if c not in SHORTCUTS[args.dataset]]}
            for m in ("ga", "mi", "rfimp"):
                if fs_sel.get(fold, {}).get(m):
                    configs[m] = fs_sel[fold][m]
            tr_idx, y_tr, roles, part_idx = fold_parts(sp, fold, fam_all)
            rows = []
            for cfg, cols in configs.items():
                c = [feats.index(x) for x in cols]
                for model in models:
                    if is_done(seed, fold, cfg, model):
                        continue
                    t0 = time.time()
                    s = fit_score(model, X_all[tr_idx][:, c], y_tr, {k: X_all[v][:, c] for k, v in part_idx.items()})
                    rows += rows_for(base(seed, fold, cfg, model, len(cols)), s, roles, rng_seed=seed * 100 + 11)
                    print(f"  [seed {seed} | {fold} | {cfg} | {model}] {time.time()-t0:.0f}s", flush=True)
            append_rows(rows, out_csv)
            summ = ", ".join(f"{x['config']}/{x['model']}={x['det_fpr1']:.3f}" for x in rows if x["role"] == "unseen")
            if summ:
                print(f"[seed {seed} | held-out {fold}] unseen det@1%: {summ}", flush=True)


# ------------------------------------------------------------------ E9: does the model rely on the shortcut fields?
def run_shortcut():
    df, feats = load(args.dataset)
    X_all = df[feats].to_numpy()
    fam_all = df["Family"].to_numpy().astype(object)
    sc = [feats.index(c) for c in SHORTCUTS[args.dataset]]
    for seed in args.seeds:
        sp = split(df, args.dataset, seed)
        for fold in MAIN[args.dataset]:
            if fold not in sp["test"]:
                continue
            tr_idx, y_tr, roles, part_idx = fold_parts(sp, fold, fam_all)
            rng = np.random.default_rng(seed * 1000 + MAIN[args.dataset].index(fold))
            Xu = X_all[part_idx[fold]]
            Xben = X_all[part_idx["benign_test"]]
            perm = Xu.copy()
            perm[:, sc] = Xu[rng.permutation(len(Xu))][:, sc]          # break the link to the rest of the flow
            benlike = Xu.copy()
            benlike[:, sc] = Xben[rng.integers(0, len(Xben), len(Xu))][:, sc]   # benign-like port and windows
            rows = []
            for model in models:
                todo = [c for c in ("intact", "permuted", "benign_values") if not is_done(seed, fold, c, model)]
                if not todo:
                    continue
                t0 = time.time()
                parts = {k: X_all[v] for k, v in part_idx.items()}
                parts["_perm"], parts["_benlike"] = perm, benlike
                s = fit_score(model, X_all[tr_idx], y_tr, parts)
                for cfg, key in (("intact", fold), ("permuted", "_perm"), ("benign_values", "_benlike")):
                    if cfg not in todo:
                        continue
                    s2 = dict(s)
                    s2[fold] = s[key]
                    rows += [x for x in rows_for(base(seed, fold, cfg, model, len(feats)), s2, roles, rng_seed=seed)
                             if x["role"] == "unseen"]
                print(f"  [seed {seed} | {fold} | {model}] {time.time()-t0:.0f}s", flush=True)
            append_rows(rows, out_csv)
            summ = ", ".join(f"{x['config']}/{x['model']}={x['det_fpr1']:.3f}" for x in rows)
            if summ:
                print(f"[seed {seed} | held-out {fold}] unseen det@1%: {summ}", flush=True)


# ------------------------------------------------------------------ E10: GA fitness weight
def run_gaweight():
    df, feats = load(args.dataset)
    X_all = df[feats].to_numpy()
    fam_all = df["Family"].to_numpy().astype(object)
    p = os.path.join(OUT_DIR, f"fs_rev_alpha_{args.dataset}.json")
    fsa = json.load(open(p)) if os.path.exists(p) else {}
    for seed in args.seeds:
        sp = split(df, args.dataset, seed)
        for fold in MAIN[args.dataset]:
            if fold not in sp["test"]:
                continue
            configs = {f"ga_{key.split('_')[0]}": v[fold]["ga"] for key, v in fsa.items()
                       if key.endswith("_s0") and fold in v and "ga" in v[fold]}
            tr_idx, y_tr, roles, part_idx = fold_parts(sp, fold, fam_all)
            rows = []
            for cfg, cols in configs.items():
                c = [feats.index(x) for x in cols]
                for model in models:
                    if is_done(seed, fold, cfg, model):
                        continue
                    t0 = time.time()
                    s = fit_score(model, X_all[tr_idx][:, c], y_tr, {k: X_all[v][:, c] for k, v in part_idx.items()})
                    rows += rows_for(base(seed, fold, cfg, model, len(cols)), s, roles, rng_seed=seed * 100 + 13)
                    print(f"  [seed {seed} | {fold} | {cfg} ({len(cols)}) | {model}] {time.time()-t0:.0f}s", flush=True)
            append_rows(rows, out_csv)
            summ = ", ".join(f"{x['config']}/{x['model']}={x['det_fpr1']:.3f}" for x in rows if x["role"] == "unseen")
            if summ:
                print(f"[seed {seed} | held-out {fold}] unseen det@1%: {summ}", flush=True)


{"ksweep": run_ksweep, "conflict": run_conflict, "cascade": run_cascade, "nontree": run_nontree,
 "shortcut": run_shortcut, "gaweight": run_gaweight}[args.exp]()
print("ALL DONE ->", out_csv)
