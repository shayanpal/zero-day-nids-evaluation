"""Per-seed feature selection for the revision (E1 k-sweep, E4 seed stability).

For every seed and held-out family, on that seed's training pools WITHOUT the held-out family:
  - full MI ranking and full RF-importance ranking (cheap), always
  - GA selection (expensive), only with --ga; seed 0 reuses the GA of fs_<ds>.json unless --rerun-seed0
Writes ~/thesis/loao/fs_rev_<ds>.json as {seed: {fold: {...}}}; resumable.
Usage: python rev_fs.py cic2017 --seeds 0 1 2 3 4 [--ga]
"""
import os
import sys
import json
import time
import random
import argparse
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loao_common import load, split, MAIN, OUT_DIR  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("dataset", choices=["cic2017", "cic2018", "cic2017i"])
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
ap.add_argument("--ga", action="store_true", help="also run the GA (slow)")
ap.add_argument("--rerun-seed0", action="store_true", help="rerun the GA for seed 0 instead of reusing it")
ap.add_argument("--pop", type=int, default=30)
ap.add_argument("--gens", type=int, default=60)
ap.add_argument("--patience", type=int, default=10)
ap.add_argument("--alpha", type=float, default=None,
                help="GA fitness weight on the fraction of removed features (main study 0.1); writes fs_rev_alpha_<ds>.json")
args = ap.parse_args()

ALPHA = 0.1 if args.alpha is None else args.alpha
if args.alpha is not None:
    args.ga = True
out_path = os.path.join(OUT_DIR, f"fs_rev_{args.dataset}.json" if args.alpha is None
                        else f"fs_rev_alpha_{args.dataset}.json")
result = json.load(open(out_path)) if os.path.exists(out_path) else {}
old_path = os.path.join(OUT_DIR, f"fs_{args.dataset}.json")
old = json.load(open(old_path)) if os.path.exists(old_path) else {}

df, feats = load(args.dataset)
N = len(feats)
X_full = df[feats].to_numpy()
lab_full = df["Label"].to_numpy().astype(object)
fam_full = df["Family"].to_numpy().astype(object)
print(f"{args.dataset}: {len(df):,} rows, {N} features", flush=True)


def save():
    tmp = out_path + ".tmp"
    json.dump(result, open(tmp, "w"), indent=1)
    os.replace(tmp, out_path)


def run_ga(Xtr, ytr, Xva, yva, fit_labels, seed):
    """Identical to fs_per_fold.py except that the GA's own random seed follows the data seed."""
    random.seed(seed)
    np.random.seed(seed)
    cache = {}

    def fitness(c):
        key = c.tobytes()
        if key not in cache:
            sel = np.flatnonzero(c)
            if len(sel) == 0:
                cache[key] = (0.0, 0.0)
            else:
                clf = RandomForestClassifier(n_estimators=30, max_depth=16, n_jobs=-1, random_state=seed)
                clf.fit(Xtr[:, sel], ytr)
                f1 = f1_score(yva, clf.predict(Xva[:, sel]), labels=fit_labels, average="macro", zero_division=0)
                cache[key] = ((1 - ALPHA) * f1 + ALPHA * (1 - len(sel) / N), f1)
        return cache[key][0]

    def rand_c():
        c = np.random.randint(0, 2, N)
        if c.sum() == 0:
            c[random.randrange(N)] = 1
        return c

    def mutate(c):
        for i in range(N):
            if random.random() < 0.02:
                c[i] = 1 - c[i]
        if c.sum() == 0:
            c[random.randrange(N)] = 1
        return c

    def tourn(pop, fits):
        ids = random.sample(range(len(pop)), 3)
        return pop[max(ids, key=lambda i: fits[i])].copy()

    pop = [rand_c() for _ in range(args.pop)]
    best, best_c, stall, gen = -1.0, None, 0, 0
    for gen in range(1, args.gens + 1):
        fits = [fitness(c) for c in pop]
        i = int(np.argmax(fits))
        if fits[i] > best:
            best, best_c, stall = fits[i], pop[i].copy(), 0
        else:
            stall += 1
        if stall >= args.patience:
            break
        order = np.argsort(fits)[::-1]
        new = [pop[j].copy() for j in order[:3]]
        while len(new) < args.pop:
            p1, p2 = tourn(pop, fits), tourn(pop, fits)
            if random.random() < 0.8:
                pt = random.randint(1, N - 1)
                p1, p2 = np.concatenate([p1[:pt], p2[pt:]]), np.concatenate([p2[:pt], p1[pt:]])
            new.append(mutate(p1))
            if len(new) < args.pop:
                new.append(mutate(p2))
        pop = new
    return best_c, best, cache[best_c.tobytes()][1], gen


for seed in args.seeds:
    sp = split(df, args.dataset, seed)
    rs = result.setdefault(str(seed) if args.alpha is None else f"a{ALPHA}_s{seed}", {})
    for fold in MAIN[args.dataset]:
        if fold not in sp["test"]:
            continue
        r = rs.setdefault(fold, {})
        need_rank = "mi_rank" not in r
        need_ga = args.ga and "ga" not in r
        if args.alpha is not None:
            need_rank = False
        if seed == 0 and need_ga and not args.rerun_seed0 and fold in old and args.alpha is None:
            o = old[fold]
            r.update(ga=o["ga"], k=o["k"], ga_val_macroF1=o.get("ga_val_macroF1"),
                     ga_generations=o.get("ga_generations"), ga_source="fs_json_seed0")
            need_ga = False
            save()
        if not (need_rank or need_ga):
            print(f"[seed {seed} | {fold}] done, skipping", flush=True)
            continue
        t0 = time.time()
        fams = [f for f in sp["train"] if f != fold]
        idx = np.concatenate([sp["train"][f] for f in fams])
        X, lab, famv = X_full[idx], lab_full[idx], fam_full[idx]
        # same label handling as fs_per_fold.py
        vc = pd.Series(lab).value_counts()
        fam_of = dict(zip(lab, famv))
        remap = {}
        for l in vc[vc < 10].index:
            big = [m for m in vc.index if fam_of[m] == fam_of[l] and vc[m] >= 10]
            remap[l] = big[0] if big else fam_of[l]
        lab = np.array([remap.get(l, l) for l in lab], dtype=object)
        vc2 = pd.Series(lab).value_counts()
        keep = ~np.isin(lab, list(vc2[vc2 < 4].index))
        X, lab = X[keep], lab[keep]
        y = LabelEncoder().fit_transform(lab)
        Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed)

        if need_rank:
            sub = np.random.RandomState(seed).choice(len(Xtr), size=min(60_000, len(Xtr)), replace=False)
            mi = mutual_info_classif(Xtr[sub], ytr[sub], random_state=seed)
            rf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=seed).fit(Xtr, ytr)
            r["mi_rank"] = [feats[i] for i in np.argsort(mi)[::-1]]
            r["rfimp_rank"] = [feats[i] for i in np.argsort(rf.feature_importances_)[::-1]]
            r["mi_score"] = [round(float(v), 5) for v in np.sort(mi)[::-1]]
            save()
        if need_ga:
            vcv = pd.Series(yva).value_counts()
            fit_labels = sorted(int(c) for c in vcv[vcv >= 10].index)
            best_c, best_fit, best_f1, gens = run_ga(Xtr, ytr, Xva, yva, fit_labels, seed)
            ga = [feats[i] for i in np.flatnonzero(best_c)]
            r.update(ga=ga, k=len(ga), ga_val_macroF1=round(best_f1, 4), ga_generations=gens, ga_source=f"seed{seed}")
            save()
        print(f"[seed {seed} | {fold}] rank={'new' if need_rank else 'kept'} ga={'new' if need_ga else 'kept/none'} "
              f"k={r.get('k')} {time.time()-t0:.0f}s", flush=True)

print("ALL DONE ->", out_path)
