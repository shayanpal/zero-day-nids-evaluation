"""Bistability check (reviewer suggestion): do RANDOM small changes to the training data flip unseen-family
detection as often as conflict removal did (8 of 170 paired runs changed by more than 50 points)?

For corrected CIC-IDS2017 and CSE-CIC-IDS2018, ENS with all features, seeds 0-4: for every held-out family,
train the reference model and three models on the same training set with a random 0.5% of its rows removed
(different removal seeds). Records unseen-family detection at 1% FPR (strict quantile threshold, as in the
main tables). Writes ~/thesis/loao/results_perturb.csv (resumable).
  python perturb.py
"""
import os
import sys
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

sys.path.insert(0, os.path.join(os.path.expanduser("~"), "thesis", "loao_code"))
from loao_common import load, split, MAIN, OUT_DIR  # noqa: E402

OUT = os.path.join(OUT_DIR, "results_perturb.csv")


def ens():
    return [RandomForestClassifier(n_estimators=150, max_depth=18, n_jobs=-1, random_state=0),
            XGBClassifier(n_estimators=150, max_depth=8, tree_method="hist", n_jobs=-1, random_state=0,
                          eval_metric="logloss"),
            LGBMClassifier(n_estimators=150, max_depth=8, n_jobs=-1, random_state=0, verbosity=-1,
                           deterministic=True, force_row_wise=True)]


def main():
    done = set()
    if os.path.exists(OUT):
        p = pd.read_csv(OUT)
        done = set(zip(p.dataset, p.seed, p.heldout, p.rep))
    for ds in ("cic2017i", "cic2018"):
        df, feats = load(ds)
        X = df[feats].to_numpy()
        fam = df["Family"].to_numpy()
        for seed in range(5):
            sp = split(df, ds, seed)
            for fold in MAIN[ds]:
                if fold not in sp["test"]:
                    continue
                known = [f for f in sp["train"] if f not in ("Benign", fold)]
                tr0 = np.concatenate([sp["train"]["Benign"]] + [sp["train"][f] for f in known])
                for rep in (0, 1, 2, 3):  # 0 = reference, 1-3 = random 0.5% removed
                    if (ds, seed, fold, rep) in done:
                        continue
                    t0 = time.time()
                    tr = tr0
                    if rep > 0:
                        r = np.random.RandomState(1000 * seed + rep)
                        tr = np.sort(r.choice(tr0, len(tr0) - int(round(0.005 * len(tr0))), replace=False))
                    y = (fam[tr] != "Benign").astype(int)
                    clfs = ens()
                    for c in clfs:
                        c.fit(X[tr], y)
                    sc = lambda idx: np.mean([c.predict_proba(X[idx])[:, 1] for c in clfs], axis=0)
                    t = np.quantile(sc(sp["val"]), 0.99)
                    det = float((sc(sp["test"][fold]) > t).mean())
                    pd.DataFrame([dict(dataset=ds, seed=seed, heldout=fold, rep=rep, det_fpr1=det,
                                       n_train=len(tr))]).to_csv(OUT, mode="a", header=not os.path.exists(OUT),
                                                                 index=False)
                    print(f"  [{ds} s{seed} {fold} rep{rep}] det={det:.3f} {time.time() - t0:.0f}s", flush=True)
    print("[OK] perturb done")


if __name__ == "__main__":
    main()
