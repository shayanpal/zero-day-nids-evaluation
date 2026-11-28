"""Re-evaluation of the comparative claim of Zoppi et al. (Computers & Security 127, 2023): unsupervised
detectors detect unknown attacks better than supervised ones ("Recall-Unk").

Their protocol: one attack category removed from training; detectors used with their default decision
rules (supervised: predicted class; unsupervised: PyOD default contamination 0.1). That compares
detectors at DIFFERENT false-positive rates. We run, on the same LOAO splits:
  A: default decision rules (supervised 0.5 probability cut; unsupervised PyOD default threshold),
     reporting Recall-Unk AND the benign FPR each rule spends
  B: every detector at the same budget, threshold at the 99th percentile of its benign validation scores
Supervised: RF, XGB. Unsupervised (PyOD defaults, trained on the unlabelled training pool of benign and
known attacks, as in the original): IForest, HBOS, COPOD, LOF (20k-row training subsample).
Datasets: UNSW-NB15 and corrected CIC-IDS2017. Seeds 0-4.
  pip install pyod
  python zoppi_reeval.py --datasets unsw cic2017i --seeds 0 1 2 3 4
Output: ~/thesis/audit/zoppi.csv (resumable)
"""
import argparse
import os
import sys
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

sys.path.insert(0, os.path.join(os.path.expanduser("~"), "thesis", "rev3_code"))
from loao_common import load, split, MAIN  # noqa: E402

OUT = os.path.join(os.path.expanduser("~"), "thesis", "audit", "zoppi.csv")


def unsup(name, seed):
    from pyod.models.iforest import IForest
    from pyod.models.hbos import HBOS
    from pyod.models.copod import COPOD
    from pyod.models.lof import LOF
    return {"IForest": lambda: IForest(random_state=seed, n_jobs=-1), "HBOS": HBOS, "COPOD": COPOD,
            "LOF": lambda: LOF(n_jobs=-1)}[name]()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["unsw", "cic2017i"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    a = ap.parse_args()
    done = set()
    if os.path.exists(OUT):
        p = pd.read_csv(OUT)
        done = set(zip(p.dataset, p.seed, p.heldout, p.model))
    for ds in a.datasets:
        df, feats = load(ds)
        X = df[feats].to_numpy(np.float32)
        fam = df["Family"].to_numpy()
        for seed in a.seeds:
            sp = split(df, ds, seed)
            for fold in MAIN[ds]:
                if fold not in sp["test"]:
                    continue
                known = [f for f in sp["train"] if f not in ("Benign", fold)]
                tr = np.concatenate([sp["train"]["Benign"]] + [sp["train"][f] for f in known])
                y = (fam[tr] != "Benign").astype(int)
                ben_te, unk = sp["test"]["Benign"], sp["test"][fold]
                rs = np.random.RandomState(seed)
                for m in ("RF", "XGB", "IForest", "HBOS", "COPOD", "LOF"):
                    if (ds, seed, fold, m) in done:
                        continue
                    t0 = time.time()
                    if m in ("RF", "XGB"):
                        clf = (RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=seed) if m == "RF"
                               else XGBClassifier(n_jobs=-1, random_state=seed, eval_metric="logloss"))
                        clf.fit(X[tr], y)
                        sc = lambda i: clf.predict_proba(X[i])[:, 1]
                        dflt = lambda s: s >= 0.5
                    else:
                        det = unsup(m, seed)
                        fit_idx = tr if m != "LOF" else rs.choice(tr, min(len(tr), 20_000), replace=False)
                        mu, sd = X[fit_idx].mean(0), X[fit_idx].std(0) + 1e-9
                        det.fit((X[fit_idx] - mu) / sd)
                        sc = lambda i: det.decision_function((X[i] - mu) / sd)
                        dflt = lambda s, d=det: s > d.threshold_
                    s_val, s_ben, s_unk = sc(sp["val"]), sc(ben_te), sc(unk)
                    t = np.quantile(s_val, 0.99)
                    row = dict(dataset=ds, seed=seed, heldout=fold, model=m,
                               A_recall_unk=float(dflt(s_unk).mean()), A_fpr=float(dflt(s_ben).mean()),
                               B_recall_unk=float((s_unk > t).mean()), B_fpr=float((s_ben > t).mean()))
                    pd.DataFrame([row]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
                    print(f"  [{ds} s{seed} {fold} {m}] A {row['A_recall_unk']:.3f}@{row['A_fpr']:.3f}  "
                          f"B {row['B_recall_unk']:.3f}@{row['B_fpr']:.3f}  {time.time() - t0:.0f}s", flush=True)
    print("[OK] zoppi done")


if __name__ == "__main__":
    main()
