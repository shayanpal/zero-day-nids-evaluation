"""Cross-environment test (reviewer: unseen family vs. new environment).

Train on original CIC-IDS2017 (benign + every family except the held-out one), set the threshold on
2017 benign validation flows, and test on CSE-CIC-IDS2018 (different network, year and benign traffic):
  - unseen family in a NEW environment (2018 test pool of the held-out family)
  - known families in the new environment
  - realised FPR on 2018 benign test flows
A second threshold is calibrated on 2018 benign validation flows only (an operator can collect benign
traffic of the target network but not its future attacks). Within-2017 detection of the same held-out
family is reported for comparison. Feature names are mapped between the two CICFlowMeter exports.

  python xenv.py --check            # print the feature mapping and exit
  python xenv.py --seeds 0 1 ... 9  # run; writes ~/thesis/loao/results_xenv.csv (resumable)
"""
import argparse
import os
import sys
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

sys.path.insert(0, os.path.join(os.path.expanduser("~"), "thesis", "loao_code"))
from loao_common import load, split, OUT_DIR  # noqa: E402

MAP18 = {  # CSE-CIC-IDS2018 name -> CIC-IDS2017 name
    "Dst Port": "Destination Port", "Flow Duration": "Flow Duration",
    "Tot Fwd Pkts": "Total Fwd Packets", "Tot Bwd Pkts": "Total Backward Packets",
    "TotLen Fwd Pkts": "Total Length of Fwd Packets", "TotLen Bwd Pkts": "Total Length of Bwd Packets",
    "Fwd Pkt Len Max": "Fwd Packet Length Max", "Fwd Pkt Len Min": "Fwd Packet Length Min",
    "Fwd Pkt Len Mean": "Fwd Packet Length Mean", "Fwd Pkt Len Std": "Fwd Packet Length Std",
    "Bwd Pkt Len Max": "Bwd Packet Length Max", "Bwd Pkt Len Min": "Bwd Packet Length Min",
    "Bwd Pkt Len Mean": "Bwd Packet Length Mean", "Bwd Pkt Len Std": "Bwd Packet Length Std",
    "Flow Byts/s": "Flow Bytes/s", "Flow Pkts/s": "Flow Packets/s",
    "Flow IAT Mean": "Flow IAT Mean", "Flow IAT Std": "Flow IAT Std", "Flow IAT Max": "Flow IAT Max",
    "Flow IAT Min": "Flow IAT Min", "Fwd IAT Tot": "Fwd IAT Total", "Fwd IAT Mean": "Fwd IAT Mean",
    "Fwd IAT Std": "Fwd IAT Std", "Fwd IAT Max": "Fwd IAT Max", "Fwd IAT Min": "Fwd IAT Min",
    "Bwd IAT Tot": "Bwd IAT Total", "Bwd IAT Mean": "Bwd IAT Mean", "Bwd IAT Std": "Bwd IAT Std",
    "Bwd IAT Max": "Bwd IAT Max", "Bwd IAT Min": "Bwd IAT Min",
    "Fwd PSH Flags": "Fwd PSH Flags", "Bwd PSH Flags": "Bwd PSH Flags",
    "Fwd URG Flags": "Fwd URG Flags", "Bwd URG Flags": "Bwd URG Flags",
    "Fwd Header Len": "Fwd Header Length", "Bwd Header Len": "Bwd Header Length",
    "Fwd Pkts/s": "Fwd Packets/s", "Bwd Pkts/s": "Bwd Packets/s",
    "Pkt Len Min": "Min Packet Length", "Pkt Len Max": "Max Packet Length",
    "Pkt Len Mean": "Packet Length Mean", "Pkt Len Std": "Packet Length Std", "Pkt Len Var": "Packet Length Variance",
    "FIN Flag Cnt": "FIN Flag Count", "SYN Flag Cnt": "SYN Flag Count", "RST Flag Cnt": "RST Flag Count",
    "PSH Flag Cnt": "PSH Flag Count", "ACK Flag Cnt": "ACK Flag Count", "URG Flag Cnt": "URG Flag Count",
    "CWE Flag Count": "CWE Flag Count", "ECE Flag Cnt": "ECE Flag Count", "Down/Up Ratio": "Down/Up Ratio",
    "Pkt Size Avg": "Average Packet Size", "Fwd Seg Size Avg": "Avg Fwd Segment Size",
    "Bwd Seg Size Avg": "Avg Bwd Segment Size", "Fwd Byts/b Avg": "Fwd Avg Bytes/Bulk",
    "Fwd Pkts/b Avg": "Fwd Avg Packets/Bulk", "Fwd Blk Rate Avg": "Fwd Avg Bulk Rate",
    "Bwd Byts/b Avg": "Bwd Avg Bytes/Bulk", "Bwd Pkts/b Avg": "Bwd Avg Packets/Bulk",
    "Bwd Blk Rate Avg": "Bwd Avg Bulk Rate", "Subflow Fwd Pkts": "Subflow Fwd Packets",
    "Subflow Fwd Byts": "Subflow Fwd Bytes", "Subflow Bwd Pkts": "Subflow Bwd Packets",
    "Subflow Bwd Byts": "Subflow Bwd Bytes", "Init Fwd Win Byts": "Init_Win_bytes_forward",
    "Init Bwd Win Byts": "Init_Win_bytes_backward", "Fwd Act Data Pkts": "act_data_pkt_fwd",
    "Fwd Seg Size Min": "min_seg_size_forward", "Active Mean": "Active Mean", "Active Std": "Active Std",
    "Active Max": "Active Max", "Active Min": "Active Min", "Idle Mean": "Idle Mean", "Idle Std": "Idle Std",
    "Idle Max": "Idle Max", "Idle Min": "Idle Min",
}
SHORT17 = ["Destination Port", "Init_Win_bytes_forward", "Init_Win_bytes_backward"]
FOLDS = ["DoS", "DDoS", "BruteForce", "Botnet", "WebAttack"]
FPR = 0.01


def norm(c):
    return c.strip()


def models(seed):
    return {
        "RF": lambda: [RandomForestClassifier(n_estimators=100, class_weight="balanced", n_jobs=-1, random_state=0)],
        "XGB": lambda: [XGBClassifier(n_estimators=300, max_depth=8, tree_method="hist", n_jobs=-1,
                                      random_state=0, eval_metric="logloss")],
        "ENS": lambda: [RandomForestClassifier(n_estimators=150, max_depth=18, n_jobs=-1, random_state=0),
                        XGBClassifier(n_estimators=150, max_depth=8, tree_method="hist", n_jobs=-1,
                                      random_state=0, eval_metric="logloss"),
                        LGBMClassifier(n_estimators=150, max_depth=8, n_jobs=-1, random_state=0, verbosity=-1,
                                       deterministic=True, force_row_wise=True)],
    }


def rand_thr(s_val):
    t = float(np.quantile(s_val, 1 - FPR))
    n, gt, eq = len(s_val), int((s_val > t).sum()), int((s_val == t).sum())
    q = 0.0 if eq == 0 else float(np.clip((FPR * n - gt) / eq, 0, 1))
    return t, q


def det(s, t, q, rng):
    f = s > t
    if q > 0:
        f = f | ((s == t) & (rng.random(len(s)) < q))
    return float(f.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--models", nargs="+", default=["RF", "XGB", "ENS", "IF"])
    args = ap.parse_args()
    d17, f17 = load("cic2017")
    d18, f18 = load("cic2018")
    f17n = {norm(c): c for c in f17}
    pairs = [(c18, f17n[MAP18[norm(c18)]]) for c18 in f18 if norm(c18) in MAP18 and MAP18[norm(c18)] in f17n]
    miss18 = [c for c in f18 if c not in {p[0] for p in pairs}]
    print(f"[map] {len(pairs)} shared features; 2018 unmatched: {miss18}")
    print(f"[map] 2017 unmatched: {[c for c in f17 if c not in {p[1] for p in pairs}]}")
    if args.check:
        return
    assert len(pairs) >= 60, "too few shared features - check names"
    c18 = [p[0] for p in pairs]
    c17 = [p[1] for p in pairs]
    X17 = d17[c17].to_numpy(np.float32)
    X18 = d18[c18].to_numpy(np.float32)
    fam17, fam18 = d17["Family"].to_numpy(), d18["Family"].to_numpy()
    fsets = {"all": list(range(len(c17))), "noshortcut": [i for i, c in enumerate(c17) if c not in SHORT17]}
    out = os.path.join(OUT_DIR, "results_xenv.csv")
    done = set()
    if os.path.exists(out):
        p = pd.read_csv(out)
        done = set(zip(p.seed, p.heldout, p.fs, p.model))
    for seed in args.seeds:
        s17, s18 = split(d17, "cic2017", seed), split(d18, "cic2018", seed)
        rng = np.random.RandomState(seed + 77)
        for fold in FOLDS:
            known = [f for f in s17["train"] if f not in ("Benign", fold)]
            tr = np.concatenate([s17["train"]["Benign"]] + [s17["train"][f] for f in known])
            y = (fam17[tr] != "Benign").astype(int)
            parts = {"val17": (X17, s17["val"]), "ben17": (X17, s17["test"]["Benign"]),
                     "val18": (X18, s18["val"]), "ben18": (X18, s18["test"]["Benign"]),
                     "unseen17": (X17, s17["test"][fold]), "unseen18": (X18, s18["test"][fold])}
            for f in FOLDS:
                if f != fold and f in s18["test"]:
                    parts[f"known18_{f}"] = (X18, s18["test"][f])
            for fs, cols in fsets.items():
                for m in args.models:
                    if (seed, fold, fs, m) in done:
                        continue
                    t0 = time.time()
                    if m == "IF":
                        if fs != "all":
                            continue
                        iso = IsolationForest(n_estimators=200, n_jobs=-1, random_state=seed)
                        iso.fit(X17[s17["train"]["Benign"]][:, cols])
                        sc = {k: -iso.score_samples(X[idx][:, cols]) for k, (X, idx) in parts.items()}
                    else:
                        clfs = models(seed)[m]()
                        for c in clfs:
                            c.fit(X17[tr][:, cols], y)
                        sc = {k: np.mean([c.predict_proba(X[idx][:, cols])[:, 1] for c in clfs], axis=0)
                              for k, (X, idx) in parts.items()}
                    t17, q17 = rand_thr(sc["val17"])
                    t18, q18 = rand_thr(sc["val18"])
                    rows = []
                    for k in sc:
                        if k.startswith("val"):
                            continue
                        rows.append(dict(seed=seed, heldout=fold, fs=fs, model=m, part=k, n=len(sc[k]),
                                         det_src_thr=det(sc[k], t17, q17, rng),
                                         det_tgt_thr=det(sc[k], t18, q18, rng)))
                    pd.DataFrame(rows).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
                    print(f"  [seed {seed} | {fold} | {fs} | {m}] {time.time() - t0:.0f}s", flush=True)
    print("[OK] xenv done")


if __name__ == "__main__":
    main()
