"""Shared helpers for the revision experiments (models, thresholds, row output, data paths)."""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loao_common import HOME, OUT_DIR, FAM2017  # noqa: E402

REV_DATA = os.path.join(HOME, "thesis", "data_rev")
FPRS = {"fpr1": 0.01, "fpr01": 0.001}

FAM2018 = {
    "Benign": "Benign",
    "DoS attacks-Hulk": "DoS", "DoS attacks-SlowHTTPTest": "DoS",
    "DoS attacks-GoldenEye": "DoS", "DoS attacks-Slowloris": "DoS",
    "DDOS attack-HOIC": "DDoS", "DDoS attacks-LOIC-HTTP": "DDoS", "DDOS attack-LOIC-UDP": "DDoS",
    "FTP-BruteForce": "BruteForce", "SSH-Bruteforce": "BruteForce",
    "Bot": "Botnet",
    "Brute Force -Web": "WebAttack", "Brute Force -XSS": "WebAttack", "SQL Injection": "WebAttack",
    "Infilteration": "Infiltration",
}
FAM2017I = {
    "BENIGN": "Benign",
    "DoS Hulk": "DoS", "DoS GoldenEye": "DoS", "DoS Slowloris": "DoS", "DoS Slowhttptest": "DoS",
    "DDoS": "DDoS", "Portscan": "PortScan",
    "FTP-Patator": "BruteForce", "SSH-Patator": "BruteForce",
    "Botnet": "Botnet",
    "Web Attack - Brute Force": "WebAttack", "Web Attack - XSS": "WebAttack",
    "Web Attack - SQL Injection": "WebAttack",
    "Infiltration": "Infiltration", "Heartbleed": "Heartbleed",
    "Infiltration - Portscan": "InfilPortscan",
}


def fit_score(model, Xtr, ytr, parts):
    """Same detectors as loao.py. Returns attack scores for every evaluation part."""
    if model == "RF":
        clfs = [RandomForestClassifier(n_estimators=100, class_weight="balanced", n_jobs=-1, random_state=0)]
    elif model == "XGB":
        clfs = [XGBClassifier(n_estimators=300, max_depth=8, tree_method="hist", n_jobs=-1,
                              random_state=0, eval_metric="logloss")]
    elif model == "ENS":
        clfs = [RandomForestClassifier(n_estimators=150, max_depth=18, n_jobs=-1, random_state=0),
                XGBClassifier(n_estimators=150, max_depth=8, tree_method="hist", n_jobs=-1,
                              random_state=0, eval_metric="logloss"),
                LGBMClassifier(n_estimators=150, max_depth=8, n_jobs=-1, random_state=0, verbosity=-1,
                               deterministic=True, force_row_wise=True)]
    elif model in ("LR", "MLP"):  # non-tree controls: signed-log + standardisation, fitted on training data only
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import FunctionTransformer, StandardScaler
        from sklearn.linear_model import LogisticRegression
        from sklearn.neural_network import MLPClassifier
        pre = [FunctionTransformer(lambda x: np.sign(x) * np.log1p(np.abs(x))), StandardScaler()]
        if model == "LR":
            est = LogisticRegression(max_iter=2000, random_state=0)
        else:
            est = MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True, max_iter=60, random_state=0)
        clfs = [make_pipeline(*pre, est)]
    else:
        raise ValueError(model)
    for c in clfs:
        c.fit(Xtr, ytr)
    return {k: np.mean([c.predict_proba(v)[:, 1] for c in clfs], axis=0) for k, v in parts.items()}


def strict_thr(s_val, fpr):
    """Threshold of the main study: flag scores strictly above the (1 - fpr) validation quantile."""
    return float(np.quantile(s_val, 1 - fpr))


def random_thr(s_val, fpr):
    """Randomised tie-breaking (Neyman-Pearson): flag scores above t, and scores equal to t with
    probability q, so that the expected validation FPR equals the target exactly."""
    t = float(np.quantile(s_val, 1 - fpr))
    n = len(s_val)
    n_gt = int((s_val > t).sum())
    n_eq = int((s_val == t).sum())
    q = 0.0 if n_eq == 0 else float(np.clip((fpr * n - n_gt) / n_eq, 0.0, 1.0))
    return t, q


def random_pred(s, t, q, rng):
    return (s > t) | ((s == t) & (rng.random(len(s)) < q))


def rows_for(base, s_parts, roles, rng_seed):
    """Detection rows with both strict and randomised thresholds for one fitted detector.
    base: dict of identifying columns. s_parts: scores for val, benign_test and each evaluated family."""
    ben = s_parts["benign_test"]
    th = {k: strict_thr(s_parts["val"], f) for k, f in FPRS.items()}
    rt = {k: random_thr(s_parts["val"], f) for k, f in FPRS.items()}
    out = []
    for name, role in roles.items():
        s = s_parts[name]
        r = dict(base, eval_family=name, role=role, n=len(s))
        y = np.r_[np.zeros(len(ben)), np.ones(len(s))]
        r["auroc"] = roc_auc_score(y, np.r_[ben, s]) if len(s) else np.nan
        for k in FPRS:
            rng = np.random.default_rng(rng_seed)
            r[f"test_{k}"] = float((ben > th[k]).mean())
            r[f"det_{k}"] = float((s > th[k]).mean()) if len(s) else np.nan
            r[f"test_rt_{k}"] = float(random_pred(ben, *rt[k], rng).mean())
            r[f"det_rt_{k}"] = float(random_pred(s, *rt[k], rng).mean()) if len(s) else np.nan
            r[f"val_ties_{k}"] = int((s_parts["val"] == rt[k][0]).sum())
        out.append(r)
    return out


def append_rows(rows, path):
    if rows:
        pd.DataFrame(rows).to_csv(path, mode="a", header=not os.path.exists(path), index=False)


def done_keys(path, cols):
    if not os.path.exists(path):
        return set()
    prev = pd.read_csv(path)
    return set(map(tuple, prev[cols].astype(str).to_numpy()))


def fold_parts(sp, fold, fam_all):
    """Training indices, labels, roles and evaluation parts for one held-out family (as in loao.py)."""
    known = [f for f in sp["train"] if f not in ("Benign", fold)]
    tr_idx = np.concatenate([sp["train"]["Benign"]] + [sp["train"][f] for f in known])
    y_tr = (fam_all[tr_idx] != "Benign").astype(int)
    roles = {fold: "unseen", **{f: "known" for f in known}, **{f: "rare" for f in sp["rare"]}}
    part_idx = {"val": sp["val"], "benign_test": sp["test"]["Benign"],
                **{f: (sp["test"][f] if f in sp["test"] else sp["rare"][f]) for f in roles}}
    return tr_idx, y_tr, roles, part_idx
