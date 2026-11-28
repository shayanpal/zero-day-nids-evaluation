"""Audit T3: Mchina et al. 2026 (Network, MDPI) adaptive-threshold zero-day claim.

Their primary protocol on CSE-CIC-IDS2018: WebAttack + Infiltration excluded from
training and validation, autoencoder trained on benign only, per-class confidence
thresholds adapted ONLINE with a proportional rule driven by observed recall
(theta <- clip(theta - 0.01*(0.90 - recall), 0.05, 0.95), window of 100
predictions). In their "supervised evaluation mode" the observed recall uses TRUE
test labels, which the paper itself calls an upper bound. Reported: zero-day
detection 0.8747 at FPR 0.0019.

This audit isolates the threshold-adaptation mechanism:
Protocol A (as published, supervised mode): anomaly scores from a benign-only
  model; threshold adapted over the shuffled test stream using true labels
  (target recall 0.90, window 100, eta 0.01, theta0 0.30).
Protocol B (corrected): identical scores; threshold frozen at the
  benign-validation (1-FPR) quantile with randomised NP tie-breaking.
Both report unseen-family detection and the benign FPR actually spent.
The anomaly model is IsolationForest (same scorer as the main study) so the
comparison is about the threshold rule, not the architecture; an AE variant via
--ae uses the Hindy-style MLPRegressor reconstruction error.

Run on the server:
    python aud_mchina.py A cic2018 0 [--ae]
    python aud_mchina.py B cic2018 0 [--ae]
"""
import os
import sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "experiments"))
from loao_common import HOME, load, split  # noqa: E402

OUT = os.path.join(HOME, "thesis", "audit")
os.makedirs(OUT, exist_ok=True)
FPR = 0.01
HELD_OUT = {"cic2018": ["WebAttack", "Infiltration"],
            "cic2017i": ["WebAttack", "Infiltration"],
            "cic2017": ["WebAttack", "Infiltration"]}
THETA0, ETA, TARGET, WINDOW = 0.30, 0.01, 0.90, 100


def scores_fn(df, feats, btr, seed, use_ae):
    X = df[feats].replace([np.inf, -np.inf], np.nan).fillna(0)
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(X.loc[btr])
    if use_ae:
        from sklearn.neural_network import MLPRegressor
        ae = MLPRegressor(hidden_layer_sizes=(15, 9, 15), alpha=1e-4, batch_size=1024,
                          max_iter=50, random_state=seed)
        Xb = sc.transform(X.loc[btr]).astype(np.float32)
        ae.fit(Xb, Xb)
        def f(idx):
            Z = sc.transform(X.loc[idx]).astype(np.float32)
            return ((Z - ae.predict(Z)) ** 2).mean(axis=1)
    else:
        from sklearn.ensemble import IsolationForest
        iso = IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1)
        iso.fit(sc.transform(X.loc[btr]))
        def f(idx):
            return -iso.score_samples(sc.transform(X.loc[idx]))
    return f


def minmax01(s_ref):
    lo, hi = float(np.min(s_ref)), float(np.max(s_ref))
    return lambda s: np.clip((s - lo) / (hi - lo + 1e-12), 0, 1)


def adaptive_stream(s, y, rng):
    """Their proportional threshold rule in supervised mode: recall over the last
    WINDOW attack predictions, computed with true labels."""
    order = rng.permutation(len(s))
    theta, hits = THETA0, []
    flags = np.zeros(len(s), bool)
    for i in order:
        flags[i] = s[i] > theta
        if y[i] == 1:
            hits.append(float(flags[i]))
            if len(hits) > WINDOW:
                hits.pop(0)
            recall = float(np.mean(hits))
            theta = float(np.clip(theta - ETA * (TARGET - recall), 0.05, 0.95))
    return flags


def run(proto, dataset, seed, use_ae):
    df, feats = load(dataset)
    sp = split(df, dataset, seed)
    held = HELD_OUT[dataset]
    btr = sp["train"]["Benign"]
    f = scores_fn(df, feats, btr, seed, use_ae)
    s_val = f(sp["val"])
    norm = minmax01(s_val)
    ben_te = sp["test"]["Benign"]
    rows, rng = [], np.random.RandomState(seed + 300)
    pools = {}
    for fam in held:
        pools[fam] = sp["test"].get(fam, sp["rare"].get(fam))
    if proto == "A":
        # one shuffled stream of benign test + held-out families, labels leak into theta
        idx = np.concatenate([ben_te] + [np.asarray(v) for v in pools.values()])
        y = np.concatenate([np.zeros(len(ben_te), int)] +
                           [np.ones(len(v), int) for v in pools.values()])
        fam_of = np.concatenate([np.array(["Benign"] * len(ben_te))] +
                                [np.array([k] * len(v)) for k, v in pools.items()])
        s = norm(f(idx))
        flags = adaptive_stream(s, y, rng)
        rows.append(dict(proto=proto, dataset=dataset, seed=seed, family="Benign_FPR",
                         value=float(flags[fam_of == "Benign"].mean()), n=int((fam_of == "Benign").sum())))
        for fam in pools:
            m = fam_of == fam
            rows.append(dict(proto=proto, dataset=dataset, seed=seed, family=fam,
                             value=float(flags[m].mean()), n=int(m.sum())))
    else:
        sv = norm(s_val)
        t = float(np.quantile(sv, 1 - FPR))
        n, n_gt, n_eq = len(sv), int((sv > t).sum()), int((sv == t).sum())
        q = 0.0 if n_eq == 0 else float(np.clip((FPR * n - n_gt) / n_eq, 0.0, 1.0))
        def det(idx):
            s = norm(f(np.asarray(idx)))
            fl = s > t
            if q > 0:
                fl = fl | ((s == t) & (rng.random(len(s)) < q))
            return float(fl.mean())
        rows.append(dict(proto=proto, dataset=dataset, seed=seed, family="Benign_FPR",
                         value=det(ben_te), n=len(ben_te)))
        for fam, v in pools.items():
            rows.append(dict(proto=proto, dataset=dataset, seed=seed, family=fam,
                             value=det(v), n=len(v)))
    out = pd.DataFrame(rows)
    tag = "ae" if use_ae else "iso"
    path = os.path.join(OUT, f"mchina_{proto}_{dataset}_{tag}_s{seed}.csv")
    out.to_csv(path, index=False)
    print(f"[OK] wrote {path} rows={len(out)}")


if __name__ == "__main__":
    use_ae = "--ae" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--ae"]
    run(args[0].upper(), args[1], int(args[2]), use_ae)
