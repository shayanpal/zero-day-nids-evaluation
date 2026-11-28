"""Audit T1: Hindy et al. 2020 (Electronics) autoencoder zero-day claim.

Protocol A (as published): AE trained on benign only (75/25 split, all rows of the
original release), features = corr>0.9 dropped + standard-scaled (both fitted on
benign train), fixed reconstruction-error thresholds {0.05, 0.1, 0.15, 0.2}.
Reported per original Label class: detection rate + benign specificity.

Protocol B (corrected): same AE, but threshold set at the (1-FPR) quantile of the
benign-validation reconstruction error with randomised NP tie-breaking, on the
de-duplicated corrected release (cic2017i) and cic2018, per family, N seeds.

Run on the server inside the thesis venv:
    python aud_hindy.py A cic2017 0
    python aud_hindy.py B cic2017i 0   (repeat seeds 0..9)
Outputs one CSV per run under ~/thesis/audit/.
"""
import os
import sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "experiments"))
from loao_common import HOME, load, split, FAM2017  # noqa: E402

OUT = os.path.join(HOME, "thesis", "audit")
os.makedirs(OUT, exist_ok=True)
# Raw MSE thresholds do not transfer across feature spaces, so protocol A matches
# the paper's OPERATING POINTS instead: the benign specificities Hindy et al.
# report at thresholds 0.05/0.10/0.15/0.20 (their Table: 81.13/90.47/95.19/96.56%).
SPEC_PAPER = {"0.05": 0.8113, "0.10": 0.9047, "0.15": 0.9519, "0.20": 0.9656}
FPR = 0.01


EPOCHS = int(os.environ.get("AUD_EPOCHS", "50"))
SCALER = os.environ.get("AUD_SCALER", "minmax")  # minmax (default) or std


def fit_ae(Xtr, seed):
    """Hindy architecture: hidden 15-9-15, MSE, L2 1e-4, batch 1024.
    sklearn MLPRegressor stands in for their keras AE; final loss is logged so a
    non-converged fit is visible."""
    from sklearn.neural_network import MLPRegressor
    ae = MLPRegressor(hidden_layer_sizes=(15, 9, 15), alpha=1e-4, batch_size=1024,
                      max_iter=EPOCHS, random_state=seed, early_stopping=False)
    ae.fit(Xtr, Xtr)
    print(f"[fit_ae] epochs={ae.n_iter_} final_train_loss={ae.loss_:.6f}")
    return ae


def recon_err(ae, X, bs=200_000):
    errs = []
    for i in range(0, len(X), bs):
        P = ae.predict(X[i:i + bs])
        errs.append(((X[i:i + bs] - P) ** 2).mean(axis=1))
    return np.concatenate(errs)


def prep(df, feats, ben_idx, n_target=18):
    """Paper's preprocessing, fitted on benign training rows only: drop
    correlated features, then standard-scale. Hindy et al. end up with 18 input
    features; our release keeps a different raw set, so the correlation cutoff
    is tightened stepwise until at most n_target features remain, which matches
    their reported input dimensionality (and hence their exact architecture)."""
    from sklearn.preprocessing import StandardScaler
    Xb = df.loc[ben_idx, feats].replace([np.inf, -np.inf], np.nan).fillna(0)
    corr = Xb.corr().abs()
    def greedy(cut):
        keep, dropped = [], set()
        for c in feats:
            if c in dropped:
                continue
            keep.append(c)
            dropped.update(corr.index[(corr[c] > cut) & (corr.index != c)])
        return keep
    keep, cut = greedy(0.9), 0.9
    for c in (0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2):
        if len(keep) <= n_target:
            break
        keep, cut = greedy(c), c
    print(f"[prep] corr cutoff {cut} -> {len(keep)} features: {keep}")
    # Scaling: the paper's raw MSE thresholds of 0.05-0.2 are only meaningful for
    # features in [0,1], so the default is MinMax fitted on benign train (values
    # outside the benign range then produce large reconstruction errors, which is
    # the zero-day signal). AUD_SCALER=std switches to StandardScaler.
    if SCALER == "minmax":
        from sklearn.preprocessing import MinMaxScaler
        sc = MinMaxScaler().fit(Xb[keep])
    else:
        sc = StandardScaler().fit(Xb[keep])
    print(f"[prep] scaler={SCALER}")
    def tx(idx):
        X = df.loc[idx, keep].replace([np.inf, -np.inf], np.nan).fillna(0)
        return sc.transform(X).astype(np.float32)
    return keep, tx


def rand_np_threshold(s_val, fpr):
    """Randomised Neyman-Pearson threshold: flag s > t always, s == t with prob q."""
    t = float(np.quantile(s_val, 1 - fpr))
    n = len(s_val)
    n_gt = int((s_val > t).sum())
    n_eq = int((s_val == t).sum())
    q = 0.0 if n_eq == 0 else float(np.clip((fpr * n - n_gt) / n_eq, 0.0, 1.0))
    return t, q


def detect(s, t, q, rng):
    flags = s > t
    if q > 0:
        flags = flags | ((s == t) & (rng.random(len(s)) < q))
    return float(flags.mean())


def load_raw2017():
    """The untouched CICIDS2017 release (8 pcap_ISCX CSVs): duplicates, label
    errors and all - the data exactly as Hindy et al. used it."""
    import glob
    files = sorted(glob.glob(os.path.join(HOME, "thesis", "data", "*.pcap_ISCX.csv")))
    assert files, "no pcap_ISCX.csv files under ~/thesis/data"
    parts = []
    for f in files:
        d = pd.read_csv(f, encoding="latin1", low_memory=False)
        d.columns = [c.strip() for c in d.columns]
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    df["Label"] = (df["Label"].astype(str).str.strip()
                   .str.replace("\x96", "-").str.replace("�", "-"))
    df["Family"] = np.where(df["Label"].str.upper() == "BENIGN", "Benign", "Attack")
    drop = [c for c in ("Flow ID", "Source IP", "Source Port", "Destination IP",
                        "Timestamp", "Protocol") if c in df.columns]
    feats = [c for c in df.columns if c not in drop + ["Label", "Family"]]
    df[feats] = df[feats].apply(pd.to_numeric, errors="coerce")
    df[feats] = df[feats].replace([np.inf, -np.inf], np.nan).fillna(0).astype(np.float32)
    print(f"[load_raw2017] {len(df)} rows, {len(feats)} features, "
          f"{int((df['Family'] == 'Benign').sum())} benign")
    return df, feats


def protocol_a(dataset, seed):
    """As published: benign-only 75/25, fixed MSE thresholds, per original Label."""
    df, feats = load_raw2017() if dataset == "cic2017raw" else load(dataset)
    rng = np.random.RandomState(seed)
    ben = df.index[df["Family"] == "Benign"].to_numpy()
    ben = rng.permutation(ben)
    ntr = int(0.75 * len(ben))
    btr, bte = ben[:ntr], ben[ntr:]
    keep, tx = prep(df, feats, btr)
    ae = fit_ae(tx(btr), seed)
    rows = []
    s_btr = recon_err(ae, tx(btr))
    s_bte = recon_err(ae, tx(bte))
    # thresholds matched to the paper's benign specificities (on benign train)
    T = {name: float(np.quantile(s_btr, spec)) for name, spec in SPEC_PAPER.items()}
    if SCALER == "minmax":  # raw paper thresholds are meaningful in [0,1] space
        T.update({f"raw{t}": t for t in (0.05, 0.10, 0.15, 0.20)})
    for name, t in T.items():
        rows.append(dict(dataset=dataset, seed=seed, cls="BENIGN_specificity",
                         op=name, thresh=t, value=float((s_bte <= t).mean()), n=len(bte)))
    att = df[df["Family"] != "Benign"].groupby("Label").indices
    s_att = {lab: recon_err(ae, tx(np.asarray(g))) for lab, g in att.items()}
    for lab, g in att.items():
        s = s_att[lab]
        for name, t in T.items():
            rows.append(dict(dataset=dataset, seed=seed, cls=lab, op=name, thresh=t,
                             value=float((s > t).mean()), n=len(g)))
        # discriminability check, threshold-free
        from sklearn.metrics import roc_auc_score
        y = np.r_[np.zeros(len(s_bte)), np.ones(len(s))]
        rows.append(dict(dataset=dataset, seed=seed, cls=lab, op="AUROC", thresh=-1.0,
                         value=float(roc_auc_score(y, np.r_[s_bte, s])), n=len(g)))
    # the 1% FPR operating point (alert budget of the main study)
    t1, q1 = rand_np_threshold(s_btr, FPR)
    rr = np.random.RandomState(seed + 1000)
    rows.append(dict(dataset=dataset, seed=seed, cls="BENIGN_fpr_at_q99",
                     op="fpr1", thresh=t1, value=detect(s_bte, t1, q1, rr), n=len(bte)))
    for lab, g in att.items():
        rows.append(dict(dataset=dataset, seed=seed, cls=lab, op="fpr1", thresh=t1,
                         value=detect(s_att[lab], t1, q1, rr), n=len(g)))
    return pd.DataFrame(rows)


def protocol_b(dataset, seed):
    """Corrected: benign train/val pools from the main split, threshold at the
    benign-validation (1-FPR) quantile with randomised tie-breaking, per family."""
    df, feats = load(dataset)
    sp = split(df, dataset, seed)
    btr = sp["train"]["Benign"]
    keep, tx = prep(df, feats, btr)
    ae = fit_ae(tx(btr), seed)
    s_val = recon_err(ae, tx(sp["val"]))
    t, q = rand_np_threshold(s_val, FPR)
    rng = np.random.RandomState(seed + 2000)
    rows = [dict(dataset=dataset, seed=seed, family="Benign_FPR", thresh=t,
                 value=detect(recon_err(ae, tx(sp["test"]["Benign"])), t, q, rng),
                 n=len(sp["test"]["Benign"]))]
    fams = {**{f: i for f, i in sp["test"].items() if f != "Benign"}, **sp["rare"]}
    for fam, idx in fams.items():
        s = recon_err(ae, tx(np.asarray(idx)))
        rows.append(dict(dataset=dataset, seed=seed, family=fam, thresh=t,
                         value=detect(s, t, q, rng), n=len(idx)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    proto, dataset, seed = sys.argv[1].upper(), sys.argv[2], int(sys.argv[3])
    out = protocol_a(dataset, seed) if proto == "A" else protocol_b(dataset, seed)
    path = os.path.join(OUT, f"hindy_{proto}_{dataset}_s{seed}.csv")
    out.to_csv(path, index=False)
    print(f"[OK] wrote {path} rows={len(out)}")
