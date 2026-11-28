"""Audit T2: Sarhan et al. 2023 (Int J Inf Secur) Z-DR claim on UNSW-NB15.

Their protocol: hold one attack class out as zero-day; train a binary classifier
(benign vs all remaining attacks); test on all classes; Z-DR = recall on the
held-out class at the model's default decision rule; 5-fold CV.
Models: RF (50 trees, gini, no depth cap) and MLP (2x100 ReLU, Adam, lr 1e-3,
L2 1e-4, 50 epochs).

Protocol A (as published): default 0.5 probability cut, raw release, all rows.
  -> also records the benign FPR this decision rule actually spends.
Protocol B (corrected): same models, threshold at the benign-validation
  (1-FPR) quantile with randomised NP tie-breaking, exact-duplicate rows dropped,
  N seeds instead of folds.

Data: put the official CSVs under ~/thesis/data_unsw/
  UNSW-NB15: UNSW-NB15_1.csv .. UNSW-NB15_4.csv + NUSW-NB15_features.csv
  (or the pre-partitioned UNSW_NB15_training-set.csv / testing-set.csv)
Run:
  python aud_sarhan.py A unsw RF 0
  python aud_sarhan.py B unsw RF 0..9
"""
import os
import sys
import numpy as np
import pandas as pd

HOME = os.path.expanduser("~")
OUT = os.path.join(HOME, "thesis", "audit")
os.makedirs(OUT, exist_ok=True)
DATA = os.path.join(HOME, "thesis", "data_unsw")
FPR = 0.01
DROP = ["id", "label", "attack_cat"]  # non-feature columns in the partitioned CSVs


def load_unsw(dedup=False):
    """Pre-partitioned Kaggle/official training+testing CSVs, concatenated."""
    parts = []
    for f in ("UNSW_NB15_training-set.csv", "UNSW_NB15_testing-set.csv"):
        p = os.path.join(DATA, f)
        assert os.path.exists(p), f"missing {p}"
        parts.append(pd.read_csv(p))
    df = pd.concat(parts, ignore_index=True)
    df["attack_cat"] = df["attack_cat"].fillna("Normal").astype(str).str.strip()
    # one-hot the three categoricals used by the dataset (proto, service, state)
    df = pd.get_dummies(df, columns=["proto", "service", "state"], dtype=np.float32)
    if dedup:
        feat_cols = [c for c in df.columns if c not in DROP]
        before = len(df)
        df = df.drop_duplicates(subset=feat_cols + ["attack_cat"]).reset_index(drop=True)
        print(f"[dedup] {before} -> {len(df)} rows")
    feats = [c for c in df.columns if c not in DROP]
    df[feats] = df[feats].replace([np.inf, -np.inf], np.nan).fillna(0).astype(np.float32)
    return df, feats


def make_model(name, seed):
    if name == "RF":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=50, criterion="gini", max_depth=None,
                                      min_samples_split=2, min_samples_leaf=1,
                                      n_jobs=-1, random_state=seed)
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.neural_network import MLPClassifier
    return make_pipeline(StandardScaler(),
                         MLPClassifier(hidden_layer_sizes=(100, 100), activation="relu",
                                       solver="adam", learning_rate_init=1e-3, alpha=1e-4,
                                       max_iter=50, random_state=seed))


def rand_np_threshold(s_val, fpr):
    t = float(np.quantile(s_val, 1 - fpr))
    n, n_gt, n_eq = len(s_val), int((s_val > t).sum()), int((s_val == t).sum())
    q = 0.0 if n_eq == 0 else float(np.clip((fpr * n - n_gt) / n_eq, 0.0, 1.0))
    return t, q


def detect(s, t, q, rng):
    flags = s > t
    if q > 0:
        flags = flags | ((s == t) & (rng.random(len(s)) < q))
    return float(flags.mean())


def run_a5(model_name, seed):
    """Protocol A with the authors' five-fold cross-validation: for each held-out class, the remaining
    data are split into 5 stratified folds; each fold trains on 4/5 of the known data and reports Z-DR on
    every row of the held-out class (default 0.5 cut) and the benign FPR on the left-out fold."""
    from sklearn.model_selection import StratifiedKFold
    df, feats = load_unsw(dedup=False)
    X = df[feats]
    y = (df["attack_cat"] != "Normal").astype(int)
    rows = []
    for zd in sorted(c for c in df["attack_cat"].unique() if c != "Normal"):
        known = df.index[df["attack_cat"] != zd].to_numpy()
        zd_idx = df.index[df["attack_cat"] == zd].to_numpy()
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for k, (tr, te) in enumerate(skf.split(known, df.loc[known, "attack_cat"])):
            tr, te = known[tr], known[te]
            clf = make_model(model_name, seed)
            clf.fit(X.loc[tr], y.loc[tr])
            s_zd = clf.predict_proba(X.loc[zd_idx])[:, 1]
            ben_te = te[df.loc[te, "attack_cat"].to_numpy() == "Normal"]
            s_ben = clf.predict_proba(X.loc[ben_te])[:, 1]
            rows.append(dict(proto="A5", model=model_name, seed=seed, fold=k, zd_class=zd,
                             zdr=float((s_zd >= 0.5).mean()), benign_fpr=float((s_ben >= 0.5).mean()),
                             n=len(s_zd)))
        print(f"[A5/{model_name}/s{seed}] {zd}: done", flush=True)
    out = pd.DataFrame(rows)
    path = os.path.join(OUT, f"sarhan_A5_{model_name}_s{seed}.csv")
    out.to_csv(path, index=False)
    print(f"[OK] wrote {path} rows={len(out)}")


def run(proto, model_name, seed):
    if proto == "A5":
        return run_a5(model_name, seed)
    dedup = proto == "B"
    df, feats = load_unsw(dedup=dedup)
    rng = np.random.RandomState(seed)
    classes = sorted(c for c in df["attack_cat"].unique() if c != "Normal")
    rows = []
    for zd in classes:
        known = df[(df["attack_cat"] != zd)]
        # 70/30 split of known data; benign validation (20% of benign train) for thresholds
        idx = rng.permutation(known.index.to_numpy())
        ntr = int(0.7 * len(idx))
        tr, te_known = idx[:ntr], idx[ntr:]
        ben_tr = [i for i in tr if df.at[i, "attack_cat"] == "Normal"]
        nval = int(0.2 * len(ben_tr))
        val, ben_tr_fit = ben_tr[:nval], ben_tr[nval:]
        tr_fit = [i for i in tr if df.at[i, "attack_cat"] != "Normal"] + ben_tr_fit
        X = df[feats]
        y = (df["attack_cat"] != "Normal").astype(int)
        clf = make_model(model_name, seed)
        clf.fit(X.loc[tr_fit], y.loc[tr_fit])
        s_zd = clf.predict_proba(X.loc[df["attack_cat"] == zd])[:, 1]
        ben_te = [i for i in te_known if df.at[i, "attack_cat"] == "Normal"]
        s_ben = clf.predict_proba(X.loc[ben_te])[:, 1]
        if proto == "A":
            zdr = float((s_zd >= 0.5).mean())
            fpr_spent = float((s_ben >= 0.5).mean())
            rows.append(dict(proto=proto, model=model_name, seed=seed, zd_class=zd,
                             zdr=zdr, benign_fpr=fpr_spent, n=len(s_zd)))
        else:
            s_val = clf.predict_proba(X.loc[val])[:, 1]
            t, q = rand_np_threshold(s_val, FPR)
            rr = np.random.RandomState(seed + 500)
            rows.append(dict(proto=proto, model=model_name, seed=seed, zd_class=zd,
                             zdr=detect(s_zd, t, q, rr), benign_fpr=detect(s_ben, t, q, rr),
                             thresh=t, n=len(s_zd)))
        print(f"[{proto}/{model_name}/s{seed}] {zd}: done")
    out = pd.DataFrame(rows)
    path = os.path.join(OUT, f"sarhan_{proto}_{model_name}_s{seed}.csv")
    out.to_csv(path, index=False)
    print(f"[OK] wrote {path} rows={len(out)}")


if __name__ == "__main__":
    proto, _, model_name, seed = sys.argv[1].upper(), sys.argv[2], sys.argv[3], int(sys.argv[4])
    run(proto, model_name, seed)
