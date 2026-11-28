"""Re-evaluation of CLAD (Wilkie et al., IEEE TNSM 2026) with the authors' own code and weights.

Place this file in the root of a clone of https://github.com/jackwilkie/CLOSR (Apache-2.0) and put
LYCOS-IDS2017 at data/lycos.csv.

Part A (authors' protocol, their released weights): reproduce per-class AUROC and FPR@95 of the two
  "zero-day" classes (classes with fewer than 100 flows), then report what the same scores give at a
  fixed false-positive rate: threshold at the 99th / 99.9th percentile of anomaly scores of one half of
  the benign test flows (validation half), realised FPR and detection on the other half.
    python closr_reeval.py A
Part B (our protocol, their training code): family-level leave-one-out on LYCOS (DoS, DDoS, PortScan,
  BruteForce, Botnet, WebAttack), exact duplicates and benign-vs-attack conflicts removed first, CLAD
  retrained per fold with the published hyperparameters, threshold from benign validation flows.
    python closr_reeval.py B --seeds 0 1 2 [--epochs 200] [--device cpu]
Outputs: ~/thesis/audit/closr_A.csv, ~/thesis/audit/closr_B.csv (resumable).
"""
import argparse
import os
import sys
import time
import numpy as np
import pandas as pd
import torch as T
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model.model import ContrastiveMLP  # noqa: E402
from losses.clad_loss import CLADLoss  # noqa: E402
from util.features import get_features  # noqa: E402
from util.distance import chunked_centroid_sims  # noqa: E402
from util.metrics import balanced_auroc, classwise_fpr_at_recall  # noqa: E402
from util.schedules import WarmupCosineSchedule, LRSchedule  # noqa: E402
from data.load_data import get_data  # noqa: E402
from data.loaders import tabular_dl  # noqa: E402
from data.utils import ZNormaliser  # noqa: E402

OUT = os.path.join(os.path.expanduser("~"), "thesis", "audit")
os.makedirs(OUT, exist_ok=True)
DATA = os.path.join(HERE, "data", "lycos.csv")
DROP = ["flow_id", "src_addr", "src_port", "dst_addr", "dst_port", "ip_prot", "timestamp"]
NEURONS = [1024, 1024, 1024, 1024]


def thr_det(s_val, s, fpr):
    t = float(np.quantile(s_val, 1 - fpr))
    return float((s > t).mean())


@T.no_grad()
def anomaly_scores(model, x_benign_train, parts, device):
    bf, _ = get_features(model=model, x_data=x_benign_train, y_data=T.zeros(len(x_benign_train)),
                         chunk_size=4096, move_to_cpu=False)
    c = F.normalize(T.mean(bf, dim=0), dim=-1)
    out = {}
    for k, x in parts.items():
        f, _ = get_features(model=model, x_data=x, y_data=T.zeros(len(x)), chunk_size=4096, move_to_cpu=False)
        s = chunked_centroid_sims(embeddings=f, centroid=c, chunk_size=4096)
        s = s.cpu().numpy() if hasattr(s, "cpu") else np.asarray(s)
        out[k] = -s.ravel()
    return out


def part_a(device):
    xtr, ytr, _, _, xte, yte, xzd, yzd = get_data(data_path=DATA, target="label", drop=DROP, class_zero="benign",
                                                  sample_thres=100, split_seed=39058032, test_ratio=0.5, val_ratio=0.0)
    n_known = int(len(np.unique(yte))) - 1
    model = ContrastiveMLP(d_in=xtr.shape[1], n_classes=12, d_out=8, neurons=NEURONS, dropout=0.0, residual=False)
    # weights only, through a restricted unpickler that replaces every non-tensor class with an inert stub
    from safe_load import load_weights
    model.load_state_dict(load_weights(os.path.join(HERE, "weights", "clad.pt.tar")))
    model = model.to(device).eval()
    tt = lambda a, dt=T.float32: T.tensor(a, dtype=dt, device=device)
    x_all = np.concatenate([xte, xzd])
    y_all = np.concatenate([yte, yzd])
    sc = anomaly_scores(model, tt(xtr[ytr == 0]), {"test": tt(x_all)}, device)["test"]
    # authors' metrics, with their functions
    au = balanced_auroc(scores=sc, labels=y_all)
    fp = classwise_fpr_at_recall(scores=sc, y_true=y_all)[:-1]
    rows = []
    rng = np.random.RandomState(0)
    ben = np.where(y_all == 0)[0]
    ben = rng.permutation(ben)
    val, tst = ben[: len(ben) // 2], ben[len(ben) // 2:]
    for i, c in enumerate(sorted(set(y_all) - {0})):
        m = y_all == c
        s_c = sc[m]
        y = np.r_[np.zeros(len(tst)), np.ones(m.sum())]
        rows.append(dict(cls=int(c), zero_day=int(c > n_known), n=int(m.sum()),
                         auroc_authors=float(au[i]) if i < len(au) else np.nan,
                         fpr95_authors=float(fp[i]) if i < len(fp) else np.nan,
                         auroc_heldout_benign=float(roc_auc_score(y, np.r_[sc[tst], s_c])),
                         det_fpr1=thr_det(sc[val], s_c, 0.01), det_fpr01=thr_det(sc[val], s_c, 0.001)))
    rows.append(dict(cls=0, zero_day=0, n=len(tst), det_fpr1=thr_det(sc[val], sc[tst], 0.01),
                     det_fpr01=thr_det(sc[val], sc[tst], 0.001)))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "closr_A.csv"), index=False)
    print(pd.DataFrame(rows).to_string())


def family(lbl):
    l = str(lbl).lower()
    if l == "benign":
        return "Benign"
    if "ddos" in l:
        return "DDoS"
    if "dos" in l:
        return "DoS"
    if "portscan" in l or "port_scan" in l:
        return "PortScan"
    if "patator" in l or "brute" in l and "web" not in l:
        return "BruteForce"
    if "bot" in l:
        return "Botnet"
    if "web" in l or "xss" in l or "sql" in l:
        return "WebAttack"
    return "Rare"  # heartbleed, infiltration


def part_b(seeds, epochs, device):
    df = pd.read_csv(DATA).drop(columns=DROP)
    df["Family"] = df["label"].map(family)
    print("[B] families:", df.groupby("Family")["label"].unique().to_dict(), flush=True)
    feats = [c for c in df.columns if c not in ("label", "Family")]
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=feats)
    n0 = len(df)
    key = pd.util.hash_pandas_object(df[feats], index=False).values
    df = df.assign(_k=key, _b=(df["Family"] == "Benign"))
    nb = df.groupby("_k")["_b"].nunique()
    df = df[~df["_k"].isin(nb.index[nb > 1])].drop_duplicates(subset="_k")
    print(f"[B] {n0} rows -> {len(df)} after conflicts and duplicates", flush=True)
    X = df[feats].to_numpy(np.float32)
    fam = df["Family"].to_numpy()
    keep = ~np.all(X == 0, axis=0)
    X = X[:, keep]
    out = os.path.join(OUT, "closr_B.csv")
    done = set()
    if os.path.exists(out):
        p = pd.read_csv(out)
        done = set(zip(p.seed, p.heldout))
    folds = ["DoS", "DDoS", "PortScan", "BruteForce", "Botnet", "WebAttack"]
    for seed in seeds:
        rng = np.random.RandomState(seed)
        idx = {f: rng.permutation(np.where(fam == f)[0]) for f in set(fam)}
        cut = {f: int(round(0.7 * len(v))) for f, v in idx.items()}
        btr = idx["Benign"][: min(cut["Benign"], 50_000)]
        nval = len(btr) // 5
        bval, btr = btr[:nval], btr[nval:]
        bte = idx["Benign"][cut["Benign"]:][:20_000]
        tr = {f: idx[f][: min(cut[f], 10_000)] for f in folds}
        te = {f: idx[f][cut[f]:][:5_000] for f in folds}
        for fold in folds:
            if (seed, fold) in done:
                continue
            t0 = time.time()
            T.manual_seed(seed)
            known = [f for f in folds if f != fold]
            tri = np.concatenate([btr] + [tr[f] for f in known])
            lab = {"Benign": 0, **{f: i + 1 for i, f in enumerate(known)}}
            ytr = np.array([lab[f] for f in fam[tri]])
            norm = ZNormaliser(X[tri])
            nx = lambda i: T.tensor(norm.normalise(X[i]), dtype=T.float32, device=device)
            dl = tabular_dl(x=norm.normalise(X[tri]), y=ytr, batch_size=4096, balanced=True, drop_last=True)
            model = ContrastiveMLP(d_in=X.shape[1], n_classes=len(lab), d_out=8, neurons=NEURONS,
                                   dropout=0.0, residual=False).to(device)
            crit = CLADLoss(m=1.0, squared=True)
            opt = T.optim.AdamW(model.parameters(), lr=1e-6, betas=(0.9, 0.999), weight_decay=3e-7)
            sched = LRSchedule(opt, schedule=WarmupCosineSchedule(start_val=1e-6, end_val=1e-6, ref_val=4.4e-6,
                                                                  T_max=epochs * len(dl),
                                                                  warmup_steps=int((epochs // 10) * len(dl))))
            model.train()
            for ep in range(epochs):
                for x, y in dl:
                    x, y = x.to(device), y.to(device)
                    loss = crit(x=model(x), y=y)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    sched.step()
            model.eval()
            parts = {"val": nx(bval), "ben": nx(bte), "unseen": nx(te[fold]),
                     **{f"known_{f}": nx(te[f]) for f in known}}
            sc = anomaly_scores(model, nx(btr), parts, device)
            rows = []
            for k in parts:
                if k == "val":
                    continue
                s = sc[k]
                au = (roc_auc_score(np.r_[np.zeros(len(sc["ben"])), np.ones(len(s))], np.r_[sc["ben"], s])
                      if k != "ben" else np.nan)
                rows.append(dict(seed=seed, heldout=fold, part=k, n=len(s), auroc=au,
                                 det_fpr1=thr_det(sc["val"], s, 0.01), det_fpr01=thr_det(sc["val"], s, 0.001),
                                 epochs=epochs))
            pd.DataFrame(rows).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
            u = [r for r in rows if r["part"] == "unseen"][0]
            print(f"  [B seed {seed} | {fold}] unseen det@1% {u['det_fpr1']:.3f} AUROC {u['auroc']:.3f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    print("[OK] part B done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["A", "B"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--device", default="cuda" if T.cuda.is_available() else "cpu")
    a = ap.parse_args()
    T.set_num_threads(max(1, os.cpu_count() // 2))
    part_a(a.device) if a.part == "A" else part_b(a.seeds, a.epochs, a.device)
