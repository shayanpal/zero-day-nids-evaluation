"""E5: how duplicates fill the capped training pools when de-duplication is skipped (pitfall P6).

For each seed and family: flows drawn for training, unique feature vectors among them, the share of
redundant copies, and the share of test flows whose exact vector also appears in that family's training pool.
Usage: python rev_dupstats.py cic2017|cic2017i|cic2018
Output: ~/thesis/loao/rev_dupstats_<ds>.csv
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loao_common import split, OUT_DIR, HOME, FAM2017  # noqa: E402
from rev_common import REV_DATA  # noqa: E402

ds = sys.argv[1]
if ds == "cic2017":
    d = os.path.join(HOME, "thesis", "data", "processed")
    df = pd.concat([pd.read_parquet(os.path.join(d, f"{p}.parquet")) for p in ("train", "test")], ignore_index=True)
    df = df[[c for c in df.columns if not c.startswith("__index_level")]]
    df["Label"] = df["Label"].astype(str).str.strip()
    df["Family"] = df["Label"].map(FAM2017)
elif ds == "cic2018":
    df = pd.read_parquet(os.path.join(HOME, "thesis", "data_2018", "processed", "ids2018_withdup.parquet"))
else:
    df = pd.read_parquet(os.path.join(REV_DATA, "cic2017i_withdup.parquet"))
feats = [c for c in df.columns if c not in ("Label", "Family")]
h = pd.util.hash_pandas_object(df[feats].astype(np.float32), index=False).to_numpy()
print(f"{ds} (with duplicates): {len(df):,} rows", flush=True)

rows = []
for seed in range(5):
    sp = split(df, ds, seed)
    for fam in sp["train"]:
        tr, te = sp["train"][fam], sp["test"][fam]
        htr = h[tr]
        n_unique = len(np.unique(htr))
        rows.append(dict(dataset=ds, seed=seed, family=fam, n_train=len(tr), unique_train=n_unique,
                         redundant_share=1 - n_unique / len(tr),
                         test_in_train_share=float(np.isin(h[te], htr).mean()), n_test=len(te)))
out = pd.DataFrame(rows)
out.to_csv(os.path.join(OUT_DIR, f"rev_dupstats_{ds}.csv"), index=False)
print(out.groupby("family")[["n_train", "unique_train", "redundant_share", "test_in_train_share"]].mean()
      .round(3).to_string())
