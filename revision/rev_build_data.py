"""Build the extra data versions the revision needs (run once per release).

  <ds>_confkept.parquet : exact duplicates removed, label-conflicting vectors KEPT (for E2)
  cic2017i_withdup.parquet : corrected CIC-IDS2017 without de-duplication or conflict removal (for P6, E5)

Same cleaning and the same feature columns as the clean tables; only the two removal steps differ.
Usage: python rev_build_data.py cic2017|cic2017i|cic2018
"""
import os
import sys
import glob
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rev_common import HOME, REV_DATA, FAM2017, FAM2017I, FAM2018  # noqa: E402

ds = sys.argv[1]
os.makedirs(REV_DATA, exist_ok=True)
T = os.path.join(HOME, "thesis")


def feature_cols(path):
    return [c for c in pq.read_schema(path).names if c not in ("Label", "Family") and not c.startswith("__")]


def add_hash(df, feats):
    df["_h"] = pd.util.hash_pandas_object(df[feats], index=False).to_numpy()
    return df


def conflict_report(df):
    n_lab = df.groupby("_h")["Label"].nunique()
    conf = n_lab[n_lab > 1].index
    m = df["_h"].isin(conf)
    return {"conflict_vectors": int(len(conf)), "conflict_rows": int(m.sum()),
            "conflict_rows_by_family": df.loc[m, "Family"].value_counts().to_dict(),
            "rows_by_family": df["Family"].value_counts().to_dict()}


if ds == "cic2017":
    feats = feature_cols(os.path.join(T, "data", "processed_v2", "train.parquet"))
    d = os.path.join(T, "data", "processed")   # thesis v1 tables: no de-duplication, no conflict removal
    df = pd.concat([pd.read_parquet(os.path.join(d, f"{p}.parquet")) for p in ("train", "test")], ignore_index=True)
    df["Label"] = df["Label"].astype(str).str.strip()
    missing = [c for c in feats if c not in df.columns]
    assert not missing, f"v1 tables lack clean features: {missing}"
    df = df[feats + ["Label"]]
    df["Family"] = df["Label"].map(FAM2017)
elif ds == "cic2018":
    feats = feature_cols(os.path.join(T, "data_2018", "processed", "ids2018_clean.parquet"))
    df = pd.read_parquet(os.path.join(T, "data_2018", "processed", "ids2018_withdup.parquet"))
    df = df[feats + ["Label", "Family"]]
elif ds == "cic2017i":
    src = os.path.join(T, "data_2017_improved")
    feats = feature_cols(os.path.join(src, "processed", "cic2017i_clean.parquet"))
    parts = []
    for f in sorted(glob.glob(os.path.join(src, "*.csv"))):
        d = pd.read_csv(f, low_memory=False)
        d.columns = d.columns.str.strip()
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    del parts
    lab = df["Label"].astype(str).str.strip()
    lab = lab.where(~lab.str.endswith("- Attempted"), "BENIGN")   # as in preprocess_2017i.py
    df = df[feats].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    df["Label"] = lab
    df = df.dropna()
    df["Family"] = df["Label"].map(FAM2017I)
else:
    raise SystemExit("dataset must be cic2017, cic2017i or cic2018")

unmapped = df.loc[df["Family"].isna(), "Label"].unique().tolist()
assert not unmapped, f"Unmapped labels: {unmapped}"
df[feats] = df[feats].astype(np.float32)
df = add_hash(df, feats)
report = {"dataset": ds, "n_features": len(feats), "rows_with_duplicates": int(len(df))}

if ds == "cic2017i":
    df.drop(columns="_h").to_parquet(os.path.join(REV_DATA, "cic2017i_withdup.parquet"), index=False)
    report["withdup_rows"] = int(len(df))
    print(f"[ok] cic2017i_withdup.parquet: {len(df):,} rows", flush=True)

df = df.drop_duplicates(subset=["_h", "Label"]).reset_index(drop=True)
report["confkept_rows"] = int(len(df))
report.update(conflict_report(df))
df.drop(columns="_h").to_parquet(os.path.join(REV_DATA, f"{ds}_confkept.parquet"), index=False)
json.dump(report, open(os.path.join(REV_DATA, f"{ds}_report.json"), "w"), indent=2)
print(f"[ok] {ds}_confkept.parquet: {len(df):,} rows, {len(feats)} features, "
      f"{report['conflict_vectors']:,} conflicting vectors ({report['conflict_rows']:,} rows)", flush=True)
print("conflicting rows by family:", report["conflict_rows_by_family"], flush=True)
