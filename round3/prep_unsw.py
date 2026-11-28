"""Clean UNSW-NB15 (official training + testing partitions combined) with the steps of Section 3.1.

Output: ~/thesis/data_unsw/processed/unsw_clean.parquet (numeric features + Label + Family),
        ~/thesis/data_unsw/processed/unsw_report.json
Families are the nine attack categories; 'Normal' becomes Benign. proto, service and state are one-hot encoded.
"""
import json
import os
import numpy as np
import pandas as pd

HOME = os.path.expanduser("~")
D = os.path.join(HOME, "thesis", "data_unsw")
OUT = os.path.join(D, "processed")
os.makedirs(OUT, exist_ok=True)

df = pd.concat([pd.read_csv(os.path.join(D, f)) for f in
                ("UNSW_NB15_training-set.csv", "UNSW_NB15_testing-set.csv")], ignore_index=True)
rep = {"raw_rows": len(df)}
df["Label"] = df["attack_cat"].fillna("Normal").astype(str).str.strip()
df["Family"] = np.where(df["Label"] == "Normal", "Benign", df["Label"])
df = df.drop(columns=["id", "label", "attack_cat"])
df = pd.get_dummies(df, columns=["proto", "service", "state"], dtype=np.float32)
feats = [c for c in df.columns if c not in ("Label", "Family")]
df[feats] = df[feats].replace([np.inf, -np.inf], np.nan)
bad = df[feats].isna().any(axis=1)
rep["rows_missing_or_inf"] = int(bad.sum())
df = df[~bad]
df[feats] = df[feats].astype(np.float32)
# step 2: vectors under more than one label
key = pd.util.hash_pandas_object(df[feats], index=False).values
df = df.assign(_k=key)
nl = df.groupby("_k")["Label"].nunique()
conf = df["_k"].isin(nl.index[nl > 1])
rep["conflicting_rows_removed"] = int(conf.sum())
rep["conflicting_rows_per_family"] = df.loc[conf, "Family"].value_counts().to_dict()
df = df[~conf]
# step 3: exact duplicates
dup = df.duplicated(subset="_k")
rep["duplicate_rows_removed"] = int(dup.sum())
rep["duplicate_share_per_family"] = df.assign(d=dup).groupby("Family")["d"].mean().round(4).to_dict()
df = df[~dup].drop(columns="_k")
# step 4: constant columns
const = [c for c in feats if df[c].nunique() <= 1]
df = df.drop(columns=const)
rep["constant_columns_removed"] = len(const)
rep["clean_rows_per_family"] = df["Family"].value_counts().to_dict()
rep["n_features"] = df.shape[1] - 2
df.reset_index(drop=True).to_parquet(os.path.join(OUT, "unsw_clean.parquet"), index=False)
json.dump(rep, open(os.path.join(OUT, "unsw_report.json"), "w"), indent=2)
print(json.dumps(rep, indent=2))
print(f"[OK] wrote {OUT}/unsw_clean.parquet rows={len(df)}")
