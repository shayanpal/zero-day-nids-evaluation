"""Preprocess CICIoT2023 (MERGED_CSV, 63 files) into the cleaned format of the main study.

Output: ~/thesis/data_iot2023/processed/ciciot2023_clean.parquet  (features + Label + Family)
        ~/thesis/data_iot2023/processed/ciciot2023_report.json   (row counts per step and family)

Families follow the seven attack categories of Neto et al. (2023):
DDoS, DoS, Mirai, Recon (incl. VulnerabilityScan), Spoofing, Web, BruteForce.

Size control: the release has ~45M rows, >97% of them DDoS/DoS/Mirai floods. All
benign rows and all rows of the small families are kept; from each file at most
CAP rows per family are sampled (seeded), which still leaves far more rows per
family than the LOAO pools use (15k train / 5k test per family).
Cleaning (same order as the main study): exact duplicates removed, feature
vectors shared by benign and attack rows removed, attack-attack sharing kept once.
"""
import glob
import json
import os
import numpy as np
import pandas as pd

HOME = os.path.expanduser("~")
SRC = os.path.join(HOME, "thesis", "data_iot2023", "MERGED_CSV")
OUT = os.path.join(HOME, "thesis", "data_iot2023", "processed")
os.makedirs(OUT, exist_ok=True)
# sampling-sensitivity runs override these: IOT_CAP=8000 IOT_SEED=1 IOT_TAG=_b python prep_iot2023.py
CAP = int(os.environ.get("IOT_CAP", "4000"))
SEED = int(os.environ.get("IOT_SEED", "0"))
TAG = os.environ.get("IOT_TAG", "")


def family(label):
    if not isinstance(label, str):
        return None
    l = label.upper()
    if l == "BENIGN":
        return "Benign"
    if l.startswith("DDOS-"):
        return "DDoS"
    if l.startswith("DOS-"):
        return "DoS"
    if l.startswith("MIRAI-"):
        return "Mirai"
    if l.startswith("RECON-") or l == "VULNERABILITYSCAN":
        return "Recon"
    if l in ("MITM-ARPSPOOFING", "DNS_SPOOFING"):
        return "Spoofing"
    if l == "DICTIONARYBRUTEFORCE":
        return "BruteForce"
    if l in ("SQLINJECTION", "COMMANDINJECTION", "XSS", "BROWSERHIJACKING",
             "BACKDOOR_MALWARE", "UPLOADING_ATTACK"):
        return "Web"
    return None


def main():
    files = sorted(glob.glob(os.path.join(SRC, "*.csv")))
    assert files, f"no CSVs under {SRC}"
    rng = np.random.RandomState(SEED)
    parts, raw_counts = [], {}
    for i, f in enumerate(files):
        d = pd.read_csv(f)
        miss = d["Label"].isna()
        if miss.any():  # a few rows in some files carry no label: dropped and counted
            raw_counts["_missing_label"] = raw_counts.get("_missing_label", 0) + int(miss.sum())
            d = d[~miss]
        d["Label"] = d["Label"].astype(str).str.strip().str.upper()
        d["Family"] = d["Label"].map(family)
        unmapped = d.loc[d["Family"].isna(), "Label"].unique().tolist()
        assert not unmapped, f"unmapped labels in {f}: {unmapped}"
        for fam, n in d["Family"].value_counts().items():
            raw_counts[fam] = raw_counts.get(fam, 0) + int(n)
        keep = []
        for fam, idx in d.groupby("Family").indices.items():
            if fam == "Benign" or len(idx) <= CAP:
                keep.append(idx)
            else:
                keep.append(rng.choice(idx, CAP, replace=False))
        parts.append(d.iloc[np.concatenate(keep)])
        print(f"[read] {i + 1}/{len(files)} {os.path.basename(f)} rows={len(d)}", flush=True)
    df = pd.concat(parts, ignore_index=True)
    feats = [c for c in df.columns if c not in ("Label", "Family")]
    df[feats] = df[feats].replace([np.inf, -np.inf], np.nan).fillna(0).astype(np.float32)
    rep = {"raw_rows_per_family": raw_counts, "sampled_rows_per_family":
           df["Family"].value_counts().to_dict(), "cap_per_family_per_file": CAP}

    # exact duplicates (same features and label), per family share before removal
    dup = df.duplicated(subset=feats + ["Label"])
    rep["duplicate_share_per_family"] = df.assign(d=dup).groupby("Family")["d"].mean().round(4).to_dict()
    df = df[~dup]
    # benign-vs-attack conflicts
    key = pd.util.hash_pandas_object(df[feats], index=False).values
    df = df.assign(_k=key, _b=(df["Family"] == "Benign"))
    nb = df.groupby("_k")["_b"].nunique()
    conflict = df["_k"].isin(nb.index[nb > 1])
    rep["conflict_rows_removed_per_family"] = df.loc[conflict, "Family"].value_counts().to_dict()
    df = df[~conflict]
    # attack-attack sharing: keep one row per feature vector
    before = len(df)
    df = df.drop_duplicates(subset="_k").drop(columns=["_k", "_b"])
    rep["attack_attack_shared_removed"] = before - len(df)
    rep["clean_rows_per_family"] = df["Family"].value_counts().to_dict()
    rep["n_features"] = len(feats)
    df.reset_index(drop=True).to_parquet(os.path.join(OUT, f"ciciot2023{TAG}_clean.parquet"), index=False)
    json.dump(rep, open(os.path.join(OUT, f"ciciot2023{TAG}_report.json"), "w"), indent=2)
    print(json.dumps(rep, indent=2))
    print(f"[OK] wrote {OUT}/ciciot2023{TAG}_clean.parquet rows={len(df)} feats={len(feats)}")


if __name__ == "__main__":
    main()
