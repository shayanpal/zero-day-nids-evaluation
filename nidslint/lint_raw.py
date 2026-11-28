"""nidslint on RAW (uncleaned) data, compared with the counts of the cleaning pipeline (reviewer request).

Builds raw tables (step 1 of Section 3.1 only: identifier/time fields and rows with missing or infinite
values dropped; duplicates and conflicts kept) for
  - original CIC-IDS2017 (8 pcap_ISCX CSVs)
  - UNSW-NB15 (official training + testing partitions)
  - CICIoT2023 (the same seeded sample as prep_iot2023.py, before cleaning)
and runs nidslint data checks with --json. Writes ~/thesis/audit/lint_raw_<name>.{md,json}.
  python lint_raw.py
"""
import glob
import os
import subprocess
import sys
import numpy as np
import pandas as pd

HOME = os.path.expanduser("~")
OUT = os.path.join(HOME, "thesis", "audit")
TMP = os.path.join(HOME, "thesis", "audit", "raw_tables")
os.makedirs(TMP, exist_ok=True)
HERE = os.path.dirname(os.path.abspath(__file__))


def raw2017():
    files = sorted(glob.glob(os.path.join(HOME, "thesis", "data", "*.pcap_ISCX.csv")))
    parts = []
    for f in files:
        d = pd.read_csv(f, encoding="latin1", low_memory=False)
        d.columns = [c.strip() for c in d.columns]
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    n0 = len(df)
    df = df[df["Label"].astype(str).str.strip() != "Label"]  # repeated headers
    df["Label"] = df["Label"].astype(str).str.strip().str.replace("\\x96", "-", regex=False).str.replace("�", "-", regex=False)
    drop = [c for c in ("Flow ID", "Source IP", "Source Port", "Destination IP", "Timestamp") if c in df.columns]
    df = df.drop(columns=drop)
    feats = [c for c in df.columns if c != "Label"]
    df[feats] = df[feats].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    bad = df[feats].isna().any(axis=1)
    df = df[~bad]
    df[feats] = df[feats].astype(np.float32)
    print(f"[raw2017] read {n0}, dropped {int(bad.sum())} rows with missing/inf, kept {len(df)}")
    return df


def rawunsw():
    D = os.path.join(HOME, "thesis", "data_unsw")
    df = pd.concat([pd.read_csv(os.path.join(D, f)) for f in
                    ("UNSW_NB15_training-set.csv", "UNSW_NB15_testing-set.csv")], ignore_index=True)
    df["Label"] = df["attack_cat"].fillna("Normal").astype(str).str.strip()
    df = df.drop(columns=["id", "label", "attack_cat"])
    df = pd.get_dummies(df, columns=["proto", "service", "state"], dtype=np.float32)
    return df


def rawiot():
    sys.path.insert(0, HERE)
    import prep_iot2023 as P
    files = sorted(glob.glob(os.path.join(P.SRC, "*.csv")))
    rng = np.random.RandomState(P.SEED)
    parts = []
    for f in files:
        d = pd.read_csv(f)
        d = d[~d["Label"].isna()]
        d["Label"] = d["Label"].astype(str).str.strip().str.upper()
        d["Family"] = d["Label"].map(P.family)
        keep = []
        for fam, idx in d.groupby("Family").indices.items():
            keep.append(idx if (fam == "Benign" or len(idx) <= P.CAP) else rng.choice(idx, P.CAP, replace=False))
        parts.append(d.iloc[np.concatenate(keep)])
    df = pd.concat(parts, ignore_index=True)
    feats = [c for c in df.columns if c not in ("Label", "Family")]
    df[feats] = df[feats].replace([np.inf, -np.inf], np.nan).fillna(0).astype(np.float32)
    return df.drop(columns=["Label"]).rename(columns={"Family": "Label"})


JOBS = {"cic2017_original": (raw2017, "BENIGN"), "unsw_nb15": (rawunsw, "Normal"), "ciciot2023": (rawiot, "Benign")}

if __name__ == "__main__":
    for name, (fn, benign) in JOBS.items():
        p = os.path.join(TMP, f"{name}.parquet")
        if not os.path.exists(p):
            fn().reset_index(drop=True).to_parquet(p, index=False)
        cmd = [sys.executable, os.path.join(HERE, "nidslint.py"), "data", "--data", p, "--label-col", "Label",
               "--family-col", "Label", "--benign", benign, "--out", os.path.join(OUT, f"lint_raw_{name}.md"),
               "--json", os.path.join(OUT, f"lint_raw_{name}.json")]
        print(f"[run] {name}", flush=True)
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        print(f"[OK] {name}", flush=True)
