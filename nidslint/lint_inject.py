"""Fault-injection benchmark for nidslint (reviewer request: does the tool find known problems?).

Base data: a sample of cleaned CIC-IDS2017 (corrected release): all families, at most 20,000 rows each,
benign 100,000. Each run injects ONE known fault and records what nidslint reports:
  dup      : copy r% of rows                               -> reported duplicate rows vs injected
  conflict : copy r% of benign rows with an attack label   -> reported binary-conflict rows vs injected
  shortcut : new identifier field 'src port' (random for all rows); for one family it is a constant with
             probability p (p = 0 is the negative control)  -> family flagged? AUROC of the field
  noise    : new family 'Injected' = 2,000 DDoS rows + benign rows relabelled so that a share b of the
             family is benign (b = 0 is the negative control) -> estimated benign-like share vs b, flag
Three repetitions (seeds) per setting. Writes ~/thesis/audit/lint_inject.csv.
  python lint_inject.py
"""
import os
import sys
import types
import numpy as np
import pandas as pd

HOME = os.path.expanduser("~")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nidslint  # noqa: E402

SRC = os.path.join(HOME, "thesis", "data_2017_improved", "processed", "cic2017i_clean.parquet")
OUT = os.path.join(HOME, "thesis", "audit", "lint_inject.csv")


def base(seed):
    df = pd.read_parquet(SRC)
    rng = np.random.RandomState(seed)
    parts = []
    for fam, idx in df.groupby("Family").indices.items():
        cap = 100_000 if fam == "Benign" else 20_000
        parts.append(df.iloc[rng.choice(idx, min(cap, len(idx)), replace=False)])
    d = pd.concat(parts, ignore_index=True)
    d["Label"] = np.where(d["Family"] == "Benign", "BENIGN", d["Family"])
    return d.drop(columns=["Family"])


def lint(d, seed):
    a = types.SimpleNamespace(data=d, label_col="Label", family_col="Label", benign="BENIGN",
                              dup_warn=0.05, dup_fail=0.30, conf_warn=0.001, conf_fail=0.01,
                              id_auc=0.90, id_fam_auc=0.95, bl_warn=0.20, bl_fail=0.40, bl_depth=6, lint_seed=seed)
    return nidslint.check_data(a, [])


def main():
    rows = []
    for seed in (0, 1, 2):
        b = base(seed)
        rng = np.random.RandomState(100 + seed)
        R0 = lint(b, seed)
        rows.append(dict(seed=seed, fault="none", level=0, truth=0, dup=R0["duplicate_rows_after_conflicts"],
                         conf=R0["conflict_rows_binary"], flag=0, est=np.nan))
        for r in (0.01, 0.05, 0.20):
            k = int(r * len(b))
            d = pd.concat([b, b.iloc[rng.choice(len(b), k, replace=False)]], ignore_index=True)
            R = lint(d, seed)
            rows.append(dict(seed=seed, fault="dup", level=r, truth=k, est=R["duplicate_rows_after_conflicts"],
                             flag=int(R["duplicate_share"] >= 0.05)))
            print(f"[s{seed}] dup {r}: injected {k}, reported {R['duplicate_rows_after_conflicts']}", flush=True)
        ben = np.where(b["Label"] == "BENIGN")[0]
        for r in (0.001, 0.01, 0.05):
            k = int(r * len(ben))
            c = b.iloc[rng.choice(ben, k, replace=False)].copy()
            c["Label"] = "DoS"
            d = pd.concat([b, c], ignore_index=True)
            R = lint(d, seed)
            rows.append(dict(seed=seed, fault="conflict", level=r, truth=2 * k, est=R["conflict_rows_binary"],
                             flag=int(R["binary_conflict_share"] >= 0.001)))
            print(f"[s{seed}] conflict {r}: injected pairs {k}, reported rows {R['conflict_rows_binary']}", flush=True)
        for p in (0.0, 0.5, 0.8, 0.95):
            d = b.copy()
            d["src port"] = rng.randint(1024, 65535, len(d)).astype(np.float32)
            m = (d["Label"] == "Botnet").to_numpy() & (rng.random(len(d)) < p)
            d.loc[m, "src port"] = 4444.0
            R = lint(d, seed)
            auc = R["family_identifier_auc"].get("Botnet|src port", np.nan)
            flag = int(any(f == "Botnet" and c == "src port" for f, c, _ in R["family_identifier_flags"]))
            fp = int(any(c == "src port" and f != "Botnet" for f, c, _ in R["family_identifier_flags"]))
            rows.append(dict(seed=seed, fault="shortcut", level=p, truth=int(p > 0), est=auc, flag=flag, other_flags=fp))
            print(f"[s{seed}] shortcut p={p}: AUROC {auc}, flagged {flag}, other families flagged {fp}", flush=True)
        ddos = np.where(b["Label"] == "DDoS")[0]
        for share in (0.0, 0.1, 0.3, 0.5, 0.7):
            n_att = 2000
            n_ben = int(round(share / (1 - share) * n_att)) if share < 1 else 0
            ia = rng.choice(ddos, n_att, replace=False)
            ib = rng.choice(ben, n_ben, replace=False)
            d = b.drop(index=np.r_[ia, ib]).reset_index(drop=True)
            inj = pd.concat([b.iloc[ia], b.iloc[ib]], ignore_index=True)
            inj["Label"] = "Injected"
            d = pd.concat([d, inj], ignore_index=True)
            R = lint(d, seed)
            est = R["benign_like_share"].get("Injected", np.nan)
            rows.append(dict(seed=seed, fault="noise", level=share, truth=share, est=est,
                             flag=int(est > 0.20) if est == est else 0,
                             other_flags=int(sum(v > 0.20 for f, v in R["benign_like_share"].items() if f != "Injected"))))
            print(f"[s{seed}] noise share={share}: estimated {est}", flush=True)
        pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"[OK] wrote {OUT}")


if __name__ == "__main__":
    main()
