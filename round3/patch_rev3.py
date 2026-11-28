"""Create two patched copies of the main-study LOAO code (originals in ~/thesis/loao_code are only read):

~/thesis/rev3_code : adds datasets "ciciot2023" and "unsw" (UNSW-NB15, LOAO on its nine attack classes)
~/thesis/p4_code   : CSE-CIC-IDS2018 with Infiltration as a main (trained) family, results written to
                     ~/thesis/loao/old_2018_with_infiltration (the P4 run of the main study, extended to seeds 5-9)
Run once: python patch_rev3.py
"""
import os
import shutil

HOME = os.path.expanduser("~")
SRC = os.path.join(HOME, "thesis", "loao_code")


def copy(dst):
    os.makedirs(dst, exist_ok=True)
    for f in ("loao.py", "loao_common.py"):
        shutil.copy(os.path.join(SRC, f), os.path.join(dst, f))


def patch(path, old, new):
    s = open(path).read()
    assert old in s, f"marker not found in {path}: {old[:70]!r}"
    open(path, "w").write(s.replace(old, new, 1))


# ---- rev3_code
D = os.path.join(HOME, "thesis", "rev3_code")
copy(D)
c, l = os.path.join(D, "loao_common.py"), os.path.join(D, "loao.py")
patch(c, "MAIN = {\n", 'MAIN = {\n    "ciciot2023": ["DDoS", "DoS", "Mirai", "Recon", "Spoofing", "Web", "BruteForce"],\n'
      '    "ciciot2023b": ["DDoS", "DoS", "Mirai", "Recon", "Spoofing", "Web", "BruteForce"],\n'
      '    "unsw": ["Analysis", "Backdoor", "DoS", "Exploits", "Fuzzers", "Generic", "Reconnaissance", "Shellcode", "Worms"],\n')
patch(c, "RARE = {", 'RARE = {"ciciot2023": [], "ciciot2023b": [], "unsw": [], ')
patch(c, "SHORTCUTS = {\n", 'SHORTCUTS = {\n    "ciciot2023": ["Time_To_Live", "Protocol Type"],\n'
      '    "ciciot2023b": ["Time_To_Live", "Protocol Type"],\n'
      '    "unsw": ["sttl", "dttl", "ct_state_ttl"],\n')
patch(c, "    else:\n        raise ValueError(dataset)",
      '    elif dataset == "ciciot2023":\n'
      '        df = pd.read_parquet(os.path.join(HOME, "thesis", "data_iot2023", "processed", "ciciot2023_clean.parquet"))\n'
      '        df["Label"] = df["Label"].astype(str).str.strip()\n'
      '    elif dataset == "ciciot2023b":\n'
      '        df = pd.read_parquet(os.path.join(HOME, "thesis", "data_iot2023", "processed", "ciciot2023_b_clean.parquet"))\n'
      '        df["Label"] = df["Label"].astype(str).str.strip()\n'
      '    elif dataset == "unsw":\n'
      '        df = pd.read_parquet(os.path.join(HOME, "thesis", "data_unsw", "processed", "unsw_clean.parquet"))\n'
      '        df["Label"] = df["Label"].astype(str).str.strip()\n'
      "    else:\n        raise ValueError(dataset)")
patch(l, 'choices=["cic2017", "cic2018", "cic2017i"]', 'choices=["cic2017", "cic2018", "cic2017i", "ciciot2023", "ciciot2023b", "unsw"]')

# ---- p4_code
D = os.path.join(HOME, "thesis", "p4_code")
copy(D)
c = os.path.join(D, "loao_common.py")
patch(c, '"cic2018": ["DoS", "DDoS", "BruteForce", "Botnet", "WebAttack"],',
      '"cic2018": ["DoS", "DDoS", "BruteForce", "Botnet", "WebAttack", "Infiltration"],')
patch(c, 'RARE = {"cic2017": ["Infiltration", "Heartbleed"], "cic2018": ["Infiltration"],',
      'RARE = {"cic2017": ["Infiltration", "Heartbleed"], "cic2018": [],')
patch(c, 'OUT_DIR = os.path.join(HOME, "thesis", "loao")',
      'OUT_DIR = os.path.join(HOME, "thesis", "loao", "old_2018_with_infiltration")')
print("[OK] patched ~/thesis/rev3_code and ~/thesis/p4_code")
