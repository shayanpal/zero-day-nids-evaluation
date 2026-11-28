"""Create ~/thesis/iot_code: copies of the main-study LOAO code with CICIoT2023 added.
The original ~/thesis/loao_code is only read, never modified.
Run once:  python patch_iot.py
"""
import os
import shutil

HOME = os.path.expanduser("~")
SRC = os.path.join(HOME, "thesis", "loao_code")
DST = os.path.join(HOME, "thesis", "iot_code")
os.makedirs(DST, exist_ok=True)
for f in ("loao.py", "loao_common.py"):
    shutil.copy(os.path.join(SRC, f), os.path.join(DST, f))


def patch(path, old, new):
    s = open(path).read()
    assert old in s, f"marker not found in {path}: {old[:60]!r}"
    s = s.replace(old, new, 1)
    open(path, "w").write(s)


c = os.path.join(DST, "loao_common.py")
patch(c, "MAIN = {\n", 'MAIN = {\n    "ciciot2023": ["DDoS", "DoS", "Mirai", "Recon", "Spoofing", "Web", "BruteForce"],\n')
patch(c, "RARE = {", 'RARE = {"ciciot2023": [], ')
patch(c, "SHORTCUTS = {\n", 'SHORTCUTS = {\n    "ciciot2023": ["Time_To_Live", "Protocol Type"],\n')
patch(c, "    else:\n        raise ValueError(dataset)",
      '    elif dataset == "ciciot2023":\n'
      '        df = pd.read_parquet(os.path.join(HOME, "thesis", "data_iot2023", "processed", "ciciot2023_clean.parquet"))\n'
      '        df["Label"] = df["Label"].astype(str).str.strip()\n'
      "    else:\n        raise ValueError(dataset)")
l = os.path.join(DST, "loao.py")
patch(l, 'choices=["cic2017", "cic2018", "cic2017i"]', 'choices=["cic2017", "cic2018", "cic2017i", "ciciot2023"]')
print(f"[OK] patched copies in {DST}")
