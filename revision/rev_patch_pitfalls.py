"""Add corrected-release (cic2017i) duplicate data to pitfalls.py, in place, keeping a backup.
Safe to run more than once."""
import os
import shutil

p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pitfalls.py")
s = open(p).read()
if "cic2017i_withdup.parquet" in s:
    print("[ok] pitfalls.py already patched")
else:
    old = '''    else:
        df = pd.read_parquet(os.path.join(HOME, "thesis", "data_2018", "processed", "ids2018_withdup.parquet"))'''
    new = '''    elif dataset == "cic2017i":   # built by rev_build_data.py (revision)
        df = pd.read_parquet(os.path.join(HOME, "thesis", "data_rev", "cic2017i_withdup.parquet"))
    else:
        df = pd.read_parquet(os.path.join(HOME, "thesis", "data_2018", "processed", "ids2018_withdup.parquet"))'''
    assert old in s, "pitfalls.py differs from the expected version; patch not applied"
    shutil.copy(p, p + ".bak")
    open(p, "w").write(s.replace(old, new))
    print("[ok] pitfalls.py patched (backup: pitfalls.py.bak)")
