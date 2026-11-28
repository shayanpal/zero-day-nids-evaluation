"""Supplement S6.8: overlap (mean pairwise Jaccard index) of the feature subsets selected on each seed's training
data for one held-out family, GA against MI and RF importance cut at the GA's size, seeds 0-9.

    python analysis/round3_subset_overlap.py
"""
import os
import json
import itertools
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results')
REL = {'cic2017': '2017 orig.', 'cic2017i': '2017 corr.', 'cic2018': '2018'}


def jac(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 1.0


rows = []
for ds, rel in REL.items():
    d = json.load(open(os.path.join(RES, 'revision', f'fs_rev_{ds}.json')))
    for fam in d['0']:
        S = [s for s in sorted(d, key=int) if fam in d[s]]
        ga = {s: d[s][fam]['ga'] for s in S}
        sets = {'GA': ga,
                'MI (same k)': {s: d[s][fam]['mi_rank'][:len(ga[s])] for s in S},
                'RF importance (same k)': {s: d[s][fam]['rfimp_rank'][:len(ga[s])] for s in S}}
        for meth, ss in sets.items():
            j = np.mean([jac(ss[a], ss[b]) for a, b in itertools.combinations(S, 2)])
            rows.append(dict(release=rel, family=fam, method=meth, seeds=len(S),
                             k_range=f'{min(map(len, ga.values()))}-{max(map(len, ga.values()))}', jaccard=round(j, 2)))
out = os.path.join(RES, 'tables', 'round3b_S6_8_subset_overlap.csv')
pd.DataFrame(rows).to_csv(out, index=False)
print('wrote', out)
