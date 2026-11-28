"""Supplement S6.9 (GA reruns and fitness weights against the seed-0 GA of Table 6, paired) and the P4 rows of
S6.11/S6.12 at ten seeds. Run after collect_round3_server_files.sh, which brings
results/old_2018_with_infiltration/results_cic2018.csv to seeds 0-9.

    python analysis/round3b_p4_ga.py
"""
import os
import sys
import itertools
import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from round3b_stats import load, unseen, table, paired, holm, REL  # noqa: E402

RES = os.path.join(HERE, '..', 'results')
OUT = os.path.join(RES, 'tables')
MAIN18 = ['Botnet', 'BruteForce', 'DDoS', 'DoS', 'WebAttack']

# S6.9: paired against the seed-0 GA subset of Table 6
rows = []
for ds in REL:
    main = pd.read_csv(os.path.join(RES, f'results_{ds}.csv'))
    gw, ks = load('gaweight', ds), load('ksweep', ds)
    for m in ['RF', 'ENS']:
        s0 = unseen(main[(main.model == m) & (main.fs == 'ga')]).set_index(['seed', 'heldout']).det_fpr1
        for cfg, src in [('ga_a0.0', gw), ('ga_a0.2', gw), ('ga_ps', ks)]:
            r = paired(s0, table(src[src.model == m], ['config'])[cfg], list(range(10)))
            rows.append(dict(release=REL[ds], model=m, run=cfg, **r))
d = pd.DataFrame(rows)
d['p_holm'] = np.nan
for rel, g in d.groupby('release'):
    d.loc[g.index, 'p_holm'] = holm(g.p.values)
d.to_csv(os.path.join(OUT, 'round3b_E410_vs_seed0.csv'), index=False)

# P4 at ten seeds: Infiltration trained as a known family against the clean reference
r = pd.read_csv(os.path.join(RES, 'results_cic2018.csv'))
q = pd.read_csv(os.path.join(RES, 'old_2018_with_infiltration', 'results_cic2018.csv'))


def uns(df, m):
    df = df[(df.role == 'unseen') & (df.eval_family == df.heldout) & df.heldout.isin(MAIN18)
            & (df.fs == 'all') & (df.model == m)]
    return df.set_index(['seed', 'heldout']).det_fpr1


def signflip(x):
    x = np.asarray(x)
    obs = abs(x.mean())
    hits = sum(abs((x * np.array(s)).mean()) >= obs - 1e-12 for s in itertools.product([1, -1], repeat=len(x)))
    return hits / 2 ** len(x)


rows = []
for m in ['RF', 'ENS']:
    j = pd.concat([uns(r, m).rename('ref'), uns(q, m).rename('p4')], axis=1).dropna()
    sd = (j.p4 - j.ref).groupby(level=0).mean() * 100
    n = len(sd)
    half = stats.t.ppf(0.975, n - 1) * sd.std(ddof=1) / np.sqrt(n)
    rows.append(dict(model=m, seeds=n, delta=sd.mean(), t_half=half, dz=sd.mean() / sd.std(ddof=1),
                     p=stats.ttest_1samp(sd, 0).pvalue, p_signflip=signflip(sd.values), seeds_pos=int((sd > 0).sum())))
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'round3b_P4_ten_seeds.csv'), index=False)
print('wrote round3b_E410_vs_seed0.csv and round3b_P4_ten_seeds.csv')
