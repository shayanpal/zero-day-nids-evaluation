"""Recompute the numbers of Table 7 (re-evaluations), Table 9 (cross-environment) and the UNSW-NB15 and
CICIoT2023 LOAO statements from results/round3/.

    python analysis/round3_crosscheck.py
"""
import glob
import numpy as np
import pandas as pd
from scipy import stats

import os
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'round3') + os.sep
E = R + 'reevaluation/'
rd = lambda pat: pd.concat([pd.read_csv(f) for f in sorted(glob.glob(E + pat))], ignore_index=True)


def ci(seedmeans):
    s = pd.Series(seedmeans)
    h = stats.t.ppf(0.975, len(s) - 1) * s.std(ddof=1) / np.sqrt(len(s)) if len(s) > 1 else np.nan
    return f'{100*s.mean():.1f}% [{100*(s.mean()-h):.1f}, {100*(s.mean()+h):.1f}] (n={len(s)})'


print('=== Table 7: Sarhan et al. ===')
for m in ['RF', 'MLP']:
    a = rd(f'sarhan_A_{m}_s*.csv'); b = rd(f'sarhan_B_{m}_s*.csv'); a5 = rd(f'sarhan_A5_{m}_s*.csv')
    print(m, 'A', ci(a.groupby('seed').zdr.mean()), 'benign FPR', f'{100*a.benign_fpr.mean():.1f}%',
          '| A5', f'{100*a5.zdr.mean():.1f}% at {100*a5.benign_fpr.mean():.1f}%', '| B', ci(b.groupby('seed').zdr.mean()))
a = rd('sarhan_A_RF_s*.csv'); b = rd('sarhan_B_RF_s*.csv')
print('  Generic RF A->B', round(a[a.zd_class == 'Generic'].zdr.mean(), 2), round(b[b.zd_class == 'Generic'].zdr.mean(), 2),
      '| Fuzzers A', round(a[a.zd_class == 'Fuzzers'].zdr.mean(), 2))

print('=== Table 7: Hindy et al. ===')
ha = rd('hindy_A_cic2017_s*.csv')
spec = ha[(ha.cls == 'BENIGN_specificity') & (ha.op == '0.05')].value.mean()
att = ha[(ha.op == '0.05') & ~ha.cls.str.startswith('BENIGN')]
print('A op 0.05: benign specificity', round(spec, 3), '| mean per-class detection', ci(att.groupby('seed').value.mean()))
au = ha[(ha.op == 'AUROC') & ~ha.cls.str.startswith('BENIGN')]
print('A AUROC mean', ci(au.groupby('seed').value.mean()), 'max', round(au.groupby('cls').value.mean().max(), 2),
      'DoS Hulk', round(au[au.cls == 'DoS Hulk'].value.mean(), 2))
MAIN = {'cic2017i': ['DoS', 'DDoS', 'PortScan', 'BruteForce', 'Botnet', 'WebAttack'],
        'cic2018': ['DoS', 'DDoS', 'BruteForce', 'Botnet', 'WebAttack']}
for ds in ['cic2017i', 'cic2018']:
    hb = rd(f'hindy_B_{ds}_s*.csv'); hb = hb[hb.family != 'Benign_FPR']   # all attack families (Table 7)
    print('B', ds, ci(hb.groupby('seed').value.mean()))
f1 = ha[(ha.op == 'fpr1') & ~ha.cls.str.startswith('BENIGN')]
print('original CIC-IDS2017 at 1% FPR (protocol A splits)', ci(f1.groupby('seed').value.mean()))

print('=== Table 7: Mchina et al. (WebAttack + Infiltration held out) ===')
for p in ['A', 'B']:
    for sc in ['iso', 'ae']:
        d = rd(f'mchina_{p}_cic2018_{sc}_s*.csv')
        det = d[d.family != 'Benign_FPR'].groupby('seed').value.mean()
        fpr = d[d.family == 'Benign_FPR'].value.mean()
        print(p, sc, ci(det), f'benign FPR {100*fpr:.2f}%')

print('=== Table 7: Zoppi et al. ===')
z = pd.read_csv(E + 'zoppi.csv')
for ds in ['cic2017i', 'unsw']:
    zz = z[z.dataset == ds]
    g = zz.groupby('model')[['A_recall_unk', 'A_fpr', 'B_recall_unk', 'B_fpr']].mean()
    print(ds); print((100 * g).round(1).to_string())

print('=== Table 7: CLAD protocol B ===')
c = pd.read_csv(E + 'closr_B.csv')
u = c[c.part == 'unseen']
print('det 1%', ci(u.groupby('seed').det_fpr1.mean()), '| det 0.1%', f'{100*u.det_fpr01.mean():.1f}%', '| AUROC', round(u.auroc.mean(), 2))
print(u.groupby('heldout').det_fpr1.mean().round(2).to_dict())

print('=== Table 9: cross-environment ===')
x = pd.read_csv(R + 'results_xenv.csv')
for fs in ['all', 'noshortcut']:
    for m in ['RF', 'XGB', 'ENS', 'IF']:
        d = x[(x.fs == fs) & (x.model == m)]
        if d.empty:
            continue
        g = lambda part, col: d[d.part == part].groupby('seed')[col].mean()
        kn = d[d.part.str.startswith('known18')]
        print(f'{fs:10} {m:3} within17 {g("unseen17","det_src_thr").mean():.3f} | 2018 src thr: FPR {100*g("ben18","det_src_thr").mean():.1f}% '
              f'unseen {g("unseen18","det_src_thr").mean():.3f} known {kn.groupby("seed").det_src_thr.mean().mean():.3f} | '
              f'recal: FPR {100*g("ben18","det_tgt_thr").mean():.1f}% unseen {g("unseen18","det_tgt_thr").mean():.3f} '
              f'known {kn.groupby("seed").det_tgt_thr.mean().mean():.3f}')


def loao(path, label):
    d = pd.read_csv(path)
    u = d[(d.role == 'unseen') & (d.eval_family == d.heldout)]
    k = d[d.role == 'known']
    print(f'=== {label} ===')
    for fs in sorted(u.fs.unique()):
        line = []
        for m in ['ENS', 'XGB', 'CASCADE', 'RF', 'IF']:
            uu = u[(u.fs == fs) & (u.model == m)]
            if len(uu):
                line.append(f'{m} {uu.groupby("seed").det_fpr1.mean().mean():.3f}')
        kk = k[(k.fs == fs) & (k.model == 'ENS')]
        print(fs, ' '.join(line), '| known ENS', round(kk.groupby(['seed', 'heldout']).det_fpr1.mean().groupby('seed').mean().mean(), 2) if len(kk) else '')
    e = u[(u.fs == 'all') & (u.model == 'ENS')]
    print('  per family ENS:', e.groupby('heldout').det_fpr1.mean().round(2).to_dict())
    return u


u = loao(R + 'results_unsw.csv', 'UNSW-NB15 LOAO')
for m in ['RF', 'XGB', 'ENS']:
    a = u[(u.fs == 'all') & (u.model == m)].set_index(['seed', 'heldout']).det_fpr1
    b = u[(u.fs == 'noshortcut') & (u.model == m)].set_index(['seed', 'heldout']).det_fpr1
    print('  P1', m, f'{100*(a - b).groupby(level=0).mean().mean():+.1f}')
loao(R + 'results_ciciot2023.csv', 'CICIoT2023 LOAO')
loao(R + 'results_ciciot2023b.csv', 'CICIoT2023 resampled')
