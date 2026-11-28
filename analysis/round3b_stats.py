"""Ten-seed statistics for the round-3 checks (E1 per-seed subsets, E2, E4, E6, E8, E9, E10) and the
perturbation test, from results/revision/rev_*.csv and results/revision/results_perturb.csv.

Unseen-family detection is averaged over held-out families within a seed; differences are paired over
(seed, family); intervals are a hierarchical bootstrap (seeds, then families within each seed, 10,000 draws);
p-values are paired t-tests over seed means, Holm-adjusted within each table and release.
Writes results/tables/round3b_<check>.csv (supplement S6.2-S6.6, S6.9, S6.13).

    python analysis/round3b_stats.py
"""

import os
import numpy as np
import pandas as pd
from scipy import stats

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'revision') + os.sep
REL = {'cic2017': '2017 orig.', 'cic2017i': '2017 corr.', 'cic2018': '2018'}


def load(exp, ds):
    return pd.read_csv(f'{R}rev_{exp}_{ds}.csv')


def unseen(d, col='det_fpr1'):
    """(seed, heldout) -> detection of the held-out family."""
    u = d[(d.role == 'unseen') & (d.eval_family == d.heldout)]
    return u


def table(d, keys, col='det_fpr1'):
    u = unseen(d)
    return u.pivot_table(index=['seed', 'heldout'], columns=keys, values=col, aggfunc='first')


def hboot(diff, n=10000, rng=None):
    """diff: Series indexed by (seed, heldout). Hierarchical bootstrap of the mean of seed means."""
    rng = rng or np.random.default_rng(0)
    groups = [g.to_numpy() for _, g in diff.groupby(level=0)]
    S = len(groups)
    out = np.empty(n)
    for b in range(n):
        si = rng.integers(0, S, S)
        out[b] = np.mean([groups[i][rng.integers(0, len(groups[i]), len(groups[i]))].mean() for i in si])
    return np.percentile(out, [2.5, 97.5])


def paired(ref, var, seeds=None, n=10000):
    """ref, var: Series indexed by (seed, heldout). Returns dict with means, delta (pts), CI, raw p, t-interval."""
    df = pd.concat([ref.rename('r'), var.rename('v')], axis=1).dropna()
    if seeds is not None:
        df = df[df.index.get_level_values(0).isin(seeds)]
    diff = df.v - df.r
    sm = diff.groupby(level=0).mean()
    ci = hboot(diff, n)
    t = stats.ttest_1samp(sm, 0.0)
    half = stats.t.ppf(0.975, len(sm) - 1) * sm.std(ddof=1) / np.sqrt(len(sm)) if len(sm) > 1 else np.nan
    return dict(ref=df.r.groupby(level=0).mean().mean(), var=df.v.groupby(level=0).mean().mean(),
                delta=100 * sm.mean(), lo=100 * ci[0], hi=100 * ci[1], p=t.pvalue if sm.std() > 0 else 1.0,
                half=100 * half, nseeds=len(sm), dz=sm.mean() / sm.std(ddof=1) if sm.std() > 0 else np.nan)


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def fmt_p(p):
    return '<0.001' if p < 0.001 else f'{p:.3f}'


S10 = list(range(10))
OUT = {}
NB = 10000


def block(name, rows):
    """rows: list of dicts with key 'rel' for Holm grouping; adds p_holm within (rel)."""
    df = pd.DataFrame(rows)
    df['p_holm'] = np.nan
    for rel, g in df.groupby('rel'):
        df.loc[g.index, 'p_holm'] = holm(g.p.values)
    OUT[name] = df
    return df


# ---------- E2 ----------
rows = []
for ds in REL:
    t = table(load('conflict', ds), ['model', 'config'])
    ntr = load('conflict', ds)
    ntr = ntr[(ntr.role == 'unseen') & (ntr.eval_family == ntr.heldout)].groupby(['model', 'config']).n_train.mean()
    for m in ['RF', 'ENS']:
        for v in ['trainonly', 'none']:
            r = paired(t[(m, 'global')], t[(m, v)], S10, NB)
            rows.append(dict(rel=REL[ds], ds=ds, model=m, variant=v, ntr_ref=ntr[(m, 'global')], ntr=ntr[(m, v)], **r))
block('E2', rows)

# E2 per family (ENS) + flips
fam = []
for ds in REL:
    t = table(load('conflict', ds), ['model', 'config'])
    for m in ['ENS', 'RF']:
        g = t[m]
        for f, gg in g.groupby(level=1):
            fam.append(dict(rel=REL[ds], model=m, family=f, before=gg['global'].mean(), train=gg['trainonly'].mean(),
                            none=gg['none'].mean(), flips=int(((gg['global'] - gg['none']).abs() > 0.5).sum()),
                            flips5=int(((gg['global'] - gg['none']).abs() > 0.5)[gg.index.get_level_values(0) < 5].sum())))
OUT['E2fam'] = pd.DataFrame(fam)

# ---------- E9 ----------
rows = []
for ds in REL:
    t = table(load('shortcut', ds), ['model', 'config'])
    for m in ['RF', 'ENS']:
        for v in ['permuted', 'benign_values']:
            rows.append(dict(rel=REL[ds], ds=ds, model=m, variant=v, **paired(t[(m, 'intact')], t[(m, v)], S10, NB)))
block('E9', rows)
fam = []
for ds in REL:
    t = table(load('shortcut', ds), ['model', 'config'])
    for m in ['ENS', 'RF']:
        for f, gg in t[m].groupby(level=1):
            fam.append(dict(rel=REL[ds], model=m, family=f, intact=gg['intact'].mean(), shuffled=gg['permuted'].mean(),
                            benign=gg['benign_values'].mean()))
OUT['E9fam'] = pd.DataFrame(fam)

# ---------- E8 ----------
rows = []
for ds in REL:
    d = load('nontree', ds)
    t = table(d, ['model', 'config'])
    kn = d[d.role == 'known'].groupby(['model', 'config', 'seed', 'heldout']).det_fpr1.mean().groupby(['model', 'config', 'seed']).mean().groupby(['model', 'config']).mean()
    fpr = unseen(d).groupby(['model', 'config']).test_fpr1.mean()
    for m in ['LR', 'MLP']:
        base = dict(rel=REL[ds], ds=ds, model=m)
        rows.append(dict(base, comp='P1: all minus no-shortcut', feats='no shortcut fields', known=kn[(m, 'noshortcut')],
                         fpr=fpr[(m, 'noshortcut')], known_ref=kn[(m, 'all')], fpr_ref=fpr[(m, 'all')],
                         **paired(t[(m, 'noshortcut')], t[(m, 'all')], S10, NB)))
        for v, lab in [('ga', 'GA (seed 0)'), ('mi', 'MI'), ('rfimp', 'RF importance')]:
            rows.append(dict(base, comp='selected minus all', feats=lab, known=kn[(m, v)], fpr=fpr[(m, v)],
                             known_ref=kn[(m, 'all')], fpr_ref=fpr[(m, 'all')], **paired(t[(m, 'all')], t[(m, v)], S10, NB)))
block('E8', rows)

# ---------- E6 ----------
rows = []
for ds in REL:
    c = load('cascade', ds)
    for col, lab in [('det_fpr1', '1%'), ('det_fpr01', '0.1%')]:
        ens = table(load('shortcut', ds), ['model', 'config'], col=col)[('ENS', 'intact')]
        tc = table(c, ['config'], col=col)
        hb = c[(c.role == 'rare') & (c.eval_family == 'Heartbleed')].groupby('config')[col].mean() if ds == 'cic2017' else None
        for sh in ['share0.5', 'share0.7', 'share0.8', 'share0.9']:
            r = paired(ens, tc[sh], S10, NB)
            rows.append(dict(rel=REL[ds] + ' ' + lab, release=REL[ds], fpr=lab, share=float(sh[5:]),
                             heartbleed=(hb[sh] if hb is not None else np.nan), **r))
block('E6', rows)

# ---------- E1 ga_ps / mi_ps / rfimp_ps at ten seeds (randomised minus all randomised, as S6.6) ----------
rows = []
for ds in REL:
    d = load('ksweep', ds)
    u = unseen(d)
    for m in ['RF', 'ENS']:
        tr = table(d[d.model == m], ['config'], col='det_rt_fpr1')
        ts = table(d[d.model == m], ['config'], col='det_fpr1')
        for cfg in ['ga_ps', 'mi_ps', 'rfimp_ps', 'mi_k5', 'mi_k10', 'mi_k20', 'mi_k30', 'rfimp_k5', 'rfimp_k10', 'rfimp_k20', 'rfimp_k30']:
            uu = u[(u.model == m) & (u.config == cfg)]
            r = paired(tr['all'], tr[cfg], S10, NB)
            rows.append(dict(rel=REL[ds], ds=ds, model=m, cfg=cfg, k=uu.n_feats.mean(), kmin=uu.n_feats.min(), kmax=uu.n_feats.max(),
                             strict=ts[cfg].groupby(level=0).mean().mean(), fpr_s=uu.test_fpr1.mean(), fpr_r=uu.test_rt_fpr1.mean(), **r))
block('E1', rows)

# ---------- E4 / E10: GA reruns and weights against the seed-0 GA of Table 6 (means only) and against all features ----------
T6_GA = {('cic2017', 'RF'): 0.441 - 0.063, ('cic2017', 'ENS'): 0.458 - 0.046,
         ('cic2017i', 'RF'): 0.728 + 0.049, ('cic2017i', 'ENS'): 0.808 - 0.032,
         ('cic2018', 'RF'): 0.516 + 0.098, ('cic2018', 'ENS'): 0.591 + 0.071}
rows = []
for ds in REL:
    gw = load('gaweight', ds)
    ks = load('ksweep', ds)
    allv = table(ks, ['model', 'config'])
    for m in ['RF', 'ENS']:
        tg = table(gw[gw.model == m], ['config'])
        tk = table(ks[ks.model == m], ['config'])
        for cfg, src, lab in [('ga_a0.0', tg, 'seed-0 GA, weight 0'), ('ga_a0.2', tg, 'seed-0 GA, weight 0.2'),
                              ('ga_ps', tk, 'GA rerun on each seed, weight 0.1')]:
            k = (gw if src is tg else ks)
            kk = unseen(k[(k.model == m) & (k.config == cfg)]).n_feats.mean()
            r = paired(allv[(m, 'all')], src[cfg], S10, NB)
            r5 = paired(allv[(m, 'all')], src[cfg], [0, 1, 2, 3, 4], 200)
            rows.append(dict(rel=REL[ds], ds=ds, model=m, run=lab, k=kk, unseen=r['var'], allf=r['ref'],
                             vs_seed0=100 * (r['var'] - T6_GA[(ds, m)]), vs_seed0_5=None, unseen5=r5['var'],
                             d_all=r['delta'], lo=r['lo'], hi=r['hi'], p=r['p']))
block('E410', rows)

# ---------- Perturbation ----------
p = pd.read_csv(R + 'results_perturb.csv')
ref = p[p.rep == 0].set_index(['dataset', 'seed', 'heldout']).det_fpr1
rep = p[p.rep > 0].set_index(['dataset', 'seed', 'heldout'])
diff = (rep.det_fpr1 - ref.reindex(rep.index).values)
pert = dict(n_runs=int(len(diff)), flips50=int((diff.abs() > 0.5).sum()), flips30=int((diff.abs() > 0.3).sum()),
            median_abs=float(diff.abs().median() * 100), mean_abs=float(diff.abs().mean() * 100),
            by_ds={ds: dict(n=int((diff.index.get_level_values(0) == ds).sum()),
                            f50=int((diff[diff.index.get_level_values(0) == ds].abs() > 0.5).sum())) for ds in ['cic2017i', 'cic2018']})
fl = diff[diff.abs() > 0.5]
pert['flip_cases'] = [dict(ds=i[0], seed=int(i[1]), fam=i[2], ref=float(ref[i]), new=float(ref[i] + v)) for i, v in fl.items()]
# within-reference spread across reps: families whose 3 perturbed runs disagree by > 0.5
spread = rep.groupby(level=[0, 1, 2]).det_fpr1.agg(lambda s: s.max() - s.min())
pert['cells_spread50'] = int((spread > 0.5).sum())
pert['n_cells'] = int(len(spread))
# comparable conflict number: ENS, corrected 2017 and 2018, seeds 0-4, before split vs not removed
cf = []
for ds in ['cic2017i', 'cic2018']:
    t = table(load('conflict', ds), ['model', 'config'])['ENS']
    t5 = t[t.index.get_level_values(0) < 5]
    cf.append(((t5['global'] - t5['none']).abs() > 0.5))
cf = pd.concat(cf)
pert['conflict_ens_corr2018_s0_4'] = dict(n=int(len(cf)), f50=int(cf.sum()))
# reference reproduces the main ENS? compare with shortcut intact ENS
for ds in ['cic2017i', 'cic2018']:
    ens = table(load('shortcut', ds), ['model', 'config'])[('ENS', 'intact')]
    rr = ref.loc[ds]
    j = pd.concat([rr, ens], axis=1, join='inner')
    pert[f'ref_vs_main_{ds}'] = float((j.iloc[:, 0] - j.iloc[:, 1]).abs().max())
OUT['perturb'] = pert

# all-seed conflict flips (10 seeds, both models, all releases), for the "8 of 170" sentence
allf = []
for ds in REL:
    t = table(load('conflict', ds), ['model', 'config'])
    for m in ['RF', 'ENS']:
        allf.append(((t[(m, 'global')] - t[(m, 'none')]).abs() > 0.5))
allf = pd.concat(allf)
OUT['conflict_flips_10'] = dict(n=int(len(allf)), f50=int(allf.sum()),
                                n5=int((allf.index.get_level_values(0) < 5).sum()),
                                f5=int(allf[allf.index.get_level_values(0) < 5].sum()))




if __name__ == '__main__':
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'tables')
    os.makedirs(out_dir, exist_ok=True)
    import json
    for k, v in OUT.items():
        if isinstance(v, pd.DataFrame):
            v.to_csv(os.path.join(out_dir, f'round3b_{k}.csv'), index=False)
        else:
            json.dump(v, open(os.path.join(out_dir, f'round3b_{k}.json'), 'w'), indent=1, default=str)
    print('wrote', len(OUT), 'tables to', os.path.abspath(out_dir))
