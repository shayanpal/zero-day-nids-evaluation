"""Figure 5: unseen-family detection against the number of kept features (fixed-k sweep, ENS)."""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

RES = sys.argv[1]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
INK, INK2, GRID, SURF = "#1f1f1e", "#5f5e5a", "#e4e3df", "#ffffff"
REL = [("cic2017", "CIC-IDS2017 (original)"), ("cic2017i", "CIC-IDS2017 (corrected)"),
       ("cic2018", "CSE-CIC-IDS2018 (original)")]
SEL = {"mi": ("Mutual information", "#2a78d6", "o"), "rfimp": ("RF importance", "#eb6834", "s")}
KS = [5, 10, 20, 30]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.linewidth": 0.6,
                     "legend.frameon": False, "pdf.fonttype": 42, "savefig.dpi": 300})


def ci(x):
    x = np.asarray(x, float)
    return x.mean(), stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3), sharey=True)
for ax, (ds, title) in zip(axes, REL):
    k = pd.read_csv(os.path.join(RES, f"rev_ksweep_{ds}.csv"))
    u = k[(k.role == "unseen") & (k.model == "ENS")]
    per_seed = u.groupby(["config", "seed"]).det_rt_fpr1.mean()
    m_all, h_all = ci(per_seed["all"])
    nall = int(u[u.config == "all"].n_feats.iloc[0])
    ax.axhspan(m_all - h_all, m_all + h_all, color="#d9d8d3", alpha=0.6, lw=0)
    ax.axhline(m_all, color=INK2, lw=1, ls="--", label="all features (band: 95% CI)")
    for j, (sel, (lab, col, mk)) in enumerate(SEL.items()):
        ms, hs = zip(*[ci(per_seed[f"{sel}_k{kk}"]) for kk in KS])
        x = np.array(KS) + (j - 0.5) * 0.7
        ax.errorbar(x, ms, yerr=hs, color=col, marker=mk, ms=4, lw=1.4, capsize=2, elinewidth=0.8,
                    label=lab, markeredgecolor=SURF, markeredgewidth=0.6)
    ax.set_title(f"{title}, {nall} features", fontsize=8)
    ax.set_xticks(KS)
    ax.set_xlim(2.5, 36)
    ax.set_ylim(0, 1)
    ax.set_xlabel("features kept (k)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
axes[0].set_ylabel("unseen-family detection at 1% FPR")
axes[0].legend(loc="upper left", fontsize=7)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fig5_ksweep.{ext}"), bbox_inches="tight", facecolor=SURF)
print("saved")
