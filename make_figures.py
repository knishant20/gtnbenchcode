import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#c2c2c2", "axes.linewidth": 0.8,
                     "xtick.color": "#444", "ytick.color": "#444", "axes.labelcolor": "#222",
                     "grid.color": "#e7e7e7", "grid.linewidth": 0.6})
COL = {"Hybrid": "#257de0", "GBM-T": "#f47230", "Rules+Evidence": "#00b894", "Rules": "#f2a600"}
HATCH = {"Hybrid": "", "GBM-T": "////", "Rules+Evidence": "....", "Rules": "xxxx"}
MARK = {"Hybrid": "o", "GBM-T": "s", "Rules+Evidence": "^", "Rules": "D"}
LABEL = {"Hybrid": "Hybrid (proposed)", "GBM-T": "GBM (transactional)", "Rules+Evidence": "Rules + evidence", "Rules": "Rules"}
ORDER = ["Rules", "Rules+Evidence", "GBM-T", "Hybrid"]
CH = [("chargebacks", "Chargebacks"), ("medicaid", "Medicaid 340B"), ("commercial", "Commercial rebates")]
CH2 = ["Chargebacks", "Medicaid\n340B", "Commercial\nrebates"]

m = pd.read_csv("results/main.csv")
m = m[m.op == "f1"]

# Fig 2: F1 by channel
fig, ax = plt.subplots(figsize=(3.5, 2.3))
w = 0.2
import json as _j
_k = _j.load(open("results/stats.json"))
BEST = {c: _k[f"best_baseline_{c}"] for c, _ in CH}
COL["Best"] = COL["GBM-T"]; HATCH["Best"] = HATCH["GBM-T"]; LABEL["Best"] = "Strongest learned baseline"
for j, meth in enumerate(["Rules", "Rules+Evidence", "Best", "Hybrid"]):
    vals = [m[(m.channel == c) & (m.method == (BEST[c] if meth == "Best" else meth))].f1 for c, _ in CH]
    mu = [v.mean() for v in vals]; sd = [v.std() for v in vals]
    x = np.arange(3) + (j - 1.5) * w
    ax.bar(x, mu, w - 0.02, yerr=sd, color=COL[meth], hatch=HATCH[meth], edgecolor="white", linewidth=0,
           error_kw=dict(lw=0.7, capsize=1.5, ecolor="#555"), label=LABEL[meth])
    for xi, v in zip(x, mu):
        ax.text(xi, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=5.5, color="#222", rotation=90)
ax.set_xticks(range(3)); ax.set_xticklabels(CH2)
ax.set_ylabel("F1 (test, mean ± s.d., 10 seeds)"); ax.set_ylim(0, 1.3); ax.set_yticks([0, .2, .4, .6, .8, 1.0]); ax.yaxis.grid(True); ax.set_axisbelow(True)
ax.legend(fontsize=6, ncol=2, frameon=False, loc="upper right", bbox_to_anchor=(1.0, 1.08))
fig.tight_layout(); fig.savefig("figures/f1_by_channel.pdf"); fig.savefig("figures/f1_by_channel.png", dpi=200)

# Fig 3: robustness to master-data noise
r = pd.read_csv("results/robustness.csv"); r = r[r.op == "f1"]
fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.1), sharey=True)
for ax, (c, name) in zip(axs, CH):
    for meth in ORDER:
        g = r[(r.channel == c) & (r.method == meth)].groupby("noise_mult").f1.mean()
        ax.plot(g.index, g.values, color=COL[meth], marker=MARK[meth], ms=4, lw=1.5, label=LABEL[meth])
    ax.set_title(name, fontsize=8); ax.set_xticks([0.5, 1, 2, 3]); ax.set_xlabel("Master-data noise multiplier")
    ax.yaxis.grid(True); ax.set_ylim(0.2, 1.0)
axs[0].set_ylabel("F1 (test, mean of 3 seeds)")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, fontsize=6.5, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.02))
fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig("figures/robustness.pdf"); fig.savefig("figures/robustness.png", dpi=200)

# Fig 4: label efficiency
fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.1), sharey=True)
fr = [0.01, 0.05, 0.2, 1.0]
for ax, (c, name) in zip(axs, CH):
    for meth in ["GBM-T", "Hybrid"]:
        ys, sds = [], []
        for f in fr:
            key = meth if f == 1.0 else f"{meth}@{f}"
            v = m[(m.channel == c) & (m.method == key)].pr_auc
            ys.append(v.mean()); sds.append(v.std())
        ys, sds = np.array(ys), np.array(sds)
        ax.plot(fr, ys, color=COL[meth], marker=MARK[meth], ms=4, lw=1.5, label=LABEL[meth])
        ax.fill_between(fr, ys - sds, ys + sds, color=COL[meth], alpha=0.12, lw=0)
    ax.set_xscale("log"); ax.set_xticks(fr); ax.set_xticklabels(["1%", "5%", "20%", "100%"])
    ax.set_title(name, fontsize=8); ax.set_xlabel("Share of training labels"); ax.yaxis.grid(True); ax.set_ylim(0, 1)
axs[0].set_ylabel("PR-AUC (test, mean ± s.d., 10 seeds)")
axs[-1].legend(fontsize=6, frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig("figures/label_efficiency.pdf"); fig.savefig("figures/label_efficiency.png", dpi=200)
print("ok")

# Fig 5: secondary-evidence quality sweep (independent of mu)
import os
if os.path.exists("results/evidence.csv"):
    ev = pd.read_csv("results/evidence.csv"); ev = ev[ev.op == "f1"]
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.1), sharey=True)
    qs = [1.0, 0.75, 0.5, 0.25, 0.0]
    for ax, (c, name) in zip(axs, CH):
        for meth in ORDER:
            g = ev[(ev.channel == c) & (ev.method == meth)].groupby("evidence_q").f1.agg(["mean", "std"]).loc[qs]
            ax.plot(range(5), g["mean"].values, color=COL[meth], marker=MARK[meth], ms=4, lw=1.5, label=LABEL[meth])
            ax.fill_between(range(5), g["mean"] - g["std"], g["mean"] + g["std"], color=COL[meth], alpha=0.12, lw=0)
        ax.set_xticks(range(5)); ax.set_xticklabels(["1.0", "0.75", "0.5", "0.25", "0"])
        ax.set_title(name, fontsize=8); ax.set_xlabel("Secondary-evidence quality $q$"); ax.yaxis.grid(True); ax.set_ylim(0.2, 1.0)
    axs[0].set_ylabel("F1 (test, mean ± s.d., 5 seeds)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=6.5, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig("figures/evidence_sweep.pdf"); fig.savefig("figures/evidence_sweep.png", dpi=200)
    print("evidence fig ok")
