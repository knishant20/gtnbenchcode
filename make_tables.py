"""Paper A tables (revision 2). Reads results/*.csv, writes results/table_*.tex and results/stats.json."""
import json
import numpy as np, pandas as pd
from scipy import stats
from gtnbench.generate import Config, generate

R = "results"
m = pd.read_csv(f"{R}/main.csv")
f1 = m[m.op == "f1"]
CH = [("chargebacks", "Chargebacks"), ("medicaid", "Medicaid 340B"), ("commercial", "Commercial")]
METH = [("Rules", "Rules"), ("Rules+Evidence", "Rules + evidence"), ("IsolationForest", "Isolation forest"),
        ("LR-T", "LR (transactional)"), ("RF-T", "RF (transactional)"), ("GBM-T", "GBM (transactional)"),
        ("LR-Hybrid", "LR on hybrid features"), ("RF-Hybrid", "RF on hybrid features"),
        ("Hybrid-noR", "Hybrid w/o rule verdicts"), ("Hybrid-noE", "Hybrid w/o evidence"),
        ("Hybrid-noGuard", "Hybrid w/o guardrails"), ("Hybrid", "Hybrid (GBM, proposed)")]
BASELINES = ["Rules", "Rules+Evidence", "IsolationForest", "LR-T", "RF-T", "GBM-T"]
ms = lambda v, d=3: f"{v.mean():.{d}f}$\\pm${v.std(ddof=1):.{d}f}" if v.notna().any() else "--"
S = {}

# ---- main table
L = []
for c, cn in CH:
    L.append(f"\\multicolumn{{5}}{{l}}{{\\textit{{{cn}}}}}\\\\")
    means = f1[f1.channel == c].groupby("method").f1.mean(); top = means[[k for k, _ in METH]].max()
    for k, kn in METH:
        x = f1[(f1.channel == c) & (f1.method == k)]
        s = ms(x.f1); s = f"\\textbf{{{s}}}" if means[k] >= top - 0.005 else s
        L.append(f"{kn} & {x.precision.mean():.3f} & {x.recall.mean():.3f} & {s} & {ms(x.pr_auc)} \\\\")
    L.append("\\midrule")
open(f"{R}/table_main.tex", "w").write("\n".join(L[:-1]))

# ---- paired significance: hybrid vs strongest baseline and vs ablations (paired by seed)
def paired(c, a, b, col="f1"):
    xa = f1[(f1.channel == c) & (f1.method == a)].set_index("seed")[col]
    xb = f1[(f1.channel == c) & (f1.method == b)].set_index("seed")[col]
    dlt = (xa - xb.loc[xa.index]).values
    n = len(dlt); mu = dlt.mean(); se = dlt.std(ddof=1) / np.sqrt(n)
    ci = stats.t.ppf(0.975, n - 1) * se
    p_t = stats.ttest_1samp(dlt, 0).pvalue if se > 0 else (1.0 if mu == 0 else 0.0)
    p_w = stats.wilcoxon(dlt).pvalue if np.any(dlt != 0) else 1.0
    return dict(a=a, b=b, channel=c, metric=col, n=n, diff=mu, ci_lo=mu - ci, ci_hi=mu + ci, p_t=p_t, p_w=p_w,
                wins=int((dlt > 0).sum()))

rows = []
for c, cn in CH:
    means = f1[(f1.channel == c) & f1.method.isin(BASELINES)].groupby("method").f1.mean()
    best = means.idxmax(); S[f"best_baseline_{c}"] = best
    for b in [best, "Hybrid-noR", "Hybrid-noE", "Hybrid-noGuard", "RF-Hybrid"]:
        for col in ["f1", "pr_auc"]:
            rows.append(paired(c, "Hybrid", b, col))
P = pd.DataFrame(rows); P.to_csv(f"{R}/paired_tests.csv", index=False)
nm = dict(METH)
fmtp = lambda p: "$<$0.001" if p < 0.001 else f"{p:.3f}"
L = []
for c, cn in CH:
    for col, coln in [("f1", "F1"), ("pr_auc", "PR-AUC")]:
        for _, r in P[(P.channel == c) & (P.metric == col)].iterrows():
            if col == "pr_auc" and r.b == "Hybrid-noGuard":
                continue  # identical scores; guardrails act after scoring
            L.append(f"{cn} & {coln} & {nm[r.b]} & {r['diff']:+.3f} & [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] & {fmtp(r.p_t)} & {r.wins}/{r.n} \\\\")
    L.append("\\midrule")
open(f"{R}/table_paired.tex", "w").write("\n".join(L[:-1]))

# ---- review-cost sensitivity (net benefit, $M, and flags), chargebacks and medicaid
nb = m[m.op.str.startswith("nb")].copy()
CM = ["Rules", "Rules+Evidence", "IsolationForest", "RF-T", "GBM-T", "Hybrid"]
L = []
for c, cn in CH:
    L.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{cn}}}}}\\\\")
    for k in CM:
        x = nb[(nb.channel == c) & (nb.method == k)].groupby("cost")
        vals = " & ".join(f"{v / 1e6:.2f}" for v in x.net_benefit.mean().values)
        fl = x.flags.mean()
        L.append(f"{nm[k]} & {vals} & {fl.loc[30.0]:.0f} / {fl.loc[300.0]:.0f} \\\\")
    L.append("\\midrule")
open(f"{R}/table_cost.tex", "w").write("\n".join(L[:-1]))

# ---- per-type recall
t = pd.read_csv(f"{R}/by_type.csv").groupby(["channel", "etype"]).mean(numeric_only=True)
names = {"duplicate": "Duplicate claim", "expired": "Outside contract term", "ineligible": "Ineligible customer",
         "price_mismatch": "Contract price mismatch", "qty_inflation": "Quantity inflation", "wac_early": "WAC applied early",
         "dup_discount_340b": "340B duplicate discount", "tier_misapplied": "Formulary tier misapplied",
         "util_inflation": "Utilization inflation"}
L = [f"{cn} & {names[e]} & {t.loc[(c, e)].n:.0f} & {t.loc[(c, e)].recall_rules:.2f} & {t.loc[(c, e)].recall_rules_ev:.2f} & {t.loc[(c, e)].recall_hybrid:.2f} \\\\"
     for c, cn in CH for e in t.loc[c].index]
open(f"{R}/table_types.tex", "w").write("\n".join(L))

# ---- guardrails
g = pd.read_csv(f"{R}/guard_log.csv").groupby(["channel", "guard"])[["dev_flags", "dev_precision", "enabled"]].mean()
gn = {"G_price": "Price mismatch, no matching signed amendment", "G_elig": "Eligibility, absent from GPO source file",
      "G_term": "Outside contract term", "G_wac": "WAC differs from price file", "G_esp": "340B claims-data match",
      "G_tier": "Tier differs from file, no change notice"}
cn_ = dict(CH)
L = [f"{cn_[c]} & {gn[k]} & {r.dev_flags:.0f} & {r.dev_precision:.3f} & {int(round(r.enabled * 10))}/10 \\\\" for (c, k), r in g.iterrows()]
open(f"{R}/table_guard.tex", "w").write("\n".join(L))

# ---- data table
d = generate(Config(seed=0)); L = []
for k, cn in [("chargebacks", "Chargebacks"), ("medicaid", "Medicaid 340B"), ("commercial", "Commercial")]:
    x = d[k]; L.append(f"{cn} & {len(x):,} & {100 * x.label.mean():.1f}\\% & {x.claimed.sum() / 1e6:.1f} & {x.leakage.sum() / 1e6:.2f} & {x.etype.nunique() - 1} \\\\")
open(f"{R}/table_data.tex", "w").write("\n".join(L))

# ---- evidence sweep summary
try:
    ev = pd.read_csv(f"{R}/evidence.csv"); ev = ev[ev.op == "f1"]
    E = ev.groupby(["channel", "method", "evidence_q"]).f1.mean().unstack()
    E.to_csv(f"{R}/evidence_summary.csv")
    ge = pd.read_csv(f"{R}/guard_log_evidence.csv").rename(columns={"amend_doc_coverage": "evidence_q"}).groupby(["channel", "guard", "evidence_q"]).enabled.mean().unstack()
    ge.to_csv(f"{R}/evidence_guards.csv")
except FileNotFoundError:
    pass

# ---- key numbers for the text
key = {}
for c, _ in CH:
    for k, _ in METH:
        x = f1[(f1.channel == c) & (f1.method == k)]
        key[f"{c}|{k}|f1"] = round(x.f1.mean(), 3); key[f"{c}|{k}|pr_auc"] = round(x.pr_auc.mean(), 3)
        key[f"{c}|{k}|recall"] = round(x.recall.mean(), 3); key[f"{c}|{k}|precision"] = round(x.precision.mean(), 3)
    for k in ["Hybrid", "GBM-T"]:
        for lf in [0.01, 0.05, 0.2]:
            x = f1[(f1.channel == c) & (f1.method == f"{k}@{lf}")]
            key[f"{c}|{k}@{lf}|f1"] = round(x.f1.mean(), 3); key[f"{c}|{k}@{lf}|pr_auc"] = round(x.pr_auc.mean(), 3)
key.update(S)
json.dump(key, open(f"{R}/stats.json", "w"), indent=1)
print(P.round(4).to_string())
