import pandas as pd, numpy as np
from gtnbench.generate import Config, generate
m = pd.read_csv("results/main.csv")
CH = [("chargebacks", "Chargebacks"), ("medicaid", "Medicaid 340B"), ("commercial", "Commercial")]
METH = [("Rules","Rules"),("Rules+Evidence","Rules + evidence"),("IsolationForest","Isolation forest"),
        ("GBM-T","GBM (transactional)"),("Hybrid-noR","Hybrid w/o rule verdicts"),("Hybrid-noE","Hybrid w/o evidence"),
        ("Hybrid-noGuard","Hybrid w/o guardrail"),("Hybrid","Hybrid (proposed)")]
def ms(v, d=3): return f"{v.mean():.{d}f}$\\pm${v.std():.{d}f}" if v.notna().any() else "--"
L=[]
for c, cn in CH:
    L.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{cn}}}}}\\\\")
    means = m[(m.channel==c)&(m.op=='f1')].groupby('method').f1.mean(); top = means.max()
    for k, kn in METH:
        f = m[(m.channel==c)&(m.method==k)&(m.op=='f1')]; nb = m[(m.channel==c)&(m.method==k)&(m.op=='nb')]
        f1 = ms(f.f1); f1 = f"\\textbf{{{f1}}}" if means[k] >= top - 0.005 else f1
        L.append(f"{kn} & {f.precision.mean():.3f} & {f.recall.mean():.3f} & {f1} & {ms(f.pr_auc)} & {nb.net_benefit.mean()/1e6:.2f} \\\\")
    L.append("\\midrule")
open("results/table_main.tex","w").write("\n".join(L[:-1]))
t = pd.read_csv("results/by_type.csv").groupby(["channel","etype"]).mean(numeric_only=True)
names={"duplicate":"Duplicate claim","expired":"Outside contract term","ineligible":"Ineligible customer","price_mismatch":"Contract price mismatch",
 "qty_inflation":"Quantity inflation","wac_early":"WAC applied early","dup_discount_340b":"340B duplicate discount","tier_misapplied":"Formulary tier misapplied","util_inflation":"Utilization inflation"}
L=[]
for c, cn in CH:
    for e in t.loc[c].index:
        r=t.loc[(c,e)]
        L.append(f"{cn} & {names[e]} & {r.n:.0f} & {r.recall_rules:.2f} & {r.recall_rules_ev:.2f} & {r.recall_hybrid:.2f} \\\\")
open("results/table_types.tex","w").write("\n".join(L))
# dataset stats (seed 0)
d = generate(Config(seed=0)); L=[]
for k,cn in [("chargebacks","Chargebacks"),("medicaid","Medicaid 340B"),("commercial","Commercial")]:
    x=d[k]; L.append(f"{cn} & {len(x):,} & {100*x.label.mean():.1f}\\% & {x.claimed.sum()/1e6:.1f} & {x.leakage.sum()/1e6:.2f} & {x.etype.nunique()-1} \\\\")
open("results/table_data.tex","w").write("\n".join(L))
g=pd.read_csv("results/guard_log.csv"); g=g[g.roster_late_load.isna()] if "roster_late_load" in g else g
gs=g.groupby(["channel","guard"])[["dev_flags","dev_precision","enabled"]].mean(); print(gs)
gn={"G_price":"Price mismatch, no matching signed amendment","G_elig":"Eligibility, absent from GPO source file","G_term":"Outside contract term","G_wac":"WAC differs from price file","G_esp":"340B claims-data match","G_tier":"Tier differs from file, no change notice"}
cn={"chargebacks":"Chargebacks","medicaid":"Medicaid 340B","commercial":"Commercial"}
open("results/table_guard.tex","w").write("\n".join(f"{cn[c]} & {gn[k]} & {r.dev_flags:.0f} & {r.dev_precision:.3f} & {int(round(r.enabled*5))}/5 \\\\" for (c,k),r in gs.iterrows()))
for f in ["table_main","table_types","table_data"]: print(open(f"results/{f}.tex").read()); print()
