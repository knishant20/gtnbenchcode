"""Builds Paper B LaTeX tables from results/agent_summary.csv (run `python run_agent.py --summarize` first)."""
import pandas as pd

s = pd.read_csv("results/agent_summary.csv")
s["model"] = s["model"].fillna("--")
name = lambda r: "Scripted expert workflow" if r.agent == "scripted" else f"LLM agent ({r.model})"
s["system"] = s.apply(name, axis=1)
cols = ["accuracy_all", "coverage", "accuracy_on_accepted", "false_denial_rate", "missed_error_rate",
        "unverifiable_rate", "leak_recovered_pct"]
L = []
for ch, cn in [("chargeback", "Chargebacks"), ("medicaid", "Medicaid 340B"), ("all", "All cases")]:
    L.append(f"\\multicolumn{{9}}{{l}}{{\\textit{{{cn}}}}}\\\\")
    g = s[s.channel == ch].groupby(["system", "guardrail"])[cols].agg(["mean", "std"])
    for (sysn, guard), r in g.iterrows():
        f = lambda c, k=3: f"{r[(c, 'mean')]:.{k}f}"
        L.append(f"{sysn} & {'yes' if guard else 'no'} & {f('accuracy_all')} & {f('coverage')} & {f('accuracy_on_accepted')} & "
                 f"{f('false_denial_rate')} & {f('missed_error_rate')} & {f('unverifiable_rate')} & {r[('leak_recovered_pct','mean')]:.1f} \\\\")
    L.append("\\midrule")
open("results/table_b_main.tex", "w").write("\n".join(L[:-1]))

c = s[(s.channel == "all") & (~s.guardrail)].groupby("system")[["mean_tool_calls", "mean_input_tokens", "mean_output_tokens", "mean_latency_s"]].mean()
L = [f"{k} & {r.mean_tool_calls:.1f} & {r.mean_input_tokens:,.0f} & {r.mean_output_tokens:,.0f} & {r.mean_latency_s:.1f} \\\\"
     for k, r in c.fillna(0).iterrows()]
open("results/table_b_cost.tex", "w").write("\n".join(L))
print(open("results/table_b_main.tex").read()); print(open("results/table_b_cost.tex").read())
