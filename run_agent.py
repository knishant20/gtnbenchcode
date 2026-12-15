"""Paper B experiment runner: agentic exception resolution on GTN-Bench.

Usage (requires ANTHROPIC_API_KEY in the environment for LLM agents):
    python run_agent.py --agent scripted                      # deterministic workflow baseline, no API needed
    python run_agent.py --agent llm --model claude-sonnet-5-5 --seeds 0 1 2
    python run_agent.py --agent llm --model claude-haiku-5-5  --seeds 0 1 2
    python run_agent.py --summarize                           # writes results/agent_summary.csv

Each case is logged to results/agent_runs/<agent>_<model>_seed<k>.jsonl so runs can resume.
"""
import argparse, json, os, time
import numpy as np
import pandas as pd

from gtnbench.agent.env import build_cases, Tools, anthropic_tools
from gtnbench.agent.verifier import verify

HUMAN_REVIEW_COST = 30.0
OUTDIR = "results/agent_runs"

SYSTEM = """You are a pharmaceutical revenue-management analyst resolving validation exceptions.
Each case is a claim line that one or more validation rules flagged. Rules raise false alarms when
master data are loaded late (rosters, contract prices, formulary files) or identifiers are not mapped,
so a flag alone is not proof of an error.

Investigate with the tools, then call submit_disposition exactly once.
Chargeback dispositions: APPROVE, DENY_PRICE, DENY_INELIGIBLE, DENY_TERM, DENY_DUPLICATE, DENY_WAC, DENY_QUANTITY.
Medicaid dispositions: APPROVE, DENY_340B_DUPLICATE.
Policy:
- Signed contract amendments and the GPO-supplied membership file are authoritative over loaded tables.
- A duplicate is a resubmission of an earlier invoice: same customer, product, contract and quantity within 45 days AND
  the same invoice number (possibly with a suffix appended or its digits reversed). Repeat orders with new invoice numbers are valid.
- Quantity inflation means a quantity far above the customer's own history.
- For Medicaid, units reported as 340B in the covered entity's claims data are duplicate discounts.
- Cite the evidence_id of every tool result your disposition relies on, including the claim record.
Days are integers 0-364 within the year."""


def scripted_policy(case, tools):
    """Deterministic evidence workflow (baseline): fixed tool sequence and decision order."""
    tools.reset()
    if case["channel"] == "chargeback":
        c = tools.get_chargeback_claim(case["line_id"]); cd = c["data"]
        k = tools.get_contract(cd["contract"]); a = tools.get_signed_amendments(cd["contract"])
        w = tools.get_wac(cd["ndc"], cd["invoice_day"]); ro = tools.get_roster_entry(cd["customer"])
        gf = tools.get_gpo_membership_file(cd["customer"]); pr = tools.find_prior_similar_claims(case["line_id"], 60)
        h = tools.get_customer_quantity_history(cd["customer"], before_day=cd["invoice_day"])
        base = [c["evidence_id"]]
        for disp, ev in [("DENY_TERM", [k]), ("DENY_WAC", [w]), ("DENY_PRICE", [a]),
                         ("DENY_INELIGIBLE", [k, ro, gf]), ("DENY_DUPLICATE", [pr]), ("DENY_QUANTITY", [h])]:
            cited = base + [e["evidence_id"] for e in ev]
            if verify(case, disp, cited, tools.log)[0]:
                return disp, cited, "scripted", {}
        return "APPROVE", base + [k["evidence_id"], w["evidence_id"], a["evidence_id"]], "scripted", {}
    m = tools.get_medicaid_line(case["line_id"]); md = m["data"]
    e = tools.get_340b_claims_data(md["pharmacy_npi"], md["ndc"], md["quarter"])
    cited = [m["evidence_id"], e["evidence_id"]]
    if verify(case, "DENY_340B_DUPLICATE", cited, tools.log)[0]:
        return "DENY_340B_DUPLICATE", cited, "scripted", {}
    return "APPROVE", cited, "scripted", {}


def llm_policy(case, tools, client, model, max_turns=14):
    tools.reset()
    msg = (f"Case {case['case_id']} ({case['channel']}), line_id {case['line_id']}. "
           f"Rule flags raised: {', '.join(case['rule_flags']) or 'none'}. Resolve it.")
    messages = [{"role": "user", "content": msg}]
    usage = dict(input_tokens=0, output_tokens=0, tool_calls=0, turns=0)
    for _ in range(max_turns):
        resp = client.messages.create(model=model, max_tokens=1500, system=SYSTEM,
                                      tools=anthropic_tools(), messages=messages)
        usage["input_tokens"] += resp.usage.input_tokens; usage["output_tokens"] += resp.usage.output_tokens
        usage["turns"] += 1
        messages.append({"role": "assistant", "content": resp.content})
        results = []
        for block in resp.content:
            if block.type != "tool_use":
                continue
            if block.name == "submit_disposition":
                x = block.input
                return x.get("disposition"), list(x.get("cited_evidence_ids", [])), x.get("rationale", ""), usage
            usage["tool_calls"] += 1
            out = tools.call(block.name, dict(block.input))
            results.append({"type": "tool_result", "tool_use_id": block.id, "content": json.dumps(out, default=str)})
        if not results:
            messages.append({"role": "user", "content": "Call submit_disposition now."})
        else:
            messages.append({"role": "user", "content": results})
    return None, [], "no disposition within turn limit", usage


def run(agent, model, seed, n_cb, n_md):
    os.makedirs(OUTDIR, exist_ok=True)
    path = f"{OUTDIR}/{agent}_{model or 'none'}_seed{seed}.jsonl"
    done = set()
    if os.path.exists(path):
        done = {json.loads(l)["case_id"] for l in open(path)}
    d, cb, md, cases = build_cases(seed, n_cb, n_md)
    tools = Tools(d, cb, md)
    client = None
    if agent == "llm":
        import anthropic
        client = anthropic.Anthropic()
    with open(path, "a") as f:
        for i, case in enumerate(cases):
            if case["case_id"] in done:
                continue
            t0 = time.time()
            for attempt in range(4):
                try:
                    disp, cited, why, usage = (scripted_policy(case, tools) if agent == "scripted"
                                               else llm_policy(case, tools, client, model))
                    break
                except Exception as e:  # rate limits / transient API errors
                    if attempt == 3:
                        disp, cited, why, usage = None, [], f"error: {e}", {}
                    time.sleep(5 * (attempt + 1))
            ok, vwhy = verify(case, disp, cited, tools.log) if disp else (False, "no disposition")
            rec = dict(case, seed=seed, agent=agent, model=model, disposition=disp, cited=cited, rationale=why,
                       verified=ok, verifier_reason=vwhy, latency_s=round(time.time() - t0, 2),
                       n_evidence=len(tools.log), **usage)
            f.write(json.dumps(rec, default=str) + "\n"); f.flush()
            if (i + 1) % 25 == 0:
                print(f"{agent}/{model} seed {seed}: {i + 1}/{len(cases)}", flush=True)
    return path


def summarize():
    rows = []
    for fn in sorted(os.listdir(OUTDIR)):
        x = pd.read_json(f"{OUTDIR}/{fn}", lines=True)
        for guard in [False, True]:
            for ch in ["chargeback", "medicaid", "all"]:
                y = x if ch == "all" else x[x.channel == ch]
                if not len(y):
                    continue
                correct = y.disposition == y.truth
                accepted = y.verified if guard else pd.Series(True, index=y.index)
                is_deny = y.disposition.fillna("").str.startswith("DENY")
                valid = y.truth == "APPROVE"
                acc_rows = y[accepted]
                false_denial = (accepted & is_deny & valid).sum() / max(valid.sum(), 1)
                missed = (accepted & (y.disposition == "APPROVE") & ~valid).sum() / max((~valid).sum(), 1)
                # leakage recovered on accepted correct denials; routed cases assumed resolved by a human
                rec_auto = y.leakage[accepted & is_deny & ~valid].sum()
                rec_human = y.leakage[~accepted & ~valid].sum()
                unsupported = (~y.verified & y.disposition.notna()).mean()
                rows.append(dict(file=fn, agent=x.agent.iloc[0], model=x.model.iloc[0], seed=int(x.seed.iloc[0]),
                                 guardrail=guard, channel=ch, n=len(y),
                                 accuracy_all=correct.mean(),
                                 coverage=accepted.mean(),
                                 accuracy_on_accepted=(acc_rows.disposition == acc_rows.truth).mean() if len(acc_rows) else np.nan,
                                 false_denial_rate=false_denial, missed_error_rate=missed,
                                 unverifiable_rate=unsupported,
                                 leak_recovered_pct=100 * (rec_auto + rec_human) / max(y.leakage[~valid].sum(), 1e-9),
                                 human_cost=HUMAN_REVIEW_COST * (~accepted).sum(),
                                 mean_tool_calls=y.get("tool_calls", pd.Series(dtype=float)).mean(),
                                 mean_input_tokens=y.get("input_tokens", pd.Series(dtype=float)).mean(),
                                 mean_output_tokens=y.get("output_tokens", pd.Series(dtype=float)).mean(),
                                 mean_latency_s=y.latency_s.mean()))
    s = pd.DataFrame(rows)
    s.to_csv("results/agent_summary.csv", index=False)
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", choices=["scripted", "llm"], default="scripted")
    ap.add_argument("--model", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--n_cb", type=int, default=300)
    ap.add_argument("--n_md", type=int, default=100)
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    if a.summarize:
        pd.set_option("display.width", 220)
        print(summarize().round(3).to_string())
    else:
        for s in a.seeds:
            print(run(a.agent, a.model, s, a.n_cb, a.n_md))
