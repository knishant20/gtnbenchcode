"""Deterministic evidence verifier (guardrail) for agent dispositions.

A disposition is accepted only if (1) every cited evidence id was returned by a tool in this
case, (2) the claim record itself is cited, and (3) the cited evidence alone establishes the
disposition under fixed contractual logic. Otherwise the case is routed to a human analyst.
"""
from __future__ import annotations

DUP_WINDOW = 45


def _by_tool(log, cited):
    out = {}
    for e in cited:
        rec = log[e]
        out.setdefault(rec["tool"], []).append(rec["data"])
    return out


def verify(case, disposition, cited, log):
    bad = [e for e in cited if e not in log]
    if bad:
        return False, f"cited evidence not returned by any tool: {bad}"
    ev = _by_tool(log, cited)
    if case["channel"] == "chargeback":
        if "get_chargeback_claim" not in ev:
            return False, "claim record not cited"
        c = ev["get_chargeback_claim"][0]
        day, price, wac, qty = c["invoice_day"], c["contract_price_claimed"], c["wac_claimed"], c["quantity"]
        k = ev.get("get_contract", [None])[0]
        term_bad = k is not None and not (k["start_day"] <= day <= k["end_day"])
        w = ev.get("get_wac", [None])[0]
        wac_bad = w is not None and w["day"] == day and abs(w["wac"] - wac) > 0.01
        am = ev.get("get_signed_amendments", [None])[0]
        if am is not None and not am.get("documents_on_file", True):
            am = None
        if am is not None:
            valid_prices = [am["original_price"]] + [a["price"] for a in am["amendments"] if a["effective_day"] <= day]
            current = [a["price"] for a in am["amendments"] if a["effective_day"] <= day]
            expected = current[-1] if current else am["original_price"]
            price_bad = abs(price - expected) > 0.01
        else:
            price_bad = None
        if disposition == "DENY_TERM":
            return (True, "invoice outside contract term") if term_bad else (False, "contract term not shown violated")
        if disposition == "DENY_WAC":
            return (True, "claimed WAC differs from WAC in effect") if wac_bad else (False, "WAC violation not shown")
        if disposition == "DENY_PRICE":
            if am is None:
                return False, "signed amendments must be cited to deny on price"
            return (True, "claimed price differs from signed contract price") if price_bad else (False, "claimed price matches signed contract")
        if disposition == "DENY_INELIGIBLE":
            if k is None or "get_roster_entry" not in ev or "get_gpo_membership_file" not in ev:
                return False, "contract, roster and GPO file must all be cited"
            ro, gf = ev["get_roster_entry"][0], ev["get_gpo_membership_file"][0]
            if ro["gpo"] != k["gpo"]:
                return True, "customer belongs to a different GPO"
            if day > ro["membership_end_day"]:
                return True, "membership ended before invoice"
            in_file = gf["listed"] and gf["start_day"] is not None and gf["start_day"] <= day
            if day < ro["roster_start_day"] and not in_file:
                return True, "not on roster or GPO file at invoice date"
            return False, "eligibility shown by roster or GPO file"
        if disposition == "DENY_DUPLICATE":
            prior = ev.get("find_prior_similar_claims", [{"claims": []}])[0]["claims"]
            inv = c["invoice_number"]
            same_inv = lambda p: inv.startswith(p["invoice_number"]) or inv == p["invoice_number"][::-1]
            hit = [p for p in prior if p["quantity"] == qty and day - p["invoice_day"] <= DUP_WINDOW and same_inv(p)]
            return (True, f"matching prior line {hit[0]['line_id']}") if hit else (False, "no matching prior line cited")
        if disposition == "DENY_QUANTITY":
            h = ev.get("get_customer_quantity_history", [None])[0]
            if h is None or not h["n_prior_lines"] or h["n_prior_lines"] < 3:
                return False, "insufficient quantity history cited"
            ok = qty >= 3 * max(1.0, h["median_qty"]) and qty > 1.5 * h["p90_qty"]
            return (True, "quantity far above customer history") if ok else (False, "quantity within history")
        if disposition == "APPROVE":
            if k is None or w is None or am is None:
                return False, "approval requires contract, WAC and signed-amendment evidence"
            if term_bad or wac_bad or price_bad:
                return False, "cited evidence shows a violation"
            return True, "no violation in cited evidence"
        return False, f"disposition {disposition} not valid for chargebacks"
    # medicaid
    if "get_medicaid_line" not in ev:
        return False, "claim record not cited"
    m = ev["get_medicaid_line"][0]
    esp = ev.get("get_340b_claims_data", [None])[0]
    pur = ev.get("get_pharmacy_purchases", [None])[0]
    esp_hit = esp is not None and esp["participating"] and esp["medicaid_units_reported_as_340b"] > 0.05 * (m["units"] + 1)
    if disposition == "DENY_340B_DUPLICATE":
        return (True, "340B claims data report Medicaid units as 340B") if esp_hit else (False, "340B claims-data evidence required")
    if disposition == "APPROVE":
        if esp is None:
            return False, "approval requires 340B claims data to be checked"
        if not esp["participating"]:
            return False, "no claims data available; route to analyst"
        return (False, "claims data show duplicate discount") if esp_hit else (True, "claims data show no 340B Medicaid units")
    return False, f"disposition {disposition} not valid for Medicaid"
