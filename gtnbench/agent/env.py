"""Exception-resolution environment for Paper B.

Builds a set of rule-flagged exception cases from GTN-Bench and exposes deterministic
lookup tools. Every tool result carries an evidence id; the verifier later checks that an
agent's cited evidence was actually returned in that case and supports its disposition.
Tools never reveal labels or error types.
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd

from gtnbench.generate import Config, generate
from gtnbench.detect import cb_features, md_features

CB_CODES = ["APPROVE", "DENY_PRICE", "DENY_INELIGIBLE", "DENY_TERM", "DENY_DUPLICATE", "DENY_WAC", "DENY_QUANTITY"]
MD_CODES = ["APPROVE", "DENY_340B_DUPLICATE"]
TRUTH_CB = {"none": "APPROVE", "price_mismatch": "DENY_PRICE", "ineligible": "DENY_INELIGIBLE", "expired": "DENY_TERM",
            "duplicate": "DENY_DUPLICATE", "wac_early": "DENY_WAC", "qty_inflation": "DENY_QUANTITY"}


def build_cases(seed=0, n_cb=300, n_md=100, cfg_over=None):
    d = generate(Config(seed=seed, **(cfg_over or {})))
    cb, T, R, E = cb_features(d)
    md, Tm, Rm, Em = md_features(d)
    rng = np.random.default_rng(seed + 7)
    cases = []
    # chargeback exceptions = test-period lines flagged by any rule (the exception workbench)
    flagged = cb[(cb.day >= 240) & (R.sum(axis=1).values > 0)]
    # stratify: half valid (false alarms), half spread across error types
    pos = flagged[flagged.label == 1]; neg = flagged[flagged.label == 0]
    take = pd.concat([neg.sample(min(len(neg), n_cb // 2), random_state=seed),
                      pos.sample(min(len(pos), n_cb - n_cb // 2), random_state=seed)])
    RN = {"R_price": "PRICE_MISMATCH", "R_elig": "ELIGIBILITY", "R_term": "CONTRACT_TERM", "R_wac": "WAC_MISMATCH",
          "R_dup": "POSSIBLE_DUPLICATE", "R_qty": "HIGH_QUANTITY", "R_opais": "340B_REGISTRY_MATCH", "R_units": "UNITS_EXCEED_PURCHASES"}
    for i, r in take.iterrows():
        cases.append(dict(case_id=f"CB-{int(r.line_id)}", channel="chargeback", line_id=int(r.line_id),
                          rule_flags=[RN[c] for c in R.columns if R.at[i, c]],
                          truth=TRUTH_CB[r.etype], leakage=float(r.leakage), claimed=float(r.claimed)))
    mflag = md[(md.quarter == 3) & ((Rm.R_opais | Rm.R_units).values.astype(bool))]
    mp, mn = mflag[mflag.label == 1], mflag[mflag.label == 0]
    takem = pd.concat([mn.sample(min(len(mn), n_md // 2), random_state=seed), mp.sample(min(len(mp), n_md - n_md // 2), random_state=seed)])
    for i, r in takem.iterrows():
        cases.append(dict(case_id=f"MD-{int(r.line_id)}", channel="medicaid", line_id=int(r.line_id),
                          rule_flags=[RN[c] for c in Rm.columns if Rm.at[i, c]],
                          truth="DENY_340B_DUPLICATE" if r.label else "APPROVE",
                          leakage=float(r.leakage), claimed=float(r.claimed)))
    rng.shuffle(cases)
    return d, cb, md, cases


class Tools:
    """Deterministic lookup tools. Each call returns {'evidence_id': ..., 'data': ...}."""

    def __init__(self, d, cb, md):
        self.d, self.cb, self.md = d, cb, md
        self.cust = d["customers"].set_index("cust")
        self.k = d["contracts"].set_index("contract")
        self.p = d["products"].set_index("ndc")
        self.cb_by_id = cb.set_index("line_id")
        self.md_by_id = md.set_index("line_id")
        self.log = {}

    def reset(self):
        self.log = {}

    def _ev(self, name, args, data):
        eid = f"EV{len(self.log) + 1:03d}"
        self.log[eid] = dict(tool=name, args=args, data=data)
        return {"evidence_id": eid, "data": data}

    # ---- chargeback tools
    def get_chargeback_claim(self, line_id):
        r = self.cb_by_id.loc[int(line_id)]
        data = dict(line_id=int(line_id), customer=r.cust, contract=r.contract, ndc=r.ndc, invoice_day=int(r.day),
                    invoice_number=r.invoice, quantity=int(r.qty), wac_claimed=float(r.wac_claimed),
                    contract_price_claimed=float(r.price_claimed), amount_claimed=float(r.claimed))
        return self._ev("get_chargeback_claim", dict(line_id=line_id), data)

    def get_contract(self, contract):
        k = self.k.loc[contract]
        data = dict(contract=contract, gpo=int(k.gpo), ndc=k.ndc, start_day=int(k.start), end_day=int(k.end))
        return self._ev("get_contract", dict(contract=contract), data)

    def get_loaded_contract_price(self, contract, day):
        k = self.k.loc[contract]; day = int(day)
        price = float(k.amend_price if day >= k.amend_day + k.amend_load_lag else k.price)
        return self._ev("get_loaded_contract_price", dict(contract=contract, day=day),
                        dict(contract=contract, day=day, loaded_price=price, source="pricing table (as loaded)"))

    def get_signed_amendments(self, contract):
        k = self.k.loc[contract]
        if not bool(k.amend_doc):
            return self._ev("get_signed_amendments", dict(contract=contract),
                            dict(contract=contract, documents_on_file=False, source="signed contract documents"))
        am = [] if k.amend_day > 365 else [dict(effective_day=int(k.amend_day), price=float(k.amend_price))]
        return self._ev("get_signed_amendments", dict(contract=contract),
                        dict(contract=contract, documents_on_file=True, original_price=float(k.price), amendments=am,
                             source="signed contract documents"))

    def get_roster_entry(self, customer):
        c = self.cust.loc[customer]
        return self._ev("get_roster_entry", dict(customer=customer),
                        dict(customer=customer, gpo=int(c.gpo), roster_start_day=int(c.roster_start),
                             membership_end_day=int(c.member_end), class_of_trade=c.cot, source="loaded roster"))

    def get_gpo_membership_file(self, customer):
        c = self.cust.loc[customer]
        start = None if np.isnan(c.gpo_file_start) else int(c.gpo_file_start)
        return self._ev("get_gpo_membership_file", dict(customer=customer),
                        dict(customer=customer, gpo=int(c.gpo), listed=start is not None, start_day=start,
                             source="GPO-supplied membership file"))

    def get_wac(self, ndc, day):
        p = self.p.loc[ndc]; day = int(day)
        return self._ev("get_wac", dict(ndc=ndc, day=day),
                        dict(ndc=ndc, day=day, wac=float(p.wac1 if day >= p.wac_change_day else p.wac0),
                             price_history=[dict(from_day=0, wac=float(p.wac0))] +
                             ([dict(from_day=int(p.wac_change_day), wac=float(p.wac1))] if p.wac_change_day <= 365 else [])))

    def find_prior_similar_claims(self, line_id, window_days=60):
        r = self.cb_by_id.loc[int(line_id)]
        x = self.cb[(self.cb.cust == r.cust) & (self.cb.ndc == r.ndc) & (self.cb.day <= r.day) &
                    (self.cb.day >= r.day - int(window_days)) & (self.cb.line_id != int(line_id))]
        x = x[(x.day < r.day) | (x.line_id < int(line_id))]
        rows = [dict(line_id=int(a.line_id), invoice_day=int(a.day), invoice_number=a.invoice, quantity=int(a.qty),
                     contract=a.contract) for a in x.itertuples()][:20]
        return self._ev("find_prior_similar_claims", dict(line_id=line_id, window_days=window_days), dict(claims=rows))

    def get_customer_quantity_history(self, customer, ndc=None, before_day=365):
        x = self.cb[(self.cb.cust == customer) & (self.cb.day < int(before_day))]
        q = x.qty.values
        data = dict(customer=customer, n_prior_lines=int(len(q)),
                    median_qty=float(np.median(q)) if len(q) else None, p90_qty=float(np.quantile(q, 0.9)) if len(q) else None,
                    max_qty=int(q.max()) if len(q) else None)
        return self._ev("get_customer_quantity_history", dict(customer=customer, before_day=before_day), data)

    # ---- medicaid tools
    def get_medicaid_line(self, line_id):
        r = self.md_by_id.loc[int(line_id)]
        return self._ev("get_medicaid_line", dict(line_id=line_id),
                        dict(line_id=int(line_id), quarter=int(r.quarter), pharmacy_npi=r.npi, state=int(r.state),
                             ndc=r.ndc, units=float(r.units), rebate_claimed=float(r.claimed)))

    def get_340b_registry_status(self, pharmacy_npi):
        r = self.md[self.md.npi == pharmacy_npi].iloc[0]
        return self._ev("get_340b_registry_status", dict(pharmacy_npi=pharmacy_npi),
                        dict(pharmacy_npi=pharmacy_npi, listed_as_contract_pharmacy=bool(r.on_opais), source="registry copy"))

    def get_pharmacy_purchases(self, pharmacy_npi, ndc, quarter):
        r = self.md[(self.md.npi == pharmacy_npi) & (self.md.ndc == ndc) & (self.md.quarter == int(quarter))].iloc[0]
        mapped = not np.isnan(r.obs_non340_purch)
        return self._ev("get_pharmacy_purchases", dict(pharmacy_npi=pharmacy_npi, ndc=ndc, quarter=quarter),
                        dict(identifier_mapped=mapped, non_340b_units=float(r.obs_non340_purch) if mapped else None,
                             units_340b=float(r.obs_340_purch) if mapped else None,
                             note="from chargeback/sales-tracing data; direct purchases are not visible"))

    def get_340b_claims_data(self, pharmacy_npi, ndc, quarter):
        r = self.md[(self.md.npi == pharmacy_npi) & (self.md.ndc == ndc) & (self.md.quarter == int(quarter))].iloc[0]
        part = not np.isnan(r.esp_md340_units)
        return self._ev("get_340b_claims_data", dict(pharmacy_npi=pharmacy_npi, ndc=ndc, quarter=quarter),
                        dict(participating=part, medicaid_units_reported_as_340b=float(r.esp_md340_units) if part else None,
                             source="covered-entity 340B claims-data submission"))

    def call(self, name, args):
        fn = getattr(self, name, None)
        if fn is None or name.startswith("_") or name in ("call", "reset"):
            return {"error": f"unknown tool {name}"}
        try:
            return fn(**args)
        except Exception as e:  # tool errors are returned to the agent, not raised
            return {"error": f"{type(e).__name__}: {e}"}


TOOL_SPECS = [
    ("get_chargeback_claim", "Return the chargeback claim line.", {"line_id": "integer"}),
    ("get_contract", "Return contract header: GPO, product, term start/end day.", {"contract": "string"}),
    ("get_loaded_contract_price", "Contract price as loaded in the pricing table on a day (may lag signed amendments).", {"contract": "string", "day": "integer"}),
    ("get_signed_amendments", "Signed contract documents: original price and any amendments with effective day.", {"contract": "string"}),
    ("get_roster_entry", "Customer entry in the loaded contract roster (may be loaded late).", {"customer": "string"}),
    ("get_gpo_membership_file", "Customer entry in the GPO-supplied membership source file.", {"customer": "string"}),
    ("get_wac", "WAC in effect for a product on a day, with price history.", {"ndc": "string", "day": "integer"}),
    ("find_prior_similar_claims", "Earlier chargeback lines for the same customer and product within a window.", {"line_id": "integer", "window_days": "integer"}),
    ("get_customer_quantity_history", "Summary of the customer's earlier chargeback quantities.", {"customer": "string", "before_day": "integer"}),
    ("get_medicaid_line", "Return the Medicaid utilization line.", {"line_id": "integer"}),
    ("get_340b_registry_status", "Whether the pharmacy is listed as a 340B contract pharmacy in the registry copy.", {"pharmacy_npi": "string"}),
    ("get_pharmacy_purchases", "Observed non-340B and 340B purchases for pharmacy, product, quarter.", {"pharmacy_npi": "string", "ndc": "string", "quarter": "integer"}),
    ("get_340b_claims_data", "Medicaid units reported as 340B by the covered entity's claims-data submission.", {"pharmacy_npi": "string", "ndc": "string", "quarter": "integer"}),
]


def anthropic_tools():
    out = []
    for name, desc, params in TOOL_SPECS:
        out.append(dict(name=name, description=desc,
                        input_schema=dict(type="object", properties={k: {"type": v} for k, v in params.items()},
                                          required=[k for k in params if k != "window_days" and k != "before_day"])))
    out.append(dict(name="submit_disposition",
                    description="Submit the final disposition for this case. Call exactly once.",
                    input_schema=dict(type="object", properties=dict(
                        disposition={"type": "string", "enum": sorted(set(CB_CODES + MD_CODES))},
                        cited_evidence_ids={"type": "array", "items": {"type": "string"}},
                        rationale={"type": "string"}),
                        required=["disposition", "cited_evidence_ids", "rationale"])))
    return out
