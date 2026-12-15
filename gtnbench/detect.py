"""Validation rules, feature engineering, and detectors for GTN-Bench.

Feature groups
  T  transactional features (what a revenue-management system sees on the claim + loaded master data)
  R  deterministic rule verdicts (the standard validations of a rules engine)
  E  evidence-reconciliation features from secondary sources
     (signed contract amendments, GPO-supplied membership file)
"""
from __future__ import annotations

import difflib
import numpy as np
import pandas as pd

DUP_WINDOW = 45


def _inv_sim(a, b):
    if not isinstance(b, str):
        return 0.0
    return max(difflib.SequenceMatcher(None, a, b).ratio(), difflib.SequenceMatcher(None, a, b[::-1]).ratio())


# ---------------------------------------------------------------- chargebacks
def cb_features(d):
    cb = d["chargebacks"].copy()
    k = d["contracts"].iloc[cb.kidx.values].reset_index(drop=True)
    cu = d["customers"].set_index("cust").loc[cb.cust.values].reset_index()
    pr = d["products"].iloc[cb.pidx.values].reset_index(drop=True)

    loaded_price = np.where(cb.day.values >= (k.amend_day + k.amend_load_lag).values, k.amend_price, k.price)
    wac_table = np.where(cb.day.values >= pr.wac_change_day.values, pr.wac1, pr.wac0)
    gpo_match = (cu.gpo.values == k.gpo.values)

    f = pd.DataFrame(index=cb.index)
    # --- T: transactional
    f["log_qty"] = np.log1p(cb.qty)
    f["log_claimed"] = np.log1p(cb.claimed.clip(lower=0))
    f["price_ratio"] = cb.price_claimed / loaded_price
    f["wac_ratio"] = cb.wac_claimed / wac_table
    f["days_to_k_end"] = k.end.values - cb.day.values
    f["days_from_k_start"] = cb.day.values - k.start.values
    f["days_from_roster_start"] = cb.day.values - cu.roster_start.values
    f["days_to_member_end"] = cu.member_end.values - cb.day.values
    f["gpo_match"] = gpo_match.astype(int)
    f["is_ce"] = cu.is_ce.astype(int).values
    for c in ["hospital", "clinic", "retail", "ltc"]:
        f[f"cot_{c}"] = (cu.cot.values == c).astype(int)
    # customer qty history (strictly prior lines only -> no look-ahead)
    tmp = cb[["cust", "qty", "day"]].copy()
    tmp["ord"] = np.arange(len(tmp))
    tmp = tmp.sort_values(["cust", "day", "ord"])
    tmp["hist_med"] = tmp.groupby("cust").qty.transform(lambda s: s.shift().expanding().median())
    tmp["hist_n"] = tmp.groupby("cust").cumcount()
    tmp = tmp.sort_values("ord")
    f["qty_vs_hist"] = cb.qty.values / (tmp.hist_med.values + 1)
    f["hist_n"] = tmp.hist_n.values
    # previous same (cust, ndc, qty, contract) line
    key = cb.cust + "|" + cb.ndc + "|" + cb.qty.astype(str) + "|" + cb.contract
    t2 = pd.DataFrame({"key": key, "day": cb.day, "inv": cb.invoice, "ord": np.arange(len(cb))}).sort_values(["key", "day", "ord"])
    t2["prev_day"] = t2.groupby("key").day.shift()
    t2["prev_inv"] = t2.groupby("key").inv.shift()
    t2["sim"] = [_inv_sim(a, b) for a, b in zip(t2.inv, t2.prev_inv)]
    t2 = t2.sort_values("ord")
    gap = (cb.day.values - t2.prev_day.values)
    f["days_since_same"] = np.where(np.isnan(gap), 999, gap)
    f["inv_sim_prev"] = t2.sim.values
    # --- R: rule verdicts
    r = pd.DataFrame(index=cb.index)
    r["R_price"] = (np.abs(cb.price_claimed.values - loaded_price) > 0.01).astype(int)
    r["R_elig"] = ((~gpo_match) | (cb.day.values < cu.roster_start.values) | (cb.day.values > cu.member_end.values)).astype(int)
    r["R_term"] = ((cb.day.values < k.start.values) | (cb.day.values > k.end.values)).astype(int)
    r["R_wac"] = (np.abs(cb.wac_claimed.values - wac_table) > 0.01).astype(int)
    r["R_dup"] = (f.days_since_same <= DUP_WINDOW).astype(int)
    q99 = np.quantile(cb.qty, 0.99)
    r["R_qty"] = (cb.qty > q99).astype(int)
    # --- E: evidence reconciliation
    e = pd.DataFrame(index=cb.index)
    doc = k.amend_doc.values.astype(bool)
    e["E_amend_doc"] = doc.astype(int)
    e["E_amend_match"] = (doc & (cb.day.values >= k.amend_day.values) & (np.abs(cb.price_claimed.values - k.amend_price.values) <= 0.01)).astype(int)
    gfs = cu.gpo_file_start.values
    e["E_in_gpo_file"] = (gpo_match & ~np.isnan(gfs) & (np.nan_to_num(gfs, nan=1e9) <= cb.day.values)).astype(int)
    return cb, f, r, e


def cb_hard(r, e):
    """High-certainty violations used as a deterministic guardrail floor."""
    return pd.DataFrame({"G_price": r.R_price & (1 - e.E_amend_match), "G_elig": r.R_elig & (1 - e.E_in_gpo_file),
                         "G_term": r.R_term, "G_wac": r.R_wac}).astype(int)


def cb_rules_evidence(r, e):
    """Deterministic rules with evidence overrides (R+E baseline)."""
    rp = r.R_price & (1 - e.E_amend_match)
    re = r.R_elig & (1 - e.E_in_gpo_file)
    return ((rp + re + r.R_term + r.R_wac + r.R_dup + r.R_qty) > 0).astype(int)


# ---------------------------------------------------------------- medicaid
def md_features(d):
    md = d["medicaid"].copy()
    f = pd.DataFrame(index=md.index)
    mapped = ~md.obs_non340_purch.isna()
    non = md.obs_non340_purch.fillna(0)
    f["mapped"] = mapped.astype(int)
    f["log_units"] = np.log1p(md.units)
    f["units_vs_non340"] = np.where(mapped, md.units / (non + 1), np.nan)
    f["units_vs_total"] = np.where(mapped, md.units / (non + md.obs_340_purch.fillna(0) + 1), np.nan)
    f["share_340"] = np.where(mapped, md.obs_340_purch.fillna(0) / (non + md.obs_340_purch.fillna(0) + 1), np.nan)
    f["log_claimed"] = np.log1p(md.claimed)
    # pharmacy-level history of the ratio in strictly earlier quarters
    tmp = pd.DataFrame({"npi": md.npi, "q": md.quarter, "x": f.units_vs_non340})
    qm = tmp.groupby(["npi", "q"]).x.mean().rename("qm").reset_index().sort_values(["npi", "q"])
    qm["hist"] = qm.groupby("npi").qm.transform(lambda s: s.shift().expanding().mean())
    f["ph_hist_ratio"] = tmp.merge(qm[["npi", "q", "hist"]], on=["npi", "q"], how="left")["hist"].values
    r = pd.DataFrame(index=md.index)
    r["R_opais"] = md.on_opais.astype(int)
    r["R_units"] = (mapped & (md.units > 0.5 * non)).astype(int)
    e = pd.DataFrame(index=md.index)
    e["E_esp_avail"] = (~md.esp_md340_units.isna()).astype(int)
    e["E_esp_share"] = md.esp_md340_units / (md.units + 1)
    return md, f, r, e


def md_rules_evidence(r, e):
    esp_hit = (e.E_esp_share.fillna(0) > 0.05)
    no_esp = e.E_esp_avail == 0
    return (esp_hit | (no_esp & (r.R_opais.astype(bool) | r.R_units.astype(bool)))).astype(int)


def md_hard(r, e):
    return pd.DataFrame({"G_esp": (e.E_esp_share.fillna(0) > 0.05)}).astype(int)


# ---------------------------------------------------------------- commercial
def cr_features(d):
    cr = d["commercial"].copy()
    f = pd.DataFrame(index=cr.index)
    f["util_vs_ref"] = cr.util / (cr.ref_util.clip(lower=1))
    f["log_util"] = np.log1p(cr.util)
    f["tier_pref"] = (cr.tier_claimed == "preferred").astype(int)
    f["file_pref"] = (cr.tier_file == "preferred").astype(int)
    f["log_claimed"] = np.log1p(cr.claimed)
    # plan x ndc tier history: tier claimed in previous quarter
    tmp = cr[["plan", "ndc", "quarter", "tier_claimed"]].copy()
    tmp["pref"] = (tmp.tier_claimed == "preferred").astype(int)
    tmp["ord"] = np.arange(len(tmp))
    tmp = tmp.sort_values(["plan", "ndc", "quarter"])
    tmp["prev_pref"] = tmp.groupby(["plan", "ndc"]).pref.shift()
    f["prev_pref"] = tmp.sort_values("ord").prev_pref.values
    r = pd.DataFrame(index=cr.index)
    r["R_tier"] = (cr.tier_claimed != cr.tier_file).astype(int)
    r["R_util"] = (f.util_vs_ref > 1.15).astype(int)
    e = pd.DataFrame(index=cr.index)
    e["E_change_notice"] = cr.change_notice.astype(int)
    e["E_tier_changed"] = ((f.prev_pref.notna()) & (f.prev_pref != f.tier_pref)).astype(int)
    return cr, f, r, e


def cr_hard(r, e):
    return pd.DataFrame({"G_tier": r.R_tier & (1 - e.E_change_notice)}).astype(int)


def cr_rules_evidence(r, e):
    return ((r.R_tier & (1 - e.E_change_notice)) | r.R_util).astype(int)


CHANNELS = {
    "chargebacks": (cb_features, cb_rules_evidence, cb_hard),
    "medicaid": (md_features, md_rules_evidence, md_hard),
    "commercial": (cr_features, cr_rules_evidence, cr_hard),
}
