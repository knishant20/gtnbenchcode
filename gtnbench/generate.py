"""GTN-Bench: synthetic generator for U.S. pharmaceutical gross-to-net (GTN) claim validation.

Generates three claim channels with ground-truth error labels:
  * chargebacks   - wholesaler chargeback lines (EDI 844-style)
  * medicaid      - state Medicaid rebate utilization lines (pharmacy x NDC x quarter)
  * commercial    - PBM/payer commercial rebate claims (plan x NDC x quarter)

Every value is synthetic. No real product, customer, payer, or contract data is used.
Master-data imperfections (late roster loads, ID crosswalk gaps, stale formulary files,
noisy reference utilization) are modelled explicitly, because these are what make
deterministic validation rules produce false positives in practice.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import numpy as np
import pandas as pd

MONTHS = 12
DAYS = 365


@dataclass
class Config:
    seed: int = 0
    n_products: int = 40
    n_customers: int = 3000
    n_gpos: int = 6
    n_states: int = 12
    n_plans: int = 600
    n_cb_lines: int = 60000
    cb_error_rate: float = 0.06
    md_error_scale: float = 1.0
    cr_error_rate: float = 0.08
    # master-data quality knobs (probabilities of imperfection)
    roster_late_load: float = 0.08      # legit membership loaded late in roster
    contract_amend_late: float = 0.30   # share of legit contract amendments loaded late
    crosswalk_coverage: float = 0.85    # pharmacy ship-to -> NPI mapping coverage
    opais_coverage: float = 0.70        # share of contract pharmacies on 340B registry copy
    direct_purchase_share: float = 0.20 # purchases invisible to chargeback data
    formulary_file_lag: float = 0.10    # formulary file updated late
    ref_util_noise: float = 0.15        # noise of third-party utilization reference
    # secondary-evidence quality knobs (independent of master-data noise)
    gpo_file_coverage: float = 0.95     # share of members listed in the GPO-supplied membership file
    amend_doc_coverage: float = 1.0     # share of contracts whose signed amendments are on file
    esp_participation: float = 0.6      # share of contract pharmacies submitting 340B claims data
    esp_noise: float = 0.2              # relative noise of 340B claims-data units (additive sd = 10x this)
    notice_coverage: float = 0.8        # share of real formulary switches with a PBM change notice

    def as_dict(self):
        return asdict(self)


def _products(rng, cfg):
    n = cfg.n_products
    base_wac = np.exp(rng.normal(np.log(300), 0.9, n)).round(2)
    # WAC change effective day (or none); 70% of products take one increase in-year
    has_inc = rng.random(n) < 0.7
    inc_day = np.where(has_inc, rng.choice([181, 274], n), DAYS + 1)
    inc_pct = np.where(has_inc, rng.uniform(0.04, 0.09, n), 0.0)
    return pd.DataFrame({
        "ndc": [f"P{i:03d}" for i in range(n)],
        "wac0": base_wac,
        "wac1": (base_wac * (1 + inc_pct)).round(2),
        "wac_change_day": inc_day,
    })


def _customers(rng, cfg):
    n = cfg.n_customers
    cot = rng.choice(["hospital", "clinic", "retail", "ltc"], n, p=[0.25, 0.30, 0.35, 0.10])
    is_ce = (rng.random(n) < 0.20) & np.isin(cot, ["hospital", "clinic"])  # 340B covered entity
    size = np.exp(rng.normal(0, 1.0, n))  # demand scale
    gpo = rng.integers(0, cfg.n_gpos, n)
    member_start = np.where(rng.random(n) < 0.85, 0, rng.integers(30, 250, n))
    member_end = np.where(rng.random(n) < 0.92, DAYS + 1, rng.integers(120, DAYS, n))
    member_end = np.maximum(member_end, member_start + 60)
    late = rng.random(n) < cfg.roster_late_load
    roster_start = np.where(late, member_start + rng.integers(20, 90, n), member_start)
    return pd.DataFrame({
        "cust": [f"C{i:05d}" for i in range(n)],
        "cot": cot, "is_ce": is_ce, "size": size, "gpo": gpo,
        "member_start": member_start, "member_end": member_end,
        "roster_start": roster_start, "roster_late": late,
        # GPO-supplied membership source file (secondary evidence), 95% complete
        "gpo_file_start": np.where(rng.random(n) < cfg.gpo_file_coverage, member_start, np.nan),
    })


def _contracts(rng, cfg, prods):
    rows = []
    for g in range(cfg.n_gpos):
        on = rng.random(cfg.n_products) < 0.6
        for i in np.where(on)[0]:
            start = int(rng.choice([0, 0, 0, 60, 120]))
            end = int(min(DAYS + 1, start + rng.integers(200, 500)))
            disc = rng.uniform(0.10, 0.40)
            price = round(prods.wac0[i] * (1 - disc), 2)
            # optional mid-term amendment (price cut) with possible late load
            amend_day = int(rng.integers(start + 60, start + 200)) if rng.random() < 0.3 else DAYS + 1
            amend_price = round(price * (1 - rng.uniform(0.03, 0.10)), 2)
            lag = int(rng.integers(15, 60)) if (amend_day <= DAYS and rng.random() < cfg.contract_amend_late) else 0
            doc = bool(rng.random() < cfg.amend_doc_coverage)
            rows.append(dict(contract=f"K{g}{i:03d}", gpo=g, ndc=prods.ndc[i], pidx=i, amend_doc=doc,
                             start=start, end=end, price=price,
                             amend_day=amend_day, amend_price=amend_price, amend_load_lag=lag))
    return pd.DataFrame(rows)


def _wac_at(prods, pidx, day):
    p = prods.iloc[pidx]
    return np.where(day >= p.wac_change_day.values, p.wac1.values, p.wac0.values)


def gen_chargebacks(rng, cfg, prods, custs, ktab):
    n = cfg.n_cb_lines
    # sample (customer, contract) pairs for legit lines
    c_idx = rng.choice(len(custs), n, p=custs["size"] / custs["size"].sum())
    cg = custs.gpo.values[c_idx]
    by_gpo = {g: ktab.index[ktab.gpo == g].values for g in range(cfg.n_gpos)}
    k_idx = np.array([rng.choice(by_gpo[g]) for g in cg])
    k = ktab.iloc[k_idx].reset_index(drop=True)
    cu = custs.iloc[c_idx].reset_index(drop=True)
    lo = np.maximum(k.start.values, cu.member_start.values)
    hi = np.minimum(k.end.values, cu.member_end.values)
    ok = hi > lo + 1
    # resample lines that have no valid window by using membership window only
    lo = np.where(ok, lo, cu.member_start.values)
    hi = np.where(ok, hi, cu.member_start.values + 30)
    day = (lo + rng.random(n) * (hi - lo)).astype(int).clip(0, DAYS - 1)
    pidx = k.pidx.values
    wac = _wac_at(prods, pidx, day)
    cprice = np.where(day >= k.amend_day.values, k.amend_price.values, k.price.values)
    base_q = np.maximum(1, rng.poisson(4 * cu["size"].values + 1))
    df = pd.DataFrame({
        "line_id": np.arange(n), "channel": "chargeback",
        "cust": cu.cust.values, "cidx": c_idx, "gpo": cg, "contract": k.contract.values,
        "kidx": k_idx, "ndc": k.ndc.values, "pidx": pidx, "day": day,
        "qty": base_q, "wac_claimed": wac, "price_claimed": cprice,
        "invoice": [f"{x:07d}" for x in rng.integers(0, 10**7, n)],
    })
    df["true_amount"] = (df.wac_claimed - df.price_claimed) * df.qty
    df["label"] = 0
    df["etype"] = "none"
    df["valid_window"] = ok

    # ---- inject errors ----
    m = int(n * cfg.cb_error_rate)
    pos = rng.choice(np.where(ok)[0], m, replace=False)
    types = rng.choice(["price_mismatch", "ineligible", "expired", "duplicate", "wac_early", "qty_inflation"],
                       m, p=[0.20, 0.15, 0.12, 0.23, 0.10, 0.20])
    dup_rows = []
    for li, t in zip(pos, types):
        if t == "price_mismatch":
            df.at[li, "price_claimed"] = round(df.at[li, "price_claimed"] * (1 - rng.uniform(0.03, 0.15)), 2)
        elif t == "ineligible":
            other = rng.choice(np.where(custs.gpo.values != df.at[li, "gpo"])[0])
            df.at[li, "cust"] = custs.cust.values[other]; df.at[li, "cidx"] = other
        elif t == "expired":
            kk = ktab.iloc[df.at[li, "kidx"]]
            if kk.end <= DAYS - 10:
                df.at[li, "day"] = int(rng.integers(kk.end + 1, min(DAYS, kk.end + 60)))
            elif kk.start >= 10:
                df.at[li, "day"] = int(rng.integers(max(0, kk.start - 45), kk.start))
            else:
                t = "price_mismatch"
                df.at[li, "price_claimed"] = round(df.at[li, "price_claimed"] * 0.9, 2)
        elif t == "duplicate":
            r = df.loc[li].copy()
            r["day"] = int(min(DAYS - 1, r["day"] + rng.integers(0, 40)))
            suffix = rng.choice(["A", "-1", "R", "", "0"])
            r["invoice"] = r["invoice"] + suffix if suffix else r["invoice"][::-1]
            r["label"], r["etype"] = 1, "duplicate"
            dup_rows.append(r)
            continue
        elif t == "wac_early":
            p = prods.iloc[df.at[li, "pidx"]]
            if p.wac_change_day <= DAYS and df.at[li, "day"] < p.wac_change_day:
                df.at[li, "wac_claimed"] = p.wac1
            else:
                t = "qty_inflation"
        if t == "qty_inflation":
            df.at[li, "qty"] = int(df.at[li, "qty"] * rng.integers(3, 10))
        df.at[li, "label"] = 1
        df.at[li, "etype"] = t
    if dup_rows:
        d = pd.DataFrame(dup_rows)
        d["line_id"] = np.arange(n, n + len(d))
        df = pd.concat([df, d], ignore_index=True)

    # legit look-alikes: repeat orders with identical qty (not errors)
    rep = rng.choice(len(df), int(0.03 * n), replace=False)
    r = df.loc[rep].copy()
    r = r[r.label == 0]
    r["day"] = (r["day"] + rng.integers(7, 35, len(r))).clip(0, DAYS - 1)
    r["invoice"] = [f"{x:07d}" for x in rng.integers(0, 10**7, len(r))]
    # a legitimate re-order is priced at its own invoice date
    kr = ktab.iloc[r.kidx.values]
    r["wac_claimed"] = _wac_at(prods, r.pidx.values, r.day.values)
    r["price_claimed"] = np.where(r.day.values >= kr.amend_day.values, kr.amend_price.values, kr.price.values)
    cur = custs.iloc[r.cidx.values]
    r = r[(r.day.values <= kr.end.values) & (r.day.values <= cur.member_end.values)]
    r["line_id"] = np.arange(len(df), len(df) + len(r))
    df = pd.concat([df, r], ignore_index=True)

    # recompute correct WAC / price for valid portion, claimed amount, leakage
    kk = ktab.iloc[df.kidx.values]
    df["wac_correct"] = _wac_at(prods, df.pidx.values, df.day.values)
    df["price_correct"] = np.where(df.day.values >= kk.amend_day.values, kk.amend_price.values, kk.price.values)
    df["claimed"] = ((df.wac_claimed - df.price_claimed) * df.qty).round(2)
    full_invalid = df.etype.isin(["ineligible", "expired", "duplicate"])
    correct = np.where(full_invalid, 0.0, (df.wac_correct - df.price_correct) * df.qty)
    # qty inflation: correct amount uses the un-inflated qty, approximated by customer typical qty
    infl = df.etype == "qty_inflation"
    typ = np.maximum(1, np.round(4 * custs["size"].values[df.cidx.values] + 1))
    correct = np.where(infl, (df.wac_correct - df.price_correct) * typ, correct)
    df["leakage"] = np.where(df.label == 1, np.maximum(0, df.claimed - correct), 0.0).round(2)
    # drop legit lines generated without a valid contract x membership window (generator artifact)
    df = df[~((df.label == 0) & (~df.valid_window.astype(bool)))]
    return df.sort_values(["day", "line_id"]).reset_index(drop=True)


def gen_medicaid(rng, cfg, prods, custs, cb):
    """Pharmacy x NDC x quarter Medicaid utilization; positives are 340B duplicate discounts."""
    n_ph = 800
    ph = pd.DataFrame({"npi": [f"N{i:05d}" for i in range(n_ph)],
                       "state": rng.integers(0, cfg.n_states, n_ph),
                       "is_cp": rng.random(n_ph) < 0.25})  # 340B contract pharmacy
    ph["on_opais"] = ph.is_cp & (rng.random(n_ph) < cfg.opais_coverage)
    ph["mixed_split_ok"] = rng.random(n_ph) < 0.6  # pharmacies with working split billing
    # covered entity behind the contract pharmacy submits 340B claims data to a
    # manufacturer-side claims-data program (secondary evidence); 60% participate
    ph["esp_participant"] = ph.is_cp & (rng.random(n_ph) < cfg.esp_participation)
    rows = []
    for q in range(4):
        for i in range(n_ph):
            ndcs = rng.choice(cfg.n_products, rng.integers(3, 9), replace=False)
            for p in ndcs:
                non340 = rng.gamma(2.0, 60)
                s340 = rng.gamma(2.0, 50) if ph.is_cp[i] else 0.0
                md_share = rng.uniform(0.1, 0.35)
                # true Medicaid units drawn from total stock
                U = (non340 + s340) * md_share
                # duplicate discount: pharmacy bills Medicaid for 340B units
                bad = ph.is_cp[i] and (not ph.mixed_split_ok[i]) and rng.random() < 0.5 * cfg.md_error_scale
                if bad:
                    dup_units = s340 * rng.uniform(0.2, 0.8) * md_share * 3
                    U_claim = U + dup_units
                else:
                    dup_units, U_claim = 0.0, U
                visible_non340 = non340 * (1 - cfg.direct_purchase_share * rng.uniform(0.5, 1.5))
                mapped = rng.random() < cfg.crosswalk_coverage
                rows.append(dict(quarter=q, npi=ph.npi[i], state=ph.state[i], pidx=p, ndc=f"P{p:03d}",
                                 units=round(U_claim, 1),
                                 obs_non340_purch=round(visible_non340, 1) if mapped else np.nan,
                                 obs_340_purch=round(s340, 1) if (mapped and ph.is_cp[i]) else (0.0 if mapped else np.nan),
                                 on_opais=ph.on_opais[i], is_cp=ph.is_cp[i],
                                 esp_md340_units=(round(max(0.0, dup_units * (1 + rng.normal(0, cfg.esp_noise)) + rng.normal(0, 10 * cfg.esp_noise)), 1)
                                                  if ph.esp_participant[i] else np.nan),
                                 dup_units=dup_units, label=int(bad)))
    md = pd.DataFrame(rows)
    ura = prods.wac0.values[md.pidx.values] * 0.231  # basic rebate share proxy
    md["claimed"] = (md.units * ura).round(2)
    md["leakage"] = (md.dup_units * ura).round(2)
    md["channel"] = "medicaid"
    md["etype"] = np.where(md.label == 1, "dup_discount_340b", "none")
    md["day"] = md.quarter * 91 + 45
    md["line_id"] = np.arange(len(md))
    return md, ph


def gen_commercial(rng, cfg, prods):
    """PBM rebate claims; positives are tier misapplication and utilization inflation.

    Formulary tier per plan x NDC follows a Markov chain (10% switch per quarter).
    The loaded formulary file lags real switches; PBM change notices (secondary
    evidence) are received for 80% of real switches.
    """
    rows = []
    grid = {"preferred": 0.30, "nonpreferred": 0.12}
    for pl in range(cfg.n_plans):
        ndcs = rng.choice(cfg.n_products, rng.integers(2, 7), replace=False)
        for p in ndcs:
            tier = "preferred" if rng.random() < 0.55 else "nonpreferred"
            base = rng.gamma(3.0, 400)
            for q in range(4):
                switched = False
                if q > 0 and rng.random() < 0.10:
                    tier = "nonpreferred" if tier == "preferred" else "preferred"
                    switched = True
                other = "nonpreferred" if tier == "preferred" else "preferred"
                lag = (switched and rng.random() < 0.5) or (rng.random() < cfg.formulary_file_lag * 0.2)
                file_tier = other if lag else tier
                notice = switched and rng.random() < cfg.notice_coverage
                util = base * rng.lognormal(0, 0.2)
                ref = util * (1 + rng.normal(0, cfg.ref_util_noise))
                claim_tier, claim_util, et = tier, util, "none"
                r = rng.random()
                if r < cfg.cr_error_rate * 0.5 and tier == "nonpreferred":
                    claim_tier, et = "preferred", "tier_misapplied"
                elif r < cfg.cr_error_rate:
                    claim_util, et = util * rng.uniform(1.2, 1.6), "util_inflation"
                price = prods.wac0.values[p]
                claimed = claim_util * price * grid[claim_tier]
                correct = util * price * grid[tier]
                rows.append(dict(quarter=q, plan=f"L{pl:03d}", pidx=p, ndc=f"P{p:03d}",
                                 tier_claimed=claim_tier, tier_file=file_tier, file_lagged=lag,
                                 change_notice=notice,
                                 util=round(claim_util, 1), ref_util=round(ref, 1),
                                 claimed=round(claimed, 2), leakage=round(max(0, claimed - correct), 2),
                                 label=int(et != "none"), etype=et))
    cr = pd.DataFrame(rows)
    cr["channel"] = "commercial"
    cr["day"] = cr.quarter * 91 + 45
    cr["line_id"] = np.arange(len(cr))
    return cr


def generate(cfg: Config):
    rng = np.random.default_rng(cfg.seed)
    prods = _products(rng, cfg)
    custs = _customers(rng, cfg)
    ktab = _contracts(rng, cfg, prods)
    cb = gen_chargebacks(rng, cfg, prods, custs, ktab)
    md, ph = gen_medicaid(rng, cfg, prods, custs, cb)
    cr = gen_commercial(rng, cfg, prods)
    return dict(products=prods, customers=custs, contracts=ktab, pharmacies=ph,
                chargebacks=cb, medicaid=md, commercial=cr)


if __name__ == "__main__":
    d = generate(Config())
    for k, v in d.items():
        print(k, v.shape)
    for ch in ["chargebacks", "medicaid", "commercial"]:
        x = d[ch]
        print(ch, "pos rate %.3f" % x.label.mean(), "leak $%.0f of claimed $%.0f" % (x.leakage.sum(), x.claimed.sum()))
        print(x.etype.value_counts().to_dict())
