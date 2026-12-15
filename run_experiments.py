"""Run all GTN-Bench experiments for Paper A. Writes results/*.csv and results/*.json."""
import json, sys, time
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.metrics import average_precision_score

from gtnbench.generate import Config, generate
from gtnbench.detect import CHANNELS

GUARD_MIN_PREC = 0.9
guard_log = []
REVIEW_COST = 30.0  # $ analyst cost per flagged claim line
OUT = "results"


def split(ch, df):
    if ch == "chargebacks":
        tr, va = df.day < 192, (df.day >= 192) & (df.day < 240)
        te = df.day >= 240
    else:
        tr, va, te = df.quarter <= 1, df.quarter == 2, df.quarter == 3
    return tr.values, va.values, te.values


def metrics(y, flag, leak, score=None):
    tp = int((flag & (y == 1)).sum()); fp = int((flag & (y == 0)).sum()); fn = int((~flag & (y == 1)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    rec = leak[flag & (y == 1)].sum()
    out = dict(precision=p, recall=r, f1=f1, flags=int(flag.sum()),
               leak_recovered_pct=100 * rec / max(leak.sum(), 1e-9),
               net_benefit=rec - REVIEW_COST * flag.sum())
    out["pr_auc"] = average_precision_score(y, score) if score is not None else np.nan
    return out


def best_threshold(y, s, leak, objective="nb"):
    qs = np.unique(np.quantile(s, np.linspace(0.3, 0.999, 400)))
    if objective == "nb":
        vals = [leak[(s >= t) & (y == 1)].sum() - REVIEW_COST * (s >= t).sum() for t in qs]
    else:
        vals = []
        for t in qs:
            fl = s >= t; tp = (fl & (y == 1)).sum()
            vals.append(2 * tp / (fl.sum() + (y == 1).sum()))
    return qs[int(np.argmax(vals))]


def gbm(seed):
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
                                          l2_regularization=1.0, random_state=seed)


def fit(X, y, tr, seed, label_frac=1.0, rng=None):
    idx = np.where(tr)[0]
    if label_frac < 1.0:
        k = max(20, int(len(idx) * label_frac))
        idx = rng.choice(idx, k, replace=False)
        if y[idx].sum() < 3:  # guarantee a few positives
            idx = np.concatenate([idx, rng.choice(np.where(tr & (y == 1))[0], 3, replace=False)])
    return gbm(seed).fit(X.iloc[idx], y[idx])


def scored_rows(base, name, s_va, s_te, y, leak, va, te, hard=None):
    out = []
    for op in ["nb", "f1"]:
        t = best_threshold(y[va], s_va, leak[va], op)
        fl = s_te >= t
        if hard is not None:
            fl = fl | hard[te]
        out.append(dict(base, method=name, op=op, **metrics(y[te], fl, leak[te], s_te)))
    return out, fl


def run_seed(seed, cfg_over=None, label_fracs=(1.0,), full=True):
    cfg = Config(seed=seed, **(cfg_over or {}))
    d = generate(cfg)
    rng = np.random.default_rng(1000 + seed)
    rows, types = [], []
    for ch, (feat_fn, re_fn, hard_fn) in CHANNELS.items():
        df, T, R, E = feat_fn(d)
        y = df.label.values; leak = df.leakage.values
        tr, va, te = split(ch, df)
        yt, lt = y[te], leak[te]
        # precision-gated guardrails: each high-certainty rule is enabled only if its precision on the
        # labelled development data (train+validation, never test) is >= GUARD_MIN_PREC
        G = hard_fn(R, E); dev = tr | va
        hard = np.zeros(len(df), bool)
        for g in G.columns:
            gv = G[g].values.astype(bool)
            n_dev = int(gv[dev].sum()); prec = float(y[dev][gv[dev]].mean()) if n_dev else np.nan
            on = n_dev >= 5 and prec >= GUARD_MIN_PREC
            guard_log.append(dict(seed=seed, channel=ch, guard=g, dev_flags=n_dev, dev_precision=prec, enabled=on,
                                  **{k: v for k, v in (cfg_over or {}).items()}))
            if on:
                hard |= gv
        base = dict(seed=seed, channel=ch, **{k: v for k, v in (cfg_over or {}).items()})
        rflag = (R.sum(axis=1) > 0).values
        reflag = re_fn(R, E).values.astype(bool)
        for op in ["nb", "f1"]:
            rows.append(dict(base, method="Rules", op=op, **metrics(yt, rflag[te], lt)))
            rows.append(dict(base, method="Rules+Evidence", op=op, **metrics(yt, reflag[te], lt)))
        XT, XTRE = T, pd.concat([T, R, E], axis=1)
        models = [("GBM-T", XT, None), ("Hybrid", XTRE, hard)]
        if full:
            Xi = T.fillna(-1)
            iso = IsolationForest(n_estimators=200, random_state=seed).fit(Xi[tr])
            rr, _ = scored_rows(base, "IsolationForest", -iso.score_samples(Xi[va]), -iso.score_samples(Xi[te]), y, leak, va, te)
            rows += rr
            models += [("Hybrid-noGuard", XTRE, None), ("Hybrid-noR", pd.concat([T, E], axis=1), hard),
                       ("Hybrid-noE", pd.concat([T, R], axis=1), hard)]
        for name, X, hd in models:
            m = fit(X, y, tr, seed)
            rr, fl = scored_rows(base, name, m.predict_proba(X[va])[:, 1], m.predict_proba(X[te])[:, 1], y, leak, va, te, hd)
            rows += rr
            if name == "Hybrid":
                et = df.etype.values[te]
                for e_ in np.unique(et[yt == 1]):
                    msk = et == e_
                    types.append(dict(seed=seed, channel=ch, etype=e_, n=int(msk.sum()),
                                      recall_rules=float(rflag[te][msk].mean()),
                                      recall_rules_ev=float(reflag[te][msk].mean()),
                                      recall_hybrid=float(fl[msk].mean())))
        for lf in [x for x in label_fracs if x < 1.0]:
            for name, X, hd in [("Hybrid", XTRE, hard), ("GBM-T", XT, None)]:
                m = fit(X, y, tr, seed, lf, rng)
                rr, _ = scored_rows(dict(base, label_frac=lf), f"{name}@{lf}", m.predict_proba(X[va])[:, 1],
                                    m.predict_proba(X[te])[:, 1], y, leak, va, te, hd)
                rows += rr
    return rows, types


if __name__ == "__main__":
    t0 = time.time()
    seeds = range(5)
    all_rows, all_types = [], []
    for s in seeds:
        r, ty = run_seed(s, label_fracs=(1.0, 0.01, 0.05, 0.2))
        all_rows += r; all_types += ty
        print("seed", s, "done %.0fs" % (time.time() - t0), flush=True)
    pd.DataFrame(all_rows).to_csv(f"{OUT}/main.csv", index=False)
    pd.DataFrame(all_types).to_csv(f"{OUT}/by_type.csv", index=False)
    # robustness to master-data noise
    rob = []
    for mult in [0.5, 1.0, 2.0, 3.0]:
        over = dict(roster_late_load=0.08 * mult, contract_amend_late=min(0.9, 0.3 * mult),
                    crosswalk_coverage=max(0.4, 1 - 0.15 * mult), opais_coverage=max(0.1, 1 - 0.3 * mult),
                    formulary_file_lag=min(0.9, 0.10 * mult))
        for s in range(3):
            r, _ = run_seed(s, over, full=False)
            for x in r:
                x["noise_mult"] = mult
            rob += r
        print("noise", mult, "done %.0fs" % (time.time() - t0), flush=True)
    pd.DataFrame(rob).to_csv(f"{OUT}/robustness.csv", index=False)
    pd.DataFrame(guard_log).to_csv(f"{OUT}/guard_log.csv", index=False)
    print("total %.0fs" % (time.time() - t0))
