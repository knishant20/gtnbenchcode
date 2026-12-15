"""GTN-Bench experiments for Paper A (revision 2).

  python run_experiments.py main        # 10 seeds, all methods, cost sensitivity, label efficiency
  python run_experiments.py noise       # master-data noise multiplier mu (3 seeds)
  python run_experiments.py evidence    # secondary-evidence quality q, independent of mu (5 seeds)

Tuning budget (selected on validation PR-AUC, never on test):
  GBM: learning rate {0.03, 0.1} x max leaf nodes {15, 63}; 300 iterations; L2 = 1.0   (4 configs)
  RF : 200 trees, max_features='sqrt', min_samples_leaf {1, 5}                            (2 configs)
  LR : L2-regularized, C {0.1, 1, 10}, median imputation + standardization                (3 configs)
  Isolation forest: 200 trees (unsupervised; threshold on validation)
"""
import sys, time, json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score

from gtnbench.generate import Config, generate
from gtnbench.detect import CHANNELS

GUARD_MIN_PREC = 0.9
REVIEW_COST = 30.0
COSTS = [5.0, 10.0, 30.0, 100.0, 300.0]
OUT = "results"


def split(ch, df):
    if ch == "chargebacks":
        return (df.day < 192).values, ((df.day >= 192) & (df.day < 240)).values, (df.day >= 240).values
    return (df.quarter <= 1).values, (df.quarter == 2).values, (df.quarter == 3).values


def metrics(y, flag, leak, score=None, cost=REVIEW_COST):
    tp = int((flag & (y == 1)).sum()); fp = int((flag & (y == 0)).sum()); fn = int((~flag & (y == 1)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    rec = leak[flag & (y == 1)].sum()
    return dict(precision=p, recall=r, f1=2 * p * r / (p + r) if p + r else 0.0, flags=int(flag.sum()),
                leak_recovered_pct=100 * rec / max(leak.sum(), 1e-9), net_benefit=rec - cost * flag.sum(),
                pr_auc=average_precision_score(y, score) if score is not None else np.nan)


def best_threshold(y, s, leak, objective="f1", cost=REVIEW_COST):
    qs = np.unique(np.quantile(s, np.linspace(0.3, 0.999, 400)))
    if objective == "nb":
        vals = [leak[(s >= t) & (y == 1)].sum() - cost * (s >= t).sum() for t in qs]
    else:
        vals = [2 * ((s >= t) & (y == 1)).sum() / ((s >= t).sum() + (y == 1).sum()) for t in qs]
    return qs[int(np.argmax(vals))]


GBM_GRID = [dict(learning_rate=a, max_leaf_nodes=b) for a in (0.03, 0.1) for b in (15, 63)]
RF_GRID = [dict(min_samples_leaf=a) for a in (1, 5)]
LR_GRID = [dict(C=c) for c in (0.1, 1.0, 10.0)]


def make(family, cfg, seed):
    if family == "gbm":
        return HistGradientBoostingClassifier(max_iter=300, l2_regularization=1.0, random_state=seed, **cfg)
    if family == "rf":
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                             RandomForestClassifier(n_estimators=200, max_features="sqrt", n_jobs=1, random_state=seed, **cfg))
    if family == "lr":
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                             LogisticRegression(max_iter=3000, **cfg))
    raise ValueError(family)


GRIDS = {"gbm": GBM_GRID, "rf": RF_GRID, "lr": LR_GRID}


def fit_tuned(family, X, y, tr, va, seed, idx=None, tune=True):
    idx = np.where(tr)[0] if idx is None else idx
    grid = GRIDS[family] if tune else [dict(learning_rate=0.06, max_leaf_nodes=31)]
    best, best_ap = None, -1
    for cfg in grid:
        m = make(family, cfg, seed).fit(X.iloc[idx], y[idx])
        ap = average_precision_score(y[va], m.predict_proba(X[va])[:, 1])
        if ap > best_ap:
            best, best_ap = m, ap
    return best


def scored_rows(base, name, s_va, s_te, y, leak, va, te, hard=None):
    out = []
    def fl_for(t):
        f = s_te >= t
        return f | hard[te] if hard is not None else f
    t = best_threshold(y[va], s_va, leak[va], "f1")
    fl = fl_for(t)
    out.append(dict(base, method=name, op="f1", **metrics(y[te], fl, leak[te], s_te)))
    for c in COSTS:
        tc = best_threshold(y[va], s_va, leak[va], "nb", c)
        out.append(dict(base, method=name, op=f"nb{int(c)}", cost=c, **metrics(y[te], fl_for(tc), leak[te], s_te, c)))
    return out, fl


def rule_rows(base, name, flag, y, leak, te):
    out = [dict(base, method=name, op="f1", **metrics(y[te], flag[te], leak[te]))]
    for c in COSTS:
        out.append(dict(base, method=name, op=f"nb{int(c)}", cost=c, **metrics(y[te], flag[te], leak[te], None, c)))
    return out


def run_seed(seed, cfg_over=None, mode="main", guard_log=None, label_fracs=(0.01, 0.05, 0.2)):
    d = generate(Config(seed=seed, **(cfg_over or {})))
    rng = np.random.default_rng(1000 + seed)
    rows, types = [], []
    for ch, (feat_fn, re_fn, hard_fn) in CHANNELS.items():
        df, T, R, E = feat_fn(d)
        y = df.label.values; leak = df.leakage.values
        tr, va, te = split(ch, df)
        G = hard_fn(R, E); dev = tr | va
        hard = np.zeros(len(df), bool)
        for g in G.columns:
            gv = G[g].values.astype(bool)
            n_dev = int(gv[dev].sum()); prec = float(y[dev][gv[dev]].mean()) if n_dev else np.nan
            on = n_dev >= 5 and prec >= GUARD_MIN_PREC
            if guard_log is not None:
                guard_log.append(dict(seed=seed, channel=ch, guard=g, dev_flags=n_dev, dev_precision=prec, enabled=on,
                                      mode=mode, **(cfg_over or {})))
            if on:
                hard |= gv
        base = dict(seed=seed, channel=ch, mode=mode, **(cfg_over or {}))
        rflag = (R.sum(axis=1) > 0).values
        reflag = re_fn(R, E).values.astype(bool)
        rows += rule_rows(base, "Rules", rflag, y, leak, te)
        rows += rule_rows(base, "Rules+Evidence", reflag, y, leak, te)
        XT, XTRE = T, pd.concat([T, R, E], axis=1)
        specs = [("GBM-T", "gbm", XT, None), ("Hybrid", "gbm", XTRE, hard)]
        if mode == "main":
            Xi = T.fillna(-1)
            iso = IsolationForest(n_estimators=200, random_state=seed).fit(Xi[tr])
            rr, _ = scored_rows(base, "IsolationForest", -iso.score_samples(Xi[va]), -iso.score_samples(Xi[te]), y, leak, va, te)
            rows += rr
            specs += [("LR-T", "lr", XT, None), ("RF-T", "rf", XT, None),
                      ("LR-Hybrid", "lr", XTRE, hard), ("RF-Hybrid", "rf", XTRE, hard),
                      ("Hybrid-noGuard", "gbm", XTRE, None), ("Hybrid-noR", "gbm", pd.concat([T, E], axis=1), hard),
                      ("Hybrid-noE", "gbm", pd.concat([T, R], axis=1), hard)]
        for name, fam, X, hd in specs:
            X = X.loc[:, X[tr].notna().any().values]  # drop features with no observed value in training
            m = fit_tuned(fam, X, y, tr, va, seed)
            rr, fl = scored_rows(base, name, m.predict_proba(X[va])[:, 1], m.predict_proba(X[te])[:, 1], y, leak, va, te, hd)
            rows += rr
            if name == "Hybrid" and mode == "main":
                et = df.etype.values[te]; yt = y[te]
                for e_ in np.unique(et[yt == 1]):
                    msk = et == e_
                    types.append(dict(seed=seed, channel=ch, etype=e_, n=int(msk.sum()),
                                      recall_rules=float(rflag[te][msk].mean()), recall_rules_ev=float(reflag[te][msk].mean()),
                                      recall_hybrid=float(fl[msk].mean())))
        if mode == "main":
            for lf in label_fracs:
                idx = np.where(tr)[0]
                idx = rng.choice(idx, max(20, int(len(idx) * lf)), replace=False)
                if y[idx].sum() < 3:
                    idx = np.concatenate([idx, rng.choice(np.where(tr & (y == 1))[0], 3, replace=False)])
                for name, X, hd in [("Hybrid", XTRE, hard), ("GBM-T", XT, None)]:
                    m = fit_tuned("gbm", X, y, tr, va, seed, idx=idx, tune=False)
                    rr, _ = scored_rows(dict(base, label_frac=lf), f"{name}@{lf}", m.predict_proba(X[va])[:, 1],
                                        m.predict_proba(X[te])[:, 1], y, leak, va, te, hd)
                    rows += rr
    return rows, types


def noise_over(mu):
    return dict(roster_late_load=0.08 * mu, contract_amend_late=min(0.9, 0.3 * mu), crosswalk_coverage=max(0.4, 1 - 0.15 * mu),
                opais_coverage=max(0.1, 1 - 0.3 * mu), formulary_file_lag=min(0.9, 0.10 * mu))


def evidence_over(q):
    """Secondary-evidence quality q in [0, 1]; q = 1 is the default world, q = 0 removes all secondary evidence."""
    return dict(gpo_file_coverage=0.95 * q, amend_doc_coverage=q, esp_participation=0.6 * q,
                esp_noise=min(2.0, 0.2 / max(q, 0.1)), notice_coverage=0.8 * q)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "main"
    t0 = time.time(); rows, types, glog = [], [], []
    if what == "main":
        for s in range(10):
            r, ty = run_seed(s, mode="main", guard_log=glog); rows += r; types += ty
            print("seed", s, "%.0fs" % (time.time() - t0), flush=True)
        pd.DataFrame(types).to_csv(f"{OUT}/by_type.csv", index=False)
        pd.DataFrame(glog).to_csv(f"{OUT}/guard_log.csv", index=False)
        pd.DataFrame(rows).to_csv(f"{OUT}/main.csv", index=False)
    elif what == "noise":
        for mu in [0.5, 1.0, 2.0, 3.0]:
            for s in range(3):
                r, _ = run_seed(s, noise_over(mu), mode="noise", guard_log=glog)
                for x in r: x["noise_mult"] = mu
                rows += r
            print("mu", mu, "%.0fs" % (time.time() - t0), flush=True)
        pd.DataFrame(rows).to_csv(f"{OUT}/robustness.csv", index=False)
        pd.DataFrame(glog).to_csv(f"{OUT}/guard_log_noise.csv", index=False)
    elif what == "evidence":
        for q in [1.0, 0.75, 0.5, 0.25, 0.0]:
            for s in range(5):
                r, _ = run_seed(s, evidence_over(q), mode="evidence", guard_log=glog)
                for x in r: x["evidence_q"] = q
                rows += r
            print("q", q, "%.0fs" % (time.time() - t0), flush=True)
        pd.DataFrame(rows).to_csv(f"{OUT}/evidence.csv", index=False)
        pd.DataFrame(glog).to_csv(f"{OUT}/guard_log_evidence.csv", index=False)
    print("total %.0fs" % (time.time() - t0))
