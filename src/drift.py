"""The "Legit Check": run_drift_check(new_df, quality) -> dict (metrics + verdict).

Part A  data drift   - is the NEW population different from the baseline population?
Part B  model decay  - do the OLD weights still describe the new population?
Part C  logic gate   - STABLE | DATA_DRIFT | MODEL_DECAY | DATA_DRIFT_AND_MODEL_DECAY
                       (+ INCONCLUSIVE_NO_LABELS when outcomes are missing, + DATA_QUALITY_ISSUE flag)

Every step is wrapped so a failure degrades the result and is logged instead of crashing.
Output is JSON-serializable (numpy types are cast to Python types).
"""
import numpy as np
import pandas as pd
from scipy import stats as st
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.config import CATEGORICAL, CONFIG, FEATURES, NUMERIC, TARGET
from src.model import design, fit_logit, inner_edges, load_artifacts, params, score

C = CONFIG
ACTIONS = {
    "STABLE": "No action. Keep the current model in production and re-check with the next data batch.",
    "DATA_DRIFT": "Keep the model (its weights still fit), but update population-level planning: the new risk level is a real change in "
                  "who the patients are. Monitor monthly and verify the data source / referral channel.",
    "MODEL_DECAY": "Do not rely on the current scores. Retrain (or at least recalibrate) the model on recent labelled data, validate it, "
                   "and redeploy. The risk factor weights have changed.",
    "DATA_DRIFT_AND_MODEL_DECAY": "Retrain on recent data from the new population before using scores; review data sources and the "
                                  "clinical context, because both the population and the risk relationships changed.",
    "INCONCLUSIVE_NO_LABELS": "Collect outcomes (high_risk labels) for this population to test whether the model still fits; meanwhile use scores with caution.",
}


def _py(o):
    """Recursively cast numpy types so the result can be json.dumps()-ed."""
    if isinstance(o, dict):
        return {str(k): _py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_py(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def psi(expected, actual):
    """Population Stability Index with an epsilon for empty bins (never inf)."""
    e = np.clip(np.asarray(expected, float), C["psi_epsilon"], None)
    a = np.clip(np.asarray(actual, float), C["psi_epsilon"], None)
    return float(np.sum((a - e) * np.log(a / e)))


def _status(p):
    return "DRIFT" if p > C["psi_drift"] else ("WATCH" if p >= C["psi_watch"] else "OK")


# ---------------------------------------------------------------- Part A: data drift
def feature_drift(new, base_stats, base_sample, skip):
    rows = []
    for c in FEATURES:
        if c in skip:
            rows.append({"feature": c, "psi": None, "test": "-", "p_value": None, "status": "MISSING",
                         "baseline_mean": base_stats["mean"][c], "new_mean": None})
            continue
        if c in NUMERIC:
            edges = inner_edges(base_stats["deciles"][c])
            cnt = np.bincount(np.searchsorted(edges, new[c], side="right"), minlength=len(edges) + 1)
            p = psi(base_stats["bin_props"][c], cnt / cnt.sum())
            test, pv = "KS", st.ks_2samp(new[c], base_sample[c]).pvalue
        else:
            levels = sorted(base_stats["freq"][c])
            exp = np.array([base_stats["freq"][c][l] for l in levels])
            obs = np.array([(new[c].astype(int).astype(str) == l).sum() for l in levels], float)
            p = psi(exp, obs / obs.sum())
            test, pv = "Chi-sq", st.chisquare(obs, exp / exp.sum() * obs.sum()).pvalue
        rows.append({"feature": c, "psi": p, "test": test, "p_value": float(pv), "status": _status(p),
                     "baseline_mean": base_stats["mean"][c], "new_mean": float(new[c].mean())})
    return sorted(rows, key=lambda r: -1 if r["psi"] is None else -r["psi"])


def domain_classifier_auc(new, base_sample, skip, imputed_rows=()):
    """Can a classifier tell baseline rows from new rows? ~0.5 = no, >0.70 = clear shift.

    Rows with imputed values are left out: identical median fills would let the
    classifier separate the files on the imputation itself, not on the population.
    """
    feats = [f for f in FEATURES if f not in skip]
    keep = np.ones(len(new), bool); keep[[i for i in imputed_rows if i < len(new)]] = False
    if keep.sum() >= CONFIG["min_valid_rows"]:
        new = new[keep]
    n = min(len(new), len(base_sample))
    a = base_sample[feats].sample(n, random_state=C["random_state"]); b = new[feats].sample(n, random_state=C["random_state"])
    X = pd.concat([a, b]).values; y = np.r_[np.zeros(n), np.ones(n)]
    cv = StratifiedKFold(C["domain_cv_folds"], shuffle=True, random_state=C["random_state"])
    proba = cross_val_predict(GradientBoostingClassifier(random_state=C["random_state"]), X, y, cv=cv, method="predict_proba")[:, 1]
    return float(roc_auc_score(y, proba)), n


# ---------------------------------------------------------------- Part B: model decay
def model_decay(lab, log):
    """Compare the old weights with a model refit on the new labelled data.

    KEY LOGIC: an AUC drop alone is NOT proof of model decay. A different case mix
    (e.g. an older, more homogeneous population) changes AUC even when every weight is
    still correct. The decisive questions are (1) does a model REFIT on the new data,
    scored out-of-fold so it gets no in-sample advantage, do meaningfully better than
    the old weights, and (2) have the weights themselves changed significantly (z-test)?
    Only then is the old model wrong for this population.
    """
    y = lab[TARGET].astype(int).values; X = design(lab)
    p_old = score(lab)
    out = {"n_labeled": int(len(y)), "positives": int(y.sum()), "auc_old": float(roc_auc_score(y, p_old)),
           "brier_old": float(brier_score_loss(y, p_old)), "observed_rate": float(y.mean()), "mean_predicted": float(p_old.mean())}
    out["calibration_gap"] = abs(out["mean_predicted"] - out["observed_rate"])
    # out-of-fold refit AUC (same Logit spec)
    oof = np.zeros(len(y))
    for tr, te in StratifiedKFold(C["refit_cv_folds"], shuffle=True, random_state=C["random_state"]).split(X, y):
        res, _ = fit_logit(X.iloc[tr], y[tr])
        oof[te] = np.asarray(res.predict(X.iloc[te]))
    out["auc_refit"] = float(roc_auc_score(y, oof)); out["auc_gain"] = out["auc_refit"] - out["auc_old"]
    # coefficient shift z-tests
    res, ok = fit_logit(X, y, log)
    base = load_artifacts()["coef"]; zrows = []
    for k in FEATURES:
        b_old, se_old = base[k]["coef"], base[k]["se"]
        b_new = float(res.params[k]); se_new = float(res.bse[k]) if ok else None
        z = (b_new - b_old) / np.sqrt(se_new ** 2 + se_old ** 2) if (ok and se_old) else None
        zrows.append({"feature": k, "coef_old": b_old, "coef_new": b_new, "z": z, "flag": bool(z is not None and abs(z) > C["coef_z_flag"])})
    out["coef_shift"] = sorted(zrows, key=lambda r: -abs(r["z"] or 0)); out["max_abs_z"] = max(abs(r["z"] or 0) for r in zrows)
    out["new_pvalues"] = {k: float(v) for k, v in res.pvalues.items()} if ok else None
    return out


# ---------------------------------------------------------------- Part C: logic gate
def run_drift_check(new_df, quality, log=None):
    log = log if log is not None else []
    A = load_artifacts(); bs, sample = A["stats"], A["baseline_sample"]
    skip = set(quality.get("missing_features", []))
    r = {"n_rows": len(new_df), "reasons": [], "errors": []}

    # Part A
    try:
        r["features"] = feature_drift(new_df, bs, sample, skip)
    except Exception as e:  # noqa: BLE001
        r["features"] = []; r["errors"].append(f"feature drift failed: {e}")
    try:
        r["domain_auc"], r["domain_n"] = domain_classifier_auc(new_df, sample, skip, quality.get("imputed_rows", []))
    except Exception as e:  # noqa: BLE001
        r["domain_auc"] = None; r["errors"].append(f"domain classifier failed: {e}")
    try:
        p_new = score(new_df); ho = A["holdout_probs"]
        edges = np.unique(np.quantile(ho, np.linspace(0, 1, 11))[1:-1])
        e_cnt = np.bincount(np.searchsorted(edges, ho, side="right"), minlength=len(edges) + 1)
        n_cnt = np.bincount(np.searchsorted(edges, p_new, side="right"), minlength=len(edges) + 1)
        r["prediction_psi"] = psi(e_cnt / e_cnt.sum(), n_cnt / n_cnt.sum())
        r["pct_high_risk"] = float((p_new >= C["high_risk_prob"]).mean() * 100)
        r["pct_high_risk_baseline"] = float((ho >= C["high_risk_prob"]).mean() * 100)
        r["mean_prob"], r["mean_prob_baseline"] = float(p_new.mean()), float(ho.mean())
    except Exception as e:  # noqa: BLE001
        r["prediction_psi"] = None; r["errors"].append(f"scoring failed: {e}")
    psis = [f["psi"] for f in r["features"] if f["psi"] is not None]
    r["max_psi"] = max(psis) if psis else None
    drift_feats = [f for f in r["features"] if f["status"] == "DRIFT"]
    watch_feats = [f for f in r["features"] if f["status"] == "WATCH"]
    data_drift = bool(drift_feats) or (r["domain_auc"] is not None and r["domain_auc"] > C["domain_auc_drift"])
    r["data_drift"] = data_drift
    for f in drift_feats:
        r["reasons"].append(f"{f['feature']}: PSI {f['psi']:.3f} > {C['psi_drift']} (mean {f['baseline_mean']:.1f} -> {f['new_mean']:.1f}).")
    if r["domain_auc"] is not None:
        r["reasons"].append(f"Domain classifier AUC {r['domain_auc']:.3f} " + (f"> {C['domain_auc_drift']}: new rows are easy to tell apart from baseline rows."
                            if r["domain_auc"] > C["domain_auc_drift"] else f"<= {C['domain_auc_drift']}: new rows look like baseline rows."))
    if watch_feats:
        r["reasons"].append("Watch list (PSI 0.10-0.25): " + ", ".join(f"{f['feature']} {f['psi']:.3f}" for f in watch_feats) + ".")
    log.append(f"Drift check - max feature PSI {r['max_psi']:.3f}, domain AUC {r['domain_auc']:.3f}, prediction PSI {r['prediction_psi']:.3f}."
               if None not in (r["max_psi"], r["domain_auc"], r["prediction_psi"]) else "Drift check - partially completed (see errors).")

    # Part B
    r["decay"] = None; decay_status = "INCONCLUSIVE_NO_LABELS"
    if quality.get("has_target") and TARGET in new_df:
        lab = new_df[new_df[TARGET].notna()]
        pos, neg = int(lab[TARGET].sum()), int((lab[TARGET] == 0).sum())
        if pos >= C["min_class_count"] and neg >= C["min_class_count"]:
            try:
                d = model_decay(lab, log); r["decay"] = d
                low_psi = (r["max_psi"] or 0) < C["psi_watch"]
                trig = []
                if d["auc_gain"] > C["refit_auc_gain"]:
                    trig.append(f"refit AUC {d['auc_refit']:.3f} vs old weights {d['auc_old']:.3f} (gain {d['auc_gain']:+.3f} > {C['refit_auc_gain']})")
                flagged = [z for z in d["coef_shift"] if z["flag"]]
                if flagged:
                    trig.append("coefficients changed: " + ", ".join(f"{z['feature']} {z['coef_old']:+.3f} -> {z['coef_new']:+.3f} (z = {z['z']:+.1f})" for z in flagged))
                if d["calibration_gap"] > C["calibration_gap"] and low_psi:
                    trig.append(f"calibration gap {d['calibration_gap']:.3f} > {C['calibration_gap']} (observed {d['observed_rate']:.1%} vs predicted {d['mean_predicted']:.1%}) with low feature PSI")
                decay_status = "MODEL_DECAY" if trig else "NO_DECAY"
                if trig:
                    r["reasons"] += [f"Model decay: {t}." for t in trig]
                else:
                    r["reasons"].append(f"Old weights still fit: refit AUC {d['auc_refit']:.3f} vs {d['auc_old']:.3f} (gain {d['auc_gain']:+.3f}), "
                                        f"max |z| {d['max_abs_z']:.1f}, calibration gap {d['calibration_gap']:.3f}.")
                log.append(f"Decay check - AUC old {d['auc_old']:.3f}, AUC refit {d['auc_refit']:.3f}, max |z| {d['max_abs_z']:.2f}, calibration gap {d['calibration_gap']:.3f}.")
            except Exception as e:  # noqa: BLE001
                r["errors"].append(f"decay check failed: {e}"); decay_status = "INCONCLUSIVE_NO_LABELS"
        else:
            r["reasons"].append(f"Decay test skipped: only {pos} positive and {neg} negative labels (need {C['min_class_count']} of each).")
    else:
        r["reasons"].append("No outcome labels: model decay cannot be tested.")
    r["decay_status"] = decay_status

    # Part C
    if decay_status == "INCONCLUSIVE_NO_LABELS":
        verdict = "DATA_DRIFT" if data_drift else "INCONCLUSIVE_NO_LABELS"
    elif decay_status == "MODEL_DECAY":
        verdict = "DATA_DRIFT_AND_MODEL_DECAY" if data_drift else "MODEL_DECAY"
    else:
        verdict = "DATA_DRIFT" if data_drift else "STABLE"
    dq = []
    for c, v in quality.get("pct_missing_per_column", {}).items():
        if v > C["dq_max_missing_pct"]:
            dq.append(f"{c} {v:.1f}% missing (> {C['dq_max_missing_pct']}%)")
    if quality.get("missing_features"):
        dq.append("absent feature(s): " + ", ".join(quality["missing_features"]))
    if quality.get("pct_out_of_range", 0) > C["dq_max_out_of_range_pct"]:
        dq.append(f"{quality['pct_out_of_range']:.1f}% of values out of range (> {C['dq_max_out_of_range_pct']}%)")
    r["data_quality_issue"] = bool(dq); r["data_quality_reasons"] = dq
    if dq:
        r["reasons"].append("DATA_QUALITY_ISSUE: " + "; ".join(dq) + ".")
    r["verdict"] = verdict
    r["legit"] = {"STABLE": "Legit - no change", "DATA_DRIFT": "Legit change - the population shifted, the model still fits",
                  "MODEL_DECAY": "Model error - the old weights no longer fit", "DATA_DRIFT_AND_MODEL_DECAY": "Real shift AND model error",
                  "INCONCLUSIVE_NO_LABELS": "Inconclusive - no outcome labels"}[verdict] + (" (data quality warning)" if dq else "")
    r["action"] = ACTIONS[verdict]
    log.append(f"Verdict - {verdict}" + (" + DATA_QUALITY_ISSUE" if dq else "") + ".")
    return _py(r)
