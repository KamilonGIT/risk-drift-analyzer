"""Baseline logistic regression (statsmodels Logit) - training, artifacts, scoring.

CLI:  python -m src.model train
Prints the fitted coefficients next to the TRUE coefficients from data_gen.py,
so we can verify the model recovers the known ground truth.
"""
import functools
import json
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import brier_score_loss, roc_auc_score

from src.cleaning import clean_data
from src.config import ARTIFACT_DIR, CATEGORICAL, CONFIG, DATA_DIR, FEATURES, NUMERIC, TARGET

warnings.filterwarnings("ignore")


def design(df):
    """Feature matrix with constant, in a fixed column order."""
    return sm.add_constant(df[FEATURES].astype(float), has_constant="add")


def fit_logit(X, y, log=None):
    """Fit Logit; on separation / non-convergence fall back to an L2-regularized fit (no p-values)."""
    try:
        res = sm.Logit(y, X).fit(disp=0, maxiter=200)
        if not res.mle_retvals.get("converged", True):
            raise RuntimeError("did not converge")
        return res, True
    except Exception as e:  # PerfectSeparationError / PerfectSeparationWarning / LinAlgError / convergence
        if log is not None:
            log.append(f"Model - Logit failed ({type(e).__name__}: {e}); fell back to L2-regularized fit, p-values unavailable.")
        return sm.Logit(y, X).fit_regularized(alpha=1.0, L1_wt=0.0, disp=0), False


def inner_edges(deciles):
    """Unique interior decile edges (ties in integer features collapse some edges)."""
    return np.unique(np.asarray(deciles, float)[1:-1])


def _bin_props(values, deciles):
    cnt = np.bincount(np.searchsorted(inner_edges(deciles), values, side="right"), minlength=len(inner_edges(deciles)) + 1)
    return [float(v) for v in cnt / cnt.sum()]


def train_baseline():
    raw = pd.read_csv(DATA_DIR / "baseline_train.csv")
    df, log, _ = clean_data(raw, stats=None)
    rng = np.random.default_rng(CONFIG["random_state"])
    idx = rng.permutation(len(df)); cut = int(0.8 * len(df))
    tr, ho = df.iloc[idx[:cut]], df.iloc[idx[cut:]]
    res, ok = fit_logit(design(tr), tr[TARGET], log)
    p_ho = np.asarray(res.predict(design(ho)))
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    ci = res.conf_int() if ok else pd.DataFrame({0: res.params * np.nan, 1: res.params * np.nan})
    coef = {k: {"coef": float(res.params[k]), "se": float(res.bse[k]) if ok else None, "p_value": float(res.pvalues[k]) if ok else None,
                "ci_low": float(ci.loc[k, 0]) if ok else None, "ci_high": float(ci.loc[k, 1]) if ok else None} for k in res.params.index}
    stats = {"n_train": len(tr), "n_holdout": len(ho), "prevalence": float(tr[TARGET].mean()),
             "auc_holdout": float(roc_auc_score(ho[TARGET], p_ho)), "brier_holdout": float(brier_score_loss(ho[TARGET], p_ho)),
             "pvalues_available": ok,
             "mean": {c: float(tr[c].mean()) for c in FEATURES}, "std": {c: float(tr[c].std()) for c in FEATURES},
             "median": {c: float(tr[c].median()) for c in NUMERIC}, "mode": {c: float(tr[c].mode().iloc[0]) for c in CATEGORICAL},
             "deciles": {c: [float(q) for q in np.quantile(tr[c], np.linspace(0, 1, 11))] for c in NUMERIC},
             "bin_props": {c: _bin_props(tr[c], np.quantile(tr[c], np.linspace(0, 1, 11))) for c in NUMERIC},
             "freq": {c: {str(int(k)): float(v) for k, v in tr[c].value_counts(normalize=True).items()} for c in CATEGORICAL}}
    (ARTIFACT_DIR / "coefficients.json").write_text(json.dumps(coef, indent=1))
    (ARTIFACT_DIR / "baseline_stats.json").write_text(json.dumps(stats, indent=1))
    np.save(ARTIFACT_DIR / "holdout_probs.npy", p_ho)
    tr[FEATURES].sample(min(2000, len(tr)), random_state=1).to_csv(ARTIFACT_DIR / "baseline_sample.csv", index=False)
    with open(ARTIFACT_DIR / "logit_results.pkl", "wb") as f:
        pickle.dump(res, f)
    load_artifacts.cache_clear()
    return res, stats


@functools.lru_cache(maxsize=1)
def load_artifacts():
    """Coefficients + baseline stats from JSON (version-proof); the pickle is optional."""
    if not (ARTIFACT_DIR / "coefficients.json").exists():
        train_baseline()
    coef = json.loads((ARTIFACT_DIR / "coefficients.json").read_text())
    stats = json.loads((ARTIFACT_DIR / "baseline_stats.json").read_text())
    return {"coef": coef, "stats": stats, "holdout_probs": np.load(ARTIFACT_DIR / "holdout_probs.npy"),
            "baseline_sample": pd.read_csv(ARTIFACT_DIR / "baseline_sample.csv")}


def params():
    c = load_artifacts()["coef"]
    return pd.Series({k: v["coef"] for k, v in c.items()})


def score(df, beta=None):
    """Predicted probability of high_risk for each row."""
    beta = params() if beta is None else beta
    X = design(df)[beta.index]
    return 1 / (1 + np.exp(-(X.values @ beta.values)))


def coef_table():
    c, s = load_artifacts()["coef"], load_artifacts()["stats"]
    rows = []
    for k, v in c.items():
        rows.append({"feature": k, "coef": v["coef"], "odds_ratio": float(np.exp(v["coef"])),
                     "ci_low": float(np.exp(v["ci_low"])) if v["ci_low"] is not None else None,
                     "ci_high": float(np.exp(v["ci_high"])) if v["ci_high"] is not None else None,
                     "p_value": v["p_value"], "se": v["se"],
                     "or_per_sd": float(np.exp(v["coef"] * s["std"][k])) if k in s["std"] else None})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "train":
        from src.data_gen import TRUE_COEF
        res, st = train_baseline()
        t = coef_table().set_index("feature")
        t["true_coef"] = pd.Series({("const" if k == "intercept" else k): v for k, v in TRUE_COEF.items()})
        t["true_in_95ci"] = [(np.log(r.ci_low) <= r.true_coef <= np.log(r.ci_high)) if r.ci_low else None for r in t.itertuples()]
        pd.set_option("display.width", 160)
        print(t[["coef", "true_coef", "true_in_95ci", "odds_ratio", "p_value"]].round(4).to_string())
        print(f"\nHold-out AUC {st['auc_holdout']:.4f}  Brier {st['brier_holdout']:.4f}  prevalence {st['prevalence']:.3f}  (train n={st['n_train']}, hold-out n={st['n_holdout']})")
    else:
        print("usage: python -m src.model train")
