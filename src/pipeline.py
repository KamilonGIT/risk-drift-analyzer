"""One call that runs the whole engine: clean -> score -> drift/decay -> clinical -> results dict.

Used by app.py and scripts/make_sample_reports.py so both produce identical results.
"""
from datetime import datetime

import numpy as np
import pandas as pd

from src import clinical
from src.cleaning import clean_data, read_csv
from src.config import CONFIG, FEATURES, NUMERIC
from src.drift import _py, run_drift_check
from src.model import coef_table, load_artifacts, score

STEPS = ["Cleaning", "Scoring", "Drift check", "Verdict", "Building PDF"]


def run_pipeline(source, filename="upload.csv", progress=None):
    """source: path / bytes / file-like. progress: optional callback(step_name)."""
    say = progress or (lambda s: None)
    log = []
    say("Cleaning")
    df, clog, quality = clean_data(read_csv(source))
    log += clog
    say("Scoring")
    try:
        probs = score(df)
        log.append(f"Scoring - {len(probs):,} patients scored with the baseline Logit model.")
    except Exception as e:  # noqa: BLE001
        probs = np.full(len(df), np.nan); log.append(f"ERROR - scoring failed ({e}); clinical view degraded.")
    say("Drift check")
    drift = run_drift_check(df, quality, log)
    say("Verdict")
    # clinical view uses the model that fits this population: refit weights when decay was detected
    use_refit = drift["decay_status"] == "MODEL_DECAY" and drift["decay"] and drift["decay"].get("new_pvalues")
    if use_refit:
        coef = {z["feature"]: z["coef_new"] for z in drift["decay"]["coef_shift"]}
        top = clinical.top_risk_factors(df, probs, coef=coef, pvalues=drift["decay"]["new_pvalues"])
        top["source"] = "model refit on the uploaded data (old weights no longer fit)"
    else:
        top = clinical.top_risk_factors(df, probs)
        top["source"] = "validated baseline model"
    # plot data for the 2 most drifted features (everything the PDF needs travels in `results`)
    A = load_artifacts(); base = A["baseline_sample"]
    ranked = [f["feature"] for f in drift["features"] if f["psi"] is not None][:2]
    plot = {f: {"baseline": base[f].round(2).tolist(), "new": df[f].round(2).tolist(), "numeric": f in NUMERIC} for f in ranked}
    results = {
        "filename": filename, "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"), "rows": len(df),
        "quality": {k: v for k, v in quality.items() if k != "imputed_rows"}, "log": log, "drift": drift,
        "clinical": top, "population": clinical.population_summary(probs) if np.isfinite(probs).all() else None,
        "coef_table": coef_table().to_dict("records"), "baseline": {k: A["stats"][k] for k in ("auc_holdout", "brier_holdout", "prevalence", "n_train", "pvalues_available")},
        "plot": plot, "disclaimer": clinical.DISCLAIMER, "config": {k: CONFIG[k] for k in ("psi_watch", "psi_drift", "domain_auc_drift", "refit_auc_gain", "coef_z_flag", "calibration_gap")},
    }
    say("Building PDF")
    return _py(results), df, probs
