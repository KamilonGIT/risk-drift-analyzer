"""Clinical view: top risk factors, deterministic interventions, population summary.

No LLM calls - every output is reproducible from the model coefficients and the data.
"""
import numpy as np

from src.config import CLINICAL_THRESHOLDS, CONFIG, FEATURES
from src.model import load_artifacts

DISCLAIMER = "Decision-support POC on synthetic data. Not for clinical use."

LABELS = {"age": "Age", "sex": "Male sex", "bmi": "Body-mass index", "systolic_bp": "Systolic blood pressure",
          "cholesterol": "Total cholesterol", "glucose": "Fasting glucose", "smoker": "Current smoker",
          "physical_activity_hours": "Physical activity (h/week)"}

INTERVENTIONS = {
    "age": "Age-appropriate screening schedule: annual cardiovascular risk review from 65.",
    "sex": "Sex-specific risk counselling; ensure men attend routine cardiovascular checks.",
    "bmi": "Referral to a structured weight-management programme (target 5-10% weight loss).",
    "systolic_bp": "Hypertension pathway: home BP monitoring, DASH diet, medication review (target < 130 mmHg).",
    "cholesterol": "Lipid panel follow-up and statin assessment per guideline.",
    "glucose": "HbA1c test and diabetes-prevention programme referral.",
    "smoker": "Referral to smoking cessation programme (counselling + nicotine replacement).",
    "physical_activity_hours": "Exercise prescription: 150 min/week moderate activity; refer to supervised programme.",
}


def _above(series, rule):
    op, v = rule
    return {">=": series >= v, "<": series < v, "==": series == v}[op]


def top_risk_factors(df, probs, n=None, coef=None, pvalues=None):
    """Rank features by mean |coef * (x - baseline_mean)| among patients with prob >= 0.5.

    Only features with p < 0.05 are eligible; if p-values are unavailable all features are
    ranked and `note` says so. Returns odds ratio per unit and per 1 SD, and the % of
    high-risk patients above the clinical threshold for that feature.
    """
    n = n or CONFIG["top_n_risk_factors"]
    A = load_artifacts(); st = A["stats"]
    coef = coef or {k: v["coef"] for k, v in A["coef"].items()}
    pvalues = pvalues if pvalues is not None else ({k: v["p_value"] for k, v in A["coef"].items()} if st["pvalues_available"] else None)
    hi = df[np.asarray(probs) >= CONFIG["high_risk_prob"]]
    note = None
    if len(hi) == 0:
        hi, note = df, "No patient reached 50% predicted risk; ranking uses all patients."
    if pvalues is None:
        note = (note + " " if note else "") + "p-values unavailable (regularized fit): all features ranked."
    rows = []
    for f in FEATURES:
        p = None if pvalues is None else pvalues.get(f)
        if p is not None and p >= CONFIG["p_value_alpha"]:
            continue
        b = coef[f]
        contrib = float(np.mean(np.abs(b * (hi[f] - st["mean"][f]))))
        rows.append({"feature": f, "label": LABELS[f], "contribution": contrib, "coef": b, "p_value": p,
                     "or_per_unit": float(np.exp(b)), "or_per_sd": float(np.exp(b * st["std"][f])),
                     "pct_high_risk_above_threshold": float(_above(hi[f], CLINICAL_THRESHOLDS[f]).mean() * 100),
                     "threshold": f"{CLINICAL_THRESHOLDS[f][0]} {CLINICAL_THRESHOLDS[f][1]}",
                     "intervention": INTERVENTIONS[f]})
    rows.sort(key=lambda r: -r["contribution"])
    return {"factors": rows[:n], "n_high_risk": int(len(hi)) if note is None or "No patient" not in note else 0, "note": note}


def population_summary(probs):
    ho = load_artifacts()["holdout_probs"]
    p = np.asarray(probs)
    return {"n_patients": int(len(p)), "pct_high_risk": float((p >= CONFIG["high_risk_prob"]).mean() * 100),
            "pct_high_risk_baseline": float((ho >= CONFIG["high_risk_prob"]).mean() * 100),
            "mean_risk": float(p.mean()), "mean_risk_baseline": float(ho.mean())}
