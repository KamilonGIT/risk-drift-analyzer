"""Central configuration: schema, valid ranges, aliases, paths and every threshold.

All other modules import from here, so a threshold is changed in exactly one place.
Paths are built from this file's location, never from the working directory.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"
OUT_DIR = ROOT / "out"

TARGET = "high_risk"

# feature -> type ("num" | "bin" | "cat"), valid range (inclusive) for numerics
SCHEMA = {
    "age":                     {"type": "num", "range": (18, 90),   "unit": "years"},
    "sex":                     {"type": "cat", "levels": {"F": 0, "M": 1}},
    "bmi":                     {"type": "num", "range": (12, 70),   "unit": "kg/m2"},
    "systolic_bp":             {"type": "num", "range": (70, 250),  "unit": "mmHg"},
    "cholesterol":             {"type": "num", "range": (80, 450),  "unit": "mg/dL"},
    "glucose":                 {"type": "num", "range": (40, 400),  "unit": "mg/dL"},
    "smoker":                  {"type": "bin"},
    "physical_activity_hours": {"type": "num", "range": (0, 40),    "unit": "h/week"},
}
FEATURES = list(SCHEMA)
NUMERIC = [f for f, s in SCHEMA.items() if s["type"] == "num"]
CATEGORICAL = [f for f, s in SCHEMA.items() if s["type"] in ("cat", "bin")]

# normalized column name -> canonical name
ALIASES = {
    "sbp": "systolic_bp", "systolic": "systolic_bp", "systolic_blood_pressure": "systolic_bp", "systolic_bp_mmhg": "systolic_bp",
    "blood_pressure": "systolic_bp", "bp": "systolic_bp",
    "chol": "cholesterol", "total_cholesterol": "cholesterol",
    "glu": "glucose", "blood_glucose": "glucose", "fasting_glucose": "glucose",
    "gender": "sex",
    "smoking": "smoker", "is_smoker": "smoker", "current_smoker": "smoker",
    "activity_hours": "physical_activity_hours", "physical_activity": "physical_activity_hours", "exercise_hours": "physical_activity_hours",
    "body_mass_index": "bmi",
    "target": TARGET, "risk": TARGET, "label": TARGET, "outcome": TARGET,
}

# clinical thresholds used for "% of high-risk patients above threshold"
CLINICAL_THRESHOLDS = {
    "age": (">=", 65), "bmi": (">=", 30), "systolic_bp": (">=", 140), "cholesterol": (">=", 240),
    "glucose": (">=", 126), "smoker": ("==", 1), "physical_activity_hours": ("<", 2.5), "sex": ("==", 1),
}

CONFIG = {
    # data validation
    "min_valid_rows": 30,
    # cleaning / data quality flags
    "dq_max_missing_pct": 20.0,          # % missing in a feature -> DATA_QUALITY_ISSUE
    "dq_max_out_of_range_pct": 2.0,      # % out-of-range values overall -> DATA_QUALITY_ISSUE
    # data drift
    "psi_watch": 0.10,
    "psi_drift": 0.25,
    "psi_epsilon": 1e-4,
    "domain_auc_drift": 0.70,
    "domain_cv_folds": 5,
    "random_state": 42,
    # model decay
    "min_class_count": 50,               # positives and negatives needed for the decay test
    "refit_auc_gain": 0.03,              # AUC_refit - AUC_old above this -> decay
    "coef_z_flag": 3.0,                  # |z| of a coefficient change above this -> decay
    "calibration_gap": 0.05,             # |mean predicted - observed| above this (with low PSI) -> decay
    "refit_cv_folds": 5,
    # scoring / clinical
    "high_risk_prob": 0.5,
    "top_n_risk_factors": 3,
    "p_value_alpha": 0.05,
}

SAMPLE_FILES = {
    "test_stable.csv": "STABLE",
    "test_data_drift.csv": "DATA_DRIFT",
    "test_model_decay.csv": "MODEL_DECAY",
    "test_messy.csv": "STABLE",
}
