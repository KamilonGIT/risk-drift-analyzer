"""End-to-end Legit Check: every test file must get the verdict listed in data/README.md."""
import json
import re

import pytest

from src.cleaning import clean_data, read_csv
from src.config import DATA_DIR
from src.drift import run_drift_check


def expected_verdicts():
    rows = re.findall(r"^\|\s*(test_\S+\.csv)\s*\|.*\|\s*([A-Z_]+)[^|]*\|\s*$", (DATA_DIR / "README.md").read_text(), re.M)
    return dict(rows)


EXPECTED = expected_verdicts()


def test_readme_lists_all_test_files():
    assert set(EXPECTED) == {"test_stable.csv", "test_data_drift.csv", "test_model_decay.csv", "test_messy.csv"}


@pytest.mark.parametrize("fname", sorted(EXPECTED))
def test_verdict_matches_ground_truth(fname):
    df, log, q = clean_data(read_csv(DATA_DIR / fname))
    r = run_drift_check(df, q, log)
    json.dumps(r)                                     # must be JSON-serializable
    assert r["verdict"] == EXPECTED[fname], r["reasons"]
    assert r["reasons"] and r["action"]


def test_no_labels_is_inconclusive_not_a_crash():
    df, log, q = clean_data(read_csv(DATA_DIR / "test_stable.csv").drop(columns=["high_risk"]))
    r = run_drift_check(df, q, log)
    assert r["decay_status"] == "INCONCLUSIVE_NO_LABELS" and r["verdict"] == "INCONCLUSIVE_NO_LABELS"


def test_missing_feature_raises_data_quality_flag():
    df, log, q = clean_data(read_csv(DATA_DIR / "test_stable.csv").drop(columns=["glucose"]))
    r = run_drift_check(df, q, log)
    assert r["data_quality_issue"] and any("glucose" in x for x in r["data_quality_reasons"])
