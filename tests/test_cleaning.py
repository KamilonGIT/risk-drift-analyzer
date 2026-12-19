"""Cleaning must survive data/test_messy.csv and report what it did."""
import io

import pandas as pd
import pytest

from src.cleaning import DataValidationError, clean_data, read_csv
from src.config import CONFIG, DATA_DIR, FEATURES, SCHEMA, TARGET

MESSY = DATA_DIR / "test_messy.csv"


@pytest.fixture(scope="module")
def cleaned():
    return clean_data(read_csv(MESSY))


def test_messy_file_cleans_without_crashing(cleaned):
    df, log, q = cleaned
    assert q["rows_in"] == 1500 and q["rows_out"] == len(df) >= 1490
    assert list(df.columns) == FEATURES + [TARGET]
    assert df[FEATURES].notna().all().all(), "no missing values may remain after imputation"


def test_junk_columns_dropped_and_header_normalized(cleaned):
    df, log, _ = cleaned
    assert "id" not in df and "patient_notes" not in df and "systolic_bp" in df
    assert any("Systolic BP" in line for line in log)
    assert any("id, patient_notes" in line for line in log)


def test_units_stripped_and_impossible_values_removed(cleaned):
    df, log, q = cleaned
    assert pd.api.types.is_numeric_dtype(df["systolic_bp"])
    for c in ["age", "bmi", "glucose"]:
        lo, hi = SCHEMA[c]["range"]
        assert df[c].between(lo, hi).all()
    assert q["n_out_of_range"] == {"age": 1, "bmi": 1, "glucose": 1}
    assert any("mmHg" in line or "text/units" in line for line in log)


def test_quality_dict_keys(cleaned):
    _, _, q = cleaned
    for k in ["rows_in", "rows_out", "pct_missing_per_column", "n_out_of_range", "missing_features", "has_target"]:
        assert k in q
    assert q["has_target"] is True and q["missing_features"] == []
    assert all(5 < v < 11 for v in q["pct_missing_per_column"].values())   # ~8% injected


def test_missing_feature_and_target_are_handled():
    df = read_csv(DATA_DIR / "test_stable.csv").drop(columns=["cholesterol", TARGET])
    out, log, q = clean_data(df)
    assert q["missing_features"] == ["cholesterol"] and q["has_target"] is False
    assert any(line.startswith("WARNING") for line in log)


@pytest.mark.parametrize("content", [b"", b"just some text without commas\n", b"a,b\n1,2\n3,4\n"])
def test_unusable_files_raise_validation_error(content):
    with pytest.raises(DataValidationError):
        clean_data(read_csv(io.BytesIO(content)))


def test_too_few_rows_raises():
    small = read_csv(DATA_DIR / "test_stable.csv").head(CONFIG["min_valid_rows"] - 1)
    with pytest.raises(DataValidationError):
        clean_data(small)
