"""Ingestion & cleaning: clean_data(df) -> (clean_df, log, quality).

Never crashes on messy input. Every step appends a human-readable line to `log`
(those lines are printed in the PDF). Only a file that cannot be analysed at all
(empty, not a CSV, fewer than CONFIG["min_valid_rows"] usable rows) raises
DataValidationError, which the UI shows as a friendly message.
"""
import io
import json
import re

import numpy as np
import pandas as pd

from src.config import ALIASES, ARTIFACT_DIR, CATEGORICAL, CONFIG, FEATURES, NUMERIC, SCHEMA, TARGET


class DataValidationError(Exception):
    """The uploaded file cannot be analysed; message is shown to the user."""


NUM_RE = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")
SEX_MAP = {"m": 1, "male": 1, "man": 1, "1": 1, "1.0": 1, "f": 0, "female": 0, "woman": 0, "0": 0, "0.0": 0}
YES_NO = {"1": 1, "1.0": 1, "yes": 1, "y": 1, "true": 1, "t": 1, "smoker": 1,
          "0": 0, "0.0": 0, "no": 0, "n": 0, "false": 0, "f": 0, "non-smoker": 0, "nonsmoker": 0}


def read_csv(source):
    """Parse an uploaded file / path / bytes into a DataFrame or raise DataValidationError."""
    try:
        if hasattr(source, "read"):
            raw = source.read()
            source = io.BytesIO(raw if isinstance(raw, bytes) else raw.encode())
        elif isinstance(source, (bytes, bytearray)):
            source = io.BytesIO(source)
        df = pd.read_csv(source, sep=None, engine="python")
    except pd.errors.EmptyDataError:
        raise DataValidationError("The file is empty.")
    except Exception as e:  # noqa: BLE001 - any parser failure is a user-facing validation error
        raise DataValidationError(f"The file could not be read as a CSV ({type(e).__name__}).")
    if df.empty or df.shape[1] == 0:
        raise DataValidationError("The file has no data rows.")
    return df


def baseline_stats():
    """Baseline medians/modes saved by src.model.train_baseline (None before the first training)."""
    p = ARTIFACT_DIR / "baseline_stats.json"
    return json.loads(p.read_text()) if p.exists() else None


def _norm(col):
    c = re.sub(r"[^a-z0-9]+", "_", str(col).strip().lower()).strip("_")
    return ALIASES.get(c, c)


def _to_number(v):
    """'130 mmHg' -> 130.0; anything without a number -> NaN."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)
    m = NUM_RE.search(str(v).replace(",", ""))
    return float(m.group()) if m else np.nan


def clean_data(df, stats=None):
    log = []
    stats = stats if stats is not None else baseline_stats()
    df = df.copy()
    rows_in = len(df)
    log.append(f"Ingestion: {rows_in:,} rows x {df.shape[1]} columns received.")

    # 1. normalize column names + aliases
    new_cols = [_norm(c) for c in df.columns]
    renamed = [f"'{o}' -> '{n}'" for o, n in zip(df.columns, new_cols) if str(o) != n]
    df.columns = new_cols
    df = df.loc[:, ~pd.Index(new_cols).duplicated()]
    if renamed:
        log.append(f"Step 1 - column names normalized: {', '.join(renamed)}.")

    # 2. drop columns outside the schema
    extra = [c for c in df.columns if c not in FEATURES + [TARGET]]
    if extra:
        df = df.drop(columns=extra)
        log.append(f"Step 2 - dropped {len(extra)} extraneous column(s): {', '.join(extra)}.")
    else:
        log.append("Step 2 - no extraneous columns.")

    present = [f for f in FEATURES if f in df.columns]
    if len(present) < len(FEATURES) / 2:
        raise DataValidationError(f"Only {len(present)} of the {len(FEATURES)} required features were found "
                                  f"({', '.join(present) or 'none'}). Expected columns: {', '.join(FEATURES)}.")

    # 3. coerce numerics (strip units/text)
    for c in [f for f in NUMERIC if f in df.columns]:
        before_na = df[c].isna().sum()
        had_text = df[c].map(lambda v: isinstance(v, str) and bool(re.search(r"[A-Za-z]", v))).sum()
        df[c] = df[c].map(_to_number)
        failed = int(df[c].isna().sum() - before_na)
        if had_text or failed:
            log.append(f"Step 3 - '{c}': {int(had_text)} value(s) contained text/units and were converted"
                       + (f"; {failed} could not be read and became missing." if failed else "."))

    # 4. categoricals
    for c in [f for f in CATEGORICAL if f in df.columns]:
        mapping = SEX_MAP if c == "sex" else YES_NO
        raw = df[c]
        df[c] = raw.map(lambda v: np.nan if pd.isna(v) else mapping.get(str(v).strip().lower(), np.nan))
        bad = int((raw.notna() & df[c].isna()).sum())
        log.append(f"Step 4 - '{c}' mapped to 0/1" + (" (F=0, M=1)" if c == "sex" else "") + (f"; {bad} unrecognized value(s) set to missing." if bad else "."))

    # valid rows check (before imputation)
    valid = df[present].notna().mean(axis=1) >= 0.5
    if valid.sum() < CONFIG["min_valid_rows"]:
        raise DataValidationError(f"Only {int(valid.sum())} usable rows (need at least {CONFIG['min_valid_rows']}).")

    # 5. out-of-range -> NaN (no silent clipping)
    n_oor = {}
    for c in [f for f in NUMERIC if f in df.columns]:
        lo, hi = SCHEMA[c]["range"]
        bad = df[c].notna() & ((df[c] < lo) | (df[c] > hi))
        if bad.any():
            n_oor[c] = int(bad.sum())
            examples = ", ".join(str(v) for v in df.loc[bad, c].head(3).tolist())
            log.append(f"Step 5 - '{c}': {n_oor[c]} value(s) outside the valid range {lo}-{hi} (e.g. {examples}) set to missing.")
            df.loc[bad, c] = np.nan
    if not n_oor:
        log.append("Step 5 - no out-of-range values.")
    pct_missing = {c: round(float(df[c].isna().mean() * 100), 2) for c in present}

    # 7. entirely missing required features
    missing_features = [f for f in FEATURES if f not in df.columns]
    if stats is None:  # first training run: baseline itself defines the reference values
        stats = {"median": {c: float(df[c].median()) for c in NUMERIC if c in df},
                 "mode": {c: float(df[c].mode().iloc[0]) for c in CATEGORICAL if c in df}}
        log.append("Note - no baseline artifacts yet; reference medians/modes taken from this file.")
    for f in missing_features:
        fill = stats["median"].get(f) if f in NUMERIC else stats["mode"].get(f)
        df[f] = fill
        log.append(f"WARNING - required feature '{f}' is missing from the file; filled with the baseline "
                   f"{'median' if f in NUMERIC else 'mode'} ({fill}). Its drift cannot be assessed.")

    # 6. impute with BASELINE medians/modes (remember which rows were touched: the
    #    domain classifier must not learn the artificial median spikes)
    imputed_mask = df[present].isna().any(axis=1).values
    imputed = []
    for c in present:
        n = int(df[c].isna().sum())
        if n:
            fill = stats["median"][c] if c in NUMERIC else stats["mode"][c]
            df[c] = df[c].fillna(fill)
            imputed.append(f"{c} {n:,} (-> {fill:g})")
    log.append("Step 6 - imputed with baseline medians/modes: " + ", ".join(imputed) + "." if imputed else "Step 6 - no missing values to impute.")

    # 8. target
    has_target = TARGET in df.columns
    if has_target:
        y = df[TARGET].map(lambda v: np.nan if pd.isna(v) else YES_NO.get(str(v).strip().lower(), np.nan))
        bad = int(y.isna().sum())
        df[TARGET] = y
        if bad:
            log.append(f"Step 8 - target '{TARGET}': {bad} row(s) without a valid 0/1 label are kept for scoring but excluded from the decay test.")
        has_target = int(y.notna().sum()) > 0
    if not has_target:
        log.append(f"Step 8 - no '{TARGET}' column: patients are scored and data drift is checked, but model decay cannot be tested.")

    # 9. exact duplicates
    n0 = len(df)
    df["_imputed"] = imputed_mask
    df = df.drop_duplicates(subset=[c for c in df.columns if c != "_imputed"])
    imputed_rows = [int(i) for i in np.flatnonzero(df["_imputed"].values)]
    df = df.drop(columns="_imputed")
    if n0 - len(df):
        log.append(f"Step 9 - removed {n0 - len(df):,} exact duplicate row(s).")
    else:
        log.append("Step 9 - no exact duplicates.")

    cols = FEATURES + ([TARGET] if has_target else [])
    df = df[cols].reset_index(drop=True)
    for c in CATEGORICAL:
        df[c] = df[c].astype(int)
    total_cells = max(1, sum(len(df) for c in NUMERIC if c not in missing_features))
    quality = {"rows_in": rows_in, "rows_out": len(df), "pct_missing_per_column": pct_missing,
               "n_out_of_range": n_oor, "n_out_of_range_total": int(sum(n_oor.values())),
               "pct_out_of_range": round(100 * sum(n_oor.values()) / total_cells, 3),
               "missing_features": missing_features, "has_target": bool(has_target),
               "imputed_rows": imputed_rows, "n_imputed_rows": len(imputed_rows)}
    log.append(f"Cleaning done: {len(df):,} rows x {len(FEATURES)} features ready for scoring.")
    return df, log, quality
