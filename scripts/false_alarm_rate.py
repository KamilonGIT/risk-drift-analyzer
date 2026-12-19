"""Regenerate test_stable.csv with 20 different seeds and report how often the verdict is NOT 'STABLE'.

Run: python scripts/false_alarm_rate.py
"""
import collections
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.cleaning import clean_data  # noqa: E402
from src.data_gen import make_dataset  # noqa: E402
from src.drift import run_drift_check  # noqa: E402

N = 20
verdicts, rows = collections.Counter(), []
for seed in range(1000, 1000 + N):
    df = make_dataset(1500, np.random.default_rng(seed))            # same population, same TRUE coefficients
    clean, log, q = clean_data(df)
    r = run_drift_check(clean, q, log)
    d = r["decay"]
    verdicts[r["verdict"]] += 1
    rows.append((seed, r["verdict"], r["max_psi"], r["domain_auc"], d["auc_gain"], d["max_abs_z"], d["calibration_gap"]))
print(f"{'seed':>5} {'verdict':12s} {'maxPSI':>7} {'domAUC':>7} {'AUCgain':>8} {'max|z|':>7} {'calib':>6}")
for s, v, p, a, g, z, c in rows:
    print(f"{s:5d} {v:12s} {p:7.3f} {a:7.3f} {g:+8.3f} {z:7.2f} {c:6.3f}")
fa = N - verdicts["STABLE"]
print(f"\nVerdicts: {dict(verdicts)}  ->  false-alarm rate {fa}/{N} = {100 * fa / N:.0f}%")
print(f"Max over seeds: PSI {max(r[2] for r in rows):.3f}, domain AUC {max(r[3] for r in rows):.3f}, AUC gain {max(r[4] for r in rows):+.3f}, |z| {max(r[5] for r in rows):.2f}, calib gap {max(r[6] for r in rows):.3f}")
