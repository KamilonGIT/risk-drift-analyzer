"""Write a PDF report for every test file in data/ into out/.  Run: python scripts/make_sample_reports.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DATA_DIR, OUT_DIR, SAMPLE_FILES  # noqa: E402
from src.pipeline import run_pipeline  # noqa: E402
from src.report import build_pdf  # noqa: E402

OUT_DIR.mkdir(exist_ok=True)
for name in SAMPLE_FILES:
    results, _, _ = run_pipeline(DATA_DIR / name, filename=name)
    out = OUT_DIR / name.replace(".csv", "_report.pdf")
    out.write_bytes(build_pdf(results))
    print(f"{name:24s} -> {out.name:32s} verdict={results['drift']['verdict']}")
