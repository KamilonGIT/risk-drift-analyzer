# Risk Drift Analyzer

**Live app:** https://risk-drift-analyzer-kamil.streamlit.app

Upload a patient risk CSV and press **Analyze & Generate Report**. The app cleans the file, scores every patient with a
pre-trained logistic regression (statsmodels `Logit`), runs the **Legit Check** (is a change in risk *data drift* or
*model decay*?) and builds a PDF report (fpdf2) with a Clinical View and a Technical View.

> Decision-support POC on synthetic data. Not for clinical use.

## Run locally

```bash
pip install -r requirements.txt
python -m src.data_gen          # (optional) regenerate data/ - already committed
python -m src.model train       # (optional) retrain artifacts/ - already committed; prints fitted vs TRUE coefficients
streamlit run app.py
pytest                          # 16 tests: cleaning + expected verdict for every test file
python scripts/make_sample_reports.py   # PDFs for all test files -> out/
python scripts/false_alarm_rate.py      # 20 regenerated stable files -> false-alarm rate
```

## How the Legit Check works

| Gate | Question | Rule (all thresholds in `src/config.py`) |
|---|---|---|
| A. Data drift | Is the new population different? | any feature PSI > 0.25 **or** domain-classifier AUC > 0.70 (PSI 0.10-0.25 = watch) |
| B. Model decay | Do the old weights still fit? | Logit refit on the new data (5-fold out-of-fold) beats the old weights by > 0.03 AUC, **or** any coefficient shift \|z\| > 3, **or** calibration gap > 0.05 while feature PSI is low |
| C. Verdict | | STABLE, DATA_DRIFT, MODEL_DECAY, DATA_DRIFT_AND_MODEL_DECAY, INCONCLUSIVE_NO_LABELS (no outcome column); separate DATA_QUALITY_ISSUE flag |

An AUC drop alone is **not** treated as model decay: a different case mix changes AUC even when every weight is still
correct. The decisive test is whether a refit does meaningfully better, or whether the weights themselves changed.

## Repository layout

```
app.py                  Streamlit dashboard
src/config.py           schema, aliases, valid ranges, ALL thresholds
src/data_gen.py         synthetic data with known TRUE coefficients
src/cleaning.py         clean_data(df) -> (clean_df, log, quality)
src/model.py            baseline Logit: train, artifacts, score, coefficient table
src/drift.py            run_drift_check(): PSI, KS/chi-square, domain classifier, decay tests, verdict
src/clinical.py         top 3 risk factors, deterministic interventions
src/pipeline.py         runs the whole engine (used by the app and the scripts)
src/report.py           build_pdf(results) -> bytes (fpdf2)
artifacts/              trained model + baseline statistics (committed)
data/                   baseline + 4 test files with expected verdicts (committed)
tests/                  pytest suite
scripts/                sample reports, false-alarm test
```

## Deploy on Streamlit Community Cloud

1. Push this folder to a **public** GitHub repository (keep `artifacts/` and `data/`).
2. Go to <https://share.streamlit.io> and sign in with GitHub.
3. **Create app -> Deploy a public app from GitHub**: repository = this repo, branch = `main`, main file path = `app.py`.
4. **Advanced settings -> Python version: 3.11** (the pinned `requirements.txt` was tested on 3.11).
5. Click **Deploy**. The first build installs the packages (2-4 min); later visits wake the app in seconds.
6. Copy the `https://<name>.streamlit.app` URL into the top of this README and into PROCESS_LOG.txt.

### Works locally but fails on Cloud? The 5 most likely causes

| # | Symptom in the Cloud logs ("Manage app" -> logs) | Cause | Fix |
|---|---|---|---|
| 1 | `ModuleNotFoundError: No module named 'fpdf'` or `FPDF has no attribute 'table'` | `fpdf2` missing, or the old `fpdf` package installed instead | keep only `fpdf2==2.9.0` in requirements.txt |
| 2 | `ERROR: No matching distribution found for numpy==...` | Python version on Cloud does not match the pinned wheels | set Python 3.11 in Advanced settings (redeploy: delete and recreate the app to change it) |
| 3 | `FileNotFoundError: .../artifacts/coefficients.json` or the app retrains on every start | `artifacts/` or `data/` not pushed (ignored or not uploaded) | commit both folders; paths use `Path(__file__)` so the working directory does not matter |
| 4 | `TclError` / `no display name` from matplotlib | GUI backend on a headless server | `matplotlib.use("Agg")` before `import matplotlib.pyplot` (done in app.py and report.py) |
| 5 | App restarts / "Oh no" during analysis of a big file | memory or upload limit (1 GB RAM on the free tier) | keep files under `maxUploadSize` (50 MB in `.streamlit/config.toml`); the pipeline samples for the domain classifier |
