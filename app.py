"""Risk Drift Analyzer - Streamlit front end.

Upload a patient Risk Data CSV -> one button runs cleaning, scoring, the Legit Check
(data drift vs model decay) and builds the PDF report.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.cleaning import DataValidationError  # noqa: E402
from src.config import CONFIG, DATA_DIR, FEATURES, NUMERIC, SAMPLE_FILES, TARGET  # noqa: E402
from src.model import load_artifacts  # noqa: E402
from src.pipeline import STEPS, run_pipeline  # noqa: E402
from src.report import build_pdf  # noqa: E402

st.set_page_config(page_title="Risk Drift Analyzer", page_icon="🩺", layout="wide")
ACCENT = "#2563eb"
st.markdown(f"""<style>
.block-container{{padding-top:1.6rem;max-width:1180px}}
h1{{font-size:2rem!important;margin-bottom:.1rem}}
.pills{{display:flex;gap:.5rem;flex-wrap:wrap;margin:.6rem 0 1rem}}
.pill{{border-radius:999px;padding:.35rem .9rem;font-size:.85rem;font-weight:600;border:1px solid #e5e7eb;background:#f3f4f6;color:#9ca3af}}
.pill.active{{background:#eff6ff;border-color:{ACCENT};color:{ACCENT}}}
.pill.active::before{{content:"";display:inline-block;width:.55rem;height:.55rem;margin-right:.45rem;border:2px solid {ACCENT};border-right-color:transparent;border-radius:50%;animation:spin .8s linear infinite;vertical-align:-1px}}
.pill.done{{background:#ecfdf5;border-color:#10b981;color:#047857}}
.pill.done::before{{content:"✓ "}}
@keyframes spin{{to{{transform:rotate(360deg)}}}}
.card{{border:1px solid #e5e7eb;border-radius:12px;padding:.9rem 1rem;background:#fff}}
.card span{{display:block;font-size:.78rem;color:#6b7280;font-weight:600}} .card b{{font-size:1.45rem;color:#111827}} .card small{{color:#6b7280}}
.verdict{{border-radius:12px;padding:1rem 1.2rem;color:#fff;margin:.4rem 0 1rem}}
.verdict h3{{color:#fff!important;margin:0 0 .25rem;font-size:1.25rem}} .verdict p{{margin:0}}
div[data-testid="stFileUploaderDropzone"]{{border:2px dashed #93c5fd;background:#f8fbff;min-height:120px}}
@media (prefers-reduced-motion:reduce){{*{{animation:none!important}}}}
</style>""", unsafe_allow_html=True)
VCOL = {"STABLE": "#15803d", "DATA_DRIFT": "#d97706", "MODEL_DECAY": "#b91c1c", "DATA_DRIFT_AND_MODEL_DECAY": "#b91c1c", "INCONCLUSIVE_NO_LABELS": "#6b7280"}


@st.cache_resource(show_spinner="Loading the baseline model...")
def artifacts():
    return load_artifacts()   # trains the baseline on first run if artifacts/ is missing


ART = artifacts()
ss = st.session_state
ss.setdefault("stage", 0)        # 0 idle, 1 uploaded, 2 processing, 3 report ready

# ---------------- sidebar
with st.sidebar:
    st.header("About")
    st.write("Upload patient **Risk Data**. The app cleans it, scores every patient with a pre-trained logistic regression "
             "(statsmodels Logit), checks whether the population or the model changed (the **Legit Check**) and writes a PDF report.")
    st.caption(f"Baseline: {ART['stats']['n_train']:,} training patients, hold-out AUC {ART['stats']['auc_holdout']:.3f}.")
    st.subheader("Expected columns")
    st.code(", ".join(FEATURES) + f"\n(optional) {TARGET}", language=None)
    st.caption("Names are matched loosely (e.g. 'Systolic BP', 'sbp'). Missing values, units like '130 mmHg' and extra columns are handled.")
    st.subheader("Sample test files")
    for f, exp in SAMPLE_FILES.items():
        st.download_button(f"{f}  (expected: {exp})", (DATA_DIR / f).read_bytes(), file_name=f, mime="text/csv", key=f"dl_{f}", width="stretch")

# ---------------- header
st.title("Risk Drift Analyzer")
st.caption("Clean → score → Legit Check (data drift vs model decay) → PDF report.")


def pills_state(stage):
    # Uploading: done once a file is present; Processing: active while running, done after; Report Ready: done at the end
    cls = ["done" if stage >= 1 else "", "active" if stage == 2 else ("done" if stage >= 3 else ""), "done" if stage >= 3 else ""]
    return '<div class="pills">' + "".join(f'<span class="pill {c}">{n}</span>' for c, n in zip(cls, ["Uploading", "Processing", "Report Ready"])) + "</div>"


pill_box = st.empty()
up = st.file_uploader("Upload Risk Data (CSV)", type="csv")
if up is None:
    ss.stage = 0; ss.pop("results", None); ss.pop("pdf", None); ss.pop("fname", None)
elif ss.get("fname") != up.name + str(up.size):
    ss.stage = 1; ss.pop("results", None); ss.pop("pdf", None); ss.fname = up.name + str(up.size)
pill_box.markdown(pills_state(ss.stage), unsafe_allow_html=True)

go = st.button("Analyze & Generate Report", type="primary", disabled=up is None, width="stretch")
if go and up is not None:
    ss.stage = 2; pill_box.markdown(pills_state(2), unsafe_allow_html=True)
    problem = None
    with st.status("Processing...", expanded=True) as status:
        try:
            results, df, probs = run_pipeline(up.getvalue(), filename=up.name, progress=lambda s: st.write(f"• {s}..."))
            pdf = build_pdf(results)
            ss.results, ss.pdf, ss.df, ss.probs, ss.stage = results, pdf, df, probs, 3
            status.update(label="Report ready", state="complete", expanded=False)
        except DataValidationError as e:
            ss.stage = 1; status.update(label="This file cannot be analysed", state="error", expanded=False)
            problem = f"**Upload problem:** {e}"
        except Exception as e:  # noqa: BLE001 - never show a traceback to the user
            ss.stage = 1; status.update(label="Something went wrong", state="error", expanded=False)
            problem = f"The analysis stopped unexpectedly ({type(e).__name__}). Please check the file format and try again."
    if problem:   # shown OUTSIDE the collapsed status box, otherwise the user never sees it
        st.error(problem)
    pill_box.markdown(pills_state(ss.stage), unsafe_allow_html=True)

R = ss.get("results")
if R:
    d, pop, cl = R["drift"], R["population"], R["clinical"]
    st.markdown(f'<div class="verdict" style="background:{VCOL.get(d["verdict"], "#6b7280")}"><h3>Legitimacy Verdict: {d["verdict"].replace("_", " ")}'
                f'{" + DATA QUALITY ISSUE" if d["data_quality_issue"] else ""}</h3><p><b>{d["legit"]}.</b> {d["action"]}</p></div>', unsafe_allow_html=True)
    st.download_button("Download PDF Report", ss.pdf, file_name=R["filename"].rsplit(".", 1)[0] + "_risk_drift_report.pdf",
                       mime="application/pdf", type="primary", width="stretch")
    dec = d.get("decay") or {}
    cards = [("Rows analyzed", f"{R['rows']:,}", f"{R['quality']['rows_in']:,} rows uploaded"),
             ("Predicted high risk", f"{pop['pct_high_risk']:.1f}%", f"baseline {pop['pct_high_risk_baseline']:.1f}%"),
             ("Domain classifier AUC", f"{d['domain_auc']:.3f}", f"drift if > {CONFIG['domain_auc_drift']}"),
             ("AUC old vs refit", f"{dec['auc_old']:.3f} / {dec['auc_refit']:.3f}" if dec else "n/a", f"gain {dec['auc_gain']:+.3f}" if dec else "no outcome labels")]
    for col, (a, b, c) in zip(st.columns(4), cards):
        col.markdown(f'<div class="card"><span>{a}</span><b>{b}</b><br><small>{c}</small></div>', unsafe_allow_html=True)
    st.write("")
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Feature drift (PSI)")
        f = [x for x in d["features"] if x["psi"] is not None][::-1]
        fig, ax = plt.subplots(figsize=(6, 3.6))
        ax.barh([x["feature"] for x in f], [x["psi"] for x in f], color=["#b91c1c" if x["psi"] > CONFIG["psi_drift"] else "#d97706" if x["psi"] >= CONFIG["psi_watch"] else "#9ca3af" for x in f])
        for v in (CONFIG["psi_watch"], CONFIG["psi_drift"]):
            ax.axvline(v, ls="--", lw=.8, color="#6b7280")
        ax.set_xlabel("PSI  (0.10 watch, 0.25 drift)")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        st.pyplot(fig, clear_figure=True)
    with right:
        st.subheader("Baseline vs new distribution")
        feat = st.selectbox("Feature", [x["feature"] for x in d["features"] if x["psi"] is not None], key="feat")
        base = ART["baseline_sample"][feat]; new = ss.df[feat]
        fig, ax = plt.subplots(figsize=(6, 3.2))
        if feat in NUMERIC:
            bins = np.histogram_bin_edges(np.r_[base, new], bins=30)
            ax.hist(base, bins=bins, density=True, alpha=.55, color="#9ca3af", label="Baseline"); ax.hist(new, bins=bins, density=True, histtype="step", lw=2, color=ACCENT, label="Uploaded file"); ax.set_yticks([])
        else:
            lv = [0, 1]; x = np.arange(2)
            ax.bar(x - .2, [np.mean(base == v) for v in lv], .4, color="#9ca3af", label="Baseline"); ax.bar(x + .2, [np.mean(new == v) for v in lv], .4, color=ACCENT, label="Uploaded file")
            ax.set_xticks(x, ["F (0)", "M (1)"] if feat == "sex" else ["No (0)", "Yes (1)"])
        ax.legend(frameon=False, fontsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        st.pyplot(fig, clear_figure=True)
    st.subheader("Why this verdict")
    for x in d["reasons"]:
        st.markdown(f"- {x}")
    st.subheader("Top 3 risk factors")
    st.caption(f"Among high-risk patients; source: {cl['source']}." + (f" {cl['note']}" if cl.get("note") else ""))
    st.dataframe(pd.DataFrame([{"Risk factor": x["label"], "Odds ratio / unit": round(x["or_per_unit"], 3), "Odds ratio / 1 SD": round(x["or_per_sd"], 2),
                                "p-value": "<0.001" if (x["p_value"] or 1) < .001 else x["p_value"], "High-risk patients above threshold": f"{x['pct_high_risk_above_threshold']:.0f}% ({x['threshold']})",
                                "Recommended intervention": x["intervention"]} for x in cl["factors"]]), hide_index=True, width="stretch")
    st.caption(R["disclaimer"])
    with st.expander("Data cleaning log"):
        for x in R["log"]:
            st.markdown(f"- {x}")
elif up is None:
    st.info("Drag a CSV into the box above, or download a sample test file from the sidebar first.")
