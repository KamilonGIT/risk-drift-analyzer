"""PDF report built on the fly with fpdf2: build_pdf(results) -> bytes.

Everything printed comes from `results`; nothing is hard-coded. Unicode safety:
the core Helvetica font is Latin-1 only, so every string passes through sanitize().
"""
import io

import matplotlib
matplotlib.use("Agg")  # must be set before pyplot is imported (no display on servers)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from fpdf import FPDF  # noqa: E402  (pip package "fpdf2")
from fpdf.enums import XPos, YPos  # noqa: E402
from fpdf.fonts import FontFace  # noqa: E402

COLORS = {"STABLE": (22, 128, 61), "DATA_DRIFT": (217, 119, 6), "MODEL_DECAY": (185, 28, 28),
          "DATA_DRIFT_AND_MODEL_DECAY": (185, 28, 28), "INCONCLUSIVE_NO_LABELS": (107, 114, 128)}
REPL = {"\u2014": "-", "\u2013": "-", "\u2265": ">=", "\u2264": "<=", "\u00d7": "x", "\u2019": "'", "\u2018": "'",
        "\u201c": '"', "\u201d": '"', "\u2192": "->", "\u2026": "...", "\u00b1": "+/-", "\u2212": "-", "\u2022": "-"}


def sanitize(t):
    t = str(t)
    for k, v in REPL.items():
        t = t.replace(k, v)
    return t.encode("latin-1", "replace").decode("latin-1")


def pfmt(p):
    if p is None:
        return "n/a"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def _png(fig):
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=170, bbox_inches="tight"); plt.close(fig); buf.seek(0); return buf


def psi_chart(features, cfg):
    f = [x for x in features if x["psi"] is not None][::-1]
    fig, ax = plt.subplots(figsize=(7, 0.34 * len(f) + 0.9))
    col = ["#b91c1c" if x["psi"] > cfg["psi_drift"] else "#d97706" if x["psi"] >= cfg["psi_watch"] else "#9ca3af" for x in f]
    ax.barh([x["feature"] for x in f], [x["psi"] for x in f], color=col, height=0.6)
    for y, x in enumerate(f):
        ax.text(x["psi"], y, f"  {x['psi']:.3f}", va="center", fontsize=8)
    for v, lab in [(cfg["psi_watch"], "watch 0.10"), (cfg["psi_drift"], "drift 0.25")]:
        ax.axvline(v, color="#6b7280", ls="--", lw=0.8); ax.text(v, len(f) - 0.4, lab, fontsize=7, color="#6b7280", ha="center")
    ax.set_xlim(0, max(max(x["psi"] for x in f) * 1.25, cfg["psi_drift"] * 1.4)); ax.set_xlabel("Population Stability Index (new vs baseline)")
    ax.set_title("Feature drift (PSI)", loc="left", fontsize=10, fontweight="bold")
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    return _png(fig)


def dist_chart(plot):
    feats = list(plot)
    fig, axes = plt.subplots(1, len(feats), figsize=(7, 2.4))
    for ax, f in zip(np.atleast_1d(axes), feats):
        b, n = np.asarray(plot[f]["baseline"]), np.asarray(plot[f]["new"])
        if plot[f]["numeric"]:
            bins = np.histogram_bin_edges(np.r_[b, n], bins=25)
            ax.hist(b, bins=bins, density=True, alpha=0.55, color="#9ca3af", label="Baseline")
            ax.hist(n, bins=bins, density=True, histtype="step", lw=1.8, color="#2563eb", label="New file")
            ax.set_yticks([])
        else:
            lv = sorted(set(b) | set(n)); x = np.arange(len(lv))
            ax.bar(x - .2, [np.mean(b == v) for v in lv], .4, color="#9ca3af", label="Baseline")
            ax.bar(x + .2, [np.mean(n == v) for v in lv], .4, color="#2563eb", label="New file"); ax.set_xticks(x, [str(int(v)) for v in lv])
        ax.set_title(f, fontsize=9, loc="left", fontweight="bold")
        for s in ("top", "right"): ax.spines[s].set_visible(False)
    np.atleast_1d(axes)[0].legend(fontsize=7, frameon=False)
    return _png(fig)


class Report(FPDF):
    def __init__(self, meta):
        super().__init__(format="Letter"); self.meta = meta
        self.set_auto_page_break(True, margin=16); self.set_margins(16, 14, 16)

    def footer(self):
        self.set_y(-12); self.set_font("Helvetica", "", 7.5); self.set_text_color(120, 120, 120)
        self.cell(0, 5, sanitize(f"Risk Drift Analyzer | {self.meta} | page {self.page_no()}"), align="C")

    def head(self, text, size=13, top=4):
        self.ln(top); self.set_font("Helvetica", "B", size); self.set_text_color(15, 23, 42)
        self.cell(0, 7, sanitize(text), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    def p(self, text, size=9.5, color=(31, 41, 55), style=""):
        self.set_font("Helvetica", style, size); self.set_text_color(*color)
        self.multi_cell(0, 4.8, sanitize(text), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    def bullets(self, items, size=8.8):
        self.set_font("Helvetica", "", size); self.set_text_color(31, 41, 55)
        for it in items:
            self.set_x(self.l_margin); self.multi_cell(0, 4.4, sanitize("- " + it), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    def grid(self, header, rows, widths, size=8):
        self.set_font("Helvetica", "", size); self.set_text_color(31, 41, 55)
        self.set_fill_color(246, 247, 249)   # reset: zebra rows otherwise inherit the last fill (e.g. the red verdict box)
        with self.table(col_widths=widths, text_align="LEFT", line_height=4.6, first_row_as_headings=True,
                        headings_style=FontFace(emphasis="BOLD", fill_color=(226, 232, 240)), borders_layout="SINGLE_TOP_LINE", cell_fill_color=(246, 247, 249), cell_fill_mode="ROWS") as t:
            for r in [header] + rows:
                row = t.row()
                for c in r:
                    row.cell(sanitize(c))
        self.ln(2)


def build_pdf(results):
    r, d, cl = results, results["drift"], results["clinical"]
    pdf = Report(f"{r['filename']} | {r['timestamp']}"); pdf.add_page()
    # ---- page 1: title + verdict
    pdf.set_font("Helvetica", "B", 18); pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 9, "Risk Drift Analyzer - Legitimacy Report", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.p(f"Generated {r['timestamp']}  |  File: {r['filename']}  |  Rows analyzed: {r['rows']:,}", size=9, color=(90, 90, 90))
    pdf.ln(3)
    col = COLORS.get(d["verdict"], (107, 114, 128))
    pdf.set_fill_color(*col); pdf.set_text_color(255, 255, 255); pdf.set_font("Helvetica", "B", 14)
    pdf.multi_cell(0, 9, sanitize(f"  LEGITIMACY VERDICT: {d['verdict'].replace('_', ' ')}" + ("  +  DATA QUALITY ISSUE" if d["data_quality_issue"] else "")),
                   fill=True, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 9.5)
    pdf.multi_cell(0, 5.2, sanitize(f"  {d['legit']}. Recommended action: {d['action']}"), fill=True, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_text_color(31, 41, 55)
    # ---- clinical view
    pdf.head("Clinical View", 14, 5)
    pop = r["population"]
    if pop:
        pdf.p(f"{pop['pct_high_risk']:.1f}% of the {pop['n_patients']:,} patients have a predicted risk of 50% or more "
              f"(baseline population: {pop['pct_high_risk_baseline']:.1f}%). Mean predicted risk {pop['mean_risk']:.1%} vs {pop['mean_risk_baseline']:.1%} at baseline.")
    pdf.p(f"Top {len(cl['factors'])} risk factors among high-risk patients (source: {cl['source']}). "
          "Ranked by average contribution to the risk score; only statistically significant factors (p < 0.05)." + (f" {cl['note']}" if cl.get("note") else ""), size=8.5, color=(90, 90, 90))
    pdf.ln(1)
    rows = [[f"{i}. {f['label']}", f"{f['or_per_unit']:.3f}", f"{f['or_per_sd']:.2f}", pfmt(f["p_value"]),
             f"{f['pct_high_risk_above_threshold']:.0f}% ({f['threshold']})", f["intervention"]] for i, f in enumerate(cl["factors"], 1)]
    pdf.grid(["Risk factor", "OR / unit", "OR / 1 SD", "p", "High-risk pts above threshold", "Recommended intervention"], rows, (34, 15, 15, 13, 30, 76))
    pdf.p(r["disclaimer"], size=8.5, color=(185, 28, 28), style="I")
    # ---- technical view
    pdf.add_page(); pdf.head("Technical View", 14, 0)
    pdf.head("1. Data cleaning log", 11, 1); pdf.bullets(r["log"])
    q = r["quality"]
    pdf.p(f"Quality: rows in {q['rows_in']:,} -> rows out {q['rows_out']:,}; out-of-range values {q['n_out_of_range_total']} ({q['pct_out_of_range']:.2f}%); "
          f"absent features: {', '.join(q['missing_features']) or 'none'}; outcome column: {'yes' if q['has_target'] else 'no'}.", size=8.5)
    pdf.head("2. Legitimacy Verdict - reasons", 11); pdf.bullets(d["reasons"])
    c = r["config"]
    pdf.p(f"Logic gate: DATA DRIFT if any feature PSI > {c['psi_drift']} or domain-classifier AUC > {c['domain_auc_drift']}. MODEL DECAY if a Logit refit on the new "
          f"data (5-fold out-of-fold) beats the old weights by > {c['refit_auc_gain']} AUC, any coefficient shift |z| > {c['coef_z_flag']}, or the calibration gap "
          f"> {c['calibration_gap']} while feature PSI is low. An AUC drop alone is not treated as decay, because a different case mix changes AUC even when the weights are right.", size=8, color=(90, 90, 90))
    pdf.head("3. Data drift", 11)
    pdf.grid(["Feature", "PSI", "Test", "p-value", "Status", "Baseline mean", "New mean"],
             [[f["feature"], "n/a" if f["psi"] is None else f"{f['psi']:.3f}", f["test"], pfmt(f["p_value"]), f["status"],
               f"{f['baseline_mean']:.2f}", "n/a" if f["new_mean"] is None else f"{f['new_mean']:.2f}"] for f in d["features"]],
             (44, 18, 16, 20, 20, 32, 32))
    pdf.p(f"Domain classifier AUC: {d['domain_auc']:.3f} (0.5 = indistinguishable, > {c['domain_auc_drift']} = clear shift). "
          f"Prediction drift (PSI of predicted probabilities vs baseline hold-out): {d['prediction_psi']:.3f}.", size=9)
    pdf.image(psi_chart(d["features"], c), w=150)
    if r["plot"]:
        pdf.p("Baseline vs new distribution for the two most drifted features:", size=8.5, color=(90, 90, 90)); pdf.image(dist_chart(r["plot"]), w=178)
    pdf.head("4. Model performance and decay", 11)
    dec = d.get("decay")
    if dec:
        b = r["baseline"]
        pdf.grid(["Metric", "Baseline hold-out", "New data"],
                 [["AUC, old weights (AUC_old)", f"{b['auc_holdout']:.3f}", f"{dec['auc_old']:.3f}"],
                  ["AUC, Logit refit on new data, 5-fold OOF (AUC_refit)", "-", f"{dec['auc_refit']:.3f}  (gain {dec['auc_gain']:+.3f})"],
                  ["Brier score, old weights", f"{b['brier_holdout']:.3f}", f"{dec['brier_old']:.3f}"],
                  ["Observed high-risk rate / mean predicted", f"{b['prevalence']:.1%}", f"{dec['observed_rate']:.1%} / {dec['mean_predicted']:.1%} (gap {dec['calibration_gap']:.3f})"],
                  ["Labelled rows (positives)", f"{b['n_train']:,} (train)", f"{dec['n_labeled']:,} ({dec['positives']:,})"]], (80, 40, 62))
        pdf.p("Coefficient shift z-tests: z = (b_new - b_old) / sqrt(se_new^2 + se_old^2); |z| > 3 flags a changed weight.", size=8.5, color=(90, 90, 90))
        pdf.grid(["Feature", "b_old", "b_new", "z", "Flag"],
                 [[z["feature"], f"{z['coef_old']:+.4f}", f"{z['coef_new']:+.4f}", "n/a" if z["z"] is None else f"{z['z']:+.2f}", "CHANGED" if z["flag"] else ""] for z in dec["coef_shift"]],
                 (60, 30, 30, 30, 32))
    else:
        pdf.p("Model decay not tested: " + next((x for x in d["reasons"] if "label" in x.lower()), "insufficient labels."), size=9)
    pdf.head("5. Baseline model - coefficients and p-values (statsmodels Logit)", 11)
    pdf.grid(["Term", "Coef.", "Odds ratio", "95% CI (OR)", "p-value"],
             [[t["feature"], f"{t['coef']:+.4f}", f"{t['odds_ratio']:.4f}", "n/a" if t["ci_low"] is None else f"{t['ci_low']:.3f} - {t['ci_high']:.3f}", pfmt(t["p_value"])]
              for t in r["coef_table"]], (56, 30, 30, 44, 22))
    if d.get("errors"):
        pdf.head("Pipeline warnings", 11); pdf.bullets(d["errors"])
    return bytes(pdf.output())
