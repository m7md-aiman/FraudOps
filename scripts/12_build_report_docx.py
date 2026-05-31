"""Build reports/FraudOps_Report.docx — polished academic format.

Reads structured content defined in this file (not the markdown — markdown
parsing loses too much fidelity for the styling we want). Re-run any time
the content changes.

Document layout:
  - Cover page (title, subtitle, author, university, course, date) with
    vertical centering
  - Auto-updating Table of Contents (Word user presses F9 to refresh)
  - Numbered sections (1., 1.1, etc.) via custom Heading styles
  - Banded-row tables with header shading
  - Monospace code blocks
  - Page numbers in footer
  - Document title in header

Edit STUDENT_NUMBER + AUTHOR_NAME below if either changes.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

# ---------------------------------------------------------------------------
# Document metadata — edit these if name/number changes.
# ---------------------------------------------------------------------------
AUTHOR_NAME = "Mohamed Alkhozendar"
STUDENT_NUMBER = "STUDENT_NUMBER_HERE"  # replace in Word after generation
COURSE_CODE = "AIN-3009"
COURSE_NAME = "Artificial Intelligence Engineering"
UNIVERSITY = "Bahçeşehir University"
PROJECT_TITLE = "FraudOps"
PROJECT_SUBTITLE = "An End-to-End MLOps System for Credit Card Fraud Detection"
SUBMISSION_DATE = date(2026, 6, 8)
REPO_URL = "https://github.com/m7md-aiman/fraudops"
LIVE_API = "http://fraudops-m7md-2026.francecentral.azurecontainer.io:8000"

OUT_PATH = Path("reports/FraudOps_Report.docx")


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------
def _set_cell_shading(cell, fill_hex: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill_hex)
    tc_pr.append(shd)


def _add_page_number_field(paragraph) -> None:
    run = paragraph.add_run()
    fld_char_begin = OxmlElement("w:fldChar"); fld_char_begin.set(qn("w:fldCharType"), "begin")
    instr_text = OxmlElement("w:instrText"); instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = "PAGE"
    fld_char_end = OxmlElement("w:fldChar"); fld_char_end.set(qn("w:fldCharType"), "end")
    run._r.extend([fld_char_begin, instr_text, fld_char_end])


def _add_toc_field(paragraph) -> None:
    """Word TOC field. User must press F9 in Word to populate it."""
    run = paragraph.add_run()
    fld_char_begin = OxmlElement("w:fldChar"); fld_char_begin.set(qn("w:fldCharType"), "begin")
    instr_text = OxmlElement("w:instrText"); instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = r'TOC \o "1-3" \h \z \u'
    fld_char_sep = OxmlElement("w:fldChar"); fld_char_sep.set(qn("w:fldCharType"), "separate")
    placeholder = OxmlElement("w:t"); placeholder.text = "Right-click → Update Field to populate this table of contents."
    placeholder_run = OxmlElement("w:r"); placeholder_run.append(placeholder)
    fld_char_end = OxmlElement("w:fldChar"); fld_char_end.set(qn("w:fldCharType"), "end")
    run._r.extend([fld_char_begin, instr_text, fld_char_sep])
    paragraph._p.append(placeholder_run)
    final_run = paragraph.add_run()
    final_run._r.append(fld_char_end)


# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
def configure_styles(doc: Document) -> None:
    styles = doc.styles

    # Body text.
    body = styles["Normal"]
    body.font.name = "Calibri"
    body.font.size = Pt(11)
    body.paragraph_format.space_after = Pt(8)
    body.paragraph_format.line_spacing = 1.25

    # Headings.
    for level, size, color in [(1, 20, "0B3D91"), (2, 15, "0B3D91"), (3, 12, "0B3D91")]:
        h = styles[f"Heading {level}"]
        h.font.name = "Calibri"
        h.font.size = Pt(size)
        h.font.bold = True
        h.font.color.rgb = RGBColor.from_string(color)
        h.paragraph_format.space_before = Pt(18 if level == 1 else 12)
        h.paragraph_format.space_after = Pt(6)
        h.paragraph_format.keep_with_next = True

    # Code block style.
    if "FraudOpsCode" not in styles:
        code = styles.add_style("FraudOpsCode", WD_STYLE_TYPE.PARAGRAPH)
        code.base_style = styles["Normal"]
        code.font.name = "Consolas"
        code.font.size = Pt(9.5)
        code.paragraph_format.space_after = Pt(0)
        code.paragraph_format.line_spacing = 1.1
        code.paragraph_format.left_indent = Cm(0.5)


def add_header_footer(doc: Document) -> None:
    section = doc.sections[0]
    # Skip header/footer on the cover page (first page different).
    section.different_first_page_header_footer = True

    # Body-page header: project title, right-aligned, smaller font.
    header = section.header
    p = header.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = p.add_run(f"{PROJECT_TITLE} — {COURSE_CODE}")
    run.font.size = Pt(9); run.font.italic = True
    run.font.color.rgb = RGBColor(0x55, 0x55, 0x55)

    # Body-page footer: centered "Page X".
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("Page "); run.font.size = Pt(9)
    _add_page_number_field(p)


# ---------------------------------------------------------------------------
# Content builders
# ---------------------------------------------------------------------------
def add_cover_page(doc: Document) -> None:
    section = doc.sections[0]
    section.top_margin = Cm(2.5); section.bottom_margin = Cm(2.5)
    section.left_margin = Cm(2.5); section.right_margin = Cm(2.5)

    # Vertical spacing on the cover — give it some breathing room.
    for _ in range(4):
        doc.add_paragraph()

    # University.
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(UNIVERSITY)
    run.font.size = Pt(14); run.font.bold = True
    run.font.color.rgb = RGBColor(0x55, 0x55, 0x55)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(f"{COURSE_CODE} — {COURSE_NAME}")
    run.font.size = Pt(12); run.font.italic = True
    run.font.color.rgb = RGBColor(0x55, 0x55, 0x55)

    for _ in range(3):
        doc.add_paragraph()

    # Title.
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(PROJECT_TITLE)
    run.font.size = Pt(36); run.font.bold = True
    run.font.color.rgb = RGBColor.from_string("0B3D91")

    # Subtitle.
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(PROJECT_SUBTITLE)
    run.font.size = Pt(16); run.font.italic = True
    run.font.color.rgb = RGBColor(0x40, 0x40, 0x40)

    for _ in range(6):
        doc.add_paragraph()

    # Author + student number.
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(AUTHOR_NAME); run.font.size = Pt(14); run.font.bold = True

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(f"Student number: {STUDENT_NUMBER}")
    run.font.size = Pt(11)
    run.font.color.rgb = RGBColor(0x55, 0x55, 0x55)

    # Date.
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(SUBMISSION_DATE.strftime("%B %Y"))
    run.font.size = Pt(11)

    # Repo + API at the bottom (italic, smaller).
    for _ in range(2):
        doc.add_paragraph()
    for label, link in [("Repository", REPO_URL), ("Live API", LIVE_API)]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(f"{label}: ")
        run.font.size = Pt(9); run.font.bold = True
        run.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
        run = p.add_run(link)
        run.font.size = Pt(9); run.font.italic = True
        run.font.color.rgb = RGBColor(0x55, 0x55, 0x55)

    # Page break to start the report proper.
    doc.add_page_break()


def add_toc_page(doc: Document) -> None:
    h = doc.add_paragraph()
    h.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = h.add_run("Table of Contents")
    run.font.size = Pt(20); run.font.bold = True
    run.font.color.rgb = RGBColor.from_string("0B3D91")

    p = doc.add_paragraph()
    _add_toc_field(p)

    doc.add_page_break()


def add_paragraph(doc: Document, text: str) -> None:
    """Add a body paragraph. Supports inline **bold** and `code` markdown."""
    p = doc.add_paragraph()
    parts = []
    buf = ""
    i = 0
    while i < len(text):
        if text[i:i+2] == "**":
            if buf: parts.append(("plain", buf)); buf = ""
            end = text.find("**", i+2)
            parts.append(("bold", text[i+2:end])); i = end + 2
        elif text[i] == "`":
            if buf: parts.append(("plain", buf)); buf = ""
            end = text.find("`", i+1)
            parts.append(("code", text[i+1:end])); i = end + 1
        else:
            buf += text[i]; i += 1
    if buf: parts.append(("plain", buf))

    for kind, value in parts:
        run = p.add_run(value)
        if kind == "bold":
            run.font.bold = True
        elif kind == "code":
            run.font.name = "Consolas"
            run.font.size = Pt(10)


def add_bullet_list(doc: Document, items: list[str]) -> None:
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        p.add_run(item)


def add_numbered_list(doc: Document, items: list[str]) -> None:
    for item in items:
        p = doc.add_paragraph(style="List Number")
        p.add_run(item)


def add_table(doc: Document, headers: list[str], rows: list[list[str]],
              col_widths_cm: list[float] | None = None) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Light Grid Accent 1"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    # Header row.
    header_row = table.rows[0]
    for i, txt in enumerate(headers):
        cell = header_row.cells[i]
        cell.text = ""
        p = cell.paragraphs[0]
        run = p.add_run(txt); run.font.bold = True
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF); run.font.size = Pt(10)
        _set_cell_shading(cell, "0B3D91")
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER

    # Body rows with banding.
    for r_idx, row in enumerate(rows):
        row_cells = table.rows[r_idx + 1].cells
        for c_idx, value in enumerate(row):
            cell = row_cells[c_idx]
            cell.text = ""
            run = cell.paragraphs[0].add_run(str(value))
            run.font.size = Pt(10)
            if r_idx % 2 == 0:
                _set_cell_shading(cell, "F0F4FA")
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER

    if col_widths_cm is not None:
        for i, w in enumerate(col_widths_cm):
            for row in table.rows:
                row.cells[i].width = Cm(w)

    doc.add_paragraph()  # spacer after table


def add_code_block(doc: Document, code: str) -> None:
    for line in code.splitlines():
        p = doc.add_paragraph(line.rstrip(), style="FraudOpsCode")
        _set_cell_shading_paragraph(p, "F4F4F4")
    doc.add_paragraph()


def _set_cell_shading_paragraph(paragraph, fill_hex: str) -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill_hex)
    p_pr.append(shd)


def h1(doc, text): doc.add_heading(text, level=1)
def h2(doc, text): doc.add_heading(text, level=2)
def h3(doc, text): doc.add_heading(text, level=3)


# ---------------------------------------------------------------------------
# Content — mirrors reports/report.md but structured for docx fidelity.
# ---------------------------------------------------------------------------
def build_report(doc: Document) -> None:
    # ---- 1. Executive summary --------------------------------------------
    h1(doc, "1. Executive Summary")
    add_paragraph(doc,
        "FraudOps is a binary classifier for credit-card fraud detection "
        "wrapped in a full MLflow-driven MLOps lifecycle. The dataset is "
        "Kaggle's *Credit Card Fraud Detection* (ULB), 284,807 transactions "
        "with 0.172 % positives — a class imbalance severe enough to break "
        "naive accuracy metrics and make the monitoring story interesting.")
    add_paragraph(doc,
        "The champion model is a Logistic Regression with "
        "`class_weight='balanced'` serving at **PR-AUC 0.873** and "
        "**recall 0.794 at precision ≥ 0.9** on the held-out time slice. "
        "It is registered as `fraudops-classifier v2 @ Production` in MLflow, "
        "served from Azure Container Instances behind a public IP, and "
        "monitored by per-window Evidently drift reports.")
    add_paragraph(doc,
        "Both deliverables — the classifier and the MLOps lifecycle around "
        "it — were completed in the 12-day window (May 27 – June 7, 2026). "
        "The lifecycle deliverable was the higher-weighted one per the brief, "
        "and the project deliberately stopped chasing extra decimal points "
        "on PR-AUC to protect time for the report and presentation.")

    # ---- 2. Problem and dataset ------------------------------------------
    h1(doc, "2. Problem and Dataset")
    h2(doc, "2.1 Business problem")
    add_paragraph(doc,
        "A bank must decide in real time, for each card swipe, whether to "
        "authorize the transaction or block it as suspected fraud. False "
        "negatives cost the bank money via chargebacks; false positives "
        "cost goodwill via legitimate transactions being declined.")

    h2(doc, "2.2 Dataset")
    add_paragraph(doc,
        "Kaggle dataset `mlg-ulb/creditcardfraud`, summarized below.")
    add_table(doc,
        headers=["Property", "Value"],
        rows=[
            ["Rows", "284,807"],
            ["Positives (fraud)", "492"],
            ["Positive rate", "0.172 %"],
            ["Time range", "2 days of European cardholder transactions, Sept 2013"],
            ["Features", "Time, Amount, V1–V28 (PCA-anonymized for privacy)"],
            ["Target", "Class (0 = legitimate, 1 = fraud)"],
        ],
        col_widths_cm=[5, 11])

    add_paragraph(doc,
        "**Limitation acknowledged up front.** The V1..V28 columns are PCA "
        "projections of the bank's original features. A model can still "
        "learn from them, but it cannot produce a human-readable explanation "
        "of any individual prediction. A real production system would either "
        "preserve original features behind appropriate privacy controls or "
        "layer a separate rules engine on top of the score (see Section 9).")

    # ---- 3. Methodology ---------------------------------------------------
    h1(doc, "3. Methodology")
    h2(doc, "3.1 Train and holdout discipline")
    add_paragraph(doc,
        "Every split in this project is **chronological**, not random. The "
        "dataset has a Time column, and random splits leak future transactions "
        "into the training set, overstating how the model will perform on "
        "tomorrow's data.")
    add_table(doc,
        headers=["Split", "Bound", "Rows", "Positives", "Pos. rate"],
        rows=[
            ["Train half", "first 60 % by Time", "170,884", "360", "0.211 %"],
            ["Stream half", "remaining 40 %", "113,923", "132", "0.116 %"],
        ])
    add_paragraph(doc,
        "Within the train half, a further chronological 80 / 20 split "
        "produced the *train-era holdout* used for all metric reporting up "
        "to Day 8. The stream half was kept pristine for Day 8 monitoring "
        "and Day 9 v2 retraining. The fraud rate halving between halves is "
        "itself a real **label drift signal** that the monitoring story "
        "exploits — no synthetic perturbation needed.")

    h2(doc, "3.2 Metric choice")
    add_paragraph(doc,
        "The headline metric is **PR-AUC** (average precision), not ROC-AUC. "
        "With 0.172 % positives, a model that predicts \"legit\" for every "
        "transaction scores 99.83 % accuracy and ROC-AUC near 0.97 — yet "
        "catches zero criminals. PR-AUC stays honest under severe imbalance.")
    add_paragraph(doc,
        "The reported *operational* metric is **recall at precision ≥ 0.9**: "
        "\"how many real frauds can we catch while keeping the false-alarm "
        "rate below the investigator's pain threshold?\" This is what a fraud "
        "team actually optimizes, and what we tune the decision threshold "
        "against.")

    h2(doc, "3.3 Imbalance handling")
    add_table(doc,
        headers=["Strategy", "Where used", "Rationale"],
        rows=[
            ["class_weight='balanced'", "Logistic Regression", "Simplest; no synthetic samples; baseline to beat"],
            ["scale_pos_weight = n_neg/n_pos", "XGBoost, LightGBM", "Standard knob for boosted trees"],
            ["SMOTE oversampling", "XGBoost (comparison only)", "Test whether synthetic minority interpolation helps"],
        ],
        col_widths_cm=[5, 5, 6])
    add_paragraph(doc,
        "SMOTE lost decisively (see Section 5.4) and was rejected. We ship "
        "the simpler class-weight / scale-pos-weight approach.")

    # ---- 4. Pipeline architecture ----------------------------------------
    h1(doc, "4. Pipeline Architecture")
    add_paragraph(doc,
        "Code is laid out as a single `fraudops` Python package under `src/`, "
        "with thin orchestrator scripts under `scripts/` (one per day's "
        "workflow). The high-level data flow is:")
    add_code_block(doc, r"""                              Engineer's laptop
                          ───────────────────
Kaggle CSV  ─►  data/raw/  ─►  chronological split  ─►  train.parquet
                                                   └─►  stream.parquet
                                                              │
          ┌───────────────────────────────────────────────────┘
          ▼
training/  ─►  baseline (LR / RF / LGBM / XGB) ─┐
tune/      ─►  Hyperopt (60 trials)             │
threshold/ ─►  recall-at-precision tuning       │   MLflow tracking
                                               ├──►  sqlite:///mlflow.db
registry/  ─►  v1 None → Staging → Production   │   + ./mlruns/ artifacts
          ─►  v2 promoted, v1 → Archived       │
                                               │
monitoring/ ─► replay stream/ in 4 windows    ─┘
              Evidently HTML + perf metrics

serving/api.py    /health  /metadata  /predict
   loaders:  registry (local dev)  | local (cloud)

                              Azure for Students
                          ────────────────────
scripts/11 export  ─►  model_artifacts/  ─►  Docker build
                                          ─►  ACR (acrfraudops2026)
                                          ─►  ACI public IP serving v2""")

    # ---- 5. Modelling results --------------------------------------------
    h1(doc, "5. Modelling Results")
    h2(doc, "5.1 Baseline comparison (Days 2–3)")
    add_paragraph(doc,
        "All four models share the same time-based 80/20 holdout from "
        "train.parquet.")
    add_table(doc,
        headers=["Model", "PR-AUC", "ROC-AUC", "recall@P≥0.9", "F1@0.5"],
        rows=[
            ["Logistic Regression (balanced)", "0.873", "0.978", "0.794", "0.130 †"],
            ["Random Forest", "0.831", "0.980", "0.825", "0.851"],
            ["LightGBM (baseline, fixed)", "0.756", "0.958", "0.680", "0.747"],
            ["XGBoost (baseline)", "0.844", "0.989", "0.794", "0.804"],
        ])
    add_paragraph(doc,
        "† LogReg's F1@0.5 is intentionally low — `class_weight='balanced'` "
        "shifts the decision boundary so 0.5 is no longer the optimal "
        "threshold. Threshold tuning (Section 5.4) recovers it.")

    h2(doc, "5.2 The LightGBM imbalance bug — viva-defensible debugging")
    add_paragraph(doc,
        "The initial LightGBM baseline achieved **PR-AUC 0.07** while "
        "ROC-AUC was 0.87 — a model that ranks positives moderately but "
        "is dominated by false positives at the top of its ranking. Three "
        "attempts, root-cause analysis, fix:")
    add_table(doc,
        headers=["Attempt", "Configuration", "PR-AUC"],
        rows=[
            ["1", "is_unbalance=True, default min_child_samples=20", "0.07"],
            ["2", "scale_pos_weight=519, default boost_from_average=True", "0.03"],
            ["3 (fix)", "scale_pos_weight=519, boost_from_average=False, min_child_samples=1", "0.76"],
        ],
        col_widths_cm=[2, 11, 3])
    add_paragraph(doc,
        "**Root cause.** With 0.18 % positives, `boost_from_average=True` "
        "initializes log-odds at approximately −6. Any positive-class "
        "reweighting (factor 519) then blows up gradient updates beyond what "
        "the optimizer can recover. Disabling `boost_from_average` and "
        "allowing 1-sample leaves recovers normal learning.")
    add_paragraph(doc,
        "The fix is documented in `scripts/02_train_tree_baselines.py` and "
        "the two broken runs were deleted from MLflow once the cause was "
        "understood.")

    h2(doc, "5.3 Hyperopt tuning (Day 4)")
    add_paragraph(doc,
        "30 nested trials each for LightGBM and XGBoost, optimizing PR-AUC "
        "on the same holdout, using TPE (Bayesian optimization).")
    add_table(doc,
        headers=["Model", "Baseline PR-AUC", "Best after 30 trials", "Δ"],
        rows=[
            ["LightGBM", "0.756", "0.861", "+0.105"],
            ["XGBoost", "0.844", "0.876", "+0.032"],
        ])
    add_paragraph(doc,
        "XGBoost emerged with the highest PR-AUC overall — but only by "
        "0.003 over the untuned Logistic Regression.")

    h2(doc, "5.4 Threshold tuning and the SMOTE comparison (Day 5)")
    add_paragraph(doc,
        "Each candidate's threshold was re-tuned on the holdout to maximize "
        "recall subject to precision ≥ 0.9.")
    add_table(doc,
        headers=["Model", "PR-AUC", "recall@P≥0.9", "Tuned threshold"],
        rows=[
            ["Logistic Regression (champion)", "0.873", "0.794", "≈ 1.000"],
            ["XGBoost tuned", "0.876", "0.784", "0.997"],
            ["LightGBM tuned", "0.861", "0.763", "0.999"],
            ["SMOTE XGBoost", "0.838", "0.753", "0.500"],
        ])
    add_paragraph(doc,
        "The champion was selected on the operational metric (recall@P≥0.9) "
        "with \"simpler model wins ties\" as the tie-breaker. SMOTE "
        "underperformed `scale_pos_weight` by 0.037 PR-AUC and was rejected.")

    h2(doc, "5.5 The genuine finding")
    add_paragraph(doc,
        "A regularized linear baseline (LogReg + class_weight='balanced') "
        "beat a heavily-tuned gradient booster on the operational metric. "
        "On this dataset the boundary between the positive and negative "
        "classes is largely linear (in the PCA-projected feature space), so "
        "the extra capacity of tree ensembles does not buy meaningful "
        "generalization improvement. This is a genuine result, not a setup "
        "artifact: both models were trained on the same data, evaluated on "
        "the same holdout, with the same threshold-tuning procedure.")

    # ---- 6. MLOps lifecycle ----------------------------------------------
    h1(doc, "6. MLOps Lifecycle — the Graded Deliverable")
    h2(doc, "6.1 Experiment tracking")
    add_paragraph(doc,
        "Every run logs parameters, metrics, tags, the fitted pipeline "
        "(preprocessor + model), and supporting figures (PR curve, confusion "
        "matrix) into MLflow. Backend is SQLite (mlflow.db); artifact store "
        "is the local filesystem (./mlruns/). The same code is cloud-agnostic "
        "— changing MLFLOW_TRACKING_URI and MLFLOW_ARTIFACT_ROOT env vars is "
        "sufficient to point at a remote tracking server.")
    add_paragraph(doc,
        "Total runs logged across the project: **128**, of which 60 are "
        "nested Hyperopt trials grouped under their parent run, and 4 are "
        "baseline runs directly comparable in the MLflow UI's "
        "run-comparison view.")

    h2(doc, "6.2 Model registry")
    add_paragraph(doc,
        "`fraudops-classifier` was registered Day 6 with v1 walked through "
        "the brief-mandated workflow None → Staging → Production. Day 9 "
        "retrained on stream data, registered v2, and transitioned it to "
        "Production with archive_existing=True — v1 automatically dropped "
        "to Archived. Final registry state:")
    add_table(doc,
        headers=["Version", "Stage", "Trained on"],
        rows=[
            ["v1", "Archived", "train.parquet"],
            ["v2", "Production", "train + first 80 % of stream"],
        ])
    add_paragraph(doc,
        "The **decision threshold ships as a model-version tag** "
        "(`chosen_threshold`). Serving reads this tag, so the operating "
        "point travels with the artifact — there is no out-of-band threshold "
        "configuration to drift out of sync.")
    add_paragraph(doc,
        "We use *stages* per the brief; in a production system today (MLflow "
        "2.13+) *aliases* would be preferred — more flexible, multiple "
        "co-existing. This tradeoff is documented in "
        "`src/fraudops/registry/promote.py`.")

    h2(doc, "6.3 REST serving")
    add_paragraph(doc,
        "FastAPI service in `src/fraudops/serving/api.py`, three endpoints:")
    add_table(doc,
        headers=["Endpoint", "Behavior"],
        rows=[
            ["GET /health", "200 always; reports whether the model loaded"],
            ["GET /metadata", "model name, version, stage, threshold, feature list"],
            ["POST /predict", "one or a list of transactions; returns probabilities + decisions"],
        ],
        col_widths_cm=[5, 11])
    add_paragraph(doc,
        "The service supports two loader factories controlled by env var "
        "ARTIFACT_SOURCE: `registry` (default) loads from MLflow, used on "
        "the laptop; `local` loads from a baked-in directory, used in the "
        "Azure deployment.")
    add_paragraph(doc,
        "Test coverage: **31 pytest cases** across split, metrics, threshold, "
        "registry, and API.")
    add_paragraph(doc,
        "A real bug was caught by live curl on Day 7 that pytest had missed: "
        "MlflowClient.get_latest_versions returns version as `int` in MLflow "
        "2.13 but the pydantic API contract is `str` — the unit-test fixture "
        "used \"7\" (string) and passed; production wire request returned "
        "500. Fixed at the boundary; test fixture updated to `str(7)` so "
        "the regression cannot recur.")

    h2(doc, "6.4 Monitoring and drift (Day 8)")
    add_paragraph(doc,
        "stream.parquet was replayed through the Production model in 4 "
        "equal-time windows. Per-window PR-AUC, recall@P≥0.9, positive rate, "
        "and flagged count were logged to MLflow with step=window_idx so "
        "they plot as a line over time.")
    add_table(doc,
        headers=["Window", "Rows", "Positives", "Pos. rate", "PR-AUC", "recall@P≥0.9"],
        rows=[
            ["0", "29,709", "25", "0.084 %", "0.60", "0.36"],
            ["1", "30,459", "36", "0.118 %", "0.82", "0.78"],
            ["2", "29,669", "50", "0.169 %", "0.83", "0.72"],
            ["3", "24,086", "21", "0.087 %", "0.60", "0.57"],
        ])
    add_paragraph(doc,
        "Real, not synthetic — performance materially drops in windows 0 and "
        "3. This gives the Day 9 retrain a legitimate trigger.")
    add_paragraph(doc,
        "Evidently 0.4.30 was used to generate per-window HTML drift reports "
        "(8 in `reports/drift/`): data drift (KS test on V1..V28, Amount) "
        "and classification quality, reference = 20k sample from train.parquet.")
    add_paragraph(doc,
        "**Honest interpretation.** The detector flags 70–83 % of features "
        "as drifted per window. On samples of n ≈ 30k, KS tests light up on "
        "any small distributional shift; this is partly a large-sample "
        "artifact, not pure signal. To validate the detector responds to "
        "*real* shifts, notebook 03_drift_sanity shifts the Amount column "
        "by +€500 in a window and reruns Evidently:")
    add_table(doc,
        headers=["Condition", "Amount drift_score"],
        rows=[
            ["Natural window", "0.044 (not flagged)"],
            ["+€500 perturbation", "1.966 (44× larger)"],
            ["Other 28 features", "delta = 0 exactly"],
        ])
    add_paragraph(doc,
        "So the detector responds *specifically* to columns that actually "
        "drift. Production gating should use effect-size thresholds (PSI > "
        "0.2 etc.), not just statistical significance.")

    h2(doc, "6.5 Drift-response retrain (Day 9)")
    add_paragraph(doc,
        "v2 trained on train.parquet + first 80 % of stream.parquet (more "
        "recent data), evaluated on a held-out chronologically-newest 20 % "
        "of stream.")
    add_table(doc,
        headers=["Version", "PR-AUC", "recall@P≥0.9"],
        rows=[
            ["v1 (Archived)", "0.5365", "0.5000"],
            ["v2 (Production)", "0.5881", "0.5000"],
        ])
    add_paragraph(doc,
        "v2 wins by **+0.052 PR-AUC (+9.6 % relative)**. Absolute numbers "
        "are much lower than the train-era holdout because this slice has "
        "only 18 positives (small-sample noise) and is genuinely the hardest "
        "data. The relative improvement is the signal.")
    add_paragraph(doc,
        "The registry handover was verified live: after v2 → Production, "
        "restarting the API picked up v2 transparently — same URI, no code "
        "changes, same client contract.")

    # ---- 7. Tests + code quality -----------------------------------------
    h1(doc, "7. Tests and Code Quality")
    add_table(doc,
        headers=["Concern", "Count", "Notes"],
        rows=[
            ["pytest cases passing", "31 / 31", "split, metrics, threshold, API shapes, registry"],
            ["Top-level git commits", "14", "one per milestone, clear messages"],
            ["Lines of Python", "~2,200", "src/fraudops/ + scripts/ + tests/"],
            ["Pinned dependencies", "30", "exact versions, no >="],
            ["Notebooks", "3", "EDA, results summary, drift sanity"],
        ],
        col_widths_cm=[5, 3, 8])
    add_paragraph(doc,
        "PEP 8 enforced via ruff; line length 100; type hints throughout `src/`.")

    # ---- 8. Cloud deployment ---------------------------------------------
    h1(doc, "8. Cloud Deployment")
    h2(doc, "8.1 The original plan and why it changed")
    add_paragraph(doc,
        "Day 10 was scoped as a single VM running MLflow tracking server + "
        "FastAPI in docker-compose. Three independent Azure-for-Students "
        "constraints forced an adaptation:")
    add_numbered_list(doc, [
        "VM cores quota = 0 in every region. A quota-increase request can take 24–72 h with no guarantee of approval — too risky against the 4-day deadline.",
        "Region-whitelist policy: only francecentral, spaincentral, germanywestcentral, swedencentral, austriaeast permitted. westeurope, northeurope, US regions all return RequestDisallowedByAzure.",
        "ACR Tasks disabled: az acr build returns TasksOperationsNotAllowed — image had to be built locally with Docker Desktop and pushed manually.",
    ])

    h2(doc, "8.2 What was deployed")
    add_table(doc,
        headers=["Resource", "Name", "Notes"],
        rows=[
            ["Resource group", "rg-fraudops", "francecentral"],
            ["Container Registry (Basic)", "acrfraudops2026.azurecr.io", "Hosts fraudops:v1 image (730 MB)"],
            ["Container Instance", "aci-fraudops-api", "1 vCPU + 1.5 GB, port 8000 public"],
            ["Storage + Blob", "stfraudopsfr2026 / fraudops-artifacts", "Provisioned, future MLflow artifact root"],
        ],
        col_widths_cm=[4, 6, 6])
    add_paragraph(doc,
        "Live endpoint: " + LIVE_API)

    h2(doc, "8.3 Live verification (recorded for the demo)")
    add_code_block(doc, """GET  /health    -> {"status":"ok","model_loaded":true}
GET  /metadata  -> v2 @ Production, threshold = 0.9999999996400997
POST /predict   -> known fraud   p=1.000000  FLAGGED
                   legit         p=0.000000  pass
                   legit         p=0.023462  pass""")

    h2(doc, "8.4 Cost")
    add_table(doc,
        headers=["Item", "Per-day"],
        rows=[
            ["ACI (1 vCPU + 1.5 GB, 24/7)", "~ $1.20"],
            ["ACR Basic", "~ $0.17"],
            ["Storage account (730 MB)", "< $0.01"],
            ["Total", "~ $1.40"],
        ],
        col_widths_cm=[10, 4])
    add_paragraph(doc,
        "`az container stop` between sessions reduces the ACI line to ~$0. "
        "`az group delete -g rg-fraudops --yes` tears everything down.")

    # ---- 9. Limitations --------------------------------------------------
    h1(doc, "9. Limitations and Honest Tradeoffs")
    add_numbered_list(doc, [
        "Threshold sits at saturation. The champion's operating point is ≈ 0.99999999, the highest unique probability emitted by LogReg+balanced. Functionally correct (the API uses >=), but a floating-point edge case at inference could theoretically lose a positive. A real review would move to a calibrated classifier or compute the threshold on a fresh holdout periodically.",
        "PCA-anonymized features prevent per-prediction explanation. A production system would need un-anonymized features behind appropriate privacy controls or a separate rules engine for the customer-facing reason code. SHAP on V1..V28 is not useful because the components themselves are not interpretable.",
        "Dataset spans only 2 days. The drift story we tell is real but modest in magnitude. A production system would benefit from a longer training window and continuous incremental retraining; we demoed the workflow with one drift-response retrain rather than a continuous loop.",
        "Single-VM-like cloud topology. ACI works but is not auto-scaling. In a real load environment we would move to App Service / Container Apps / AKS — but those require quota requests on this subscription.",
        "No A/B test on v1 vs v2 in production traffic. The Day 9 promotion was an immediate swap. A production handover would canary-route a small fraction of traffic to v2 first.",
        "Experiments deliberately not run: we did not try CalibratedClassifierCV on top of XGBoost, an explicit LogReg + XGB ensemble, or further feature engineering on Amount. On the train-era holdout we already sit at PR-AUC 0.873 with overlapping confidence intervals between methods, and the time was better spent on the lifecycle deliverables that are graded higher per the brief.",
    ])

    # ---- 10. Conclusion --------------------------------------------------
    h1(doc, "10. Conclusion")
    add_paragraph(doc, "Both deliverables shipped in the 12-day window:")
    add_bullet_list(doc, [
        "The classifier — PR-AUC 0.873 / recall 0.794 at precision ≥ 0.9 on the train-era holdout; live in Production at v2.",
        "The MLOps lifecycle — tracking (128 runs), hyperparameter tuning (60-trial TPE search), model registry (v1 → Archived, v2 → Production), REST serving (3 endpoints, 31 tests), drift monitoring (8 Evidently reports + MLflow time-series metrics), drift-response retrain workflow, and Azure deployment of the API as a public-IP container.",
    ])
    add_paragraph(doc,
        "The most informative single moment was the LightGBM debugging story "
        "(Section 5.2) — a 10× PR-AUC swing from a single non-obvious config "
        "flag illustrates exactly why honest MLOps discipline (consistent "
        "metrics, run tracking, defensible-not-magic configs) matters more "
        "than algorithm choice on imbalanced problems.")

    # ---- Appendix A ------------------------------------------------------
    h1(doc, "Appendix A — Reproducing the Project from Scratch")
    add_code_block(doc, """git clone https://github.com/m7md-aiman/fraudops.git
cd fraudops
python -m venv .venv && source .venv/Scripts/activate
pip install -r requirements.txt && pip install -e .

# Drop creditcard.csv at data/raw/ — see data/README.md
python scripts/00_check_dataset.py

python scripts/01a_make_split.py
python scripts/01_train_baselines.py
python scripts/02_train_tree_baselines.py
python scripts/03_tune_trees.py
python scripts/04_tune_thresholds.py
python scripts/05_smote_comparison.py
python scripts/06_register_champion.py
python scripts/08_simulate_stream.py
python scripts/09_drift_report.py
python scripts/10_train_and_promote_v2.py

mlflow ui --backend-store-uri sqlite:///mlflow.db
uvicorn fraudops.serving.api:app --host 0.0.0.0 --port 8000""")

    h1(doc, "Appendix B — Live Demo Script")
    add_paragraph(doc,
        "The full 5-minute demo path with pre-demo checklist and Q&A "
        "appendix is in `reports/demo_script.md` in the repository.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> int:
    doc = Document()
    configure_styles(doc)
    add_header_footer(doc)
    add_cover_page(doc)
    add_toc_page(doc)
    build_report(doc)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT_PATH))

    size_kb = OUT_PATH.stat().st_size / 1024
    print(f"wrote {OUT_PATH}  ({size_kb:.1f} KB)")
    print("Note: open in Word, right-click the Table of Contents and choose")
    print("      'Update Field' to populate it from the headings.")
    if STUDENT_NUMBER == "STUDENT_NUMBER_HERE":
        print()
        print("REMINDER: STUDENT_NUMBER placeholder is on the cover page.")
        print("          Edit scripts/12_build_report_docx.py line ~28 and re-run,")
        print("          OR just replace it directly in Word before submission.")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
