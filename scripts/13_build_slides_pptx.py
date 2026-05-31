"""Build reports/FraudOps_Slides.pptx — 7-slide deck for the 5-minute talk.

Visual design:
  - 16:9, dark-blue (#0B3D91) accent matching the DOCX report
  - Big number / single-message-per-slide approach (talk-friendly, not text-heavy)
  - Tables for structured comparison, large numerals for headline metrics
  - Speaker-facing: bullets are pointers, not the whole script
    (full talk track lives in reports/demo_script.md)

Edit AUTHOR_NAME / STUDENT_NUMBER below if needed and re-run.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Cm, Pt

# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------
AUTHOR_NAME = "Mohamed Alkhozendar"
STUDENT_NUMBER = "STUDENT_NUMBER_HERE"
COURSE_CODE = "AIN-3009"
UNIVERSITY = "Bahçeşehir University"
PROJECT_TITLE = "FraudOps"
PROJECT_SUBTITLE = "End-to-End MLOps for Credit Card Fraud Detection"
PRESENTATION_DATE = date(2026, 6, 8)
LIVE_API = "fraudops-m7md-2026.francecentral.azurecontainer.io:8000"

OUT_PATH = Path("reports/FraudOps_Slides.pptx")

# Palette
DARK_BLUE = RGBColor(0x0B, 0x3D, 0x91)
LIGHT_BLUE_BG = RGBColor(0xF0, 0xF4, 0xFA)
ACCENT_RED = RGBColor(0xC0, 0x39, 0x2B)
ACCENT_GREEN = RGBColor(0x1B, 0x80, 0x4E)
SUBTLE_GREY = RGBColor(0x55, 0x55, 0x55)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BLACK = RGBColor(0x20, 0x20, 0x20)

# Slide dimensions (16:9 in EMU)
SLIDE_W_CM = 33.867
SLIDE_H_CM = 19.05


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def add_textbox(slide, x, y, w, h, text, *, font_size=18, bold=False, italic=False,
                color=BLACK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, font_name="Calibri"):
    box = slide.shapes.add_textbox(Cm(x), Cm(y), Cm(w), Cm(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = Cm(0); tf.margin_right = Cm(0)
    tf.margin_top = Cm(0); tf.margin_bottom = Cm(0)
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = font_name
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    return box


def add_bullet_list(slide, x, y, w, h, bullets, *, font_size=18, color=BLACK,
                    bullet_color=DARK_BLUE):
    """Each item in `bullets` is (text, [optional sub-bullets list])."""
    box = slide.shapes.add_textbox(Cm(x), Cm(y), Cm(w), Cm(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = Cm(0); tf.margin_right = Cm(0)
    tf.margin_top = Cm(0); tf.margin_bottom = Cm(0)

    first = True
    for item in bullets:
        if isinstance(item, tuple):
            text, subs = item
        else:
            text, subs = item, []
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_after = Pt(6)
        run = p.add_run()
        run.text = f"●  {text}"
        run.font.name = "Calibri"
        run.font.size = Pt(font_size)
        run.font.color.rgb = color
        for sub in subs:
            sp = tf.add_paragraph()
            sp.space_after = Pt(4)
            sp.level = 1
            sr = sp.add_run()
            sr.text = f"–  {sub}"
            sr.font.name = "Calibri"
            sr.font.size = Pt(font_size - 3)
            sr.font.color.rgb = SUBTLE_GREY
    return box


def add_filled_rect(slide, x, y, w, h, fill_color, *, line_color=None):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Cm(x), Cm(y), Cm(w), Cm(h))
    shape.fill.solid(); shape.fill.fore_color.rgb = fill_color
    if line_color is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line_color
    shape.shadow.inherit = False
    return shape


def add_top_band(slide, title_text, *, subtitle=None):
    """Title band at the top of body slides."""
    add_filled_rect(slide, 0, 0, SLIDE_W_CM, 2.0, DARK_BLUE)
    add_textbox(slide, 1.0, 0.45, SLIDE_W_CM - 2, 1.2,
                title_text, font_size=24, bold=True, color=WHITE)
    if subtitle:
        add_textbox(slide, 1.0, 1.4, SLIDE_W_CM - 2, 0.6,
                    subtitle, font_size=12, italic=True, color=LIGHT_BLUE_BG)


def add_footer(slide, page_no, total):
    add_textbox(slide, 1.0, SLIDE_H_CM - 0.8, 15, 0.5,
                f"{PROJECT_TITLE}  ·  {AUTHOR_NAME}  ·  {COURSE_CODE}",
                font_size=9, italic=True, color=SUBTLE_GREY)
    add_textbox(slide, SLIDE_W_CM - 3.5, SLIDE_H_CM - 0.8, 2.5, 0.5,
                f"{page_no} / {total}",
                font_size=9, color=SUBTLE_GREY, align=PP_ALIGN.RIGHT)


def add_metric_card(slide, x, y, w, h, big_text, label, *, big_color=DARK_BLUE):
    """Card with a giant number + small label."""
    add_filled_rect(slide, x, y, w, h, LIGHT_BLUE_BG)
    add_textbox(slide, x, y + 0.3, w, h * 0.55,
                big_text, font_size=44, bold=True, color=big_color,
                align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    add_textbox(slide, x, y + h * 0.65, w, h * 0.3,
                label, font_size=11, color=SUBTLE_GREY,
                align=PP_ALIGN.CENTER)


def add_table(slide, x, y, w, h, headers, rows, *, font_size=12,
              header_fill=DARK_BLUE, header_color=WHITE, band_fill=LIGHT_BLUE_BG):
    n_rows = 1 + len(rows)
    n_cols = len(headers)
    table_shape = slide.shapes.add_table(n_rows, n_cols, Cm(x), Cm(y), Cm(w), Cm(h))
    table = table_shape.table

    # Header
    for c, txt in enumerate(headers):
        cell = table.cell(0, c)
        cell.text = ""
        cell.fill.solid(); cell.fill.fore_color.rgb = header_fill
        tf = cell.text_frame
        tf.margin_left = Cm(0.2); tf.margin_right = Cm(0.2)
        tf.margin_top = Cm(0.1); tf.margin_bottom = Cm(0.1)
        p = tf.paragraphs[0]; p.alignment = PP_ALIGN.LEFT
        run = p.add_run(); run.text = txt
        run.font.bold = True; run.font.color.rgb = header_color
        run.font.size = Pt(font_size); run.font.name = "Calibri"

    # Body
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            cell = table.cell(r + 1, c)
            cell.text = ""
            if r % 2 == 0:
                cell.fill.solid(); cell.fill.fore_color.rgb = band_fill
            else:
                cell.fill.solid(); cell.fill.fore_color.rgb = WHITE
            tf = cell.text_frame
            tf.margin_left = Cm(0.2); tf.margin_right = Cm(0.2)
            tf.margin_top = Cm(0.1); tf.margin_bottom = Cm(0.1)
            p = tf.paragraphs[0]; p.alignment = PP_ALIGN.LEFT
            run = p.add_run(); run.text = str(val)
            run.font.color.rgb = BLACK; run.font.size = Pt(font_size)
            run.font.name = "Calibri"
    return table_shape


# ---------------------------------------------------------------------------
# Slides
# ---------------------------------------------------------------------------
def slide_cover(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])  # blank
    add_filled_rect(s, 0, 0, SLIDE_W_CM, SLIDE_H_CM, DARK_BLUE)
    # Decorative diagonal line
    add_filled_rect(s, 0, SLIDE_H_CM - 0.4, SLIDE_W_CM, 0.4, ACCENT_RED)

    # University + course (small, top)
    add_textbox(s, 1.5, 1.5, 30, 0.8,
                UNIVERSITY, font_size=14, italic=True, color=LIGHT_BLUE_BG,
                align=PP_ALIGN.LEFT)
    add_textbox(s, 1.5, 2.2, 30, 0.7,
                f"{COURSE_CODE} — Artificial Intelligence Engineering",
                font_size=11, color=LIGHT_BLUE_BG, align=PP_ALIGN.LEFT)

    # Main title (centered)
    add_textbox(s, 1, 6.0, SLIDE_W_CM - 2, 3.5,
                PROJECT_TITLE, font_size=88, bold=True, color=WHITE,
                align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    add_textbox(s, 1, 10.2, SLIDE_W_CM - 2, 1.5,
                PROJECT_SUBTITLE, font_size=22, italic=True, color=LIGHT_BLUE_BG,
                align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

    # Author + meta (bottom)
    add_textbox(s, 1, SLIDE_H_CM - 4.2, SLIDE_W_CM - 2, 0.8,
                AUTHOR_NAME, font_size=18, bold=True, color=WHITE,
                align=PP_ALIGN.CENTER)
    add_textbox(s, 1, SLIDE_H_CM - 3.4, SLIDE_W_CM - 2, 0.6,
                f"Student number: {STUDENT_NUMBER}",
                font_size=12, color=LIGHT_BLUE_BG, align=PP_ALIGN.CENTER)
    add_textbox(s, 1, SLIDE_H_CM - 2.6, SLIDE_W_CM - 2, 0.6,
                PRESENTATION_DATE.strftime("%B %Y"),
                font_size=12, color=LIGHT_BLUE_BG, align=PP_ALIGN.CENTER)


def slide_problem(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_top_band(s, "The problem", subtitle="Build a fraud detection classifier AND the MLOps lifecycle around it")

    # Left: dataset facts as bullets
    add_textbox(s, 1.0, 2.8, 16, 0.8,
                "Kaggle Credit Card Fraud (ULB)", font_size=22, bold=True, color=DARK_BLUE)
    add_bullet_list(s, 1.0, 4.0, 16, 6, [
        "284,807 transactions, 2 days of European data (Sept 2013)",
        "Features: Time, Amount, V1–V28 (PCA-anonymized for privacy)",
        "Target: Class — 0 legit, 1 fraud",
        "Brief weighting: MLOps lifecycle > model accuracy",
    ], font_size=15)

    # Right: BIG number — the hook
    add_metric_card(s, 19, 3.5, 13, 5.5, "0.172 %", "Positive (fraud) rate")
    add_metric_card(s, 19, 9.5, 13, 5.5, "99.83 %",
                    "Accuracy of \"always predict legit\" — catches zero criminals")

    # Bottom takeaway
    add_filled_rect(s, 1.0, SLIDE_H_CM - 3.0, SLIDE_W_CM - 2, 1.5, LIGHT_BLUE_BG)
    add_textbox(s, 1.5, SLIDE_H_CM - 2.7, SLIDE_W_CM - 3, 1.0,
                "→  Headline metric: PR-AUC, not ROC-AUC. "
                "Operational metric: recall at precision ≥ 0.9.",
                font_size=15, italic=True, bold=True, color=DARK_BLUE,
                anchor=MSO_ANCHOR.MIDDLE)
    add_footer(s, 2, 7)


def slide_tracking(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_top_band(s, "MLflow tracking",
                 subtitle="One central system of record for every experiment")

    # Three metric cards across the top
    add_metric_card(s, 1.0, 2.8, 10, 4.5, "128", "Runs logged across 10 days")
    add_metric_card(s, 12.0, 2.8, 10, 4.5, "60", "Nested Hyperopt trials (TPE, Bayesian)")
    add_metric_card(s, 23.0, 2.8, 9.5, 4.5, "31 / 31", "Pytest cases passing")

    # What each run logs
    add_textbox(s, 1.0, 8.0, SLIDE_W_CM - 2, 0.8,
                "Every run logs the same artifact set — comparisons are honest:",
                font_size=15, bold=True, color=DARK_BLUE)
    add_bullet_list(s, 1.0, 8.8, SLIDE_W_CM - 2, 6, [
        "Parameters & tags (algorithm, holdout rows, positive rate)",
        "Metrics: PR-AUC, ROC-AUC, F1, recall@P≥0.9",
        "Figures: PR curve, confusion matrix",
        "Fitted pipeline (preprocessor + model) as a packaged sklearn artifact",
        "Same code, cloud-agnostic: env vars switch backend to remote tracking",
    ], font_size=15)
    add_footer(s, 3, 7)


def slide_lightgbm_bug(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_top_band(s, "The most informative debug",
                 subtitle="LightGBM PR-AUC: 0.07 → 0.76 from one config flag")

    # Comparison table — 3 attempts
    add_textbox(s, 1.0, 2.8, 31, 0.8,
                "Three attempts. Root-cause analysis. Fix.",
                font_size=15, bold=True, color=DARK_BLUE)
    add_table(s, 1.0, 3.7, 31, 3.5,
              headers=["#", "Configuration", "PR-AUC"],
              rows=[
                  ["1", "is_unbalance=True, default min_child_samples=20", "0.07"],
                  ["2", "scale_pos_weight=519, default boost_from_average=True", "0.03"],
                  ["3 ✓", "boost_from_average=False  +  min_child_samples=1  +  scale_pos_weight", "0.76"],
              ], font_size=13)

    # Root cause box
    add_filled_rect(s, 1.0, 9.0, SLIDE_W_CM - 2, 4.5, LIGHT_BLUE_BG)
    add_textbox(s, 1.5, 9.3, SLIDE_W_CM - 3, 0.8,
                "Root cause",
                font_size=18, bold=True, color=DARK_BLUE)
    add_textbox(s, 1.5, 10.1, SLIDE_W_CM - 3, 3.5,
                "boost_from_average=True initializes log-odds at ≈ −6 (because positives are 0.18%).\n"
                "Multiplying gradient updates by scale_pos_weight=519 then blows them past where the\n"
                "optimizer can recover. Disable boost_from_average + allow 1-sample leaves → normal learning.",
                font_size=14, color=BLACK)

    # Lesson
    add_textbox(s, 1.0, 14.5, SLIDE_W_CM - 2, 1.5,
                "→  Honest run tracking made this comparison trivial. Lifecycle discipline > algorithm choice on imbalanced data.",
                font_size=14, italic=True, bold=True, color=ACCENT_RED, align=PP_ALIGN.CENTER,
                anchor=MSO_ANCHOR.MIDDLE)
    add_footer(s, 4, 7)


def slide_lifecycle(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_top_band(s, "The lifecycle, end-to-end",
                 subtitle="Champion = Logistic Regression (yes, it beat XGBoost)")

    # Stages as flow boxes
    stages = [
        ("Data",     "chronological split\n60/40 by Time"),
        ("Train",    "LR + RF + LGBM + XGB\n+ Hyperopt 60 trials"),
        ("Tune",     "threshold @ P≥0.9\nSMOTE rejected"),
        ("Registry", "v1 → Archived\nv2 → Production"),
        ("Serve",    "FastAPI\n/health /metadata /predict"),
        ("Monitor",  "Evidently HTML\n+ per-window PR-AUC"),
    ]
    box_w = 5.0; box_h = 3.5; gap = 0.4
    total_w = len(stages) * box_w + (len(stages) - 1) * gap
    start_x = (SLIDE_W_CM - total_w) / 2
    y = 3.2
    for i, (name, sub) in enumerate(stages):
        x = start_x + i * (box_w + gap)
        add_filled_rect(s, x, y, box_w, box_h, DARK_BLUE)
        add_textbox(s, x, y + 0.3, box_w, 1.0, name,
                    font_size=18, bold=True, color=WHITE,
                    align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        add_textbox(s, x, y + 1.4, box_w, 2.0, sub,
                    font_size=11, color=LIGHT_BLUE_BG,
                    align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.TOP)
        # Arrow connector except after last box
        if i < len(stages) - 1:
            arrow_x = x + box_w + 0.05
            arrow = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW,
                Cm(arrow_x), Cm(y + box_h / 2 - 0.3), Cm(0.3), Cm(0.6))
            arrow.fill.solid(); arrow.fill.fore_color.rgb = ACCENT_RED
            arrow.line.fill.background()

    # Champion comparison table
    add_textbox(s, 1.0, 8.5, SLIDE_W_CM - 2, 0.8,
                "Champion model — selected on recall@P≥0.9 (operational), tiebreak: simpler wins",
                font_size=15, bold=True, color=DARK_BLUE)
    add_table(s, 1.0, 9.4, SLIDE_W_CM - 2, 4.5,
              headers=["Model", "PR-AUC", "recall@P≥0.9", "Decision"],
              rows=[
                  ["Logistic Regression (balanced)   ← CHAMPION", "0.873", "0.794", "Shipped"],
                  ["XGBoost (tuned)", "0.876", "0.784", "Runner-up"],
                  ["LightGBM (tuned)", "0.861", "0.763", "—"],
                  ["XGBoost + SMOTE", "0.838", "0.753", "Rejected"],
              ], font_size=13)
    add_footer(s, 5, 7)


def slide_azure(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_top_band(s, "Azure deployment",
                 subtitle="Live, public-IP REST service in francecentral")

    # Big URL box
    add_filled_rect(s, 1.0, 3.0, SLIDE_W_CM - 2, 2.4, DARK_BLUE)
    add_textbox(s, 1.0, 3.1, SLIDE_W_CM - 2, 0.8,
                "Live endpoint",
                font_size=12, italic=True, color=LIGHT_BLUE_BG,
                align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    add_textbox(s, 1.0, 3.8, SLIDE_W_CM - 2, 1.4,
                f"http://{LIVE_API}",
                font_size=20, bold=True, color=WHITE, font_name="Consolas",
                align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

    # Adaptation story (left) + verification (right)
    add_textbox(s, 1.0, 6.0, 14.5, 0.7,
                "Why ACI, not a VM",
                font_size=15, bold=True, color=DARK_BLUE)
    add_bullet_list(s, 1.0, 6.7, 14.5, 7.0, [
        "Student sub VM cores quota = 0 in every region",
        "Region whitelist blocks westeurope / northeurope / US",
        "ACR Tasks disabled (no cloud-side build)",
        "→  Single-container ACI, model + threshold baked in via scripts/11",
    ], font_size=14)

    add_textbox(s, 17.0, 6.0, 15.5, 0.7,
                "Live verification (will run in demo)",
                font_size=15, bold=True, color=DARK_BLUE)
    add_filled_rect(s, 17.0, 6.7, 15.5, 7.0, LIGHT_BLUE_BG)
    add_textbox(s, 17.3, 7.0, 15, 6.5,
                "GET  /health\n"
                "  → {\"status\":\"ok\",\"model_loaded\":true}\n\n"
                "GET  /metadata\n"
                "  → v2 @ Production, threshold = 0.99999999\n\n"
                "POST /predict   (1 fraud + 2 legit rows)\n"
                "  → fraud  p=1.000  FLAGGED\n"
                "  → legit  p=0.000  pass\n"
                "  → legit  p=0.023  pass",
                font_size=11, font_name="Consolas", color=BLACK,
                anchor=MSO_ANCHOR.TOP)
    add_footer(s, 6, 7)


def slide_results(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_top_band(s, "Results & honest limitations")

    # 4 metric cards across the top
    cards = [
        ("0.873", "PR-AUC on train-era holdout", DARK_BLUE),
        ("0.794", "Recall @ Precision ≥ 0.9", DARK_BLUE),
        ("+9.6 %", "v2 vs v1 on newest data", ACCENT_GREEN),
        ("$1.40", "Cloud cost per day", ACCENT_GREEN),
    ]
    card_w = (SLIDE_W_CM - 2 - 3 * 0.5) / 4
    for i, (big, label, col) in enumerate(cards):
        x = 1.0 + i * (card_w + 0.5)
        add_metric_card(s, x, 2.8, card_w, 4.5, big, label, big_color=col)

    # Two-column: what worked vs honest limitations
    add_filled_rect(s, 1.0, 8.0, 15.5, 0.8, ACCENT_GREEN)
    add_textbox(s, 1.0, 8.0, 15.5, 0.8, "  What we shipped",
                font_size=14, bold=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
    add_bullet_list(s, 1.0, 9.0, 15.5, 6, [
        "Full MLflow lifecycle (tracking → registry → serve → monitor)",
        "Drift-response retrain: v2 promoted, v1 archived",
        "Public-IP REST API live on Azure ACI",
        "31 / 31 pytest, 14 commits, ~2,200 LOC Python",
    ], font_size=13)

    add_filled_rect(s, 17.0, 8.0, 15.5, 0.8, ACCENT_RED)
    add_textbox(s, 17.0, 8.0, 15.5, 0.8, "  Honest limitations",
                font_size=14, bold=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
    add_bullet_list(s, 17.0, 9.0, 15.5, 6, [
        "Champion threshold sits at probability saturation (≈ 1.0)",
        "PCA features prevent per-prediction explainability",
        "Dataset is 2 days only — drift story is small",
        "ACI not auto-scaling; no canary A/B on v1→v2",
    ], font_size=13)
    add_footer(s, 7, 7)


def slide_qa(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_filled_rect(s, 0, 0, SLIDE_W_CM, SLIDE_H_CM, DARK_BLUE)
    add_filled_rect(s, 0, SLIDE_H_CM - 0.4, SLIDE_W_CM, 0.4, ACCENT_RED)

    add_textbox(s, 1, 6.5, SLIDE_W_CM - 2, 4, "Questions?",
                font_size=110, bold=True, color=WHITE,
                align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    add_textbox(s, 1, 11.5, SLIDE_W_CM - 2, 1.5,
                "github.com/m7md-aiman/fraudops",
                font_size=18, italic=True, color=LIGHT_BLUE_BG, font_name="Consolas",
                align=PP_ALIGN.CENTER)
    add_textbox(s, 1, 13.0, SLIDE_W_CM - 2, 1.5,
                f"{LIVE_API}",
                font_size=15, italic=True, color=LIGHT_BLUE_BG, font_name="Consolas",
                align=PP_ALIGN.CENTER)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> int:
    prs = Presentation()
    prs.slide_width = Cm(SLIDE_W_CM)
    prs.slide_height = Cm(SLIDE_H_CM)

    slide_cover(prs)
    slide_problem(prs)
    slide_tracking(prs)
    slide_lightgbm_bug(prs)
    slide_lifecycle(prs)
    slide_azure(prs)
    slide_results(prs)
    slide_qa(prs)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PATH))

    size_kb = OUT_PATH.stat().st_size / 1024
    print(f"wrote {OUT_PATH}  ({size_kb:.1f} KB, {len(prs.slides)} slides)")
    if STUDENT_NUMBER == "STUDENT_NUMBER_HERE":
        print()
        print("REMINDER: STUDENT_NUMBER placeholder is on the cover slide.")
        print("          Edit scripts/13_build_slides_pptx.py and re-run, OR")
        print("          replace it directly in PowerPoint before the talk.")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
