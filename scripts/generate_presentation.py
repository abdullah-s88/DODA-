"""
Visual-First Widescreen PowerPoint Generator (`scripts/generate_presentation.py`)
---------------------------------------------------------------------------------
Builds a clean, image-driven 11-slide presentation (`Final_Presentation_G29_DODA.pptx`)
for Group G-29 (FAST-NUCES Computer Vision Fall 2026):
  - Every slide is ~80% visual (real crop grids, failure zoom-ins, diagrams, charts, app UI)
  - Punchy KPI stat cards & ultra-short bullets (zero text walls!)
  - Aspect-ratio-locked image fitting (zero squishing or overflow)
  - Full talking points placed cleanly in Presenter Speaker Notes
"""

import os
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ASSETS = os.path.join(ROOT, "results", "slide_assets")
FIGS = os.path.join(ROOT, "results", "figures")

C_DARK = RGBColor(15, 23, 42)
C_DARK2 = RGBColor(30, 41, 59)
C_EMERALD = RGBColor(16, 185, 129)
C_EMERALD_DARK = RGBColor(6, 95, 70)
C_EMERALD_BG = RGBColor(236, 253, 245)
C_RED = RGBColor(220, 38, 38)
C_RED_BG = RGBColor(254, 242, 242)
C_SKY = RGBColor(56, 189, 248)
C_SLATE = RGBColor(100, 116, 139)
C_LIGHT_BG = RGBColor(248, 250, 252)
C_BORDER = RGBColor(203, 213, 225)
C_WHITE = RGBColor(255, 255, 255)


def add_fitted_picture(slide, img_path, box_l, box_t, box_w, box_h):
    """Places image centered inside (box_l, box_t, box_w, box_h) preserving exact aspect ratio."""
    if not os.path.exists(img_path):
        return
    with Image.open(img_path) as im:
        iw, ih = im.size
    aspect = iw / float(ih)
    box_aspect = box_w / float(box_h)
    if aspect >= box_aspect:
        w = box_w
        h = box_w / aspect
        left = box_l
        top = box_t + (box_h - h) / 2.0
    else:
        h = box_h
        w = box_h * aspect
        top = box_t
        left = box_l + (box_w - w) / 2.0
    slide.shapes.add_picture(img_path, Inches(left), Inches(top), width=Inches(w), height=Inches(h))


def add_top_bar(slide, title, slide_num, total_slides=11):
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.88))
    bg.fill.solid()
    bg.fill.fore_color.rgb = C_DARK
    bg.line.fill.background()

    stripe = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0.88), Inches(13.333), Inches(0.05))
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = C_EMERALD
    stripe.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.45), Inches(0.14), Inches(11.4), Inches(0.62))
    tf = tb.text_frame
    tf.word_wrap = False
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(22)
    p.font.bold = True
    p.font.color.rgb = C_WHITE

    nb = slide.shapes.add_textbox(Inches(11.9), Inches(0.22), Inches(1.05), Inches(0.45))
    ntf = nb.text_frame
    np_ = ntf.paragraphs[0]
    np_.alignment = PP_ALIGN.RIGHT
    np_.text = f"{slide_num} / {total_slides}"
    np_.font.size = Pt(13)
    np_.font.bold = True
    np_.font.color.rgb = C_SKY


def add_kpi_card(slide, left, top, width, height, big_val, label, bg_rgb=C_LIGHT_BG, border_rgb=C_BORDER, val_rgb=C_DARK):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.adjustments[0] = 0.14
    card.fill.solid()
    card.fill.fore_color.rgb = bg_rgb
    card.line.color.rgb = border_rgb
    card.line.width = Pt(1.5)

    tf = card.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p1 = tf.paragraphs[0]
    p1.alignment = PP_ALIGN.CENTER
    p1.text = big_val
    p1.font.size = Pt(20)
    p1.font.bold = True
    p1.font.color.rgb = val_rgb

    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    p2.text = label
    p2.font.size = Pt(11.5)
    p2.font.bold = True
    p2.font.color.rgb = C_DARK2


def add_short_bullets(slide, bullets, left, top, width, height, font_pt=16.5, color=C_DARK2):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, b_txt in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = b_txt
        p.font.size = Pt(font_pt)
        p.font.bold = b_txt.startswith("▸") or b_txt.startswith("✓") or b_txt.startswith("✗")
        p.font.color.rgb = color
        p.space_after = Pt(10)


def set_notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def build_pptx(out_path="Final_Presentation_G29_DODA.pptx"):
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: VISUAL TITLE SLIDE (Split Hero + 2x2 Detection Showcase)
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    bg1 = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg1.fill.solid()
    bg1.fill.fore_color.rgb = C_DARK
    bg1.line.fill.background()

    accent = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.16), Inches(7.5))
    accent.fill.solid()
    accent.fill.fore_color.rgb = C_EMERALD
    accent.line.fill.background()

    tb1 = s1.shapes.add_textbox(Inches(0.65), Inches(1.15), Inches(6.1), Inches(5.4))
    tf1 = tb1.text_frame
    tf1.word_wrap = True
    p = tf1.paragraphs[0]
    p.text = "DODA++"
    p.font.size = Pt(48)
    p.font.bold = True
    p.font.color.rgb = C_EMERALD

    p2 = tf1.add_paragraph()
    p2.text = "Overcoming Scale, Label Noise & Weather Blindness in Diffusion Domain Adaptation"
    p2.font.size = Pt(22)
    p2.font.bold = True
    p2.font.color.rgb = C_WHITE
    p2.space_before = Pt(6)

    p3 = tf1.add_paragraph()
    p3.text = "Baseline: DODA (Xiang et al., WACV 2026)"
    p3.font.size = Pt(15)
    p3.font.color.rgb = C_SKY
    p3.space_before = Pt(18)

    p4 = tf1.add_paragraph()
    p4.text = "Group G-29 (i232655@isb.nu.edu.pk)\nDept. of AI & Data Science · FAST-NUCES Islamabad"
    p4.font.size = Pt(14)
    p4.font.color.rgb = RGBColor(203, 213, 225)
    p4.space_before = Pt(22)

    add_fitted_picture(s1, os.path.join(ASSETS, "title_hero_2x2.png"), 6.85, 0.45, 6.1, 6.6)
    set_notes(s1, "Welcome! We present DODA++, improving WACV 2026 DODA for zero-label cross-farm wheat detection.")

    # =========================================================================
    # SLIDE 2: THE PROBLEM — CROSS-FARM DOMAIN SHIFT (6-Image Real Field Grid)
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    add_top_bar(s2, "The Problem: Severe Cross-Farm Domain Shift", 2)
    add_fitted_picture(s2, os.path.join(ASSETS, "domain_shift_6grid.png"), 0.35, 1.08, 9.35, 6.15)

    add_kpi_card(s2, 9.95, 1.18, 3.0, 1.32, "89.3% → 32.8%", "Tiny Post-Flowering Drop", C_RED_BG, C_RED, C_RED)
    add_kpi_card(s2, 9.95, 2.70, 3.0, 1.32, "89.3% → 41.3%", "Wind Blur & Fog Drop", C_RED_BG, C_RED, C_RED)
    add_kpi_card(s2, 9.95, 4.22, 3.0, 1.32, "111 Heads / Img", "Extreme Canopy Overlap", C_LIGHT_BG, C_BORDER, C_DARK)
    add_kpi_card(s2, 9.95, 5.74, 3.0, 1.32, "0 Target Labels", "Adaptation Constraint", C_EMERALD_BG, C_EMERALD, C_EMERALD_DARK)
    set_notes(s2, "A YOLOv8n detector trained on Canadian wheat (89.3% mAP) collapses on unseen farms with dense overlap, tiny spikes, shadows, and blur.")

    # =========================================================================
    # SLIDE 3: BASELINE — OFFICIAL DODA (WACV 2026)
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    add_top_bar(s3, "Selected Baseline: Official DODA (WACV 2026)", 3)
    add_fitted_picture(s3, os.path.join(ROOT, "doda_official/figures/DODA_overview.png"), 0.4, 1.12, 12.5, 4.45)

    add_kpi_card(s3, 0.45, 5.80, 3.95, 1.35, "1. 3-Ch Layout Mask", "Draws random boxes in R / G / B", C_LIGHT_BG, C_BORDER, C_DARK)
    add_kpi_card(s3, 4.68, 5.80, 3.95, 1.35, "2. CLIP Style + LDM", "15 unlabeled target refs → 256px synth", C_LIGHT_BG, C_BORDER, C_DARK)
    add_kpi_card(s3, 8.92, 5.80, 3.95, 1.35, "3. 1-Epoch Fine-Tune", "Adapts detector on synthetic images", C_LIGHT_BG, C_BORDER, C_DARK)
    set_notes(s3, "Official DODA conditions a 301M ControlNet diffusion model on random 3-channel box layouts + unlabeled target style images.")

    # =========================================================================
    # SLIDE 4: FLAW 1 & FIX 1 — 2x2 NATIVE TILING (TQ-LI2I)
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    add_top_bar(s4, "Flaw 1 & Fix 1: Scale Shrinkage & Box Merging → 2×2 Tiling", 4)
    add_fitted_picture(s4, os.path.join(ASSETS, "issue1_scale_and_collision.png"), 0.35, 1.05, 9.55, 6.2)

    add_kpi_card(s4, 10.1, 1.15, 2.88, 1.35, "22.8% Merged", "DODA 3-Ch Box Collisions", C_RED_BG, C_RED, C_RED)
    add_kpi_card(s4, 10.1, 2.72, 2.88, 1.35, "n_lay ≤ 3", "Sub-Crop Only Training", C_RED_BG, C_RED, C_RED)
    add_kpi_card(s4, 10.1, 4.29, 2.88, 1.35, "2×2 Quadrants", "Matches Native Crop Scale", C_EMERALD_BG, C_EMERALD, C_EMERALD_DARK)
    add_kpi_card(s4, 10.1, 5.85, 2.88, 1.35, "Graph Coloring", "3 Separate Channels", C_EMERALD_BG, C_EMERALD, C_EMERALD_DARK)
    set_notes(s4, "DODA was trained only on zoomed 512px sub-crops with <=3 overlap layers. Full-field masks shrink spikes 4x and merge 22.8% of boxes. TQ-LI2I splits into 2x2 graph-colored tiles.")

    # =========================================================================
    # SLIDE 5: FLAW 2 & FIX 2 — LABEL NOISE & DRIFT -> TL-CBR
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    add_top_bar(s5, "Flaw 2 & Fix 2: Diffusion Label Noise → Teacher Box Audit (TL-CBR)", 5)
    add_fitted_picture(s5, os.path.join(ASSETS, "issue2_label_noise_and_tlcbr.png"), 0.35, 1.05, 12.6, 4.65)

    add_kpi_card(s5, 0.45, 5.88, 2.95, 1.28, "517 Pruned", "Empty Leaf/Soil Boxes Deleted", C_RED_BG, C_RED, C_RED)
    add_kpi_card(s5, 3.65, 5.88, 2.95, 1.28, "303 Rescued", "Unlabeled Extra Spikes Saved", C_EMERALD_BG, C_EMERALD, C_EMERALD_DARK)
    add_kpi_card(s5, 6.85, 5.88, 2.95, 1.28, "1,196 Snapped", "Tightened to Glume Edges", C_EMERALD_BG, C_EMERALD, C_EMERALD_DARK)
    add_kpi_card(s5, 10.05, 5.88, 2.85, 1.28, "88.5% Stable", "Source Co-Train Stops Drift", C_EMERALD_BG, C_EMERALD, C_EMERALD_DARK)
    set_notes(s5, "Across 200 diffusion tiles, 517 boxes render empty leaves while 303 extra spikes appear unlabeled. TL-CBR cleans both using only our Canada teacher + source co-training.")

    # =========================================================================
    # SLIDE 6: FLAW 3 & FIX 3 — WEATHER & TINY SCALE -> MS-PBD
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    add_top_bar(s6, "Flaw 3 & Fix 3: Clean-Ref Blindness → Multi-Scale & Weather Views", 6)
    add_fitted_picture(s6, os.path.join(ASSETS, "issue3_weather_and_multiscale.png"), 0.35, 1.05, 9.55, 6.2)

    add_kpi_card(s6, 10.1, 1.18, 2.88, 1.38, "1 × 768 [CLS]", "Drops Spatial/Weather Detail", C_RED_BG, C_RED, C_RED)
    add_kpi_card(s6, 10.1, 2.80, 2.88, 1.38, "2×2 Shrunk", "Synthesizes ~110 Tiny Heads", C_EMERALD_BG, C_EMERALD, C_EMERALD_DARK)
    add_kpi_card(s6, 10.1, 4.42, 2.88, 1.38, "+9.3% Shadow", "Beats Aug-Only Control (I)", C_EMERALD_BG, C_EMERALD, C_EMERALD_DARK)
    add_kpi_card(s6, 10.1, 6.02, 2.88, 1.22, "+20.4% Blur", "True Diffusion × Weather Synergy", C_EMERALD_BG, C_EMERALD, C_EMERALD_DARK)
    set_notes(s6, "FrozenViTCLIP compresses clean sunny references to one 768-D vector. Combining target diffusion style with 2x2 dense composites and physical shadow/blur views beats aug-only by +20.4%.")

    # =========================================================================
    # SLIDE 7: END-TO-END ARCHITECTURE & FAIR BENCHMARK PROTOCOL
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    add_top_bar(s7, "Baseline vs. Proposed DODA++ Pipeline & Fair Setup", 7)
    add_fitted_picture(s7, os.path.join(ASSETS, "pipeline_diagram.png"), 0.35, 1.05, 12.6, 4.45)

    add_kpi_card(s7, 0.45, 5.75, 2.95, 1.38, "Identical YOLOv8n", "3.01M Params · 512×512 Eval", C_LIGHT_BG, C_BORDER, C_DARK)
    add_kpi_card(s7, 3.65, 5.75, 2.95, 1.38, "140 Source Imgs", "Canada Only · 0% Target Leak", C_LIGHT_BG, C_BORDER, C_DARK)
    add_kpi_card(s7, 6.85, 5.75, 2.95, 1.38, "8 Variants × 3 Seeds", "24 Controlled GPU Checkpoints", C_LIGHT_BG, C_BORDER, C_DARK)
    add_kpi_card(s7, 10.05, 5.75, 2.85, 1.38, "~4,400 Views", "Exact Matched Training Budget", C_EMERALD_BG, C_EMERALD, C_EMERALD_DARK)
    set_notes(s7, "Every variant starts from the exact same Canadian YOLOv8n checkpoint, uses matched ~4,400 training image-views across 3 seeds, and evaluates at 512x512.")

    # =========================================================================
    # SLIDE 8: QUANTITATIVE RESULTS — mAP@50 & COUNTING ERROR (MAE)
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    add_top_bar(s8, "Quantitative Results: Accuracy (mAP@50) & Counting MAE", 8)
    add_fitted_picture(s8, os.path.join(ASSETS, "clean_results_bars.png"), 0.3, 1.02, 12.7, 4.75)

    add_kpi_card(s8, 0.45, 5.92, 2.95, 1.25, "89.1% (2.48 MAE)", "Standard Japan Target", C_EMERALD_BG, C_EMERALD, C_EMERALD_DARK)
    add_kpi_card(s8, 3.65, 5.92, 2.95, 1.25, "40.7 → 26.7 MAE", "35% Lower Dense Error (J)", C_EMERALD_BG, C_EMERALD, C_EMERALD_DARK)
    add_kpi_card(s8, 6.85, 5.92, 2.95, 1.25, "22.3 → 12.4 MAE", "44% Lower Tiny Error (J)", C_EMERALD_BG, C_EMERALD, C_EMERALD_DARK)
    add_kpi_card(s8, 10.05, 5.92, 2.85, 1.25, "+16% / +25% mAP", "Shadow & Wind Blur Gains (H)", C_EMERALD_BG, C_EMERALD, C_EMERALD_DARK)
    set_notes(s8, "Pure diffusion DODA++ (J) beats recipe-matched DODA (K) on all 3 real unmodified farms, while Full DODA++ (H) delivers massive gains on shadow and blur.")

    # =========================================================================
    # SLIDE 9: STEP-BY-STEP ABLATION PROGRESSION
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    add_top_bar(s9, "Controlled Ablation Study: Isolating Each Contribution", 9)
    add_fitted_picture(s9, os.path.join(FIGS, "fig3_ablation_study_progression.png"), 0.35, 1.08, 8.55, 6.1)

    add_kpi_card(s9, 9.15, 1.20, 3.78, 1.35, "+ TQ-LI2I (Fix 1)", "Cuts Standard MAE: 4.62 → 3.16", C_LIGHT_BG, C_BORDER, C_DARK)
    add_kpi_card(s9, 9.15, 2.75, 3.78, 1.35, "+ TL-CBR (Fix 2)", "Cuts Dense MAE: 40.7 → 23.9", C_EMERALD_BG, C_EMERALD, C_EMERALD_DARK)
    add_kpi_card(s9, 9.15, 4.30, 3.78, 1.35, "+ Dense Synth (J)", "Best Real Dense & Tiny mAP@50", C_EMERALD_BG, C_EMERALD, C_EMERALD_DARK)
    add_kpi_card(s9, 9.15, 5.85, 3.78, 1.35, "Aug-Only Control (I)", "Fails on Blur (46.3% vs 66.7% H)", C_RED_BG, C_RED, C_RED)
    set_notes(s9, "Our 8-variant ablation isolates tiling, box cleaning, dense synthesis, and augmentation-only controls across 3 random seeds.")

    # =========================================================================
    # SLIDE 10: QUALITATIVE VISUAL PROOF ON FAILURE CASES
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    add_top_bar(s10, "Visual Proof: Official DODA vs. DODA++ on Failure Cases", 10)
    add_fitted_picture(s10, os.path.join(ASSETS, "qualitative_widescreen_2x3.png"), 0.35, 1.02, 12.6, 6.25)
    set_notes(s10, "Top row: Tiny <24px post-flowering wheat (Error cut from 56 down to 21). Bottom row: Harsh canopy shadow & glare (Error cut from 10 down to 2).")

    # =========================================================================
    # SLIDE 11: LIVE WEB APP DEMO, HONEST TRADE-OFFS & TAKEAWAYS
    # =========================================================================
    s11 = prs.slides.add_slide(blank)
    add_top_bar(s11, "Live Custom-Crop Fine-Tuning App & Key Takeaways", 11)
    add_fitted_picture(s11, os.path.join(ASSETS, "webapp_tab1.png"), 0.35, 1.08, 6.15, 3.85)
    add_fitted_picture(s11, os.path.join(ASSETS, "webapp_tab2.png"), 6.80, 1.08, 6.15, 3.85)

    add_kpi_card(s11, 0.40, 5.20, 4.0, 1.95, "Live Crop Fine-Tuning", "Upload unlabeled crop photos →\nQuick (45s) or Full Diffusion (80s)", C_EMERALD_BG, C_EMERALD, C_EMERALD_DARK)
    add_kpi_card(s11, 4.66, 5.20, 4.0, 1.95, "Zero Inference Cost", "3.6 ms / image on RTX 3050\n(Identical 3.01M YOLOv8n)", C_LIGHT_BG, C_BORDER, C_DARK)
    add_kpi_card(s11, 8.92, 5.20, 4.0, 1.95, "Key Trade-Off Found", "Use Pure Diff (J) for dense counts;\nFull (H) for shadow/blur weather", C_LIGHT_BG, C_BORDER, C_DARK)
    set_notes(s11, "Now let's switch to our live Streamlit web app to test failure cases and fine-tune YOLOv8n on unseen crop photos live!")

    try:
        prs.save(out_path)
        saved_p = out_path
    except PermissionError:
        alt_path = out_path.replace(".pptx", "_Visual_v2.pptx")
        prs.save(alt_path)
        saved_p = alt_path
    print(f"Saved visual-first 11-slide deck: {os.path.abspath(saved_p)}")
    return os.path.abspath(saved_p)


if __name__ == "__main__":
    build_pptx()
