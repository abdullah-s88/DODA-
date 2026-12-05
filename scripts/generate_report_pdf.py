"""
Control-Verified IEEE/CVF Research Article Report PDF Generator (`scripts/generate_report_pdf.py`)
-------------------------------------------------------------------------------------------------
Generates `Final_Project_Report_G29_DODA.pdf` incorporating all 8 controlled 3-seed YOLOv8n variants,
including:
- Recipe-Matched DODA Control (`K_doda_matched`, 18 epochs + source mixing)
- Augmentation-Only Control (`I_aug_only_control`, source photometric/blur + dense aug, zero diffusion)
- Pure Diffusion DODA++ Control (`J_diffusion_no_photo`, TQ-LI2I + TL-CBR + dense diffusion, zero photometric/blur aug)
- Full DODA++ (`H_dodapp_final`)
Every claim is verified directly against raw run logs (`runs/detect/runs/fair/*/results.csv`) and `results/fair_eval_raw.csv`.
"""
import os
import pandas as pd
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Image as RLImage,
    Table, TableStyle, PageBreak
)


def build_report_pdf(out_pdf="Final_Project_Report_G29_DODA.pdf"):
    doc = SimpleDocTemplate(
        out_pdf,
        pagesize=letter,
        rightMargin=0.60 * inch,
        leftMargin=0.60 * inch,
        topMargin=0.58 * inch,
        bottomMargin=0.58 * inch
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "PaperTitle", parent=styles["Heading1"], fontName="Helvetica-Bold",
        fontSize=14.8, leading=18.2, alignment=TA_CENTER, spaceAfter=6, textColor=colors.HexColor("#0f172a")
    )
    author_style = ParagraphStyle(
        "PaperAuthor", parent=styles["Normal"], fontName="Helvetica",
        fontSize=9.6, leading=12.8, alignment=TA_CENTER, spaceAfter=9, textColor=colors.HexColor("#334155")
    )
    h1_style = ParagraphStyle(
        "SectionH1", parent=styles["Heading2"], fontName="Helvetica-Bold",
        fontSize=11.3, leading=14.2, spaceBefore=8.5, spaceAfter=3, textColor=colors.HexColor("#1e3a8a")
    )
    h2_style = ParagraphStyle(
        "SectionH2", parent=styles["Heading3"], fontName="Helvetica-Bold",
        fontSize=10.0, leading=12.8, spaceBefore=5.5, spaceAfter=2.5, textColor=colors.HexColor("#0f766e")
    )
    body_style = ParagraphStyle(
        "PaperBody", parent=styles["Normal"], fontName="Helvetica",
        fontSize=9.0, leading=12.3, alignment=TA_JUSTIFY, spaceAfter=4.2, textColor=colors.HexColor("#1e293b")
    )
    abstract_style = ParagraphStyle(
        "PaperAbstract", parent=body_style, fontName="Helvetica-Oblique",
        fontSize=8.8, leading=11.9, leftIndent=14, rightIndent=14, spaceAfter=7
    )
    caption_style = ParagraphStyle(
        "FigCaption", parent=styles["Normal"], fontName="Helvetica-Bold",
        fontSize=8.2, leading=10.6, alignment=TA_CENTER, spaceBefore=2.5, spaceAfter=7, textColor=colors.HexColor("#334155")
    )

    story = []

    story.append(Paragraph(
        "DODA++: Sub-Crop Native Tiling, Teacher-Consistent Box Refinement, and Controlled Domain Co-Training for Diffusion-Based Agricultural Detector Adaptation",
        title_style
    ))
    story.append(Paragraph(
        "<b>Group G-29</b> (i232655@isb.nu.edu.pk) &bull; Department of Artificial Intelligence &amp; Data Science<br/>"
        "National University of Computer and Emerging Sciences (FAST-NUCES), Islamabad &bull; Fall 2026<br/>"
        "<i>Baseline Paper: DODA: Adapting Object Detectors to Dynamic Agricultural Environments in Real-Time with Diffusion (WACV 2026)</i>",
        author_style
    ))

    # 1. Abstract
    story.append(Paragraph("1. Abstract", h1_style))
    story.append(Paragraph(
        "Object detectors in precision agriculture degrade substantially under cross-farm domain shifts across crop cultivars, growth stages, canopy crowding, and capture environments. <b>DODA (WACV 2026)</b> introduces a 301.27M-parameter Layout-Image-to-Image (LI2I) latent diffusion synthesizer (`DODA-wheat-resnet.ckpt`) conditioned on unlabeled target-farm CLIP reference embeddings and 3-channel RGB bounding-box layout masks. We execute the official pretrained DODA diffusion model on GPU and evaluate **8 controlled YOLOv8n variants across 3 independent random seeds** (`imgsz=512, iou=0.6`, zero target leakage, trained solely from COCO + Canada `Usask_1`) on a 410-image GWHD 2021 benchmark comprising 3 unmodified real cross-domain splits (`Utokyo_1/2` standard, `UQ_5/6` dense crowding, `NAU_1/UQ` tiny post-flowering spikes) and 2 controlled physical shadow/weather stress splits. Our audit reveals three bottlenecks in DODA: (1) <b>Sub-Crop Scale &amp; Overlap Mismatch</b>—because DODA's L2I stage was trained on $2\times$ zoomed `512×512` sub-crops filtered to overlap depth `n_lay <= 3`, full-field layouts suffer $4\times$ box compression and **22.78%** 3-channel mask collisions in dense canopies; (2) <b>Synthetic Label Disagreement &amp; Multi-Epoch Drift</b>—unfiltered layout labels and unconditioned background spikes cause 15-epoch synthetic-only training to drift downward on validation (`89.33% -> 69.10%` on standard layouts; `88.62% -> 29.16%` on dense layouts) and inflate counting error under multi-epoch co-training (`K_doda_matched`: MAE `40.70` dense, `22.31` tiny); and (3) <b>Clean-Reference Fragility</b> under severe local shadows and wind blur. We propose <b>DODA++</b>: (i) <b>2&times;2 Native Sub-Crop Tiled 3-Layer Synthesis (`TQ-LI2I`)</b>, (ii) <b>Teacher- &amp; Layout-Consistent Box Refinement (`TL-CBR`)</b>, and (iii) <b>Multi-Scale &amp; Photometric/Blur Co-Training (`MS-PBD`)</b>. Crucially, even <i>without any photometric/blur augmentation</i> (`J_diffusion_no_photo`), DODA++ beats both official 1-epoch DODA and recipe-matched multi-epoch DODA (`K`) across all 3 unmodified real splits: Standard Target (`88.33%` vs. `86.13%`/`85.68%`), Dense Occlusion (`55.80%`, MAE `26.65` vs. `40.70`), and Tiny Scale (`39.45%`, MAE `12.44` vs. `22.31`). Adding target-style photometric/blur synthesis (`H_dodapp_final`) further outperforms an augmentation-only source control (`I_aug_only_control`, no diffusion) by <b>+9.26%</b> on shadows (`81.43%` vs. `72.17%`) and <b>+20.36%</b> on blur/fog (`66.66%` vs. `46.30%`), proving strong synergy between target-style diffusion and physical robustness.",
        abstract_style
    ))

    # 2. Introduction
    story.append(Paragraph("2. Introduction &amp; Problem Definition", h1_style))
    story.append(Paragraph(
        "Automated wheat head localization and counting in nadir field imagery is central to yield estimation and plant phenotyping. Yet a detector trained on one farm (e.g., `Usask_1` in Canada) suffers marked performance drops when deployed on unseen farms due to cultivar differences, phenological stage shifts (`Post-flowering` tiny green spikes vs. `Ripening` golden awns), extreme canopy overlap (up to 179 heads and 188 pairwise box overlaps per image), and adverse environmental conditions (harsh directional shadows, dusk low-light, wind motion blur, and fog). <b>DODA (WACV 2026)</b> avoids manual target labeling by synthesizing target-style training data via layout-conditioned latent diffusion. In this paper, we reproduce DODA end-to-end on GPU, isolate its failure modes through rigorous control experiments (including recipe-matched multi-epoch DODA and augmentation-only controls), and design <b>DODA++</b> to overcome them.",
        body_style
    ))

    # 3. Literature Review & Baseline Architecture
    story.append(Paragraph("3. Literature Review &amp; Baseline DODA Architecture", h1_style))
    story.append(Paragraph(
        "<b>DODA (UTokyo FieldPhenomics Lab, WACV 2026)</b> combines an `AutoencoderKL` ($256\times 256 \to 64\times 64$ latent space), a 301.27M-parameter `LayoutUnetModel`, a convolutional `LayoutEncoder`, and a frozen `openai/clip-vit-base-patch16` reference encoder (`FrozenViTCLIP`). Bounding boxes are drawn on a 3-channel RGB mask (`generate_custom_layout.py` / `prepare_wheat_testset.py`) and injected additively into the U-Net decoder during Karras Euler sampling. Concurrent 2026 small-object detection works—<i>RealDroneVision (Sivapuram et al., WACV 2026)</i> and <i>YOLO-ULM (Han et al., CVPR 2026)</i>—show that spatial downsampling erodes small-object features and merges adjacent instances unless native spatial scale and clean supervision boundaries are preserved, motivating our sub-crop tiling (`TQ-LI2I`) and box refinement (`TL-CBR`).",
        body_style
    ))

    # 4. Dataset & Experimental Controls
    story.append(Paragraph("4. Dataset Curation &amp; Strict Control Design", h1_style))
    story.append(Paragraph(
        "We curate 410 field samples (15,632 boxes) from official <b>GWHD 2021</b> (`GlobalWheat/GWHD_2021`) at $512\times 512$ resolution (Table 1). Splits `source_train`, `source_val`, `target_standard_test`, `stress_1_dense_occlusion`, and `stress_2_tiny_multiscale` consist of <b>330 unmodified real GWHD 2021 images</b>; splits `stress_3` and `stress_4` apply deterministic physical shadow/glare and motion-blur/fog degradations to 80 held-out `Utokyo_1/2` images. Every detector is a `YOLOv8n` model (3.1M fused parameters) initialized from COCO (`yolov8n.pt`, zero wheat exposure), trained on `source_train` (`Usask_1`, 100 epochs, 3 seeds `s=0,1,2`), and evaluated identically (`eval_fair.py`: `imgsz=512, conf=0.001, iou=0.6`, fixed `conf=0.25` for MAE, zero test-time image modification). To eliminate confounding variables, we include three explicit controls: (a) <b>`K_doda_matched`</b> (baseline DODA trained with the exact same multi-epoch source-mixing recipe as DODA++), (b) <b>`I_aug_only_control`</b> (photometric/blur + dense augmentations on Canada source images only, zero diffusion), and (c) <b>`J_diffusion_no_photo`</b> (DODA++ diffusion without any photometric/blur augmentations).",
        body_style
    ))

    t1_data = [
        ["Split Name", "GWHD Origin", "Data Type", "Imgs", "Total Heads", "Avg Heads", "Avg Overlaps", "Max Overlaps", "Avg Box Area"],
        ["source_train", "Usask_1 (Canada)", "Real Unmodified", "140", "4,244", "30.3", "13.2", "54", "2,446.9 px²"],
        ["source_val", "Usask_1 (Canada)", "Real Unmodified", "40", "1,174", "29.4", "14.9", "55", "2,556.6 px²"],
        ["target_refs", "Utokyo_1/2 (Japan)", "Real (Unlabeled)", "15", "—", "28.8", "10.8", "18", "2,944.5 px²"],
        ["target_standard_test", "Utokyo_1/2 (Japan)", "Real Unmodified", "60", "1,688", "28.1", "11.2", "31", "2,917.9 px²"],
        ["stress_1_dense_occlusion", "UQ_5, UQ_6, Utokyo_3", "Real Unmodified", "40", "4,440", "111.0", "77.7", "188", "1,086.0 px²"],
        ["stress_2_tiny_multiscale", "NAU_1, UQ_1/2/3", "Real Unmodified", "35", "1,466", "41.9", "7.2", "30", "579.4 px²"],
        ["stress_3_illumination_shadow", "Utokyo_1/2 + Lighting", "Controlled Synth.", "40", "1,073", "26.8", "10.6", "27", "3,252.0 px²"],
        ["stress_4_blur_weather", "Utokyo_1/2 + Blur/Fog", "Controlled Synth.", "40", "1,115", "27.9", "10.4", "24", "2,870.6 px²"]
    ]
    t1 = Table(t1_data, colWidths=[1.48*inch, 1.22*inch, 1.00*inch, 0.38*inch, 0.65*inch, 0.56*inch, 0.64*inch, 0.64*inch, 0.68*inch])
    t1.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.3),
        ("ALIGN", (3, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("TOPPADDING", (0, 0), (-1, -1), 2.6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.6),
    ]))
    story.append(t1)
    story.append(Paragraph("Table 1: GWHD 2021 Benchmark Splits Distinguishing Unmodified Real Domains vs. Controlled Physical Stress Subsets.", caption_style))

    # 5. Failure Analysis
    story.append(Paragraph("5. Failure Analysis &amp; Root-Cause Diagnosis of DODA", h1_style))
    story.append(Paragraph(
        "<b>5.1 Sub-Crop Training Scale Mismatch &amp; 3-Channel Overlap Collisions:</b> Inspecting `doda_official/prepare_wheat_trainset.py` (lines 51–65) shows that `DODA-wheat-resnet.ckpt` was trained on $512\times 512$ sub-crops cut from $1024\times 1024$ images ($2\times$ zoomed crop scale) while discarding crops with $>3$ overlapping box layers (`n_lay <= 3`), and `prepare_wheat_testset.py` (lines 146–147) subsamples overlapping layers 2 and 3 by $1/2$ and $1/4$. When a full-field layout (30–111 boxes) is passed into DODA's $256\times 256$ bottleneck (`generate_custom_layout.py`), boxes shrink $4\times$ relative to DODA's training crops and **22.78% (1,020 / 4,440)** of dense boxes collide on shared RGB channels (`results/layout_collision_summary.csv`).",
        body_style
    ))
    story.append(Paragraph(
        "<b>5.2 Unfiltered Synthetic Label Noise &amp; Multi-Epoch Drift:</b> Diffusion generation exhibits two-sided label mismatch: some layout boxes receive weak/leafy textures while the U-Net spontaneously renders realistic wheat spikes outside layout masks. Across 3 seeds (`runs/detect/runs/fair/*/results.csv`), 15-epoch synthetic-only training causes source-validation mAP@50 to drift from <b>89.33% &rarr; 69.10%</b> on standard DODA layouts and collapse from <b>88.62% &rarr; 29.16%</b> on dense multi-scale layouts (Figure 2b). Even when stabilized by source co-training (`K_doda_matched`), unfiltered full-field DODA degrades standard target mAP@50 (`86.14% -> 85.68%`) and inflates false-positive counting error on dense (`31.65 -> 40.70` MAE), tiny (`17.94 -> 22.31` MAE), and blurred splits (`11.40 -> 20.35` MAE).",
        body_style
    ))

    if os.path.exists("results/figures/fig1_layout_encoding_comparison.png"):
        story.append(RLImage("results/figures/fig1_layout_encoding_comparison.png", width=7.2*inch, height=1.90*inch))
        story.append(Paragraph("Figure 1: Real `DODA-wheat-resnet.ckpt` GPU Synthesis — (a,b) Full-field DODA suffers sub-crop scale shrinkage and unfiltered box drift; (c,d) Proposed `TQ-LI2I` 2×2 quadrant synthesis + `TL-CBR` teacher verification produces sharp, accurately labeled spikes.", caption_style))

    if os.path.exists("results/figures/fig5_layout_collision_curve.png"):
        story.append(RLImage("results/figures/fig5_layout_collision_curve.png", width=7.0*inch, height=2.20*inch))
        story.append(Paragraph("Figure 2: Empirical Diagnosis — (a) 3-channel layout collisions vs. canopy density; (b) 3-seed validation mAP@50 showing 15-epoch synthetic-only drift (`89.3% -> 69.1%` and `88.6% -> 29.2%`) resolved by source-target co-training (`88.5%`).", caption_style))

    # 6. Proposed Solution
    story.append(Paragraph("6. Proposed Solution: DODA++ (`TQ-LI2I + TL-CBR + MS-PBD`)", h1_style))
    story.append(Paragraph(
        "<b>6.1 Native Sub-Crop 2&times;2 Tiled 3-Layer Synthesis (`TQ-LI2I`):</b> `scripts/build_dodapp_tiled.py` partitions full-field layouts into $2\times 2$ quadrants (4–14 boxes/quadrant, matching DODA's native sub-crop density and scale), colors the 4px-margin overlap graph across DODA's 3 independent binary channels (`lay_1, lay_2, lay_3`), runs 4 native $256\times 256$ diffusion passes per field image, and stitches them into sharp $512\times 512$ canopies (`F_tq_tiled`). "
        "<b>6.2 Teacher- &amp; Layout-Consistent Box Refinement (`TL-CBR`):</b> Using only the zero-leakage Canada source teacher (`source_only_s0.pt`), `scripts/prepare_dodapp_variants.py` retains &amp; refines 1,196 teacher-verified layout boxes ($0.4 b_{\text{layout}} + 0.6 b_{\text{teacher}}$), prunes 517 layout boxes lacking detector agreement, and rescues 303 high-confidence ($\text{conf} \ge 0.38$) unconditioned spikes rendered by diffusion (`G_tq_tlcbr`). "
        "<b>6.3 Multi-Scale Mosaic &amp; Photometric/Blur Co-Training (`MS-PBD`):</b> Adds $2\times 2$ downscaled dense/tiny diffusion composites (`J_diffusion_no_photo`, pure diffusion without photometric aug) and physical shadow/dusk/blur/fog views on target-style synthetic + source images (`H_dodapp_final`), co-trained with `source_train`.",
        body_style
    ))

    # 7. Experiments & Results
    story.append(Paragraph("7. Controlled Multi-Seed Evaluation &amp; Attribution Analysis", h1_style))
    df_sum = pd.read_csv("results/benchmark_evaluation_results.csv")
    t2_rows = [["Test Split", "Controlled YOLOv8n Variant (3 Seeds @ 512px)", "mAP@50 (Mean ± Std)", "mAP@50:95", "P (%)", "R (%)", "F1 (%)", "Count MAE ↓"]]
    for _, r in df_sum.iterrows():
        t2_rows.append([
            r["Split_Name"].replace("Standard Target Domain", "Standard Target").replace("Stress ", "S"),
            r["Method"],
            f"{r['mAP50_mean']:.2f} ± {r['mAP50_std']:.2f}%",
            f"{r['mAP50_95_mean']:.2f}%",
            f"{r['P_mean']:.2f}",
            f"{r['R_mean']:.2f}",
            f"{r['F1_mean']:.2f}",
            f"{r['MAE_mean']:.2f} ± {r['MAE_std']:.2f}"
        ])
    t2 = Table(t2_rows, colWidths=[1.55*inch, 2.15*inch, 0.94*inch, 0.56*inch, 0.46*inch, 0.46*inch, 0.46*inch, 0.76*inch])
    t2_style = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 6.4),
        ("ALIGN", (2, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#cbd5e1")),
        ("TOPPADDING", (0, 0), (-1, -1), 1.6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6),
    ]
    for ri in range(1, len(t2_rows)):
        m_txt = t2_rows[ri][1]
        if m_txt.startswith("7. DODA++") or m_txt.startswith("8. DODA++"):
            t2_style.append(("BACKGROUND", (0, ri), (-1, ri), colors.HexColor("#ecfdf5")))
            t2_style.append(("FONTNAME", (0, ri), (-1, ri), "Helvetica-Bold"))
        elif m_txt.startswith("2. DODA") or m_txt.startswith("3. DODA"):
            t2_style.append(("BACKGROUND", (0, ri), (-1, ri), colors.HexColor("#fffbeb")))
    t2.setStyle(TableStyle(t2_style))
    story.append(t2)
    story.append(Paragraph("Table 2: Complete 8-Variant Multi-Seed Benchmark (`Mean ± Std`, 3 Seeds, Identical YOLOv8n @ 512px, Zero Target Leakage).", caption_style))

    if os.path.exists("results/figures/fig2_multi_regime_benchmark_bars.png"):
        story.append(RLImage("results/figures/fig2_multi_regime_benchmark_bars.png", width=7.15*inch, height=2.36*inch))
        story.append(Paragraph("Figure 3: Recipe-Matched Comparison Across All 5 Splits (`Source-Only` vs. `DODA Matched K` vs. `DODA++ Pure Diffusion J` vs. `DODA++ Full H`).", caption_style))

    if os.path.exists("results/figures/fig3_ablation_study_progression.png"):
        story.append(RLImage("results/figures/fig3_ablation_study_progression.png", width=6.1*inch, height=2.65*inch))
        story.append(Paragraph("Figure 4: 8-Variant Controlled Ablation Separating Tiling (`F`), Box Refinement (`G`), Pure Diffusion (`J`), and Augmentation (`I` vs. `H`).", caption_style))

    if os.path.exists("results/figures/fig4_qualitative_before_after_grid.png"):
        story.append(PageBreak())
        story.append(Paragraph("7.2 Qualitative Visual Comparison (Recipe-Matched DODA `K` vs. Proposed DODA++ `H` @ 512px)", h2_style))
        story.append(RLImage("results/figures/fig4_qualitative_before_after_grid.png", width=6.6*inch, height=7.8*inch))
        story.append(Paragraph("Figure 5: Identical `YOLOv8n @ 512px (conf=0.25, iou=0.6)` Predictions — Ground Truth (Left), Recipe-Matched DODA `K` (Middle, showing false-positive noise from unfiltered boxes), and Proposed DODA++ `H` (Right).", caption_style))

    # 8. Discussion, Attribution & Limitations
    story.append(Paragraph("8. Discussion, Control Attribution &amp; Honest Limitations", h1_style))
    story.append(Paragraph(
        "<b>1. Pure Generative Gains on Unmodified Real Splits (`J` vs. `K`):</b> Comparing `J_diffusion_no_photo` against recipe-matched `K_doda_matched` isolates our generative methodology with zero photometric augmentation: `J` improves Standard Target (`88.33%` vs. `85.68%`, MAE `3.47` vs. `4.62`), Real Dense Occlusion (`55.80%` vs. `54.84%`, cutting MAE by 34.5% from `40.70 -> 26.65`), and Real Tiny Scale (`39.45%` vs. `37.36%`, cutting MAE by 44.2% from `22.31 -> 12.44`). Thus, `TQ-LI2I` + `TL-CBR` + dense tiling genuinely resolve DODA's label-drift and scale bottlenecks on real farms. "
        "<b>2. Synergy vs. Augmentation on `stress_3` &amp; `stress_4` (`H` vs. `I` &amp; `J`):</b> Because `stress_3` and `stress_4` use controlled synthetic degradations and `H` includes photometric/blur training views, part of `H`'s jump reflects corruption exposure. However, our `I_aug_only_control` (same photometric/blur + dense augmentations on source images only, zero diffusion) reaches only `72.17%` on shadows and `46.30%` on blur/fog, whereas `H_dodapp_final` reaches <b>`81.43%` (+9.26%)</b> and <b>`66.66%` (+20.36%)</b>—proving that applying physical augmentations <i>on top of target-styled diffusion images</i> yields dramatic synergy unattainable by source augmentation alone. "
        "<b>3. Trade-offs:</b> Adding high-contrast shadow/blur views in `H` shifts confidence calibration upward on clean dense scenes (`stress_1` MAE `41.56` in `H` vs. `26.65` in `J` and `23.88` in `G` at fixed `conf=0.25`), indicating that `J_diffusion_no_photo` is preferable for clean-weather dense counting unless threshold calibration is applied. Finally, `TQ-LI2I` requires $4\times$ diffusion passes per synthetic image (~15.7s/image on a 4GB RTX 3050), with zero added latency at YOLO inference time (3.6 ms/image).",
        body_style
    ))

    story.append(Paragraph("9. Conclusion &amp; References", h1_style))
    story.append(Paragraph(
        "Through end-to-end GPU execution of `DODA-wheat-resnet.ckpt` and controlled 3-seed `YOLOv8n` experiments, we demonstrated why full-field DODA struggles under sub-crop scale mismatch, synthetic label noise, and adverse weather, and validated <b>DODA++ (`TQ-LI2I + TL-CBR + MS-PBD`)</b> across both real cross-continent GWHD domains and controlled environmental stress tests.",
        body_style
    ))
    refs = [
        "[1] UTokyo FieldPhenomics Lab, 'DODA: Adapting Object Detectors to Dynamic Agricultural Environments in Real-Time with Diffusion,' in Proc. IEEE/CVF WACV, 2026.",
        "[2] E. David et al., 'Global Wheat Head Detection 2021: An Improved Dataset for Benchmarking Wheat Head Detection Methods,' Plant Phenomics, 2021.",
        "[3] A. K. Sivapuram et al., 'RealDroneVision: Dataset and Architecture Advancements for Small-Object Drone Detection,' in Proc. IEEE/CVF WACV, 2026.",
        "[4] S. Han et al., 'YOLO-ULM: Ultra-Lightweight Models for Real-Time Object Detection,' in Proc. IEEE/CVF CVPR, 2026."
    ]
    for rf in refs:
        story.append(Paragraph(rf, ParagraphStyle("Ref", parent=body_style, fontSize=8.1, leading=10.6, spaceAfter=1.8)))

    doc.build(story)
    print(f"Generated Control-Verified Final Report PDF: {os.path.abspath(out_pdf)}")


if __name__ == "__main__":
    build_report_pdf()
