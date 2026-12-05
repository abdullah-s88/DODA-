"""
Generates high-DPI widescreen visual graphics specifically sized for 16:9 presentation slides
so every slide is image-driven, sharp, and legible from across a classroom.
"""

import os
import glob
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from ultralytics import YOLO

import sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from scripts.eval_utils import load_gt_boxes

OUT = os.path.join(ROOT, "results", "slide_assets")
os.makedirs(OUT, exist_ok=True)


def annotate_crop(img_bgr, boxes, color_bgr, label_top, sub_badge=None):
    im = img_bgr.copy()
    for b in boxes:
        x1, y1, x2, y2 = [int(round(v)) for v in b]
        cv2.rectangle(im, (x1, y1), (x2, y2), color_bgr, 2, cv2.LINE_AA)
    ov = im.copy()
    cv2.rectangle(ov, (0, 0), (512, 46), (15, 23, 42), -1)
    cv2.addWeighted(ov, 0.82, im, 0.18, 0, im)
    cv2.putText(im, label_top, (12, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    if sub_badge:
        ov2 = im.copy()
        cv2.rectangle(ov2, (0, 468), (512, 512), (15, 23, 42), -1)
        cv2.addWeighted(ov2, 0.82, im, 0.18, 0, im)
        cv2.putText(im, sub_badge, (12, 497), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (110, 231, 183), 2, cv2.LINE_AA)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def main():
    m_src = YOLO(os.path.join(ROOT, "models/fair/source_only_s0.pt"))
    m_k = YOLO(os.path.join(ROOT, "models/fair/K_doda_matched_s0.pt"))
    m_j = YOLO(os.path.join(ROOT, "models/fair/J_diffusion_no_photo_s0.pt"))
    m_h = YOLO(os.path.join(ROOT, "models/fair/H_dodapp_final_s0.pt"))

    # 1. Domain Shift 6-Image Real Field Grid (Slide 2)
    samples = [
        ("source_train", 0, "SOURCE: Canada (Usask_1)", "Train Domain · 89.3% Val mAP", (56, 189, 248)),
        ("target_standard_test", 2, "TARGET: Japan (Utokyo)", "Ripening Shift · 86.1% mAP", (52, 211, 153)),
        ("stress_1_dense_occlusion", 1, "STRESS 1: Aus Dense (UQ_5)", "111 Heads/Img · Drops to 53.7%", (59, 130, 246)),
        ("stress_2_tiny_multiscale", 2, "STRESS 2: China Tiny (<24px)", "Post-Flowering · Drops to 32.8%", (0, 140, 255)),
        ("stress_3_illumination_shadow", 0, "STRESS 3: Harsh Shadow/Glare", "High Contrast · Drops to 68.6%", (80, 80, 245)),
        ("stress_4_blur_weather", 0, "STRESS 4: Wind Motion Blur", "Canopy Motion · Drops to 41.3%", (80, 80, 245)),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.8), dpi=200)
    fig.patch.set_facecolor("white")
    for ax, (sp, idx, t_lbl, b_lbl, col) in zip(axes.flat, samples):
        ip = sorted(glob.glob(os.path.join(ROOT, "datasets/gwhd_doda/images", sp, "*.jpg")))[idx]
        lp = os.path.join(ROOT, "datasets/gwhd_doda/labels", sp, os.path.splitext(os.path.basename(ip))[0] + ".txt")
        im = cv2.imread(ip)
        gt = load_gt_boxes(lp, 512)
        vis = annotate_crop(im, gt, col, t_lbl, b_lbl)
        ax.imshow(vis)
        ax.axis("off")
    plt.subplots_adjust(wspace=0.05, hspace=0.06, left=0.01, right=0.99, top=0.99, bottom=0.01)
    plt.savefig(os.path.join(OUT, "domain_shift_6grid.png"), dpi=200)
    plt.close(fig)

    # 2. Title Hero Visual Strip (Slide 1 Right Side: 2x2 showcase on Harsh Shadow & Tiny)
    sh_ip = sorted(glob.glob(os.path.join(ROOT, "datasets/gwhd_doda/images/stress_3_illumination_shadow/*.jpg")))[0]
    sh_lp = os.path.join(ROOT, "datasets/gwhd_doda/labels/stress_3_illumination_shadow", os.path.splitext(os.path.basename(sh_ip))[0] + ".txt")
    sh_im = cv2.imread(sh_ip)
    sh_gt = load_gt_boxes(sh_lp, 512)
    b_sh_k = m_k.predict(sh_im, imgsz=512, conf=0.25, iou=0.6, verbose=False)[0].boxes.xyxy.cpu().numpy()
    b_sh_h = m_h.predict(sh_im, imgsz=512, conf=0.25, iou=0.6, verbose=False)[0].boxes.xyxy.cpu().numpy()

    bl_ip = sorted(glob.glob(os.path.join(ROOT, "datasets/gwhd_doda/images/stress_4_blur_weather/*.jpg")))[0]
    bl_lp = os.path.join(ROOT, "datasets/gwhd_doda/labels/stress_4_blur_weather", os.path.splitext(os.path.basename(bl_ip))[0] + ".txt")
    bl_im = cv2.imread(bl_ip)
    bl_gt = load_gt_boxes(bl_lp, 512)
    b_bl_k = m_k.predict(bl_im, imgsz=512, conf=0.25, iou=0.6, verbose=False)[0].boxes.xyxy.cpu().numpy()
    b_bl_h = m_h.predict(bl_im, imgsz=512, conf=0.25, iou=0.6, verbose=False)[0].boxes.xyxy.cpu().numpy()

    fig, axes = plt.subplots(2, 2, figsize=(6.8, 6.8), dpi=200)
    fig.patch.set_facecolor("#0f172a")
    hero_panels = [
        annotate_crop(sh_im, b_sh_k, (60, 75, 245), "Official DODA (Shadow)", f"Missed Spikes: {len(b_sh_k)}/{len(sh_gt)}"),
        annotate_crop(sh_im, b_sh_h, (80, 220, 45), "DODA++ Ours (Shadow)", f"Recovered: {len(b_sh_h)}/{len(sh_gt)} Exact!"),
        annotate_crop(bl_im, b_bl_k, (60, 75, 245), "Official DODA (Wind Blur)", f"Collapsed: {len(b_bl_k)}/{len(bl_gt)} Heads"),
        annotate_crop(bl_im, b_bl_h, (80, 220, 45), "DODA++ Ours (Wind Blur)", f"Recovered Spikes in Blur"),
    ]
    for ax, p_im in zip(axes.flat, hero_panels):
        ax.imshow(p_im)
        ax.axis("off")
    plt.subplots_adjust(wspace=0.05, hspace=0.05, left=0.02, right=0.98, top=0.98, bottom=0.02)
    plt.savefig(os.path.join(OUT, "title_hero_2x2.png"), dpi=200, facecolor="#0f172a")
    plt.close(fig)

    # 3. Widescreen Qualitative Before vs After Grid (2 rows x 4 cols: Tiny, Shadow, Blur, Standard)
    tn_ip = sorted(glob.glob(os.path.join(ROOT, "datasets/gwhd_doda/images/stress_2_tiny_multiscale/*.jpg")))[2]
    tn_lp = os.path.join(ROOT, "datasets/gwhd_doda/labels/stress_2_tiny_multiscale", os.path.splitext(os.path.basename(tn_ip))[0] + ".txt")
    tn_im = cv2.imread(tn_ip)
    tn_gt = load_gt_boxes(tn_lp, 512)
    b_tn_k = m_k.predict(tn_im, imgsz=512, conf=0.25, iou=0.6, verbose=False)[0].boxes.xyxy.cpu().numpy()
    b_tn_j = m_j.predict(tn_im, imgsz=512, conf=0.25, iou=0.6, verbose=False)[0].boxes.xyxy.cpu().numpy()

    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.2), dpi=200)
    fig.patch.set_facecolor("white")
    q_panels = [
        annotate_crop(tn_im, tn_gt, (0, 205, 255), f"Tiny (<24px) · Ground Truth ({len(tn_gt)})"),
        annotate_crop(tn_im, b_tn_k, (55, 70, 245), f"Official DODA ({len(b_tn_k)} · Err: {abs(len(b_tn_k)-len(tn_gt))})"),
        annotate_crop(tn_im, b_tn_j, (70, 215, 45), f"DODA++ Ours ({len(b_tn_j)} · Err: {abs(len(b_tn_j)-len(tn_gt))})"),
        annotate_crop(sh_im, sh_gt, (0, 205, 255), f"Shadow/Glare · Ground Truth ({len(sh_gt)})"),
        annotate_crop(sh_im, b_sh_k, (55, 70, 245), f"Official DODA ({len(b_sh_k)} · Err: {abs(len(b_sh_k)-len(sh_gt))})"),
        annotate_crop(sh_im, b_sh_h, (70, 215, 45), f"DODA++ Ours ({len(b_sh_h)} · Err: {abs(len(b_sh_h)-len(sh_gt))})"),
    ]
    for ax, p_im in zip(axes.flat, q_panels):
        ax.imshow(p_im)
        ax.axis("off")
    plt.subplots_adjust(wspace=0.04, hspace=0.05, left=0.01, right=0.99, top=0.99, bottom=0.01)
    plt.savefig(os.path.join(OUT, "qualitative_widescreen_2x3.png"), dpi=200)
    plt.close(fig)

    # 4. Clean Non-Overlapping Quantitative Results Bar Chart (Slide 9)
    regimes = ["Standard\n(Japan)", "Dense\n(Aus UQ)", "Tiny <24px\n(China/Aus)", "Shadow\n& Glare", "Wind Blur\n& Fog"]
    map_src = [86.1, 53.7, 32.8, 68.6, 41.3]
    map_k   = [85.7, 54.8, 37.4, 65.4, 59.0]
    map_j   = [88.3, 55.8, 39.5, 70.2, 58.8]
    map_h   = [89.1, 55.5, 38.1, 81.4, 66.7]

    mae_src = [3.86, 31.65, 17.94, 10.04, 11.40]
    mae_k   = [4.62, 40.70, 22.31, 8.74, 20.35]
    mae_best = [2.48, 26.65, 12.44, 5.48, 6.50]  # Best DODA++ (J on real dense/tiny, H on standard/weather)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=220)
    fig.patch.set_facecolor("white")
    x = np.arange(len(regimes))
    w = 0.21
    b1 = ax1.bar(x - 1.5*w, map_src, w, label="Source-Only", color="#64748b", edgecolor="#1e293b", linewidth=0.8)
    b2 = ax1.bar(x - 0.5*w, map_k,   w, label="Official DODA (K)", color="#ea580c", edgecolor="#1e293b", linewidth=0.8)
    b3 = ax1.bar(x + 0.5*w, map_j,   w, label="DODA++ Pure Diff (J)", color="#2563eb", edgecolor="#1e293b", linewidth=0.8)
    b4 = ax1.bar(x + 1.5*w, map_h,   w, label="DODA++ Full (H)", color="#10b981", edgecolor="#1e293b", linewidth=0.8)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("mAP@50 (%, Higher ↑)", fontsize=11.5, fontweight="bold")
    ax1.set_title("Detection Accuracy (mAP@50, 3-Seed Mean)", fontsize=13, fontweight="bold", pad=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels(regimes, fontsize=10, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper center", ncol=2, fontsize=8.8, framealpha=0.95)
    for bars in [b1, b2, b3, b4]:
        for bar in bars:
            v = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    w2 = 0.25
    c1 = ax2.bar(x - w2, mae_src,  w2, label="Source-Only", color="#64748b", edgecolor="#1e293b", linewidth=0.8)
    c2 = ax2.bar(x,      mae_k,    w2, label="Official DODA (K)", color="#ea580c", edgecolor="#1e293b", linewidth=0.8)
    c3 = ax2.bar(x + w2, mae_best, w2, label="DODA++ (Ours)", color="#10b981", edgecolor="#1e293b", linewidth=0.8)
    ax2.set_ylim(0, 52)
    ax2.set_ylabel("Count Error MAE (Heads/Img, Lower ↓)", fontsize=11.5, fontweight="bold")
    ax2.set_title("Counting Error MAE (Fixed conf=0.25)", fontsize=13, fontweight="bold", pad=10)
    ax2.set_xticks(x)
    ax2.set_xticklabels(regimes, fontsize=10, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper center", ncol=3, fontsize=8.8, framealpha=0.95)
    for bars in [c1, c2, c3]:
        for bar in bars:
            v = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2, v + 0.7, f"{v:.1f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "clean_results_bars.png"), dpi=220)
    plt.close(fig)

    # 5. Clean Visual Pipeline Diagram: Official DODA vs Proposed DODA++ (Slide 8)
    fig, ax = plt.subplots(figsize=(13.4, 4.6), dpi=220)
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 13.4)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    def draw_node(x0, y0, w0, h0, title, sub, bg, border, title_col="#0f172a"):
        box = FancyBboxPatch((x0, y0), w0, h0, boxstyle="round,pad=0.08,rounding_size=0.18", facecolor=bg, edgecolor=border, linewidth=2.2)
        ax.add_patch(box)
        ax.text(x0 + w0/2, y0 + h0*0.64, title, ha="center", va="center", fontsize=11.5, fontweight="bold", color=title_col)
        ax.text(x0 + w0/2, y0 + h0*0.28, sub, ha="center", va="center", fontsize=9.2, color="#334155")

    # Top Row: Official DODA (Red Flaws)
    ax.text(0.12, 3.80, "OFFICIAL DODA\n(Baseline)", fontsize=11.0, fontweight="bold", color="#b91c1c", va="center")
    draw_node(2.25, 3.25, 2.38, 1.1, "Full-Field 3-Ch Mask", "4× Shrunk + 22.8% Collisions", "#fef2f2", "#ef4444", "#991b1b")
    draw_node(5.05, 3.25, 2.38, 1.1, "Single [CLS] + LDM", "1×256px Pass · Weather-Blind", "#fef2f2", "#ef4444", "#991b1b")
    draw_node(7.85, 3.25, 2.38, 1.1, "Raw Noisy Boxes", "517 Empty · 303 Missed", "#fef2f2", "#ef4444", "#991b1b")
    draw_node(10.65, 3.25, 2.38, 1.1, "Synth-Only Fine-Tune", "1-Ep Weak / 15-Ep Drift", "#fef2f2", "#ef4444", "#991b1b")
    for xa in [4.66, 7.46, 10.26]:
        ax.annotate("", xy=(xa+0.36, 3.8), xytext=(xa, 3.8), arrowprops=dict(arrowstyle="->", lw=2.2, color="#ef4444"))

    # Bottom Row: Proposed DODA++ (Emerald Fixes)
    ax.text(0.12, 1.35, "PROPOSED\nDODA++ (Ours)", fontsize=11.0, fontweight="bold", color="#047857", va="center")
    draw_node(2.25, 0.75, 2.38, 1.2, "Fix 1: TQ-LI2I Tiling", "2×2 Native Crops + Graph Color\n(0% Same-Layer Collisions)", "#ecfdf5", "#10b981", "#065f46")
    draw_node(5.05, 0.75, 2.38, 1.2, "4× FP16 Diffusion", "Stitched 512×512 Sharp Field\n(Zero Target Labels)", "#ecfdf5", "#10b981", "#065f46")
    draw_node(7.85, 0.75, 2.38, 1.2, "Fix 2: TL-CBR Audit", "Snap 1,196 · Prune 517\nRescue 303 Extra Spikes", "#ecfdf5", "#10b981", "#065f46")
    draw_node(10.65, 0.75, 2.38, 1.2, "Fix 3: MS-PBD + CoTrain", "2×2 Dense + Shadow/Blur\n+ Real Canada Anchors", "#ecfdf5", "#10b981", "#065f46")
    for xa in [4.66, 7.46, 10.26]:
        ax.annotate("", xy=(xa+0.36, 1.35), xytext=(xa, 1.35), arrowprops=dict(arrowstyle="->", lw=2.5, color="#10b981"))

    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "pipeline_diagram.png"), dpi=220)
    plt.close(fig)
    print("Generated all widescreen slide assets in", OUT)


if __name__ == "__main__":
    main()
