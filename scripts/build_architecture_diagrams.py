"""
Builds three in-depth architecture diagrams (PNG) into `architecture_diagrams/`:
  1_Official_DODA_Architecture.png   - baseline paper: pre-training stages + generation-time pipeline + its 3 weak points
  2_DODA_plus_plus_Architecture.png  - our system: Fix 1 / Fix 2 / Fix 3, sizes at every step, training and deployment
  3_UNet_and_Layout_Encoder.png      - the diffusion UNet (shared by both) with the layout-encoder injection points

Every number below comes from doda_official/configs/DODA/DODA_wheat_ldm_kl_4_layout_clip.yaml,
doda_official/ldm/models/diffusion/layout_ddpm.py, ldm/modules/encoders/modules.py, the paper's Tables 4/5,
and our own scripts (build_dodapp_tiled.py, prepare_dodapp_variants.py, train_fair.py).
Drawing units are inches (1 data unit = 1 inch) so text sizes are predictable.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "architecture_diagrams")
os.makedirs(OUT, exist_ok=True)

# palette
INK = "#0f172a"
GREY_BG, GREY_EC = "#f1f5f9", "#64748b"
RED_BG, RED_EC = "#fef2f2", "#dc2626"
GRN_BG, GRN_EC = "#ecfdf5", "#059669"
BLU_BG, BLU_EC = "#eff6ff", "#2563eb"
PUR_BG, PUR_EC = "#f5f3ff", "#7c3aed"
ORG_BG, ORG_EC = "#fff7ed", "#ea580c"
YEL_BG, YEL_EC = "#fefce8", "#ca8a04"

WARN = []


def new_fig(w=20.0, h=11.5, title="", subtitle=""):
    fig = plt.figure(figsize=(w, h), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    ax.text(w / 2, h - 0.42, title, ha="center", va="center", fontsize=21, fontweight="bold", color=INK)
    if subtitle:
        ax.text(w / 2, h - 0.82, subtitle, ha="center", va="center", fontsize=11.5, color="#475569")
    return fig, ax


def box(ax, x, y, w, h, title, lines=(), bg=GREY_BG, ec=GREY_EC, fs=9.2, tfs=10.6, name=""):
    """Rounded box with a bold title and body lines laid out top-down (checks for overflow)."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.12",
                                facecolor=bg, edgecolor=ec, linewidth=1.8))
    lh_t = 1.32 * tfs / 72.0
    lh_b = 1.30 * fs / 72.0
    pad = 0.09
    t_lines = title.split("\n") if title else []
    cur = y + h - pad
    for tl in t_lines:
        ax.text(x + w / 2, cur - lh_t / 2, tl, ha="center", va="center", fontsize=tfs, fontweight="bold", color=INK)
        cur -= lh_t
    cur -= 0.03
    for ln in lines:
        ax.text(x + w / 2, cur - lh_b / 2, ln, ha="center", va="center", fontsize=fs, color="#1e293b")
        cur -= lh_b
    need_h = (len(t_lines) * lh_t + len(lines) * lh_b + 2 * pad + 0.03)
    longest = max([len(s) for s in list(lines) + t_lines] + [1])
    need_w = longest * 0.56 * fs / 72.0 + 0.16
    if need_h > h + 0.02:
        WARN.append(f"[height] '{name or title[:30]}' needs {need_h:.2f} has {h:.2f}")
    if need_w > w + 0.02:
        WARN.append(f"[width ] '{name or title[:30]}' needs {need_w:.2f} has {w:.2f}")


def arrow(ax, p1, p2, color=INK, lw=2.0, style="-|>", rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=16, color=color, linewidth=lw,
                                 connectionstyle=f"arc3,rad={rad}", linestyle=ls, zorder=5))


def badge(ax, x, y, n, color=RED_EC, r=0.19):
    ax.add_patch(Circle((x, y), r, facecolor=color, edgecolor="white", linewidth=1.5, zorder=7))
    ax.text(x, y, str(n), ha="center", va="center", fontsize=11, fontweight="bold", color="white", zorder=8)


def band(ax, x, y, w, text, color):
    ax.text(x, y, text, ha="left", va="center", fontsize=12.5, fontweight="bold", color=color)
    ax.plot([x, x + w], [y - 0.2, y - 0.2], color=color, linewidth=1.6, alpha=0.6)


# =====================================================================================
# 1) OFFICIAL DODA
# =====================================================================================
def fig_official():
    fig, ax = new_fig(title="OFFICIAL DODA  -  Architecture and Data Flow (the base paper)",
                      subtitle="Xiang et al., WACV 2026  |  DODA = a diffusion image PAINTER (301.27M params); the detector is a separate model")

    band(ax, 0.4, 10.2, 19.2, "A.  PRE-TRAINING  (done once by the authors, 3 stages)", BLU_EC)
    box(ax, 0.4, 8.0, 2.55, 1.85, "GWHD train set", ["~3,657 photos", "1024x1024 + boxes", "(18 European farms)"], name="A1")
    box(ax, 3.25, 8.0, 3.45, 1.85, "Data prep (prepare_wheat_trainset)",
        ["3x3 overlapping crops 512x512", "(stride 256) of every photo", "graph-colored 3-layer mask,", "drop images needing >3 layers"], name="A2")
    box(ax, 7.0, 8.0, 3.7, 1.85, "Loader (wheat_dataset)",
        ["target: rotate +-90 / zoom-in 0.6-1.0", "(p=0.8) -> resize 256x256, flip 0.5", "reference = random 256x256 crop", "-> CLIP processor -> 224x224"], name="A3")
    box(ax, 11.0, 8.0, 2.4, 1.85, "Stage 1: VAE", ["f=4, ch 128", "170k iter, lr 2.5e-6", "batch 8"], bg=BLU_BG, ec=BLU_EC, name="A4")
    box(ax, 13.7, 8.0, 2.75, 1.85, "Stage 2: LDM + CLIP ref", ["224 ch, mult 1-2-4", "315k iter, lr 2.5e-5", "batch 16 (paper Table 4)"], bg=BLU_BG, ec=BLU_EC, name="A5")
    box(ax, 16.75, 8.0, 2.85, 1.85, "Stage 3: Layout-to-image", ["adds Layout Encoder", "80k iter, lr 1e-5, batch 16", "loss = L1 on noise"], bg=BLU_BG, ec=BLU_EC, name="A6")
    for a, b in [(2.95, 3.25), (6.7, 7.0), (10.7, 11.0), (13.4, 13.7), (16.45, 16.75)]:
        arrow(ax, (a, 8.92), (b, 8.92))
    box(ax, 11.0, 6.55, 8.6, 1.0, "DODA-wheat-resnet.ckpt   (the file we downloaded and reuse)",
        ["301.27M parameters  |  3.56 GB  |  frozen from here on"], bg=BLU_BG, ec=BLU_EC, name="ckpt")
    arrow(ax, (18.2, 8.0), (18.2, 7.55), color=BLU_EC)

    band(ax, 0.4, 6.15, 10.3, "B.  ADAPTING TO A NEW FARM  (generation time)", RED_EC)
    box(ax, 0.4, 4.2, 3.9, 1.65, "Random layout generator",
        ["generate_custom_layout.py", "3-49 random rotated rectangles", "on a 512x512 canvas, each box in", "ONE random R / G / B channel"], bg=RED_BG, ec=RED_EC, name="B1")
    box(ax, 4.6, 4.2, 2.35, 1.65, "Shrink 512 -> 256", ["whole field squeezed", "into ONE 256x256", "mask (boxes x 0.5)"], bg=RED_BG, ec=RED_EC, name="B2")
    box(ax, 7.25, 4.2, 3.0, 1.65, "Layout Encoder", ["3x256x256 mask + timestep", "-> 10 feature maps", "(see UNet diagram)"], bg=PUR_BG, ec=PUR_EC, name="B3")
    arrow(ax, (4.3, 5.0), (4.6, 5.0), color=RED_EC)
    arrow(ax, (6.95, 5.0), (7.25, 5.0), color=RED_EC)

    box(ax, 0.4, 2.1, 3.9, 1.6, "Reference photos (unlabeled)", ["a few photos of the new farm", "random 256x256 crop", "-> resized to 224x224"], bg=GREY_BG, ec=GREY_EC, name="B4")
    box(ax, 4.6, 2.1, 3.1, 1.6, "CLIP ViT-B/16 (frozen)", ["keeps only the [CLS] token", "= ONE vector, 1x768", "context length 1"], bg=RED_BG, ec=RED_EC, name="B5")
    box(ax, 8.0, 2.1, 2.25, 1.6, "Pure noise", ["64x64x3", "random"], bg=GREY_BG, ec=GREY_EC, name="B6")
    arrow(ax, (4.3, 2.9), (4.6, 2.9))

    box(ax, 10.65, 2.1, 3.15, 3.75, "UNet (frozen)",
        ["inputs:", "noisy latent 3x64x64", "timestep t", "context: CLIP 1x768", "layout: 10 maps", "", "Euler sampler,", "50 steps, CFG 1.5", "", "output: predicted", "noise (3x64x64)"], bg=PUR_BG, ec=PUR_EC, name="UNet")
    arrow(ax, (10.25, 5.0), (10.65, 5.0), color=PUR_EC)
    arrow(ax, (7.7, 3.45), (10.65, 3.95), color=GREY_EC, rad=-0.18)
    arrow(ax, (10.25, 2.9), (10.65, 2.9), color=GREY_EC)

    box(ax, 14.15, 3.15, 2.25, 1.7, "VAE decoder", ["64x64x3 latent", "-> 256x256x3", "photo"], bg=BLU_BG, ec=BLU_EC, name="B7")
    box(ax, 16.7, 3.15, 2.9, 1.7, "Synthetic photo", ["256x256 + boxes x 0.5", "boxes are TRUSTED", "(never checked)"], bg=RED_BG, ec=RED_EC, name="B8")
    box(ax, 16.7, 0.95, 2.9, 1.7, "Fine-tune detector", ["synthetic images only", "1 epoch, fixed LR,", "mosaic augmentation"], bg=GREY_BG, ec=GREY_EC, name="B9")
    arrow(ax, (13.8, 4.0), (14.15, 4.0), color=PUR_EC)
    arrow(ax, (16.4, 4.0), (16.7, 4.0), color=BLU_EC)
    arrow(ax, (18.15, 3.15), (18.15, 2.65), color=RED_EC)

    badge(ax, 4.15, 5.7, 1)
    badge(ax, 7.55, 3.55, 3)
    badge(ax, 19.4, 4.7, 2)

    ax.add_patch(FancyBboxPatch((0.4, 0.25), 15.7, 1.55, boxstyle="round,pad=0,rounding_size=0.12", facecolor="#fff1f2", edgecolor=RED_EC, linewidth=1.6))
    ax.text(0.65, 1.58, "Where the base paper is weak (what our fixes target):", fontsize=10.8, fontweight="bold", color=RED_EC, va="center")
    rows = [
        (1, "Whole field squeezed into one 256x256 pass: heads end up >=2x smaller per side than any training crop; overlapping boxes can share a channel (22.8% of heads lost on our dense real layouts)."),
        (2, "Nothing checks what was painted: in our audit of 200 tiles, 517 boxes had no wheat inside and 303 wheat heads had no box."),
        (3, "Style = one CLIP [CLS] vector from clean photos: no spatial detail, so tiny spikes, shadows and wind blur are not carried over."),
    ]
    yy = 1.28
    for n, t in rows:
        badge(ax, 0.72, yy, n, r=0.14)
        ax.text(1.0, yy, t, fontsize=9.3, va="center", color="#1e293b")
        yy -= 0.37
    fig.savefig(os.path.join(OUT, "1_Official_DODA_Architecture.png"), dpi=150)
    plt.close(fig)


# =====================================================================================
# 2) DODA++  (ours)
# =====================================================================================
def fig_ours():
    fig, ax = new_fig(title="OUR DODA++  -  Architecture, Fixes and Image Sizes",
                      subtitle="Same frozen DODA generator as the base paper. Everything new is in how masks are built, how boxes are checked, and what data we mix.")

    band(ax, 0.4, 10.2, 19.2, "1.  BUILD MASKS + STYLE, THEN GENERATE   (Fix 1: 2x2 tiling + graph coloring)", GRN_EC)
    box(ax, 0.4, 8.1, 3.1, 1.75, "Canada label files", ["140 .txt files, 512x512", "(only the BOXES are used;", "no Canada photo pixels)"], bg=GREY_BG, ec=GREY_EC, name="C1")
    box(ax, 3.85, 8.1, 3.45, 1.75, "Fix 1a: cut into quarters",
        ["2x2 grid -> 4 quarters, 256x256", "keep quarters with 4-14 boxes", "drop slivers < 12 px", "pick 4 random quarters"], bg=GRN_BG, ec=GRN_EC, name="C2")
    box(ax, 7.65, 8.1, 2.95, 1.75, "Fix 1b: graph coloring",
        ["touching boxes get different", "R/G/B channels (4 px margin)", "-> 4 masks, 256x256x3"], bg=GRN_BG, ec=GRN_EC, name="C3")
    arrow(ax, (3.5, 8.98), (3.85, 8.98), color=GRN_EC)
    arrow(ax, (7.3, 8.98), (7.65, 8.98), color=GRN_EC)

    box(ax, 0.4, 5.85, 3.1, 1.7, "Japan reference photos", ["15 unlabeled, 512x512", "9 crops each: 256x256", "(stride 128)"], bg=GREY_BG, ec=GREY_EC, name="C4")
    box(ax, 3.85, 5.85, 3.45, 1.7, "CLIP ViT-B/16 (frozen)", ["crop -> 224x224", "-> [CLS] vector 1x768", "= Japan's colour/light style"], bg=GREY_BG, ec=GREY_EC, name="C5")
    arrow(ax, (3.5, 6.7), (3.85, 6.7))

    box(ax, 10.95, 5.85, 3.6, 4.0, "Frozen DODA generator",
        ["(official checkpoint, unchanged)", "", "Layout Encoder + UNet + VAE", "", "4 tiles in ONE batch:", "4 x 3 x 64 x 64 noise", "25 Euler steps, CFG 1.0, FP16", "", "output: 4 tiles, 256x256x3"], bg=BLU_BG, ec=BLU_EC, name="C6")
    arrow(ax, (10.6, 8.98), (10.95, 8.5), color=GRN_EC)
    arrow(ax, (7.3, 6.7), (10.95, 6.7), color=GREY_EC)

    box(ax, 14.95, 6.45, 4.65, 2.75, "Glue the 4 tiles",
        ["2x2 stitch -> ONE 512x512 photo", "4 px seam blended", "boxes: right tiles +256 in x,", "bottom tiles +256 in y", "", "repeat: 200 tiles -> 50 photos"], bg=GRN_BG, ec=GRN_EC, name="C7")
    arrow(ax, (14.55, 7.85), (14.95, 7.85), color=BLU_EC)
    badge(ax, 0.72, 9.55, "1", color=GRN_EC)

    band(ax, 0.4, 5.15, 19.2, "2.  CLEAN, EXPAND, TRAIN, DEPLOY   (Fix 2: box check   |   Fix 3: tiny/crowded + weather)", GRN_EC)
    box(ax, 0.4, 1.55, 4.15, 3.25, "Fix 2: TL-CBR box check",
        ["Canada YOLO looks at the 512x512 photo", "box inside a layout box (IoU>=0.20,", "  conf>=0.12): snap, 0.4 layout + 0.6 YOLO", "    -> 1,196 kept", "no wheat found there: delete -> 517", "outside all boxes, conf>=0.38:", "  add a new box -> 303", "only the .txt file changes"], bg=GRN_BG, ec=GRN_EC, fs=8.8, name="D1")
    box(ax, 0.4, 0.2, 4.15, 1.05, "Canada YOLO (source_only.pt)", ["YOLOv8n, 140 Canada photos, 100 epochs"], bg=GREY_BG, ec=GREY_EC, fs=8.8, tfs=10, name="Canada")
    arrow(ax, (2.5, 1.25), (2.5, 1.55), color=GREY_EC)
    box(ax, 4.85, 2.35, 3.55, 2.45, "Set G (Fix 1 + 2)", ["50 photos 512x512", "1,499 clean boxes"], bg=GRN_BG, ec=GRN_EC, name="G")
    box(ax, 8.7, 1.55, 3.45, 3.25, "Fix 3A: tiny + crowded",
        ["4 photos, each shrunk to 256x256,", "glued 2x2 -> 512x512", "~110 tiny heads, boxes x 0.5", "Set J = 50 G + 40 Japan", "composites + 30 Canada", "composites = 120 photos"], bg=GRN_BG, ec=GRN_EC, fs=8.8, name="D2")
    box(ax, 12.45, 1.55, 3.2, 3.25, "Fix 3B: weather",
        ["shadow / dusk + grain /", "wind blur / fog on 512x512", "photos, boxes unchanged", "Set H = J + 50 Japan", "weather + 60 Canada", "weather = 230 photos"], bg=GRN_BG, ec=GRN_EC, fs=8.8, name="D3")
    arrow(ax, (4.55, 3.5), (4.85, 3.5), color=GRN_EC)
    arrow(ax, (8.4, 3.5), (8.7, 3.5), color=GRN_EC)
    arrow(ax, (12.15, 3.2), (12.45, 3.2), color=GRN_EC)
    arrow(ax, (17.3, 6.45), (17.3, 5.15), color=GRN_EC, rad=0.0)
    ax.plot([17.3, 2.5], [5.15, 5.15], color=GRN_EC, linewidth=0, alpha=0)
    arrow(ax, (17.3, 5.05), (2.5, 4.85), color=GRN_EC, rad=0.0, ls=(0, (4, 3)), lw=1.4)

    box(ax, 15.95, 2.65, 3.65, 2.15, "Co-train YOLOv8n",
        ["synthetic + 140 REAL Canada", "freeze first 10 layers", "SGD lr 0.0005, imgsz 512", "J: 260 x 17 ep | H: 370 x 12 ep"], bg=ORG_BG, ec=ORG_EC, fs=8.6, tfs=10.2, name="D4")
    box(ax, 15.95, 0.2, 3.65, 2.1, "Deploy / test",
        ["any photo -> 512x512", "-> YOLOv8n only", "3.6 ms per image", "no diffusion, no CLIP"], bg=PUR_BG, ec=PUR_EC, fs=8.8, tfs=10.4, name="D5")
    arrow(ax, (15.65, 3.6), (15.95, 3.7), color=ORG_EC)
    arrow(ax, (17.8, 2.65), (17.8, 2.3), color=ORG_EC)

    badge(ax, 0.72, 4.5, "2", color=GRN_EC)
    badge(ax, 8.98, 4.5, "3", color=GRN_EC)
    ax.text(5.15, 0.75, "Sizes: 1024 -> 512 (dataset)   512 -> 4 x 256 (masks)   256 -> 64 (latent) -> 256 (tiles)   4 x 256 -> 512 (photo)",
            fontsize=9.6, color="#334155", va="center", style="italic")
    ax.text(5.15, 0.42, "Dashed arrow: Sets G, J and H are all built from the stitched photos and then cleaned/expanded in the order shown.",
            fontsize=9.0, color="#64748b", va="center")
    fig.savefig(os.path.join(OUT, "2_DODA_plus_plus_Architecture.png"), dpi=150)
    plt.close(fig)


# =====================================================================================
# 3) UNET + LAYOUT ENCODER
# =====================================================================================
def fig_unet():
    fig, ax = new_fig(title="THE DIFFUSION UNet (shared by DODA and DODA++)  -  with the Layout Encoder",
                      subtitle="From doda_official config: 224 base channels, multipliers 1-2-4, attention at 32x32 and 16x16, 8 heads, context 768. Maps m1..m10 are ADDED into the skip paths.")

    # ----- left: inputs + layout encoder
    box(ax, 0.3, 8.9, 3.7, 1.1, "Noisy latent z_t", ["3 x 64 x 64"], bg=GREY_BG, ec=GREY_EC, name="in1")
    box(ax, 0.3, 7.55, 3.7, 1.1, "Timestep t (0-999)", ["sin embedding -> MLP 224 -> 896"], bg=GREY_BG, ec=GREY_EC, fs=8.8, name="in2")
    box(ax, 0.3, 6.2, 3.7, 1.1, "CLIP [CLS] vector", ["1 x 768 (sequence of length 1)"], bg=RED_BG, ec=RED_EC, name="in3")
    box(ax, 0.3, 4.85, 3.7, 1.1, "Layout mask", ["3 x 256 x 256 (R/G/B layers)"], bg=GREY_BG, ec=GREY_EC, name="in4")
    arrow(ax, (2.15, 4.85), (2.15, 4.55), color=PUR_EC)
    box(ax, 0.3, 0.45, 3.7, 4.1, "Layout Encoder",
        ["conv 3->64", "ResBlock 64->128, Down  (128x128)", "ResBlock 128->256, Down (64x64)", "ResBlock 256->512 -> 224", "then a UNet-shaped ladder", "(also takes timestep t)", "", "emits 10 maps:", "m1-m3   64x64x224", "m4      32x32x224", "m5-m6   32x32x448", "m7      16x16x448", "m8-m10  16x16x896"],
        bg=PUR_BG, ec=PUR_EC, fs=8.6, tfs=10.4, name="LE")

    # ----- center/right: UNet U-shape
    rows = 10
    top, bot = 10.0, 0.55
    rh = (top - bot) / rows          # row height
    gap = 0.07
    ex, ew = 4.7, 4.6               # encoder column
    dx, dw = 11.1, 4.6              # decoder column
    enc = [
        ("conv_in 3->224", "64x64", GREY_BG, GREY_EC),
        ("ResBlock 224", "64x64", BLU_BG, BLU_EC),
        ("ResBlock 224", "64x64", BLU_BG, BLU_EC),
        ("Downsample 224", "-> 32x32", ORG_BG, ORG_EC),
        ("ResBlock + Attn 448", "32x32", PUR_BG, PUR_EC),
        ("ResBlock + Attn 448", "32x32", PUR_BG, PUR_EC),
        ("Downsample 448", "-> 16x16", ORG_BG, ORG_EC),
        ("ResBlock + Attn 896", "16x16", PUR_BG, PUR_EC),
        ("ResBlock + Attn 896", "16x16", PUR_BG, PUR_EC),
    ]
    dec = [  # d0 (bottom) ... d8 (top)
        ("ResBlock + Attn 896", "16x16", PUR_BG, PUR_EC),
        ("ResBlock + Attn 896", "16x16", PUR_BG, PUR_EC),
        ("ResBlock + Attn 896, Up", "-> 32x32", PUR_BG, PUR_EC),
        ("ResBlock + Attn 448", "32x32", PUR_BG, PUR_EC),
        ("ResBlock + Attn 448", "32x32", PUR_BG, PUR_EC),
        ("ResBlock + Attn 448, Up", "-> 64x64", PUR_BG, PUR_EC),
        ("ResBlock 224", "64x64", BLU_BG, BLU_EC),
        ("ResBlock 224", "64x64", BLU_BG, BLU_EC),
        ("ResBlock 224", "64x64", BLU_BG, BLU_EC),
    ]
    ax.text(ex + ew / 2, top + 0.17, "ENCODER (down path)", ha="center", fontsize=11, fontweight="bold", color=INK)
    ax.text(dx + dw / 2, top + 0.17, "DECODER (up path)", ha="center", fontsize=11, fontweight="bold", color=INK)

    def row_y(k):
        return top - (k + 1) * rh + gap / 2

    def small(x, y, w, h, t1, t2, bg, ec):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08", facecolor=bg, edgecolor=ec, linewidth=1.5))
        ax.text(x + 0.12, y + h / 2, t1, ha="left", va="center", fontsize=9.6, fontweight="bold", color=INK)
        ax.text(x + w - 0.12, y + h / 2, t2, ha="right", va="center", fontsize=9.2, color="#334155")

    for k in range(9):
        y = row_y(k)
        small(ex, y, ew, rh - gap, f"e{k}  {enc[k][0]}", enc[k][1], enc[k][2], enc[k][3])
        d_idx = 8 - k   # decoder block at the same row
        small(dx, y, dw, rh - gap, f"d{d_idx}  {dec[d_idx][0]}", dec[d_idx][1], dec[d_idx][2], dec[d_idx][3])
        # skip arrow with + map
        ymid = y + (rh - gap) / 2
        arrow(ax, (ex + ew, ymid), (dx, ymid), color="#94a3b8", lw=1.6)
        cx = (ex + ew + dx) / 2
        ax.add_patch(Circle((cx, ymid), 0.17, facecolor="white", edgecolor=PUR_EC, linewidth=1.8, zorder=6))
        ax.text(cx, ymid, "+", ha="center", va="center", fontsize=12, fontweight="bold", color=PUR_EC, zorder=7)
        ax.text(cx, ymid + 0.3, f"skip + m{k + 1}", ha="center", va="center", fontsize=8.2, color=PUR_EC, fontweight="bold")
        if k < 8:
            arrow(ax, (ex + ew / 2, y), (ex + ew / 2, y - gap - 0.0), color=INK, lw=1.2)
        if d_idx > 0:
            pass

    # bottleneck row (k = 9)
    yb = row_y(9)
    bw = (dx + dw) - ex
    ax.add_patch(FancyBboxPatch((ex, yb), bw, rh - gap, boxstyle="round,pad=0,rounding_size=0.08", facecolor=YEL_BG, edgecolor=YEL_EC, linewidth=1.8))
    ax.text(ex + 0.15, yb + (rh - gap) / 2, "BOTTLENECK   ResBlock -> Attn -> ResBlock, 896 @ 16x16", ha="left", va="center", fontsize=10, fontweight="bold", color=INK)
    ax.text(ex + bw - 0.15, yb + (rh - gap) / 2, "h = h + m10", ha="right", va="center", fontsize=10, fontweight="bold", color=PUR_EC)
    arrow(ax, (ex + ew / 2, row_y(8)), (ex + ew / 2, yb + rh - gap), color=INK, lw=1.4)
    arrow(ax, (dx + dw / 2, yb + rh - gap), (dx + dw / 2, row_y(8) + 0.0), color=INK, lw=1.4)

    # in / out arrows
    arrow(ax, (4.0, 9.45), (ex, row_y(0) + (rh - gap) / 2 + 0.0), color=INK, lw=1.8)
    arrow(ax, (4.0, 5.4), (4.35, 3.0), color=PUR_EC, lw=1.4, rad=-0.1, ls=(0, (4, 3)))
    ax.text(4.2, 3.55, "m1..m10", fontsize=8.5, color=PUR_EC, fontweight="bold", rotation=0)
    # output
    fx = dx + dw + 0.35
    oy, oh = 8.65, 1.45
    ax.add_patch(FancyBboxPatch((fx, oy), 3.35, oh, boxstyle="round,pad=0,rounding_size=0.1", facecolor=GRN_BG, edgecolor=GRN_EC, linewidth=1.8))
    ax.text(fx + 1.675, oy + 1.15, "GroupNorm + SiLU", ha="center", fontsize=9.3, color="#1e293b")
    ax.text(fx + 1.675, oy + 0.85, "conv 224 -> 3", ha="center", fontsize=9.3, color="#1e293b")
    ax.text(fx + 1.675, oy + 0.48, "OUTPUT: predicted noise", ha="center", fontsize=10, fontweight="bold", color=INK)
    ax.text(fx + 1.675, oy + 0.18, "3 x 64 x 64", ha="center", fontsize=9.3, color="#1e293b")
    arrow(ax, (dx + dw, row_y(0) + (rh - gap) / 2), (fx, oy + oh / 2), color=INK, lw=1.8)

    # legend / facts (right column)
    box(ax, fx, 5.80, 3.35, 2.55, "How it is conditioned",
        ["Time t: added in every ResBlock", "CLIP vector: cross-attention in", "every Attn block (1 token only)", "Layout: m1..m10 added to the", "skip paths + bottleneck"], bg=GREY_BG, ec=GREY_EC, fs=8.5, tfs=10.2, name="legend1")
    box(ax, fx, 3.15, 3.35, 2.40, "Training facts",
        ["Loss: L1 | predicted noise - true", "noise |  (eps-prediction, T=1000)", "Layout stage: down path +", "bottleneck run under no_grad;", "gradients reach the layout", "encoder and the decoder half"], bg=GREY_BG, ec=GREY_EC, fs=8.3, tfs=10.2, name="legend2")
    box(ax, fx, 1.25, 3.35, 1.65, "Colour key",
        ["blue  ResBlock   purple  ResBlock + Attn", "orange  Down/Up-sample  yellow  bottleneck"], bg=GREY_BG, ec=GREY_EC, fs=8.0, tfs=10.0, name="legend3")
    fig.savefig(os.path.join(OUT, "3_UNet_and_Layout_Encoder.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    fig_official()
    fig_ours()
    fig_unet()
    for w in WARN:
        print(w)
    print("saved to", OUT, os.listdir(OUT))
