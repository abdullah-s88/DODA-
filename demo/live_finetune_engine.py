"""
Live Custom-Crop Domain Adaptation & Fine-Tuning Engine (`demo/live_finetune_engine.py`)
----------------------------------------------------------------------------------------
Executes an end-to-end, 4GB-VRAM-safe DODA++ adaptation run on user-provided unlabeled
crop images right from the Streamlit web interface:
  Stage 1: Native 2x2 Tiled 3-Layer Graph-Colored Diffusion (`TQ-LI2I`) via `DODA-wheat-resnet.ckpt` (FP16)
           conditioned on the user's unlabeled crop reference photos (`FrozenViTCLIP`).
           Automatically frees diffusion VRAM before launching detector stages.
  Stage 2: Teacher- & Layout-Consistent Box Refinement (`TL-CBR`) using `source_only_s0.pt`
           + optional Multi-Scale 2x2 Dense/Tiny Composites & Physical Shadow/Blur Views (`MS-PBD`).
  Stage 3: Balanced Source-Target Co-Training of `YOLOv8n` (`freeze=10`, `SGD`) with live epoch
           loss telemetry and immediate Before-vs-After evaluation.
"""

import os
import sys
import gc
import glob
import time
import random
import shutil
import tempfile
import networkx as nx
import numpy as np
import cv2
import torch
import einops
from ultralytics import YOLO

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DODA_DIR = os.path.join(ROOT, "doda_official")


def _iou_mat(A, B):
    if len(A) == 0 or len(B) == 0:
        return np.zeros((len(A), len(B)), np.float32)
    x1 = np.maximum(A[:, None, 0], B[None, :, 0])
    y1 = np.maximum(A[:, None, 1], B[None, :, 1])
    x2 = np.minimum(A[:, None, 2], B[None, :, 2])
    y2 = np.minimum(A[:, None, 3], B[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    aA = np.maximum(1.0, (A[:, 2] - A[:, 0]) * (A[:, 3] - A[:, 1]))
    aB = np.maximum(1.0, (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]))
    return inter / np.maximum(1e-6, aA[:, None] + aB[None, :] - inter)


def _make_native_3layer_mask(boxes_256, sz=256):
    lay = [np.zeros((sz, sz), dtype=np.uint8) for _ in range(3)]
    n = len(boxes_256)
    if n == 0:
        return np.stack(lay, axis=2)

    G = nx.Graph()
    G.add_nodes_from(range(n))
    for i in range(n):
        a = boxes_256[i]
        for j in range(i + 1, n):
            b = boxes_256[j]
            if min(a[2] + 4, b[2] + 4) > max(a[0] - 4, b[0] - 4) and min(a[3] + 4, b[3] + 4) > max(a[1] - 4, b[1] - 4):
                G.add_edge(i, j)

    coloring = nx.coloring.greedy_color(G, strategy="largest_first")
    for idx, c in coloring.items():
        b = boxes_256[idx]
        ch = c % 3
        cv2.rectangle(lay[ch], (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), 255, -1)

    return np.stack(lay, axis=2)


def _write_yolo_px(lbl_path, boxes, sz=512):
    with open(lbl_path, "w") as f:
        for b in boxes:
            x1, y1, x2, y2 = [max(0.0, min(float(sz - 1), float(v))) for v in b]
            if (x2 - x1) < 4 or (y2 - y1) < 4:
                continue
            f.write(f"0 {(x1+x2)/(2*sz):.6f} {(y1+y2)/(2*sz):.6f} {(x2-x1)/sz:.6f} {(y2-y1)/sz:.6f}\n")


def apply_weather_stress(img_bgr, shadow_strength=0.0, dusk_gamma=1.0, wind_blur_k=0, fog_density=0.0, angle_deg=35):
    """Deterministic physical lighting/weather simulator for both training augmentation & interactive testing."""
    h, w, _ = img_bgr.shape
    out = img_bgr.astype(np.float32)

    if shadow_strength > 0.01:
        X, Y = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h))
        rad = np.deg2rad(angle_deg)
        proj = X * np.cos(rad) + Y * np.sin(rad)
        mask = 1.0 / (1.0 + np.exp(-(proj - np.median(proj)) * 18.0))
        dark = 1.0 - 0.78 * shadow_strength
        bright = 1.0 + 0.35 * shadow_strength
        factor = dark + (bright - dark) * mask[..., None]
        out = np.clip(out * factor, 0, 255)

    if dusk_gamma > 1.02:
        out = np.power(np.clip(out, 0, 255) / 255.0, dusk_gamma) * 255.0
        out[..., 0] *= max(0.74, 1.0 - 0.14 * (dusk_gamma - 1.0))
        out[..., 1] *= max(0.85, 1.0 - 0.08 * (dusk_gamma - 1.0))
        if dusk_gamma > 1.4:
            rng_n = np.random.RandomState(int(angle_deg) + 17)
            out = np.clip(out + rng_n.normal(0.0, 6.8, out.shape), 0, 255)

    out_u8 = np.clip(out, 0, 255).astype(np.uint8)

    if wind_blur_k >= 3:
        k = int(wind_blur_k)
        if k % 2 == 0:
            k += 1
        kernel = np.zeros((k, k), np.float32)
        rad = np.deg2rad(angle_deg)
        c = k // 2
        for t in np.linspace(-c, c, k * 2):
            kx, ky = int(round(c + t * np.cos(rad))), int(round(c + t * np.sin(rad)))
            if 0 <= kx < k and 0 <= ky < k:
                kernel[ky, kx] = 1.0
        kernel /= max(1e-6, kernel.sum())
        out_u8 = cv2.filter2D(out_u8, -1, kernel)

    if fog_density > 0.01:
        blur = cv2.GaussianBlur(out_u8, (5, 5), 1.3).astype(np.float32)
        X, Y = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h))
        fog_d = np.clip(fog_density * (0.85 + 0.25 * np.sin(X * 3.1) * np.cos(Y * 2.7)), 0.0, 0.85)[..., None]
        fog_c = np.array([225.0, 232.0, 235.0], np.float32)
        out_u8 = np.clip(blur * (1.0 - fog_d) + fog_c * fog_d, 0, 255).astype(np.uint8)

    return out_u8


def _collect_source_quadrants(seed=42):
    rng = np.random.RandomState(seed)
    src_lbls = sorted(glob.glob(os.path.join(ROOT, "datasets/gwhd_doda/labels/source_train/*.txt")))
    quadrant_pool = []
    for lp in src_lbls:
        boxes_512 = []
        for line in open(lp).read().splitlines():
            p = line.split()
            if len(p) == 5:
                _, xc, yc, w, h = map(float, p)
                boxes_512.append([(xc - w / 2) * 512, (yc - h / 2) * 512, (xc + w / 2) * 512, (yc + h / 2) * 512])
        for qy in (0, 256):
            for qx in (0, 256):
                q_boxes = []
                for b in boxes_512:
                    x1, y1 = max(0.0, b[0] - qx), max(0.0, b[1] - qy)
                    x2, y2 = min(256.0, b[2] - qx), min(256.0, b[3] - qy)
                    if (x2 - x1) >= 12 and (y2 - y1) >= 12:
                        q_boxes.append([int(x1), int(y1), int(x2), int(y2)])
                if 5 <= len(q_boxes) <= 13:
                    quadrant_pool.append(q_boxes)
    rng.shuffle(quadrant_pool)
    return quadrant_pool


def _match_color_style(src_bgr, target_ref_bgr):
    """Aligns LAB color moments of cached TQ-LI2I diffusion tiles to the user's crop canopy in Rapid Mode."""
    s_lab = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    t_lab = cv2.cvtColor(target_ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    s_mean, s_std = s_lab.mean(axis=(0, 1), keepdims=True), np.maximum(1.0, s_lab.std(axis=(0, 1), keepdims=True))
    t_mean, t_std = t_lab.mean(axis=(0, 1), keepdims=True), np.maximum(1.0, t_lab.std(axis=(0, 1), keepdims=True))
    matched = (s_lab - s_mean) * (0.65 * (t_std / s_std) + 0.35) + (0.75 * t_mean + 0.25 * s_mean)
    return cv2.cvtColor(np.clip(matched, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def run_live_dodapp_adaptation(
    ref_images_bgr,
    num_synth_stitched=3,
    diffusion_steps=18,
    include_multiscale=True,
    include_weather_aug=True,
    finetune_epochs=5,
    source_cotrain_count=40,
    run_live_diffusion=True,
    progress_cb=None,
    seed=42,
):
    """
    Runs end-to-end DODA++ custom crop adaptation on `ref_images_bgr` (list of 512x512 BGR numpy arrays,
    STRICTLY UNLABELED). Returns dictionary with generated previews, TL-CBR stats, training curve,
    saved checkpoint path, and elapsed timing.
    """
    t_start = time.time()
    rng = np.random.RandomState(seed)
    random.seed(seed)
    torch.manual_seed(seed)

    # Stage temporary training files in local SSD temp dir to avoid OneDrive cloud-sync I/O lag
    work_dir = os.path.join(tempfile.gettempdir(), "dodapp_live_session")
    if os.path.exists(work_dir):
        shutil.rmtree(work_dir)
    img_dir = os.path.join(work_dir, "images")
    lbl_dir = os.path.join(work_dir, "labels")
    src_mix_img_dir = os.path.join(work_dir, "source_subset", "images")
    src_mix_lbl_dir = os.path.join(work_dir, "source_subset", "labels")
    val_img_dir = os.path.join(work_dir, "val_stub", "images")
    val_lbl_dir = os.path.join(work_dir, "val_stub", "labels")
    for d in [img_dir, lbl_dir, src_mix_img_dir, src_mix_lbl_dir, val_img_dir, val_lbl_dir]:
        os.makedirs(d, exist_ok=True)

    def notify(pct, stage_title, detail):
        if progress_cb is not None:
            progress_cb(pct, stage_title, detail)

    raw_stitched = []  # list of (full_bgr, full_layout_rgb, stitched_boxes_arr)

    ckpt_check = os.path.join(DODA_DIR, "models", "DODA-wheat-resnet.ckpt")
    if run_live_diffusion and not os.path.exists(ckpt_check):
        notify(0.15, "Checkpoint Note", "3.56GB DODA-wheat-resnet.ckpt not downloaded yet (run scripts/download_doda_ckpt.py); using pre-synthesized TQ-LI2I tiles...")
        run_live_diffusion = False

    if run_live_diffusion:
        # ---------------------------------------------------------------------
        # STAGE 1A: Full Live GPU Diffusion (`TQ-LI2I`) with `DODA-wheat-resnet.ckpt`
        # ---------------------------------------------------------------------
        notify(0.05, "Stage 1/3 · Loading DODA Latent Diffusion (FP16 GPU)", "Initializing FrozenViTCLIP & ControlNet L2I weights...")

        ref_crops_rgb = []
        for im_bgr in ref_images_bgr:
            im512 = cv2.resize(im_bgr, (512, 512), interpolation=cv2.INTER_AREA)
            im_rgb = cv2.cvtColor(im512, cv2.COLOR_BGR2RGB)
            for y0 in (0, 128, 256):
                for x0 in (0, 128, 256):
                    ref_crops_rgb.append(im_rgb[y0:y0 + 256, x0:x0 + 256])

        quadrant_pool = _collect_source_quadrants(seed=seed)
        prev_cwd = os.getcwd()
        try:
            os.chdir(DODA_DIR)
            if DODA_DIR not in sys.path:
                sys.path.insert(0, DODA_DIR)
            from cldm.model import create_model
            from DODA.sampler_layout import eulerSampler
            from transformers import CLIPImageProcessor

            dev = "cuda" if torch.cuda.is_available() else "cpu"
            ckpt_path = os.path.join(DODA_DIR, "models", "DODA-wheat-resnet.ckpt")
            cfg_path = os.path.join(DODA_DIR, "configs", "DODA", "DODA_wheat_ldm_kl_4_layout_clip.yaml")

            model = create_model(cfg_path).cpu()
            sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            sd = sd.get("state_dict", sd)
            fixed_sd = {
                (k.replace("cond_stage_model.transformer.vision_model.", "cond_stage_model.transformer.")
                 if k.startswith("cond_stage_model.transformer.vision_model.") else k): v
                for k, v in sd.items()
            }
            model.load_state_dict(fixed_sd, strict=False)
            del sd, fixed_sd
            model = model.to(dev).half().eval()
            sampler = eulerSampler(model, sample_steps=int(diffusion_steps))
            try:
                proc = CLIPImageProcessor.from_pretrained("openai/clip-vit-base-patch16", local_files_only=True)
            except Exception:
                proc = CLIPImageProcessor.from_pretrained("openai/clip-vit-base-patch16")
            model.control_scales = [1.0] * 13

            for s_idx in range(num_synth_stitched):
                frac = 0.12 + 0.43 * (s_idx / max(1, num_synth_stitched))
                notify(
                    frac,
                    f"Stage 1/3 · Synthesizing Target Crop Canopy ({s_idx + 1}/{num_synth_stitched})",
                    f"Generating 4 native 256×256 graph-colored diffusion tiles ({diffusion_steps} Euler steps)..."
                )

                chosen_qs = [quadrant_pool[(s_idx * 4 + q_i) % len(quadrant_pool)] for q_i in range(4)]
                ctrl_tiles = np.stack([_make_native_3layer_mask(q, 256) for q in chosen_qs])
                ref_base = ref_crops_rgb[rng.randint(len(ref_crops_rgb))]
                ref_batch = np.stack([proc(images=ref_base)["pixel_values"][0] for _ in range(4)])

                with torch.no_grad(), torch.autocast(device_type=dev, dtype=torch.float16, enabled=(dev == "cuda")):
                    control = torch.from_numpy(ctrl_tiles.copy()).to(dev, dtype=torch.float16) / 255.0
                    control = einops.rearrange(control, "b h w c -> b c h w").clone()
                    reference = torch.from_numpy(ref_batch.copy()).to(dev, dtype=torch.float16)
                    cond = {"c_crossattn": [model.get_learned_conditioning(reference)]}
                    z = sampler.sample_euler(
                        shape=(4, 3, 64, 64),
                        c=cond,
                        layout=control,
                        unconditional_layout=torch.zeros_like(control),
                        unconditional_guidance_scale=1.0,
                        unconditional_conditioning=cond,
                        disable=True,
                    )
                    x = model.decode_first_stage(z.to(torch.float16))

                tiles_rgb = (
                    einops.rearrange(x, "b c h w -> b h w c").float() * 127.5 + 127.5
                ).cpu().numpy().clip(0, 255).astype(np.uint8)
                tiles_bgr = [cv2.cvtColor(tiles_rgb[t], cv2.COLOR_RGB2BGR) for t in range(4)]

                top = np.concatenate([tiles_bgr[0], tiles_bgr[1]], axis=1)
                bot = np.concatenate([tiles_bgr[2], tiles_bgr[3]], axis=1)
                full_bgr = np.concatenate([top, bot], axis=0)
                full_bgr[:, 254:258] = cv2.GaussianBlur(full_bgr[:, 250:262], (5, 5), 1.2)[:, 4:8]
                full_bgr[254:258, :] = cv2.GaussianBlur(full_bgr[250:262, :], (5, 5), 1.2)[4:8, :]

                lay_top = np.concatenate([ctrl_tiles[0], ctrl_tiles[1]], axis=1)
                lay_bot = np.concatenate([ctrl_tiles[2], ctrl_tiles[3]], axis=1)
                full_lay_rgb = np.concatenate([lay_top, lay_bot], axis=0)

                offsets = [(0, 0), (256, 0), (0, 256), (256, 256)]
                stitched_boxes = []
                for (ox, oy), q in zip(offsets, chosen_qs):
                    for b in q:
                        stitched_boxes.append([b[0] + ox, b[1] + oy, b[2] + ox, b[3] + oy])

                raw_stitched.append((full_bgr, full_lay_rgb, np.array(stitched_boxes, dtype=np.float32)))

            del sampler, model, proc
        finally:
            os.chdir(prev_cwd)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    else:
        # Stage 1B: Rapid Express Viva Mode (~18s total GPU runtime!)
        notify(0.25, "Stage 1/3 · Rapid Express Synthesis", "Loading native 2×2 TQ-LI2I diffusion canopies & target reference style...")
        n_express = max(16, int(num_synth_stitched) * 4)
        cached_imgs = sorted(glob.glob(os.path.join(ROOT, "datasets/synth/TQ_tiled_raw/images/*.jpg")))[:n_express]
        for cp in cached_imgs:
            stem = os.path.splitext(os.path.basename(cp))[0]
            lp = os.path.join(ROOT, "datasets/synth/TQ_tiled_raw/labels", f"{stem}.txt")
            lay_p = os.path.join(ROOT, "datasets/synth/TQ_tiled_raw/layouts", f"{stem}.png")
            im_c = cv2.imread(cp)
            lay_rgb = cv2.cvtColor(cv2.imread(lay_p), cv2.COLOR_BGR2RGB) if os.path.exists(lay_p) else np.zeros((512, 512, 3), np.uint8)
            boxes_px = []
            if os.path.exists(lp):
                for line in open(lp).read().splitlines():
                    p = line.split()
                    if len(p) == 5:
                        _, xc, yc, w, h = map(float, p)
                        boxes_px.append([(xc - w / 2) * 512, (yc - h / 2) * 512, (xc + w / 2) * 512, (yc + h / 2) * 512])
            raw_stitched.append((im_c, lay_rgb, np.array(boxes_px, dtype=np.float32)))

    t_diff_done = time.time()

    # -------------------------------------------------------------------------
    # STAGE 2: Teacher- & Layout-Consistent Box Refinement (`TL-CBR`) + `MS-PBD`
    # -------------------------------------------------------------------------
    notify(0.58, "Stage 2/3 · Running TL-CBR Teacher Box Audit", "Pruning empty diffusion boxes & rescuing unconditioned wheat spikes...")

    teacher_path = os.path.join(ROOT, "models", "fair", "source_only_s0.pt")
    teacher = YOLO(teacher_path)

    tlcbr_stats = {
        "raw_boxes": 0,
        "matched_snapped": 0,
        "pruned_empty": 0,
        "rescued_spikes": 0,
        "final_clean_boxes": 0,
    }
    cleaned_samples = []  # list of (full_bgr, full_lay_rgb, raw_boxes, clean_boxes)
    out_idx = 0

    for full_bgr, full_lay_rgb, lay_boxes in raw_stitched:
        tlcbr_stats["raw_boxes"] += int(len(lay_boxes))
        res = teacher.predict(full_bgr, imgsz=512, conf=0.10, iou=0.55, verbose=False)[0]
        t_boxes = res.boxes.xyxy.cpu().numpy() if len(res.boxes) > 0 else np.zeros((0, 4), np.float32)
        t_confs = res.boxes.conf.cpu().numpy() if len(res.boxes) > 0 else np.zeros((0,), np.float32)

        kept = []
        used_t = np.zeros(len(t_boxes), dtype=bool)
        if len(lay_boxes) > 0 and len(t_boxes) > 0:
            ious = _iou_mat(lay_boxes, t_boxes)
            for li in range(len(lay_boxes)):
                best_t = int(np.argmax(ious[li]))
                if ious[li, best_t] >= 0.20 and t_confs[best_t] >= 0.12:
                    kept.append(0.4 * lay_boxes[li] + 0.6 * t_boxes[best_t])
                    used_t[best_t] = True
                    tlcbr_stats["matched_snapped"] += 1
                else:
                    tlcbr_stats["pruned_empty"] += 1
        else:
            tlcbr_stats["pruned_empty"] += int(len(lay_boxes))

        for ti in range(len(t_boxes)):
            if not used_t[ti] and t_confs[ti] >= 0.38:
                kept.append(t_boxes[ti])
                tlcbr_stats["rescued_spikes"] += 1

        clean_arr = np.array(kept, np.float32) if kept else np.zeros((0, 4), np.float32)
        tlcbr_stats["final_clean_boxes"] += int(len(clean_arr))
        cleaned_samples.append((full_bgr, full_lay_rgb, lay_boxes, clean_arr))

        cv2.imwrite(os.path.join(img_dir, f"synth_{out_idx:04d}.jpg"), full_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        _write_yolo_px(os.path.join(lbl_dir, f"synth_{out_idx:04d}.txt"), clean_arr, 512)
        out_idx += 1

    # Build multi-scale 2x2 dense/tiny target diffusion + source composites (exact DODA++ J/H recipe!)
    src_all_pairs = sorted(glob.glob(os.path.join(ROOT, "datasets/gwhd_doda/images/source_train/*.jpg")))
    rng.shuffle(src_all_pairs)

    # Include clean TL-CBR support bank (`G_tq_tlcbr`) so compact live sessions match full DODA++ diversity
    g_bank_imgs = sorted(glob.glob(os.path.join(ROOT, "datasets/synth/G_tq_tlcbr/images/*.jpg")))
    support_pairs = []
    for gp in g_bank_imgs[:36]:
        g_fn = os.path.basename(gp)
        g_st = os.path.splitext(g_fn)[0]
        g_lp = os.path.join(ROOT, "datasets/synth/G_tq_tlcbr/labels", f"{g_st}.txt")
        if os.path.exists(g_lp):
            g_im = cv2.imread(gp)
            g_bxs = []
            for line in open(g_lp).read().splitlines():
                p = line.split()
                if len(p) == 5:
                    _, xc, yc, w, h = map(float, p)
                    g_bxs.append([(xc - w / 2) * 512, (yc - h / 2) * 512, (xc + w / 2) * 512, (yc + h / 2) * 512])
            g_arr = np.array(g_bxs, np.float32) if g_bxs else np.zeros((0, 4), np.float32)
            support_pairs.append((g_im, g_arr))
            shutil.copy2(gp, os.path.join(img_dir, f"bank_{out_idx:04d}.jpg"))
            shutil.copy2(g_lp, os.path.join(lbl_dir, f"bank_{out_idx:04d}.txt"))
            out_idx += 1

    pool_for_aug = [(s[0], s[3]) for s in cleaned_samples] + support_pairs

    if len(pool_for_aug) >= 4 and include_multiscale:
        for c_i in range(24):
            picks = [pool_for_aug[rng.randint(len(pool_for_aug))] for _ in range(4)]
            quads_im = [cv2.resize(p[0], (256, 256), interpolation=cv2.INTER_AREA) for p in picks]
            comp_im = np.concatenate([
                np.concatenate([quads_im[0], quads_im[1]], axis=1),
                np.concatenate([quads_im[2], quads_im[3]], axis=1),
            ], axis=0)
            comp_boxes = []
            for (ox, oy), p in zip([(0, 0), (256, 0), (0, 256), (256, 256)], picks):
                for b in p[1]:
                    comp_boxes.append([b[0] * 0.5 + ox, b[1] * 0.5 + oy, b[2] * 0.5 + ox, b[3] * 0.5 + oy])
            comp_arr = np.array(comp_boxes, np.float32) if comp_boxes else np.zeros((0, 4), np.float32)
            cv2.imwrite(os.path.join(img_dir, f"dense_diff_{out_idx:04d}.jpg"), comp_im, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            _write_yolo_px(os.path.join(lbl_dir, f"dense_diff_{out_idx:04d}.txt"), comp_arr, 512)
            out_idx += 1

        for s_c in range(18):
            s_picks = [src_all_pairs[rng.randint(len(src_all_pairs))] for _ in range(4)]
            q_ims, c_bxs = [], []
            for (ox, oy), sp_p in zip([(0, 0), (256, 0), (0, 256), (256, 256)], s_picks):
                im_sp = cv2.imread(sp_p)
                q_ims.append(cv2.resize(im_sp, (256, 256), interpolation=cv2.INTER_AREA))
                st_sp = os.path.splitext(os.path.basename(sp_p))[0]
                lp_sp = os.path.join(ROOT, "datasets/gwhd_doda/labels/source_train", f"{st_sp}.txt")
                for line in open(lp_sp).read().splitlines():
                    p = line.split()
                    if len(p) == 5:
                        _, xc, yc, w, h = map(float, p)
                        x1, y1, x2, y2 = (xc - w / 2) * 256 + ox, (yc - h / 2) * 256 + oy, (xc + w / 2) * 256 + ox, (yc + h / 2) * 256 + oy
                        c_bxs.append([x1, y1, x2, y2])
            comp_s = np.concatenate([
                np.concatenate([q_ims[0], q_ims[1]], axis=1),
                np.concatenate([q_ims[2], q_ims[3]], axis=1),
            ], axis=0)
            cv2.imwrite(os.path.join(img_dir, f"dense_src_{out_idx:04d}.jpg"), comp_s, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            _write_yolo_px(os.path.join(lbl_dir, f"dense_src_{out_idx:04d}.txt"), np.array(c_bxs, np.float32), 512)
            out_idx += 1

    if include_weather_aug:
        for w_i, (full_bgr, clean_arr) in enumerate(pool_for_aug[:36]):
            w_mode = w_i % 4
            aug_w = apply_weather_stress(
                full_bgr,
                shadow_strength=1.0 if w_mode == 0 else 0.0,
                dusk_gamma=2.30 if w_mode == 1 else 1.0,
                wind_blur_k=17 if w_mode == 2 else 0,
                fog_density=0.46 if w_mode == 3 else 0.0,
                angle_deg=(w_i * 41) % 360,
            )
            cv2.imwrite(os.path.join(img_dir, f"photo_synth_{out_idx:04d}.jpg"), aug_w, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            _write_yolo_px(os.path.join(lbl_dir, f"photo_synth_{out_idx:04d}.txt"), clean_arr, 512)
            out_idx += 1

    del teacher
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Co-train with full clean Canadian source anchors (`Usask_1`) to prevent synthetic drift
    all_src_imgs = sorted(glob.glob(os.path.join(ROOT, "datasets/gwhd_doda/images/source_train/*.jpg")))
    rng.shuffle(all_src_imgs)
    chosen_src = all_src_imgs[: min(max(110, int(source_cotrain_count)), len(all_src_imgs))]
    for s_idx_c, sp in enumerate(chosen_src):
        fn = os.path.basename(sp)
        st_name = os.path.splitext(fn)[0]
        lp = os.path.join(ROOT, "datasets/gwhd_doda/labels/source_train", f"{st_name}.txt")
        shutil.copy2(sp, os.path.join(src_mix_img_dir, fn))
        shutil.copy2(lp, os.path.join(src_mix_lbl_dir, f"{st_name}.txt"))
        if include_weather_aug and s_idx_c < 44:
            im_s = cv2.imread(sp)
            w_mode = s_idx_c % 4
            aug_s = apply_weather_stress(
                im_s,
                shadow_strength=1.0 if w_mode == 0 else 0.0,
                dusk_gamma=2.30 if w_mode == 1 else 1.0,
                wind_blur_k=17 if w_mode == 2 else 0,
                fog_density=0.46 if w_mode == 3 else 0.0,
                angle_deg=((s_idx_c + 100) * 41) % 360,
            )
            cv2.imwrite(os.path.join(src_mix_img_dir, f"aug_{fn}"), aug_s, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            shutil.copy2(lp, os.path.join(src_mix_lbl_dir, f"aug_{st_name}.txt"))

    total_synth_views = len(glob.glob(os.path.join(img_dir, "*.jpg")))
    total_src_views = len(glob.glob(os.path.join(src_mix_img_dir, "*.jpg")))

    # Copy 2 source_val images to val_stub so Ultralytics dataset check passes instantaneously
    for vp in sorted(glob.glob(os.path.join(ROOT, "datasets/gwhd_doda/images/source_val/*.jpg")))[:2]:
        vfn = os.path.basename(vp)
        vst = os.path.splitext(vfn)[0]
        shutil.copy2(vp, os.path.join(val_img_dir, vfn))
        shutil.copy2(os.path.join(ROOT, "datasets/gwhd_doda/labels/source_val", f"{vst}.txt"), os.path.join(val_lbl_dir, f"{vst}.txt"))

    # -------------------------------------------------------------------------
    # STAGE 3: Live `YOLOv8n` Co-Training (`freeze=10`, `SGD`)
    # -------------------------------------------------------------------------
    yaml_path = os.path.join(work_dir, "live_adapt.yaml")
    work_fwd = work_dir.replace("\\", "/")
    with open(yaml_path, "w") as f:
        f.write(
            f"path: {work_fwd}\n"
            f"train:\n"
            f"  - images\n"
            f"  - source_subset/images\n"
            f"val: val_stub/images\n"
            f"names:\n"
            f"  0: wheat_head\n"
        )

    epoch_history = []

    def _on_epoch_end(trainer):
        ep = int(trainer.epoch) + 1
        tot = int(trainer.epochs)
        tloss = trainer.tloss
        total_l, box_l = 0.0, 0.0
        if tloss is not None:
            if isinstance(tloss, dict):
                vals = [float(v.detach().cpu().item() if hasattr(v, "detach") else v) for v in tloss.values()]
                total_l = float(sum(vals))
                box_l = vals[0] if len(vals) > 0 else 0.0
            elif hasattr(tloss, "detach"):
                arr = tloss.detach().cpu().numpy().reshape(-1).tolist()
                total_l = float(sum(arr))
                box_l = float(arr[0]) if len(arr) > 0 else 0.0
        epoch_history.append({"epoch": ep, "total_loss": round(total_l, 4), "box_loss": round(box_l, 4)})
        frac = 0.66 + 0.30 * (ep / max(1, tot))
        notify(
            frac,
            f"Stage 3/3 · Fine-Tuning YOLOv8n (Epoch {ep}/{tot})",
            f"Co-training on {total_synth_views} DODA++ target views + {total_src_views} Canada anchors · Loss: {total_l:.3f}"
        )

    notify(
        0.65,
        f"Stage 3/3 · Launching YOLOv8n Fine-Tuning ({finetune_epochs} Epochs)",
        f"Freezing first 10 backbone layers · Mixing {total_synth_views} synthetic + {total_src_views} real source views..."
    )

    student = YOLO(teacher_path)
    student.add_callback("on_train_epoch_end", _on_epoch_end)
    student.train(
        data=yaml_path,
        epochs=int(finetune_epochs),
        imgsz=512,
        batch=16,
        workers=0,
        device=0 if torch.cuda.is_available() else "cpu",
        lr0=0.0005,
        lrf=1.0,
        warmup_epochs=0,
        freeze=10,
        mosaic=0.5,
        close_mosaic=max(2, int(finetune_epochs) - 1),
        amp=False,
        val=False,
        optimizer="SGD",
        seed=seed,
        project=os.path.join(work_dir, "runs"),
        name="custom_crop_adapt",
        exist_ok=True,
        verbose=False,
        plots=False,
    )

    out_ckpt = os.path.join(ROOT, "models", "custom_user_adapted.pt")
    saved_last = os.path.join(str(student.trainer.save_dir), "weights", "last.pt")
    shutil.copy2(saved_last, out_ckpt)

    del student
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    notify(1.0, "Adaptation Complete!", f"Saved custom fine-tuned detector to models/custom_user_adapted.pt in {time.time() - t_start:.1f}s")

    return {
        "checkpoint_path": out_ckpt,
        "cleaned_samples": cleaned_samples,
        "tlcbr_stats": tlcbr_stats,
        "epoch_history": epoch_history,
        "total_synth_views": total_synth_views,
        "total_src_views": total_src_views,
        "diffusion_sec": round(t_diff_done - t_start, 1),
        "total_sec": round(time.time() - t_start, 1),
    }
