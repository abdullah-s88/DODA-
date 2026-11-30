"""
Confidence- & Edge-Guided Synthetic Consistency Filter (CG-SCF) for Real DODA Diffusion Outputs
-----------------------------------------------------------------------------------------------
Takes a DODA diffusion-synthesized dataset (`--src_synth`) and filters out hallucinated / failed
bounding boxes where the diffusion model failed to render a distinct wheat head (e.g., background
soil/leaf bleed-through or zero source-detector + edge/contrast support).

Uses two complementary, target-label-free signals (strictly zero target leakage):
1. Source-Domain Teacher Confidence (`source_only_s0.pt` evaluated at low conf=0.03)
2. Local Morphological Edge & Foreground Contrast Score inside the layout bounding box.

Boxes where BOTH the source teacher has near-zero response AND local edge/contrast energy is weak
are pruned from the synthetic training labels before adapting YOLOv8n.
"""
import os
import glob
import shutil
import argparse
import numpy as np
import cv2
from ultralytics import YOLO


def box_iou(boxA, boxesB):
    if len(boxesB) == 0:
        return np.zeros((0,), dtype=np.float32)
    x1 = np.maximum(boxA[0], boxesB[:, 0])
    y1 = np.maximum(boxA[1], boxesB[:, 1])
    x2 = np.minimum(boxA[2], boxesB[:, 2])
    y2 = np.minimum(boxA[3], boxesB[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    areaA = max(1.0, (boxA[2] - boxA[0]) * (boxA[3] - boxA[1]))
    areaB = np.maximum(1.0, (boxesB[:, 2] - boxesB[:, 0]) * (boxesB[:, 3] - boxesB[:, 1]))
    return inter / np.maximum(1e-6, areaA + areaB - inter)


def edge_contrast_score(img_bgr, x1, y1, x2, y2):
    crop = img_bgr[max(0, y1):min(img_bgr.shape[0], y2), max(0, x1):min(img_bgr.shape[1], x2)]
    if crop.size == 0 or crop.shape[0] < 4 or crop.shape[1] < 4:
        return 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge = float(np.mean(np.hypot(gx, gy))) / 45.0
    std = float(np.std(gray)) / 32.0
    return min(1.0, 0.55 * edge + 0.45 * std)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src_synth", required=True)
    ap.add_argument("--out_synth", required=True)
    ap.add_argument("--teacher", default="models/fair/source_only_s0.pt")
    ap.add_argument("--thresh", type=float, default=0.30)
    ap.add_argument("--augment_robust", action="store_true",
                    help="Also add illumination/shadow & mild motion-blur augmented copies for domain robustness")
    a = ap.parse_args()

    out_img = os.path.join(a.out_synth, "images")
    out_lbl = os.path.join(a.out_synth, "labels")
    os.makedirs(out_img, exist_ok=True)
    os.makedirs(out_lbl, exist_ok=True)

    teacher = YOLO(a.teacher)
    img_paths = sorted(glob.glob(os.path.join(a.src_synth, "images", "*.jpg")))

    total_boxes, kept_boxes, pruned_boxes = 0, 0, 0
    rng = np.random.RandomState(42)

    for idx, ip in enumerate(img_paths):
        fname = os.path.basename(ip)
        stem = os.path.splitext(fname)[0]
        lp = os.path.join(a.src_synth, "labels", f"{stem}.txt")
        img = cv2.imread(ip)
        h, w = img.shape[:2]

        res = teacher.predict(img, imgsz=512, conf=0.02, iou=0.7, device=0, verbose=False)[0]
        t_boxes = res.boxes.xyxy.cpu().numpy() if len(res.boxes) > 0 else np.zeros((0, 4))
        t_confs = res.boxes.conf.cpu().numpy() if len(res.boxes) > 0 else np.zeros((0,))

        kept_lines = []
        if os.path.exists(lp):
            for line in open(lp).read().splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                total_boxes += 1
                _, xc, yc, bw, bh = map(float, parts)
                x1, y1 = int((xc - bw / 2) * w), int((yc - bh / 2) * h)
                x2, y2 = int((xc + bw / 2) * w), int((yc + bh / 2) * h)

                ious = box_iou([x1, y1, x2, y2], t_boxes)
                best_t_conf = float(np.max(t_confs[ious >= 0.25])) if np.any(ious >= 0.25) else 0.0
                ec_score = edge_contrast_score(img, x1, y1, x2, y2)
                combined_q = 0.55 * min(1.0, best_t_conf * 2.5) + 0.45 * ec_score

                if combined_q >= a.thresh:
                    kept_lines.append(line)
                    kept_boxes += 1
                else:
                    pruned_boxes += 1

        shutil.copy2(ip, os.path.join(out_img, fname))
        with open(os.path.join(out_lbl, f"{stem}.txt"), "w") as f:
            f.write("\n".join(kept_lines))

        if a.augment_robust and len(kept_lines) > 0:
            # Create illumination/shadow or motion-blur robust twin for half the synthetic images
            mode = idx % 3
            aug = img.copy().astype(np.float32)
            if mode == 0:
                # Directional canopy shadow + glare
                X, Y = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h))
                rad = np.deg2rad((idx * 47) % 360)
                proj = X * np.cos(rad) + Y * np.sin(rad)
                mask = 1.0 / (1.0 + np.exp(-(proj - np.median(proj)) * 16.0))
                aug = np.clip(aug * (0.25 + 1.25 * mask[..., None]), 0, 255)
            elif mode == 1:
                # Wind motion blur
                ksize = 13
                kernel = np.zeros((ksize, ksize), np.float32)
                angle = (idx * 31) % 180
                rad = np.deg2rad(angle)
                c = ksize // 2
                for t in np.linspace(-c, c, ksize * 2):
                    kx, ky = int(round(c + t * np.cos(rad))), int(round(c + t * np.sin(rad)))
                    if 0 <= kx < ksize and 0 <= ky < ksize:
                        kernel[ky, kx] = 1.0
                kernel /= kernel.sum()
                aug = cv2.filter2D(aug, -1, kernel)
            else:
                # Morning fog / atmospheric haze
                fog = np.array([225.0, 232.0, 235.0], np.float32)
                aug = np.clip(aug * 0.55 + fog * 0.45, 0, 255)

            cv2.imwrite(os.path.join(out_img, f"{stem}_rob.jpg"), aug.astype(np.uint8), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            with open(os.path.join(out_lbl, f"{stem}_rob.txt"), "w") as f:
                f.write("\n".join(kept_lines))

    print(f"CG-SCF Filter ({a.out_synth}): total={total_boxes}, kept={kept_boxes}, pruned={pruned_boxes} ({100*pruned_boxes/max(1,total_boxes):.1f}%)")


if __name__ == "__main__":
    main()
