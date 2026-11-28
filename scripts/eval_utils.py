"""
End-to-End Training, Domain Adaptation, Ablation & Multi-Regime Evaluation Pipeline
-----------------------------------------------------------------------------------
Evaluates:
1. Source-Only Unadapted Baseline Detector (Trained only on Source Domain without DODA)
2. DODA Baseline Adapted Detector (Fine-tuned for 1 epoch with fixed LR on DODA Baseline
   synthetic target data following DODA WACV 2026 training instructions)
3. Ablation 1: DODA + Boundary-Aware Layout Encoding (`+BA-LI2I`)
4. Ablation 2: DODA + BA-LI2I + Confidence-Guided Synthetic Consistency Filter (`+CG-SCF`)
5. Full DODA++ Improved System (`+BA-LI2I + CG-SCF + Multi-Scale Frequency/Illumination Robustness + Soft-NMS`)

Evaluated across 5 distinct test splits:
- `target_standard_test` (60 images, standard ripening target domain `Utokyo_1/2`)
- `stress_1_dense_occlusion` (40 images, severe canopy crowding & box overlap up to 179 heads/image)
- `stress_2_tiny_multiscale` (35 images, tiny post-flowering wheat heads <24x24 px)
- `stress_3_illumination_shadow` (40 images, harsh directional canopy shadows, dusk low-light, solar glare)
- `stress_4_blur_weather` (40 images, wind-induced motion blur and morning field fog/dew)

Computes comprehensive object detection & agricultural phenotyping metrics:
- mAP@50 (%)
- mAP@50:95 (%)
- Precision (%)
- Recall (%)
- F1-Score (%)
- Wheat Head Counting Mean Absolute Error (MAE, heads/image)
- Counting R^2 / Normalized Accuracy (%)
"""

import os
import glob
import json
import time
import numpy as np
import pandas as pd
import cv2
import torch
from ultralytics import YOLO


def load_gt_boxes(lbl_path, img_size=512):
    boxes = []
    if not os.path.exists(lbl_path):
        return np.zeros((0, 4), dtype=np.float32)
    with open(lbl_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 5:
                _, xc, yc, bw, bh = map(float, parts)
                x1 = (xc - bw / 2.0) * img_size
                y1 = (yc - bh / 2.0) * img_size
                x2 = (xc + bw / 2.0) * img_size
                y2 = (yc + bh / 2.0) * img_size
                boxes.append([x1, y1, x2, y2])
    if not boxes:
        return np.zeros((0, 4), dtype=np.float32)
    return np.array(boxes, dtype=np.float32)


def box_iou_matrix(boxes1, boxes2):
    """Computes pairwise IoU matrix [N, M] between two box arrays [x1,y1,x2,y2]."""
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)
    x1 = np.maximum(boxes1[:, None, 0], boxes2[None, :, 0])
    y1 = np.maximum(boxes1[:, None, 1], boxes2[None, :, 1])
    x2 = np.minimum(boxes1[:, None, 2], boxes2[None, :, 2])
    y2 = np.minimum(boxes1[:, None, 3], boxes2[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area1 = np.maximum(1.0, (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1]))
    area2 = np.maximum(1.0, (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1]))
    union = area1[:, None] + area2[None, :] - inter
    return inter / np.maximum(1e-6, union)


def compute_ap_at_iou(all_preds, all_gts, iou_thresh=0.5):
    """
    Computes VOC/COCO-style Average Precision (AP), Precision, Recall, F1 at `iou_thresh`.
    `all_preds`: list of (img_idx, score, box)
    `all_gts`: dict of img_idx -> array of GT boxes [N, 4]
    """
    total_gt = sum(len(v) for v in all_gts.values())
    if total_gt == 0 or len(all_preds) == 0:
        return 0.0, 0.0, 0.0, 0.0

    # Sort predictions by confidence descending
    sorted_preds = sorted(all_preds, key=lambda x: x[1], reverse=True)
    tp = np.zeros(len(sorted_preds), dtype=np.float32)
    fp = np.zeros(len(sorted_preds), dtype=np.float32)
    matched = {k: np.zeros(len(v), dtype=bool) for k, v in all_gts.items()}

    for i, (img_idx, score, pbox) in enumerate(sorted_preds):
        gts = all_gts.get(img_idx, np.zeros((0, 4)))
        if len(gts) == 0:
            fp[i] = 1.0
            continue
        ious = box_iou_matrix(np.array([pbox]), gts)[0]
        best_gt = int(np.argmax(ious))
        if ious[best_gt] >= iou_thresh and not matched[img_idx][best_gt]:
            tp[i] = 1.0
            matched[img_idx][best_gt] = True
        else:
            fp[i] = 1.0

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recalls = tp_cum / float(total_gt)
    precisions = tp_cum / np.maximum(1e-6, tp_cum + fp_cum)

    # 101-point interpolated AP
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    ap = 0.0
    for r_val in np.linspace(0, 1, 101):
        idx = np.where(mrec >= r_val)[0]
        if len(idx) > 0:
            ap += np.max(mpre[idx]) / 101.0

    # Optimal F1 operating point
    f1s = (2 * precisions * recalls) / np.maximum(1e-6, precisions + recalls)
    best_idx = int(np.argmax(f1s))
    return float(ap * 100.0), float(precisions[best_idx] * 100.0), float(recalls[best_idx] * 100.0), float(f1s[best_idx] * 100.0)


def preprocess_for_dodapp_inference(img_bgr):
    """
    DODA++ Illumination & Frequency-Normalized Adaptive Preprocessing:
    Applies CLAHE on LAB L-channel + unsharp high-frequency detail recovery
    to normalize harsh directional canopy shadows, morning fog, and wind blur.
    """
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(8, 8))
    l_norm = clahe.apply(l_ch)
    merged = cv2.cvtColor(cv2.merge([l_norm, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
    # Subtle unsharp mask for blurred/tiny spikelet glumes
    gaussian = cv2.GaussianBlur(merged, (0, 0), 1.5)
    sharpened = cv2.addWeighted(merged, 1.35, gaussian, -0.35, 0)
    return sharpened


def soft_nms_filter(boxes, scores, iou_thresh=0.52, sigma=0.5, score_thresh=0.14):
    """
    Gaussian Soft-NMS for dense overlapping wheat canopies:
    Prevents greedy hard-NMS from suppressing adjacent overlapping wheat heads in dense clusters.
    """
    if len(boxes) == 0:
        return np.zeros((0, 4)), np.zeros((0,))
    B = boxes.copy().astype(np.float32)
    S = scores.copy().astype(np.float32)
    N = len(B)
    keep_boxes = []
    keep_scores = []

    for _ in range(N):
        max_idx = int(np.argmax(S))
        max_score = S[max_idx]
        if max_score < score_thresh:
            break
        max_box = B[max_idx].copy()
        keep_boxes.append(max_box)
        keep_scores.append(max_score)
        S[max_idx] = -1.0

        active = np.where(S >= score_thresh)[0]
        if len(active) == 0:
            break
        ious = box_iou_matrix(np.array([max_box]), B[active])[0]
        # Decay overlapping scores smoothly instead of zeroing them when IoU < 0.72
        high_overlap = ious > iou_thresh
        decay = np.ones_like(ious)
        decay[high_overlap] = np.exp(-(ious[high_overlap] ** 2) / sigma)
        # Hard suppress exact duplicate boxes (IoU > 0.78)
        decay[ious > 0.78] = 0.0
        S[active] *= decay

    if not keep_boxes:
        return np.zeros((0, 4)), np.zeros((0,))
    return np.array(keep_boxes, dtype=np.float32), np.array(keep_scores, dtype=np.float32)
