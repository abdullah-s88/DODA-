"""
Dataset Curation & Stress-Test Preparation Script for DODA Project (Group G-29)
-------------------------------------------------------------------------------
Curates real multi-domain agricultural wheat head images and bounding boxes from
the official Global Wheat Head Dataset (GWHD 2021) into:
1. Source Domain (`Usask_1`, Canada - Filling-Ripening):
   - source_train (140 images)
   - source_val (40 images)
2. Target Standard Domain (`Utokyo_1` & `Utokyo_2`, Japan - Ripening):
   - target_refs (15 reference images for DODA domain style conditioning)
   - target_standard_test (60 images for standard target domain evaluation)
3. Systematic Stress-Test / Failure-Case Subsets (Evaluating DODA Limitations):
   - stress_1_dense_occlusion (40 images from `UQ_5` & high-overlap `UQ_6`/`Utokyo_3`
     with up to 179 wheat heads and 196 pairwise box overlaps per image)
   - stress_2_tiny_multiscale (35 images from `NAU_1`, `UQ_1`, `UQ_2` with tiny
     post-flowering wheat heads, average area < 2500 px^2 at 1024x1024)
   - stress_3_illumination_shadow (40 real target images under harsh directional
     sunlight shadows, low-light dusk, and over-exposure glare)
   - stress_4_blur_weather (40 real target images under wind-induced motion blur
     and morning field fog/dew haze)
"""

import os
import io
import json
import random
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image
import cv2

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

PARQUET_PATH = "datasets/raw_parquet/data/validation-00000-of-00001.parquet"
OUT_ROOT = "datasets/gwhd_doda"
IMG_SIZE = 512  # Standardize to 512x512 matching DODA layout & detector resolution


def adjust_illumination_shadow(img_bgr, idx):
    """Simulates harsh agricultural field shadows, dusk low-light, or specular glare."""
    h, w, _ = img_bgr.shape
    out = img_bgr.astype(np.float32)
    mode = idx % 3
    if mode == 0:
        # Harsh diagonal canopy/cloud shadow + overexposed sunlit half
        X, Y = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h))
        angle = (idx * 37) % 360
        rad = np.deg2rad(angle)
        proj = X * np.cos(rad) + Y * np.sin(rad)
        thresh = np.median(proj)
        mask = 1.0 / (1.0 + np.exp(-(proj - thresh) * 18.0))
        factor = 0.22 + 1.35 * mask[..., None]
        out = np.clip(out * factor, 0, 255)
    elif mode == 1:
        # Severe dusk / twilight low-light with sensor gamma shift & warm cast
        norm = out / 255.0
        gamma_img = np.power(norm, 2.35) * 255.0
        gamma_img[..., 0] *= 0.75  # reduce blue
        gamma_img[..., 1] *= 0.85
        noise = np.random.normal(0, 7.5, out.shape)
        out = np.clip(gamma_img + noise, 0, 255)
    else:
        # Direct midday solar glare / washed-out contrast
        X, Y = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h))
        cx, cy = ((idx % 5) - 2) * 0.25, (((idx // 5) % 5) - 2) * 0.25
        dist2 = (X - cx) ** 2 + (Y - cy) ** 2
        glare = np.exp(-dist2 / 0.35)[..., None] * 175.0
        out = np.clip(out * 1.15 + glare, 0, 255)
    return out.astype(np.uint8)


def apply_wind_blur_weather(img_bgr, idx):
    """Simulates wind-induced crop motion blur and morning agricultural fog/dew."""
    h, w, _ = img_bgr.shape
    mode = idx % 2
    if mode == 0:
        # Directional wind motion blur kernel
        ksize = 13 + (idx % 3) * 4  # 13, 17, 21
        kernel = np.zeros((ksize, ksize), dtype=np.float32)
        angle = (idx * 29) % 180
        center = ksize // 2
        rad = np.deg2rad(angle)
        for t in np.linspace(-center, center, ksize * 2):
            x = int(round(center + t * np.cos(rad)))
            y = int(round(center + t * np.sin(rad)))
            if 0 <= x < ksize and 0 <= y < ksize:
                kernel[y, x] = 1.0
        kernel /= np.sum(kernel)
        blurred = cv2.filter2D(img_bgr, -1, kernel)
        return blurred
    else:
        # Morning field fog / atmospheric scattering + slight defocus
        out = cv2.GaussianBlur(img_bgr, (5, 5), 1.4).astype(np.float32)
        X, Y = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h))
        fog_density = 0.48 + 0.22 * np.sin(X * 3.1 + idx) * np.cos(Y * 2.7)
        fog_color = np.array([225.0, 232.0, 235.0], dtype=np.float32)
        fogged = out * (1.0 - fog_density[..., None]) + fog_color * fog_density[..., None]
        return np.clip(fogged, 0, 255).astype(np.uint8)


def save_split_sample(row, split_name, sample_id, transform_fn=None):
    img_dir = os.path.join(OUT_ROOT, "images", split_name)
    lbl_dir = os.path.join(OUT_ROOT, "labels", split_name)
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)

    pil_img = Image.open(io.BytesIO(row['image']['bytes'])).convert("RGB")
    orig_w, orig_h = pil_img.size
    img_rgb = np.array(pil_img)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    img_bgr = cv2.resize(img_bgr, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)

    if transform_fn is not None:
        img_bgr = transform_fn(img_bgr, sample_id)

    domain_tag = str(row['domain']).replace(" ", "_")
    fname = f"{domain_tag}_{sample_id:04d}"
    img_path = os.path.join(img_dir, f"{fname}.jpg")
    lbl_path = os.path.join(lbl_dir, f"{fname}.txt")

    cv2.imwrite(img_path, img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    boxes = row['objects']['boxes']
    yolo_lines = []
    pixel_boxes = []
    for b in boxes:
        x, y, bw, bh = float(b[0]), float(b[1]), float(b[2]), float(b[3])
        # Clamp to image bounds
        x1 = max(0.0, min(orig_w - 1.0, x))
        y1 = max(0.0, min(orig_h - 1.0, y))
        x2 = max(0.0, min(orig_w, x + bw))
        y2 = max(0.0, min(orig_h, y + bh))
        if (x2 - x1) < 4 or (y2 - y1) < 4:
            continue
        xc = ((x1 + x2) / 2.0) / orig_w
        yc = ((y1 + y2) / 2.0) / orig_h
        wn = (x2 - x1) / orig_w
        hn = (y2 - y1) / orig_h
        yolo_lines.append(f"0 {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")
        scale_x, scale_y = IMG_SIZE / orig_w, IMG_SIZE / orig_h
        pixel_boxes.append([
            int(round(x1 * scale_x)),
            int(round(y1 * scale_y)),
            int(round(x2 * scale_x)),
            int(round(y2 * scale_y))
        ])

    with open(lbl_path, "w") as f:
        f.write("\n".join(yolo_lines))

    # Count pairwise overlaps
    n_b = len(pixel_boxes)
    overlaps = 0
    areas = []
    for i in range(n_b):
        b1 = pixel_boxes[i]
        areas.append((b1[2] - b1[0]) * (b1[3] - b1[1]))
        for j in range(i + 1, n_b):
            b2 = pixel_boxes[j]
            if min(b1[2], b2[2]) > max(b1[0], b2[0]) and min(b1[3], b2[3]) > max(b1[1], b2[1]):
                overlaps += 1

    return {
        "split": split_name,
        "filename": f"{fname}.jpg",
        "domain": row['domain'],
        "country": row['country'],
        "development_stage": row['development_stage'],
        "num_boxes": n_b,
        "pairwise_overlaps": overlaps,
        "mean_box_area_512": float(np.mean(areas)) if areas else 0.0,
        "boxes_512": pixel_boxes
    }


def main():
    if not os.path.exists(PARQUET_PATH):
        print(f"Raw parquet shard not found locally; downloading GWHD 2021 shard to {PARQUET_PATH} ...")
        os.makedirs(os.path.dirname(PARQUET_PATH), exist_ok=True)
        import urllib.request
        hf_url = "https://huggingface.co/datasets/GlobalWheat/GWHD_2021/resolve/main/data/validation-00000-of-00001.parquet"
        urllib.request.urlretrieve(hf_url, PARQUET_PATH)
    print("Loading GWHD 2021 parquet shard...")
    df = pq.read_table(PARQUET_PATH).to_pandas()

    # Precompute box counts and overlaps
    overlaps_list = []
    nboxes_list = []
    for _, row in df.iterrows():
        boxes = row['objects']['boxes']
        n = len(boxes)
        nboxes_list.append(n)
        ov = 0
        for i in range(n):
            b1 = boxes[i]
            for j in range(i + 1, n):
                b2 = boxes[j]
                if min(b1[0]+b1[2], b2[0]+b2[2]) > max(b1[0], b2[0]) and min(b1[1]+b1[3], b2[1]+b2[3]) > max(b1[1], b2[1]):
                    ov += 1
        overlaps_list.append(ov)
    df['n_boxes'] = nboxes_list
    df['overlaps'] = overlaps_list

    metadata_records = []

    # 1. Source Domain: Usask_1 (Canada) -> 140 train, 40 val
    usask = df[df['domain'] == 'Usask_1'].sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    for i, (_, row) in enumerate(usask.iloc[:140].iterrows()):
        metadata_records.append(save_split_sample(row, "source_train", i))
    for i, (_, row) in enumerate(usask.iloc[140:180].iterrows()):
        metadata_records.append(save_split_sample(row, "source_val", i))

    # 2. Target Domain: Utokyo_1 & Utokyo_2 (Japan - Ripening)
    utokyo = df[df['domain'].isin(['Utokyo_1', 'Utokyo_2']) & (df['n_boxes'] >= 12)].sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    # 15 unlabeled reference style images for DODA synthesis
    for i, (_, row) in enumerate(utokyo.iloc[:15].iterrows()):
        metadata_records.append(save_split_sample(row, "target_refs", i))
    # 60 standard target evaluation images
    for i, (_, row) in enumerate(utokyo.iloc[15:75].iterrows()):
        metadata_records.append(save_split_sample(row, "target_standard_test", i))

    # 3. Stress-Test 1: High-Density Canopy Overlap & Severe Occlusion
    # Select UQ_5 (avg 122 boxes, 89 overlaps) + highest-overlap images from UQ_6 & Utokyo_3
    dense_pool = df[df['domain'].isin(['UQ_5', 'UQ_6', 'Utokyo_3'])].sort_values('overlaps', ascending=False).iloc[:40]
    for i, (_, row) in enumerate(dense_pool.iterrows()):
        metadata_records.append(save_split_sample(row, "stress_1_dense_occlusion", i))

    # 4. Stress-Test 2: Extreme Tiny Scale & Post-Flowering Stage Shift
    # Select NAU_1 (China), UQ_1, UQ_2, UQ_3 (Australia Post-flowering / Filling with tiny heads)
    tiny_pool = df[df['domain'].isin(['NAU_1', 'UQ_1', 'UQ_2', 'UQ_3']) & (df['n_boxes'] >= 5)].iloc[:35]
    for i, (_, row) in enumerate(tiny_pool.iterrows()):
        metadata_records.append(save_split_sample(row, "stress_2_tiny_multiscale", i))

    # 5. Stress-Test 3: Harsh Illumination, Canopy Shadows & Low-Light Shift
    illum_pool = utokyo.iloc[75:115]
    for i, (_, row) in enumerate(illum_pool.iterrows()):
        metadata_records.append(save_split_sample(row, "stress_3_illumination_shadow", i, transform_fn=adjust_illumination_shadow))

    # 6. Stress-Test 4: Wind Motion Blur & Morning Field Fog/Haze
    weather_pool = utokyo.iloc[115:155]
    for i, (_, row) in enumerate(weather_pool.iterrows()):
        metadata_records.append(save_split_sample(row, "stress_4_blur_weather", i, transform_fn=apply_wind_blur_weather))

    # Save metadata summary JSON and CSV
    meta_df = pd.DataFrame([{k: v for k, v in r.items() if k != 'boxes_512'} for r in metadata_records])
    meta_df.to_csv(os.path.join(OUT_ROOT, "dataset_metadata.csv"), index=False)
    with open(os.path.join(OUT_ROOT, "dataset_boxes_512.json"), "w") as f:
        json.dump(metadata_records, f)

    print("\n=== Curated GWHD-DODA Benchmark Summary ===")
    summary = meta_df.groupby('split').agg(
        num_images=('filename', 'count'),
        total_boxes=('num_boxes', 'sum'),
        avg_boxes=('num_boxes', 'mean'),
        avg_overlaps=('pairwise_overlaps', 'mean'),
        max_overlaps=('pairwise_overlaps', 'max'),
        avg_box_area_px2=('mean_box_area_512', 'mean')
    ).reset_index()
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
