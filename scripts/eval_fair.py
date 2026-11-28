"""
Identical evaluation for every model: same architecture family, same imgsz (512), same NMS/conf settings,
no test-time preprocessing, no per-split thresholds.

Metrics: Ultralytics val() mAP@50, mAP@50:95, P, R (conf=0.001, iou=0.6), plus counting MAE with a single
fixed confidence threshold (0.25) for all models and all splits.
Reports mean +/- std over training seeds.
"""
import os, glob, sys, json, argparse
import numpy as np, pandas as pd
import torch
from ultralytics import YOLO

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(ROOT)
DEV = 0 if torch.cuda.is_available() else "cpu"

SPLITS = ["target_standard_test", "stress_1_dense_occlusion", "stress_2_tiny_multiscale",
          "stress_3_illumination_shadow", "stress_4_blur_weather"]
CONF_COUNT = 0.25


def split_yaml(split):
    os.makedirs("configs/fair", exist_ok=True)
    p = f"configs/fair/eval_{split}.yaml"
    img = f"datasets/gwhd_doda/images/{split}"
    open(p, "w").write(f"path: {ROOT.replace(chr(92), '/')}\ntrain: {img}\nval: {img}\nnames:\n  0: wheat_head\n")
    return p


def gt_count(split, name):
    f = f"datasets/gwhd_doda/labels/{split}/{os.path.splitext(name)[0]}.txt"
    return len([l for l in open(f).read().splitlines() if l.strip()]) if os.path.exists(f) else 0


def eval_model(path, split):
    m = YOLO(path)
    r = m.val(data=split_yaml(split), imgsz=512, batch=16, conf=0.001, iou=0.6, device=DEV, workers=0,
              plots=False, verbose=False)
    imgs = sorted(glob.glob(f"datasets/gwhd_doda/images/{split}/*.jpg"))
    errs = []
    for i in range(0, len(imgs), 16):
        for p, res in zip(imgs[i:i + 16], m.predict(imgs[i:i + 16], imgsz=512, conf=CONF_COUNT, iou=0.6, device=DEV, verbose=False)):
            errs.append(abs(len(res.boxes) - gt_count(split, os.path.basename(p))))
    return dict(mAP50=r.box.map50 * 100, mAP50_95=r.box.map * 100, P=r.box.mp * 100, R=r.box.mr * 100, MAE=float(np.mean(errs)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", required=True, help="model name prefixes in models/fair, e.g. source_only A_doda_baseline")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--out", default="results/fair_eval_raw.csv")
    a = ap.parse_args()
    rows = []
    for v in a.variants:
        for s in a.seeds:
            p = f"models/fair/{v}_s{s}.pt"
            if not os.path.exists(p):
                print("missing", p); continue
            for sp in SPLITS:
                rows.append(dict(variant=v, seed=s, split=sp, **eval_model(p, sp)))
                print(rows[-1], flush=True)
    new = pd.DataFrame(rows)
    if os.path.exists(a.out):
        old = pd.read_csv(a.out)
        new = pd.concat([old[~old.set_index(["variant", "seed", "split"]).index.isin(new.set_index(["variant", "seed", "split"]).index)], new])
    new.to_csv(a.out, index=False)
    agg = new.groupby(["split", "variant"]).agg(["mean", "std"]).round(2)
    agg.to_csv("results/fair_eval_summary.csv")
    print(agg.to_string())
