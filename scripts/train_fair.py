"""
Fair training pipeline (same architecture, same recipe, no target leakage).

source   : YOLOv8n initialised from COCO weights (yolov8n.pt, has never seen wheat), trained ONLY on
           `source_train` (Usask_1, Canada). Several seeds.
adapted  : for each synthetic dataset variant, start from the SAME source-only checkpoint (same seed) and
           fine-tune on the synthetic images only (DODA protocol: synthetic target data, no real target
           labels). Identical hyper-parameters for every variant; only the data differ.

Usage:
  python scripts/train_fair.py source --seeds 0 1 2
  python scripts/train_fair.py adapt --variant A_doda_baseline --data datasets/synth/A_doda_baseline --seeds 0 1 2
"""
import os, sys, shutil, argparse
import torch
from ultralytics import YOLO

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(ROOT)

COMMON = dict(imgsz=512, batch=16, workers=0, device=(0 if torch.cuda.is_available() else "cpu"), verbose=False, plots=False, exist_ok=True,
              project="runs/fair")


def yaml_for(name, train, val):
    os.makedirs("configs/fair", exist_ok=True)
    p = f"configs/fair/{name}.yaml"
    open(p, "w").write(f"path: {ROOT.replace(chr(92), '/')}\ntrain: {train}\nval: {val}\nnames:\n  0: wheat_head\n")
    return p


def train_source(seeds, epochs):
    os.makedirs("models/fair", exist_ok=True)
    y = yaml_for("source", "datasets/gwhd_doda/images/source_train", "datasets/gwhd_doda/images/source_val")
    for s in seeds:
        m = YOLO("yolov8n.pt")
        m.train(data=y, epochs=epochs, seed=s, name=f"source_s{s}", **COMMON)
        shutil.copy2(os.path.join(str(m.trainer.save_dir), "weights", "last.pt"), f"models/fair/source_only_s{s}.pt")
        print("saved", f"models/fair/source_only_s{s}.pt")


def adapt(variant, data, seeds, epochs, lr0, mix_source=False):
    train_dirs = [f"{data}/images"]
    if mix_source:
        train_dirs.append("datasets/gwhd_doda/images/source_train")
    y = yaml_for(variant, train_dirs, "datasets/gwhd_doda/images/source_val")
    for s in seeds:
        m = YOLO(f"models/fair/source_only_s{s}.pt")
        m.train(data=y, epochs=epochs, seed=s, lr0=lr0, lrf=1.0, warmup_epochs=0, freeze=10, mosaic=0.5,
                optimizer="SGD", name=f"{variant}_s{s}", **COMMON)
        shutil.copy2(os.path.join(str(m.trainer.save_dir), "weights", "last.pt"), f"models/fair/{variant}_s{s}.pt")
        print("saved", f"models/fair/{variant}_s{s}.pt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["source", "adapt"])
    ap.add_argument("--variant")
    ap.add_argument("--data")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr0", type=float, default=0.0005)
    ap.add_argument("--mix_source", action="store_true")
    a = ap.parse_args()
    if a.mode == "source":
        train_source(a.seeds, a.epochs or 100)
    else:
        adapt(a.variant, a.data, a.seeds, a.epochs or 1, a.lr0, a.mix_source)
