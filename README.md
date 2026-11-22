# DODA vs. DODA++: Diffusion-Based Domain Adaptation for Agricultural Wheat Detection
**Course Project — Computer Vision (Fall 2026, Department of AI & DS, FAST-NUCES)**  
**Group:** G-29 (`i232655@isb.nu.edu.pk`)  
**Selected Baseline Paper:**  
> Shuai Xiang et al., *DODA: Adapting Object Detectors to Dynamic Agricultural Environments in Real-Time with Diffusion*, IEEE/CVF Winter Conference on Applications of Computer Vision (WACV), 2026. ([Official Repo: `UTokyo-FieldPhenomics-Lab/DODA`](https://github.com/UTokyo-FieldPhenomics-Lab/DODA))

---

## 1. Repository Structure (Baseline vs. Improved System)

```text
├── demo/
│   ├── app.py                        # Clean interactive Streamlit web app (Test Detector + Custom Crop Fine-Tuning)
│   └── live_finetune_engine.py       # 4GB-VRAM-safe end-to-end GPU fine-tuning engine
├── doda_official/                    # Official DODA baseline architecture & ControlNet L2I modules
├── scripts/
│   ├── download_doda_ckpt.py         # Downloads official 3.56 GB DODA-wheat-resnet.ckpt from Google Drive
│   ├── prepare_dataset.py            # Curates 410-image GWHD 2021 benchmark + 4 stress-test splits
│   ├── make_layouts.py               # Baseline 3-channel layout generator
│   ├── generate_all_doda_sets.py     # Official DODA full-field diffusion synthesis (Baseline)
│   ├── build_dodapp_tiled.py         # DODA++ Fix 1: 2x2 Native Tiled 3-Layer Graph-Colored Diffusion (TQ-LI2I)
│   ├── prepare_dodapp_variants.py    # DODA++ Fix 2 & 3: Teacher Box Refinement (TL-CBR) + Scale/Weather Synthesis (MS-PBD)
│   ├── train_fair.py                 # Fair multi-seed YOLOv8n training & co-training pipeline
│   ├── eval_fair.py                  # Identical 512px evaluation across standard + 4 failure-case splits
│   └── generate_figures.py           # Reproduces comparative & failure-analysis figures in results/figures/
├── datasets/
│   ├── gwhd_doda/                    # 410 curated field images + YOLO labels (source, target, stress_1..4)
│   └── synth/                        # Synthesized GPU diffusion datasets (Baseline A vs. DODA++ F/G/J/H)
├── docs/
│   └── Dataset_Documentation.md      # Complete dataset provenance, split stats, preprocessing & ethics
├── configs/                          # Dataset YAML configs
├── models/                           # Pre-trained YOLOv8n checkpoints (Source-Only, Official DODA, DODA++)
├── results/                          # Multi-seed CSV results & comparative visual figures
└── requirements.txt                  # Python dependencies
```

---

## 2. Installation Steps

1. **Create a Python 3.10 / 3.11 environment and install PyTorch (CUDA recommended):**
   ```bash
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
   pip install -r requirements.txt
   ```
2. **(Optional — Only required if running full diffusion from scratch; pre-generated GPU diffusion sets and trained `.pt` weights are already included!):**
   ```bash
   python scripts/download_doda_ckpt.py
   ```
   *(Downloads the official `3.56 GB` `DODA-wheat-resnet.ckpt` into `doda_official/models/`.)*

---

## 3. How to Run the Live Web Demo, Baseline, and Improved System

### A. Launch Interactive Web Application (Inference + Live Custom Crop Fine-Tuning)
```bash
streamlit run demo/app.py
```
* **Tab 1 (`Test Detector`):** Test `Source Baseline`, `Official DODA`, and `DODA++` side-by-side on any split of the curated dataset or upload your own wheat crop photo.
* **Tab 2 (`Fine-Tune on Your Crop`):** Upload unlabeled crop photos (or choose an unseen sample farm), choose **Quick Generation** or **Full Diffusion Generation**, fine-tune `YOLOv8n` live on GPU, view Before-vs-After detections, and download your custom `.pt` model.

### B. Evaluate Pre-Trained Baseline vs. Improved Checkpoints on All Standard & Stress Splits
```bash
python scripts/eval_fair.py --variants source_only A_doda_1ep K_doda_matched I_aug_only_control F_tq_tiled G_tq_tlcbr J_diffusion_no_photo H_dodapp_final --seeds 0
```

### C. Reproduce End-to-End Training from Scratch
```bash
# 1. Train zero-leakage Canadian source detector (Usask_1, 140 images)
python scripts/train_fair.py source --seeds 0 --epochs 100

# 2. Run Official DODA Baseline synthesis & adaptation
python scripts/make_layouts.py --variant baseline --n 100 --out datasets/synth/A_doda_baseline
python scripts/generate_all_doda_sets.py
python scripts/train_fair.py adapt --variant A_doda_1ep --data datasets/synth/A_doda_baseline --seeds 0 --epochs 1
python scripts/train_fair.py adapt --variant K_doda_matched --data datasets/synth/A_doda_baseline --seeds 0 --epochs 18 --mix_source

# 3. Run Proposed DODA++ (TQ-LI2I + TL-CBR + MS-PBD) synthesis & adaptation
python scripts/build_dodapp_tiled.py --n 50
python scripts/prepare_dodapp_variants.py
python scripts/train_fair.py adapt --variant J_diffusion_no_photo --data datasets/synth/J_diffusion_no_photo --seeds 0 --epochs 17 --mix_source
python scripts/train_fair.py adapt --variant H_dodapp_final --data datasets/synth/H_dodapp_final --seeds 0 --epochs 12 --mix_source
```

---

## 4. Expected Output Examples (Standard & Failure-Case Comparisons)

All models use identical `YOLOv8n` (`3.01M` params) evaluated at `imgsz=512, iou=0.6` (`mAP@50 Mean ± Std` across 3 seeds, with Counting `MAE` at `conf=0.25` in parentheses):

| Evaluation Split | `source_only` | `A_doda_1ep` (Official) | `K_doda_matched` (Fair DODA) | `I_aug_only` (No Diff) | **`J_diffusion_no_photo`** | **`H_dodapp_final`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Standard Target (`Utokyo`, Real)** | 86.14 ± 2.21% (3.86) | 86.13 ± 2.10% (3.84) | 85.68 ± 0.60% (4.62) | 86.14 ± 1.82% (3.92) | **88.33 ± 0.72%** (3.47) | **89.09 ± 0.05%** (**2.48**) |
| **Stress 1: Dense Occlusion (`UQ_5/6`, Real)** | 53.71 ± 0.82% (31.65) | 53.74 ± 0.67% (30.71) | 54.84 ± 1.61% (40.70) | 54.42 ± 1.70% (38.80) | **55.80 ± 1.29%** (**26.65**) | 55.50 ± 1.50% (41.56) |
| **Stress 2: Tiny Scale (`NAU/UQ`, Real)** | 32.77 ± 3.11% (17.94) | 33.31 ± 3.30% (17.58) | 37.36 ± 3.36% (22.31) | 36.28 ± 4.46% (17.22) | **39.45 ± 1.38%** (**12.44**) | 38.09 ± 1.14% (15.21) |
| **Stress 3: Shadow & Glare (Controlled)** | 68.59 ± 5.00% (10.04) | 68.59 ± 4.33% (10.29) | 65.39 ± 2.27% (8.74) | 72.17 ± 3.62% (7.69) | 70.16 ± 2.35% (11.26) | **81.43 ± 1.08%** (**5.48**) |
| **Stress 4: Wind Blur & Fog (Controlled)** | 41.31 ± 9.40% (11.40) | 41.66 ± 9.25% (10.85) | 58.98 ± 1.61% (20.35) | 46.30 ± 8.86% (12.55) | 58.77 ± 2.19% (6.68) | **66.66 ± 1.64%** (**6.50**) |

Visual side-by-side comparisons on failure cases are saved in `results/figures/fig1..fig5_*.png`.
