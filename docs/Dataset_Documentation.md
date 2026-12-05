# Dataset Collection, Curation & Stress-Test Documentation
**Course Project — Computer Vision (Fall 2026, Department of AI & DS, FAST-NUCES)**  
**Group:** G-29 (`i232655@isb.nu.edu.pk`)  
**Selected Baseline Paper:** *DODA: Adapting Object Detectors to Dynamic Agricultural Environments in Real-Time with Diffusion* (WACV 2026)

---

## 1. Data Sources & Provenance
Our dataset is curated from the **Global Wheat Head Dataset 2021 (GWHD 2021)** benchmark (David et al., *Plant Phenomics* / Hugging Face `GlobalWheat/GWHD_2021`), the official multi-country agricultural object detection dataset used in DODA (WACV 2026). GWHD 2021 aggregates nadir field imagery collected across multiple continents, wheat genotypes, sowing densities, growth stages (`Post-flowering`, `Filling`, `Filling-Ripening`, `Ripening`), and camera sensors.

To evaluate cross-farm domain adaptation without target data leakage and systematically stress-test DODA's failure modes, we curated **410 field samples (15,632 annotated wheat head bounding boxes)**: **330 unmodified real GWHD 2021 images** across source, target, dense-crowding, and tiny-scale domains, plus **80 real target GWHD 2021 images subjected to controlled physical photometric and weather/blur degradations** (`stress_3` and `stress_4`).

---

## 2. Dataset Size, Format & Split Structure

All images are standardized to `512 × 512` RGB `.jpg` format with normalized YOLO label files (`class_id x_center y_center width height` in `datasets/gwhd_doda/labels/<split>/`) and pixel-space metadata in [datasets/gwhd_doda/dataset_metadata.csv](file:///c:/Users/DELL/OneDrive/Desktop/CV/Project/datasets/gwhd_doda/dataset_metadata.csv) and [datasets/gwhd_doda/dataset_boxes_512.json](file:///c:/Users/DELL/OneDrive/Desktop/CV/Project/datasets/gwhd_doda/dataset_boxes_512.json).

| Split Name | GWHD Origin | Image Type | Growth Stage | Imgs | Total Heads | Avg Heads | Avg Overlaps | Max Overlaps | Mean Box Area ($512^2$) | Role in Pipeline |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `source_train` | `Usask_1` (Canada) | Real unmodified | Filling–Ripening | 140 | 4,244 | 30.31 | 13.20 | 54 | 2,446.9 px² | Zero-leakage source detector training & layout bank |
| `source_val` | `Usask_1` (Canada) | Real unmodified | Filling–Ripening | 40 | 1,174 | 29.35 | 14.88 | 55 | 2,556.6 px² | Source domain validation |
| `target_refs` | `Utokyo_1/2` (Japan) | Real (unlabeled) | Ripening | 15 | *(Unlabeled)* | 28.80 | 10.80 | 18 | 2,944.5 px² | Unlabeled reference style images for DODA `FrozenViTCLIP` |
| `target_standard_test` | `Utokyo_1/2` (Japan) | Real unmodified | Ripening | 60 | 1,688 | 28.13 | 11.20 | 31 | 2,917.9 px² | Standard target domain evaluation benchmark |
| `stress_1_dense_occlusion` | `UQ_5`, `UQ_6`, `Utokyo_3` | Real unmodified | Filling–Ripening | 40 | 4,440 | **111.00** | **77.70** | **188** | 1,086.0 px² | **Stress 1:** Real extreme canopy crowding & overlap |
| `stress_2_tiny_multiscale` | `NAU_1`, `UQ_1/2/3` | Real unmodified | Post-flowering | 35 | 1,466 | 41.89 | 7.23 | 30 | **579.4 px²** | **Stress 2:** Real tiny post-flowering heads ($<24\times 24\text{ px}$) |
| `stress_3_illumination_shadow` | `Utokyo_1/2` + Physical Lighting | Real + Synthetic Shadow/Glare | Ripening | 40 | 1,073 | 26.83 | 10.60 | 27 | 3,252.0 px² | **Stress 3:** Controlled diagonal shadow, twilight & glare |
| `stress_4_blur_weather` | `Utokyo_1/2` + Physical Weather | Real + Synthetic Blur/Fog | Ripening | 40 | 1,115 | 27.88 | 10.38 | 24 | 2,870.6 px² | **Stress 4:** Controlled wind motion blur & morning fog |

### Real GPU Diffusion Synthetic Datasets (`datasets/synth/`)
Generated on an NVIDIA GeForce RTX 3050 GPU using the official 3.56 GB `DODA-wheat-resnet.ckpt` (`301.27M` parameters, `sample_steps=25, cfg=1.0`):
1. **`A_doda_baseline`** (100 images, 2,889 boxes): Official DODA full-field random 3-channel RGB layouts (`make_layouts.py --variant baseline`) conditioned on `target_refs`.
2. **`F_tq_tiled`** (50 stitched $512\times 512$ images from 200 native $256\times 256$ diffusion tiles, 1,713 raw layout boxes): Synthesized via our $2\times 2$ native sub-crop tiling and 3-layer greedy overlap-graph coloring (`TQ-LI2I`, `scripts/build_dodapp_tiled.py`).
3. **`G_tq_tlcbr`** (50 images, 1,499 teacher-consistent boxes): Applies Teacher- & Layout-Consistent Box Refinement (`TL-CBR`, `scripts/prepare_dodapp_variants.py`) using only the Canada source teacher (`source_only_s0.pt`)—keeping & refining 1,196 matched boxes, pruning 517 unsupported layout boxes, and rescuing 303 unconditioned diffusion spikes.
4. **`J_diffusion_no_photo`** (120 images: 50 `G_tq_tlcbr` + 40 $2\times 2$ dense/tiny diffusion composites + 30 dense source composites): Pure diffusion + scale adaptation **without any photometric/blur augmentations** (isolating pure generative layout/scale gains on real splits).
5. **`I_aug_only_control`** (90 images: 60 photometric/blur-augmented Canada source images + 30 dense source composites, **zero diffusion**): Augmentation-only control isolating how much of `stress_3`/`stress_4` improvement comes from photometric augmentation alone vs. target-domain diffusion.
6. **`H_dodapp_final`** (230 images): Full DODA++ combining `J_diffusion_no_photo` + target-style and source photometric/blur domain views.

---

## 3. Data Preprocessing Steps
Implemented reproducibly in [scripts/prepare_dataset.py](file:///c:/Users/DELL/OneDrive/Desktop/CV/Project/scripts/prepare_dataset.py):
1. **Spatial Standardization:** Raw `1024 × 1024` GWHD 2021 Parquet images are decoded and resized via `cv2.INTER_AREA` to `512 × 512`, matching the coordinate resolution of DODA's layout generator.
2. **Bounding-Box Sanitization:** Boxes $[x_{\min}, y_{\min}, w, h]$ are clamped to $[0, 1024]$, degenerate boxes ($<4\text{ px}$) are dropped, and labels are exported in normalized YOLO format.
3. **Methodological Transparency on `stress_3` & `stress_4`:** Because GWHD 2021 metadata does not separate shadow-corrupted or wind-blurred captures into dedicated splits, `stress_3_illumination_shadow` and `stress_4_blur_weather` apply deterministic physical degradations (diagonal sigmoid shadow masks, $\gamma=2.35$ dusk curves, specular glare, linear wind motion-blur kernels $K \in \{13, 17, 21\}$, and spatially varying atmospheric haze) to held-out `Utokyo_1/2` images (`iloc[75:155]`). To prevent circularity when evaluating `H_dodapp_final` (which includes photometric/blur training augmentations), we explicitly evaluate both **`J_diffusion_no_photo`** (zero photometric/blur augmentation) and **`I_aug_only_control`** (photometric/blur augmentation on source images only, zero diffusion).

---

## 4. Curated Edge Cases Exposing DODA Limitations
1. **`stress_1_dense_occlusion` (Real `UQ_5`, `UQ_6`, `Utokyo_3`):** Exposes DODA's 3-channel layout overlap collision (**22.78%** merged instances in random 3-channel RGB masks) and `prepare_wheat_trainset.py`'s `n_lay <= 3` training filter.
2. **`stress_2_tiny_multiscale` (Real `NAU_1`, `UQ_1/2/3`):** Exposes the $4\times$ scale shrinkage when full-field tiny heads ($579.4\text{ px}^2$) are compressed into DODA's $256\times 256$ input (`64 × 64` latent space), whereas DODA was trained on $2\times$ zoomed `512 × 512` sub-crops of `1024 × 1024` images.
3. **`stress_3_illumination_shadow` & `stress_4_blur_weather`:** Expose the fragility of conditioning on a single global CLIP `[CLS]` reference vector from clean daylight images when target fields suffer from severe local shadows, low-light dusk, wind blur, or morning fog.

---

## 5. Ethical & Legal Considerations
GWHD 2021 is licensed under **CC BY 4.0** (David et al., 2021), and DODA is open-sourced by the UTokyo FieldPhenomics Lab. All images depict agricultural wheat canopies with zero human subjects or PII.
