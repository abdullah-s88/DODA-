"""
Packages the complete, self-contained G-29 submission folder and `.zip` archive:
  - `G29_CV_Project_Submission/`
  - `G29_CV_Project_Submission.zip`
Includes all code, web app, datasets (410 curated GWHD images + 7 synthesized diffusion sets),
all 24 multi-seed YOLOv8n checkpoints (`s0, s1, s2`), configs, docs, report PDF, and visual PPTX.
"""

import os
import shutil
import zipfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEST = os.path.join(ROOT, "G29_CV_Project_Submission")
ZIP_PATH = os.path.join(ROOT, "G29_CV_Project_Submission.zip")


def copy_clean_tree(src, dst, skip_exts=(".cache", ".pyc", ".ckpt"), skip_dirs=("__pycache__", ".git", "slide_previews")):
    for r, dirs, files in os.walk(src):
        dirs[:] = [d for d in dirs if d not in skip_dirs]
        rel = os.path.relpath(r, src)
        target_dir = dst if rel == "." else os.path.join(dst, rel)
        os.makedirs(target_dir, exist_ok=True)
        for fn in files:
            if fn.endswith(skip_exts):
                continue
            shutil.copy2(os.path.join(r, fn), os.path.join(target_dir, fn))


def main():
    os.chdir(ROOT)
    if os.path.exists(ZIP_PATH):
        os.remove(ZIP_PATH)
    os.makedirs(DEST, exist_ok=True)

    # 1. Root deliverables & 1-click Windows launcher
    root_files = [
        "README.md",
        "requirements.txt",
        "yolov8n.pt",
        "Final_Project_Report_G29_DODA.pdf",
        "Final_Presentation_G29_DODA.pptx",
    ]
    for f in root_files:
        if os.path.exists(f):
            shutil.copy2(f, os.path.join(DEST, f))

    with open(os.path.join(DEST, "run_demo.bat"), "w") as bf:
        bf.write('@echo off\ncd /d "%~dp0"\nstreamlit run demo/app.py\npause\n')

    with open(os.path.join(DEST, ".gitignore"), "w") as gf:
        gf.write("__pycache__/\n*.pyc\n*.cache\nruns/\ndatasets/raw_parquet/\ndoda_official/models/*.ckpt\nmodels/custom_user_adapted.pt\n")

    for folder in ["docs", "demo", "scripts", "results"]:
        copy_clean_tree(folder, os.path.join(DEST, folder))

    # 2. Official DODA codebase
    copy_clean_tree("doda_official", os.path.join(DEST, "doda_official"))
    os.makedirs(os.path.join(DEST, "doda_official", "models"), exist_ok=True)
    with open(os.path.join(DEST, "doda_official", "models", "README_WEIGHTS.md"), "w") as wf:
        wf.write(
            "# DODA Diffusion Weights\n"
            "All synthesized datasets and trained YOLOv8n checkpoints are already bundled in `datasets/` and `models/`.\n"
            "To also download the 3.56 GB `DODA-wheat-resnet.ckpt` from the official UTokyo Google Drive release, run:\n"
            "`python scripts/download_doda_ckpt.py`\n"
        )

    # 3. Complete 410-image GWHD-DODA Benchmark + All 4 Stress-Test Splits
    copy_clean_tree("datasets/gwhd_doda", os.path.join(DEST, "datasets", "gwhd_doda"))

    # 4. All 7 Core Synthesized GPU Diffusion Datasets
    keep_synth = [
        "A_doda_baseline",
        "TQ_tiled_raw",
        "F_tq_tiled",
        "G_tq_tlcbr",
        "I_aug_only_control",
        "J_diffusion_no_photo",
        "H_dodapp_final",
    ]
    for ks in keep_synth:
        sp = os.path.join("datasets", "synth", ks)
        if os.path.exists(sp):
            copy_clean_tree(sp, os.path.join(DEST, "datasets", "synth", ks))

    # 5. Portable YAML configs
    os.makedirs(os.path.join(DEST, "configs", "fair"), exist_ok=True)
    keep_variants = [
        "source",
        "A_doda_1ep",
        "K_doda_matched",
        "I_aug_only_control",
        "F_tq_tiled",
        "G_tq_tlcbr",
        "J_diffusion_no_photo",
        "H_dodapp_final",
    ]
    root_fwd = ROOT.replace("\\", "/")
    for kv in keep_variants:
        yp = os.path.join("configs", "fair", f"{kv}.yaml")
        if os.path.exists(yp):
            txt = open(yp).read().replace(root_fwd, ".")
            open(os.path.join(DEST, "configs", "fair", f"{kv}.yaml"), "w").write(txt)

    # 6. Pre-trained YOLOv8n Checkpoints (canonical + all 3 seeds s0, s1, s2 across all 8 variants!)
    os.makedirs(os.path.join(DEST, "models", "fair"), exist_ok=True)
    for top_m in [
        "1_source_only_baseline.pt",
        "2_doda_baseline_adapted.pt",
        "3_dodapp_nophoto_adapted.pt",
        "4_dodapp_full_adapted.pt",
    ]:
        if os.path.exists(os.path.join("models", top_m)):
            shutil.copy2(os.path.join("models", top_m), os.path.join(DEST, "models", top_m))

    variant_prefixes = [
        "source_only",
        "A_doda_1ep",
        "K_doda_matched",
        "I_aug_only_control",
        "F_tq_tiled",
        "G_tq_tlcbr",
        "J_diffusion_no_photo",
        "H_dodapp_final",
    ]
    for vp in variant_prefixes:
        for s in (0, 1, 2):
            fm = f"{vp}_s{s}.pt"
            fp = os.path.join("models", "fair", fm)
            if os.path.exists(fp):
                shutil.copy2(fp, os.path.join(DEST, "models", "fair", fm))

    # 7. Compress into G29_CV_Project_Submission.zip
    with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for r, _, files in os.walk(DEST):
            for fn in files:
                full_p = os.path.join(r, fn)
                arc_p = os.path.relpath(full_p, ROOT)
                zf.write(full_p, arc_p)

    folder_mb = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(DEST) for f in fs) / 1048576
    zip_mb = os.path.getsize(ZIP_PATH) / 1048576
    print(f"COMPLETE! Folder Size: {folder_mb:.2f} MB | Zip Size: {zip_mb:.2f} MB")


if __name__ == "__main__":
    main()
