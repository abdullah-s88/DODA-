"""
Download Official Pretrained DODA Diffusion Checkpoint (`DODA-wheat-resnet.ckpt`, 3.56 GB)
------------------------------------------------------------------------------------------
Fetches the official GWHD-2021 ControlNet L2I weights released by UTokyo FieldPhenomics Lab
(WACV 2026: https://github.com/UTokyo-FieldPhenomics-Lab/DODA) into `doda_official/models/`.

Usage:
    python scripts/download_doda_ckpt.py
"""

import os
import sys

GDRIVE_FILE_ID = "1rkSxNTL0mnZiPLmNxnIMf1KRgobF4_dW"
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEST_DIR = os.path.join(ROOT, "doda_official", "models")
DEST_PATH = os.path.join(DEST_DIR, "DODA-wheat-resnet.ckpt")


def main():
    os.makedirs(DEST_DIR, exist_ok=True)
    if os.path.exists(DEST_PATH) and os.path.getsize(DEST_PATH) > 3_000_000_000:
        print(f"Checkpoint already present: {DEST_PATH} ({os.path.getsize(DEST_PATH)/1e9:.2f} GB)")
        return

    try:
        import gdown
    except ImportError:
        print("Installing gdown...")
        os.system(f'"{sys.executable}" -m pip install gdown')
        import gdown

    url = f"https://drive.google.com/uc?id={GDRIVE_FILE_ID}"
    print(f"Downloading DODA-wheat-resnet.ckpt (~3.56 GB) to {DEST_PATH} ...")
    gdown.download(url, DEST_PATH, quiet=False)
    print("Done!")


if __name__ == "__main__":
    main()
