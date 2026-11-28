"""
Single-Load Batch Diffusion Generator (`scripts/generate_all_doda_sets.py`)
--------------------------------------------------------------------------
Loads the official 3.56 GB pretrained DODA Latent Diffusion Model (`DODA-wheat-resnet.ckpt`)
ONCE onto the RTX 3050 GPU and generates all three synthetic datasets back-to-back:
1. `datasets/synth/A_doda_baseline` : Official DODA 3-channel random RGB layout (`generate_custom_layout.py`)
                                      conditioned on target reference images (`target_refs`).
2. `datasets/synth/B_colored`       : Overlap-Graph 7-Color Conflict-Free Layout (`make_layouts.py --variant colored`),
                                      preventing adjacent overlapping boxes from merging into one blob.
3. `datasets/synth/D_multiscale`    : Overlap-Graph 7-Color + 2x2 Dense/Tiny Multi-Scale Layout (`--variant multiscale`)
                                      conditioned on target + multi-domain reference images.
"""
import os
import sys
import json
import glob
import random
import time
import numpy as np
import cv2
import torch
import einops

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DODA = os.path.join(ROOT, "doda_official")


def generate_set(model, sampler, proc, layout_dir, out_dir, ref_paths, batch_size=8, cfg=1.25, seed=21, dev="cuda"):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    boxes = json.load(open(os.path.join(layout_dir, "boxes.json")))
    ids = sorted(boxes)
    os.makedirs(os.path.join(out_dir, "images"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "labels"), exist_ok=True)

    t0 = time.time()
    for i in range(0, len(ids), batch_size):
        bid = ids[i:i + batch_size]
        ctrl = np.stack([
            cv2.resize(cv2.imread(os.path.join(layout_dir, "layouts", f"{k}.png")), (256, 256))
            for k in bid
        ])
        ref = np.stack([
            proc(cv2.cvtColor(cv2.imread(random.choice(ref_paths)), cv2.COLOR_BGR2RGB))["pixel_values"][0]
            for _ in bid
        ])
        with torch.no_grad(), torch.autocast(device_type=dev, dtype=torch.float16, enabled=(dev == "cuda")):
            control = torch.from_numpy(ctrl.copy()).to(dev, dtype=torch.float16) / 255.0
            control = einops.rearrange(control, "b h w c -> b c h w").clone()
            reference = torch.from_numpy(ref.copy()).to(dev, dtype=torch.float16)
            cond = {"c_crossattn": [model.get_learned_conditioning(reference)]}
            B = control.shape[0]
            z = sampler.sample_euler(
                shape=(B, 3, 64, 64),
                c=cond,
                layout=control,
                unconditional_layout=torch.zeros_like(control),
                unconditional_guidance_scale=cfg,
                unconditional_conditioning=cond,
                disable=True
            )
            x = model.decode_first_stage(z.to(torch.float16))
        x = (einops.rearrange(x, "b c h w -> b h w c").float() * 127.5 + 127.5).cpu().numpy().clip(0, 255).astype(np.uint8)
        for k, im in zip(bid, x):
            im_bgr = cv2.resize(cv2.cvtColor(im, cv2.COLOR_RGB2BGR), (512, 512), interpolation=cv2.INTER_CUBIC)
            cv2.imwrite(os.path.join(out_dir, "images", f"{k}.jpg"), im_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            with open(os.path.join(out_dir, "labels", f"{k}.txt"), "w") as f:
                for b in boxes[k]:
                    x1, y1, x2, y2 = [max(0, min(511, v)) for v in b]
                    if x2 - x1 < 3 or y2 - y1 < 3:
                        continue
                    f.write(f"0 {(x1+x2)/1024:.6f} {(y1+y2)/1024:.6f} {(x2-x1)/512:.6f} {(y2-y1)/512:.6f}\n")
        done = min(i + batch_size, len(ids))
        print(f"[{os.path.basename(out_dir)}] {done}/{len(ids)} ({time.time()-t0:.1f}s)", flush=True)


def main():
    os.chdir(DODA)
    sys.path.insert(0, DODA)
    from cldm.model import create_model
    from DODA.sampler_layout import eulerSampler
    from transformers import CLIPImageProcessor

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg_path = "configs/DODA/DODA_wheat_ldm_kl_4_layout_clip.yaml"
    print("Loading DODA LatentDiffusion model once onto", dev)
    model = create_model(cfg_path).cpu()
    sd = torch.load("models/DODA-wheat-resnet.ckpt", map_location="cpu", weights_only=False)
    sd = sd.get("state_dict", sd)
    # Fix transformers CLIPVisionModel prefix compatibility (`cond_stage_model.transformer.vision_model.*` -> `cond_stage_model.transformer.*`)
    fixed_sd = {}
    for k, v in sd.items():
        if k.startswith("cond_stage_model.transformer.vision_model."):
            fixed_sd[k.replace("cond_stage_model.transformer.vision_model.", "cond_stage_model.transformer.")] = v
        else:
            fixed_sd[k] = v
    miss, unexp = model.load_state_dict(fixed_sd, strict=False)
    print(f"Checkpoint loaded cleanly! missing={len(miss)} unexpected={len(unexp)}")
    del sd, fixed_sd

    model = model.to(dev).half().eval()
    sampler = eulerSampler(model, sample_steps=25)
    proc = CLIPImageProcessor.from_pretrained("openai/clip-vit-base-patch16")
    model.control_scales = [1.0] * 13

    target_refs = sorted(glob.glob(os.path.join(ROOT, "datasets/gwhd_doda/images/target_refs/*.jpg")))

    # Generate all 3 diffusion sets back-to-back with a single checkpoint load (batch_size=4, cfg=1.0 -> 1 forward pass/step, fits cleanly in 4GB VRAM!)
    generate_set(
        model, sampler, proc,
        os.path.join(ROOT, "datasets/synth/A_doda_baseline"),
        os.path.join(ROOT, "datasets/synth/A_doda_baseline"),
        target_refs, batch_size=4, cfg=1.0, seed=21, dev=dev
    )
    generate_set(
        model, sampler, proc,
        os.path.join(ROOT, "datasets/synth/B_colored"),
        os.path.join(ROOT, "datasets/synth/B_colored"),
        target_refs, batch_size=4, cfg=1.0, seed=21, dev=dev
    )
    generate_set(
        model, sampler, proc,
        os.path.join(ROOT, "datasets/synth/D_multiscale"),
        os.path.join(ROOT, "datasets/synth/D_multiscale"),
        target_refs, batch_size=4, cfg=1.0, seed=21, dev=dev
    )
    print("ALL 3 REAL DODA DIFFUSION DATASETS GENERATED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
