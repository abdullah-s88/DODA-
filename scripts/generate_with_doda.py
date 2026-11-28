"""
Generate synthetic target-domain images with the REAL pretrained DODA diffusion model
(doda_official/models/DODA-wheat-resnet.ckpt), following doda_official/generate_custom_data.py.

Inputs : layouts + boxes.json produced by scripts/make_layouts.py, and unlabeled target reference images.
Outputs: <out>/images/<id>.jpg (upsampled 256->512)  and  <out>/labels/<id>.txt (YOLO format; boxes come
         from the layout, exactly as in DODA).
"""
import os, sys, json, glob, argparse, random
import numpy as np
import cv2
import torch
import einops

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DODA = os.path.join(ROOT, "doda_official")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--refs", default=os.path.join(ROOT, "datasets/gwhd_doda/images/target_refs"))
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--cfg", type=float, default=1.0)
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    layout_dir, out_dir, refs_dir = [os.path.abspath(p) for p in (a.layout_dir, a.out, a.refs)]
    os.chdir(DODA); sys.path.insert(0, DODA)
    from cldm.model import create_model
    from DODA.sampler_layout import eulerSampler
    from transformers import CLIPImageProcessor

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg_path = "configs/DODA/DODA_wheat_ldm_kl_4_layout_clip.yaml"
    model = create_model(cfg_path).cpu()
    sd = torch.load("models/DODA-wheat-resnet.ckpt", map_location="cpu", weights_only=False)
    sd = sd.get("state_dict", sd)
    miss, unexp = model.load_state_dict(sd, strict=False)
    print(f"loaded ckpt; missing={len(miss)} unexpected={len(unexp)}")
    del sd
    model = model.to(dev).eval()
    sampler = eulerSampler(model, a.steps)
    proc = CLIPImageProcessor.from_pretrained("openai/clip-vit-base-patch16")
    model.control_scales = [a.strength] * 13

    boxes = json.load(open(os.path.join(layout_dir, "boxes.json")))
    ids = sorted(boxes)
    if a.limit:
        ids = ids[:a.limit]
    refs = sorted(glob.glob(os.path.join(refs_dir, "*.jpg")))
    os.makedirs(os.path.join(out_dir, "images"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "labels"), exist_ok=True)

    for i in range(0, len(ids), a.batch):
        bid = ids[i:i + a.batch]
        ctrl = np.stack([cv2.resize(cv2.imread(os.path.join(layout_dir, "layouts", f"{k}.png")), (256, 256)) for k in bid])
        ref = np.stack([proc(cv2.cvtColor(cv2.imread(random.choice(refs)), cv2.COLOR_BGR2RGB))["pixel_values"][0] for _ in bid])
        with torch.no_grad(), torch.autocast(device_type=dev, dtype=torch.float16, enabled=(dev == "cuda")):
            control = torch.from_numpy(ctrl.copy()).float().to(dev) / 255.0
            control = einops.rearrange(control, "b h w c -> b c h w").clone()
            reference = torch.from_numpy(ref.copy()).float().to(dev)
            cond = {"c_crossattn": [model.get_learned_conditioning(reference)]}
            B = control.shape[0]
            z = sampler.sample_euler(shape=(B, 3, 64, 64), c=cond, layout=control,
                                     unconditional_layout=torch.zeros_like(control),
                                     unconditional_guidance_scale=a.cfg, unconditional_conditioning=cond, disable=True)
            x = model.decode_first_stage(z.float())
        x = (einops.rearrange(x, "b c h w -> b h w c").float() * 127.5 + 127.5).cpu().numpy().clip(0, 255).astype(np.uint8)
        for k, im in zip(bid, x):
            im = cv2.resize(cv2.cvtColor(im, cv2.COLOR_RGB2BGR), (512, 512), interpolation=cv2.INTER_CUBIC)
            cv2.imwrite(os.path.join(out_dir, "images", f"{k}.jpg"), im, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            with open(os.path.join(out_dir, "labels", f"{k}.txt"), "w") as f:
                for b in boxes[k]:
                    x1, y1, x2, y2 = [max(0, min(511, v)) for v in b]
                    if x2 - x1 < 3 or y2 - y1 < 3:
                        continue
                    f.write(f"0 {(x1+x2)/1024:.6f} {(y1+y2)/1024:.6f} {(x2-x1)/512:.6f} {(y2-y1)/512:.6f}\n")
        print(f"generated {min(i + a.batch, len(ids))}/{len(ids)}", flush=True)


if __name__ == "__main__":
    main()
