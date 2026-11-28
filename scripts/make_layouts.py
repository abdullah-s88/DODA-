"""
Layout generation for the fair re-run.

All layout sets use the SAME boxes (bounding boxes of the labelled source domain, `source_train`,
Usask_1 / Canada). Only the *colouring / geometry* differs, so any difference downstream comes from
the layout encoding and not from different box statistics.

  baseline  : official DODA convention - each box is a filled rectangle painted in ONE random pure
              channel (R, G or B)  [doda_official/generate_custom_layout.py].
  colored   : overlap-aware colouring. The DODA README explicitly allows any colour with channels at
              0/255 (e.g. (255,0,255)), i.e. 7 distinguishable colours. We build the box-overlap graph
              and greedy-colour it so overlapping boxes never share a colour. This is a drop-in change
              for the pretrained DODA checkpoint (same 3-channel RGB input, no retraining needed).
  multiscale: `colored` + 2x2 tiled, 0.5x down-scaled copies of the layout (4x denser, 2x smaller
              boxes) for half of the images -> dense & small-object layouts.

Writes, per variant:  <out>/layouts/<id>.png   and   <out>/boxes.json  ({id: [[x1,y1,x2,y2],...]}).
"""
import os, json, glob, argparse
import numpy as np
import cv2

SZ = 512
PALETTE = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255), (255, 255, 255)]


def load_boxes(lbl_path):
    out = []
    for line in open(lbl_path).read().strip().splitlines():
        p = line.split()
        if len(p) != 5:
            continue
        _, xc, yc, w, h = map(float, p)
        out.append([int((xc - w / 2) * SZ), int((yc - h / 2) * SZ), int((xc + w / 2) * SZ), int((yc + h / 2) * SZ)])
    return out


def overlap_graph(boxes):
    n = len(boxes)
    adj = [set() for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            a, b = boxes[i], boxes[j]
            if min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1]):
                adj[i].add(j); adj[j].add(i)
    return adj


def draw_baseline(boxes, rng):
    img = np.zeros((SZ, SZ, 3), np.uint8)
    for b in boxes:
        c = [0, 0, 0]; c[rng.randint(3)] = 255
        cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), tuple(int(v) for v in c), -1)
    return img


def draw_colored(boxes):
    adj = overlap_graph(boxes)
    order = sorted(range(len(boxes)), key=lambda i: -len(adj[i]))
    color = {}
    for i in order:
        used = {color[j] for j in adj[i] if j in color}
        color[i] = next((k for k in range(len(PALETTE)) if k not in used), min(range(len(PALETTE)), key=lambda k: sum(color.get(j) == k for j in adj[i])))
    img = np.zeros((SZ, SZ, 3), np.uint8)
    # draw large first so small boxes stay visible on top
    for i in sorted(range(len(boxes)), key=lambda i: -(boxes[i][2] - boxes[i][0]) * (boxes[i][3] - boxes[i][1])):
        b = boxes[i]
        cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), PALETTE[color[i]], -1)
    n_conf = sum(1 for i in range(len(boxes)) for j in adj[i] if color[i] == color[j]) // 2
    return img, n_conf


def tile_small(boxes):
    s = SZ // 2
    out = []
    for oy in (0, s):
        for ox in (0, s):
            for b in boxes:
                out.append([ox + b[0] // 2, oy + b[1] // 2, ox + b[2] // 2, oy + b[3] // 2])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["baseline", "colored", "multiscale"])
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--src", default="datasets/gwhd_doda/labels/source_train")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = np.random.RandomState(a.seed)
    files = sorted(glob.glob(os.path.join(a.src, "*.txt")))
    os.makedirs(os.path.join(a.out, "layouts"), exist_ok=True)
    store, conflicts, total = {}, 0, 0
    for k in range(a.n):
        f = files[rng.randint(len(files))]  # identical draw sequence across variants (same seed)
        boxes = load_boxes(f)
        tile = (a.variant == "multiscale" and k % 2 == 1)
        if tile:
            boxes = tile_small(boxes)
        if a.variant == "baseline":
            img = draw_baseline(boxes, np.random.RandomState(a.seed * 1000 + k))
        else:
            img, nc = draw_colored(boxes); conflicts += nc
        total += len(boxes)
        cv2.imwrite(os.path.join(a.out, "layouts", f"{k:04d}.png"), img)
        store[f"{k:04d}"] = boxes
    json.dump(store, open(os.path.join(a.out, "boxes.json"), "w"))
    print(f"{a.variant}: {a.n} layouts, {total} boxes, same-colour overlapping pairs after colouring: {conflicts}")


if __name__ == "__main__":
    main()
