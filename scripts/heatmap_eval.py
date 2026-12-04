"""Label-space generalisation check for RGB Matters checkpoints.

For each checkpoint and each named scene set, evaluate the training objective
(label MSE) and the heatmap ranking the grasp decoder consumes (top-20 cell
precision: fraction of the 20 highest-scoring (view, angle, pixel) cells that
are label-positive) on a fixed, evenly spaced frame subset - no augmentation.
A train-vs-held-out gap that widens with iterations is overfitting.

Usage:
  heatmap_eval.py --ckpt A.pth [--ckpt B.pth ...] --set name=0-19 --set val=90-99 \
      [--frames_per_scene 8] [--device cpu] [--out rows.jsonl]
"""

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rgb_matters.data import GraspNetDataset  # noqa: E402
from rgb_matters.net.rgb_normal_net import RGBNormalNet  # noqa: E402

CACHE = "/home/bam/.local/share/rgbm_cache"


def scene_range(text):
    ids = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        ids += list(range(int(a), int(b or a) + 1))
    return ids


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", action="append", required=True)
    p.add_argument("--set", action="append", required=True, help="name=0-19,30")
    p.add_argument("--frames_per_scene", type=int, default=8)
    p.add_argument("--device", default="cpu")
    p.add_argument("--camera", default="realsense")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    sets = {}
    for s in args.set:
        name, _, rng = s.partition("=")
        ds = GraspNetDataset(use_normal=False, camera=args.camera, split="custom",
                             scene_ids=scene_range(rng), cache_dir=CACHE)
        step = 256 // args.frames_per_scene
        idx = [i for i in range(len(ds)) if (i % 256) % step == step // 2]
        sets[name] = (ds, idx)

    net = RGBNormalNet(num_layers=50, use_normal=False, normal_only=False).to(args.device)
    net.eval()
    out = open(args.out, "a") if args.out else None
    for ckpt in args.ckpt:
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)
        net.load_state_dict(sd["net"])
        for name, (ds, idx) in sets.items():
            t0 = time.time()
            mse, top20, pos_rate = [], [], []
            with torch.no_grad():
                for i in idx:
                    rgb, _, label, normal = ds[i]
                    prob = net(rgb.unsqueeze(0).to(args.device), normal.unsqueeze(0).to(args.device))[0]
                    label = label.to(args.device).float()
                    mse.append(torch.mean((prob - label) ** 2).item())
                    top = torch.topk(prob.reshape(-1), 20).indices
                    top20.append(label.reshape(-1)[top].mean().item())
                    pos_rate.append(label.mean().item())
            row = {"ckpt": ckpt, "iter": int(sd.get("total_iter", -1)), "set": name,
                   "n": len(idx), "mse_x1e4": 1e4 * sum(mse) / len(mse),
                   "top20_precision": sum(top20) / len(top20),
                   "label_pos_rate_x1e4": 1e4 * sum(pos_rate) / len(pos_rate),
                   "sec": round(time.time() - t0, 1)}
            print(json.dumps(row), flush=True)
            if out:
                out.write(json.dumps(row) + "\n")
                out.flush()


if __name__ == "__main__":
    main()
