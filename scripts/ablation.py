"""Sampling settings vs quality and speed on 50 test pairs: DDIM steps, guidance scale, Best-of-N."""
import argparse
import os
import time

from app.reward import GarmentReward, best_of_n
from app.tryon_model import TryOnPipeline, load_models
from scripts.evaluate import DEVICE, DATA, compute_metrics, load_pair, png, save_row

# (steps, guidance, candidates)
SETTINGS = [(10, 2.5, 1), (30, 2.5, 1), (50, 2.5, 1), (30, 1.0, 1), (30, 5.0, 1), (30, 2.5, 4)]

parser = argparse.ArgumentParser()
parser.add_argument("--weights", default="mix")
parser.add_argument("--n", type=int, default=50)
args = parser.parse_args()

pipe = TryOnPipeline(*load_models(args.weights), device=DEVICE)
reward = GarmentReward(DEVICE)
names = open(f"{DATA}/test.txt").read().split()[:args.n]
pipe(*load_pair(names[0]), steps=2)  # warm-up so the first timing does not include GPU start-up

for steps, guidance, candidates in SETTINGS:
    out_dir = f"results/ablation/s{steps}_g{guidance}_n{candidates}"
    os.makedirs(out_dir, exist_ok=True)
    start = time.time()
    for name in names:
        image, _ = best_of_n(pipe, reward, *load_pair(name), n=candidates, steps=steps, guidance=guidance)
        image.save(f"{out_dir}/{png(name)}")
    seconds = (time.time() - start) / len(names)

    metrics = compute_metrics(names, out_dir)
    row = {"steps": steps, "guidance": guidance, "candidates": candidates, "sec_per_image": round(seconds, 2),
           "ssim": metrics["ssim"], "lpips": metrics["lpips"]}
    print(row)
    save_row("results/ablation.csv", row)
