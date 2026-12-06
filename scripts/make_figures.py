"""Figures for the report: training loss curve and a side-by-side comparison of the models."""
import os

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

MODELS = ["baseline", "finetuned", "catvton_vitonhd"]
os.makedirs("figures", exist_ok=True)

# loss curve
loss = pd.read_csv("checkpoints/loss.csv")
plt.figure(figsize=(6, 3.5))
plt.plot(loss["step"], loss["loss"], alpha=0.3, label="loss")
plt.plot(loss["step"], loss["loss"].rolling(50).mean(), label="50-step average")
plt.xlabel("step")
plt.ylabel("MSE")
plt.legend()
plt.tight_layout()
plt.savefig("figures/loss_curve.png", dpi=150)

# side-by-side comparison
names = open("data/vitonhd/test.txt").read().split()[:4]
columns = ["person", "garment", "baseline", "Trained samples", "Full-scale CatVTON"]
fig, axes = plt.subplots(len(names), len(columns), figsize=(2.2 * len(columns), 2.9 * len(names)))
for i, name in enumerate(names):
    images = [f"data/vitonhd/test/image/{name}", f"data/vitonhd/test/cloth/{name}"]
    images += [f"results/{m}/{name.replace('.jpg', '.png')}" for m in MODELS]
    for j, path in enumerate(images):
        axes[i, j].imshow(Image.open(path))
        axes[i, j].axis("off")
        if i == 0:
            axes[i, j].set_title(columns[j])
plt.tight_layout()
plt.savefig("figures/comparison.png", dpi=150)

# sampling ablation: quality (LPIPS, lower is better) against seconds per image
ab = pd.read_csv("results/ablation.csv")
fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
steps = ab[(ab.guidance == 2.5) & (ab.candidates == 1)]
axes[0].plot(steps["steps"], steps["lpips"], marker="o")
axes[0].set_xlabel("DDIM steps")
axes[0].set_ylabel("LPIPS")
for _, r in steps.iterrows():
    axes[0].annotate(f"{r.sec_per_image}s", (r.steps, r.lpips), textcoords="offset points", xytext=(0, 8))
guidance = ab[(ab.steps == 30) & (ab.candidates == 1)].sort_values("guidance")
axes[1].plot(guidance["guidance"], guidance["lpips"], marker="o")
axes[1].set_xlabel("guidance scale")
axes[1].set_ylabel("LPIPS")
plt.tight_layout()
plt.savefig("figures/ablation.png", dpi=150)

print(pd.read_csv("results/metrics.csv").round(4).to_markdown(index=False))
print(ab.round(4).to_markdown(index=False))
