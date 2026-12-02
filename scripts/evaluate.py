"""Generates try-on images for the held-out test pairs and computes FID, KID, SSIM and LPIPS.

--weights vae skips diffusion and only encodes and decodes the real photo with the VAE:
the best score any latent diffusion model on this VAE can reach (Module 5).
"""
import argparse
import os

import numpy as np
import torch
from PIL import Image
from torchmetrics.image import (FrechetInceptionDistance, KernelInceptionDistance,
                                LearnedPerceptualImagePatchSimilarity, StructuralSimilarityIndexMeasure)

from app.tryon_model import TryOnPipeline, encode, load_models, to_pil, to_tensor

DATA = "data/vitonhd"
DEVICE = "cuda"


def png(name):
    return name.replace(".jpg", ".png")  # results are saved lossless


def load_pair(name):
    root = f"{DATA}/test"
    person = Image.open(f"{root}/image/{name}")
    garment = Image.open(f"{root}/cloth/{name}")
    mask = Image.open(f"{root}/mask/{png(name)}")
    return person, garment, mask


@torch.no_grad()
def vae_reconstruct(names, out_dir):
    _, vae = load_models("none")
    vae = vae.to(DEVICE).eval()
    for name in names:
        x = to_tensor(load_pair(name)[0]).to(DEVICE)
        to_pil(vae.decode(encode(vae, x) / vae.config.scaling_factor).sample).save(f"{out_dir}/{png(name)}")


def compute_metrics(names, out_dir):
    """Paired setting: the ground truth is the original photo."""
    def load(paths):
        images = [np.array(Image.open(p).convert("RGB")) for p in paths]
        return torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2)

    real = load([f"{DATA}/test/image/{n}" for n in names])
    fake = load([f"{out_dir}/{png(n)}" for n in names])
    fid = FrechetInceptionDistance().to(DEVICE)
    kid = KernelInceptionDistance(subset_size=min(50, len(names))).to(DEVICE)
    ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(DEVICE)
    lpips = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to(DEVICE)

    for i in range(0, len(names), 25):
        r, f = real[i:i + 25].to(DEVICE), fake[i:i + 25].to(DEVICE)
        fid.update(r, real=True)
        fid.update(f, real=False)
        kid.update(r, real=True)
        kid.update(f, real=False)
        ssim.update(f / 255, r / 255)
        lpips.update(f / 255, r / 255)
    return {"fid": fid.compute().item(), "kid": kid.compute()[0].item(),
            "ssim": ssim.compute().item(), "lpips": lpips.compute().item()}


def save_row(path, row):
    new_file = not os.path.exists(path)
    with open(path, "a") as f:
        if new_file:
            f.write(",".join(row) + "\n")
        f.write(",".join(str(v) for v in row.values()) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="none", help="'none', 'vae', a CatVTON version or path to finetuned.pt")
    parser.add_argument("--name", default="baseline")
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--guidance", type=float, default=2.5)
    args = parser.parse_args()

    out_dir = f"results/{args.name}"
    os.makedirs(out_dir, exist_ok=True)
    names = open(f"{DATA}/test.txt").read().split()[:args.n]

    if args.weights == "vae":
        vae_reconstruct(names, out_dir)
    else:
        pipe = TryOnPipeline(*load_models(args.weights), device=DEVICE)
        for name in names:
            pipe(*load_pair(name), steps=args.steps, guidance=args.guidance).save(f"{out_dir}/{png(name)}")

    row = {"model": args.name} | compute_metrics(names, out_dir)
    print(row)
    save_row("results/metrics.csv", row)
