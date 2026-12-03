"""Builds a small VITON-HD subset at 512x384 with our own garment masks.

Expected source layout (Kaggle "high-resolution-viton-zalando-dataset"):
    src/train/image, src/train/cloth, src/test/image, src/test/cloth
"""
import argparse
import os
import random

import torch
from PIL import Image

from app.masking import ClothMasker
from app.tryon_model import fit_garment, fit_person

parser = argparse.ArgumentParser()
parser.add_argument("--src", default="/kaggle/input/datasets/marquis03/high-resolution-viton-zalando-dataset")
parser.add_argument("--out", default="data/vitonhd")
parser.add_argument("--n_train", type=int, default=2000)
parser.add_argument("--n_test", type=int, default=200)
args = parser.parse_args()

random.seed(0)
masker = ClothMasker("cuda" if torch.cuda.is_available() else "cpu")

for split, n in [("train", args.n_train), ("test", args.n_test)]:
    names = sorted(os.listdir(f"{args.src}/{split}/image"))
    names = sorted(random.sample(names, n))
    for folder in ["image", "cloth", "mask"]:
        os.makedirs(f"{args.out}/{split}/{folder}", exist_ok=True)

    for name in names:
        person = fit_person(Image.open(f"{args.src}/{split}/image/{name}"))
        garment = fit_garment(Image.open(f"{args.src}/{split}/cloth/{name}"))
        person.save(f"{args.out}/{split}/image/{name}")
        garment.save(f"{args.out}/{split}/cloth/{name}")
        masker(person, "upper").save(f"{args.out}/{split}/mask/{name.replace('.jpg', '.png')}")

    with open(f"{args.out}/{split}.txt", "w") as f:
        f.write("\n".join(names))
    print(split, len(names))
