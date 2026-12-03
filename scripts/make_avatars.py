"""Prepares the avatar set (108 front-facing avatars: body x skin x hair length x hair color).

Each image is resized to 512 px high and widened to 384 px by repeating its edge columns, so the person is
never cropped and the background has no visible seam. Garment masks are precomputed for tops and dresses.
"""
import csv
import json
import os

import numpy as np
from PIL import Image

from app.masking import ClothMasker
from app.tryon_model import HEIGHT, WIDTH

SRC = "data/avatars_src"
OUT = "data/avatars"


def to_canvas(image):
    w, h = image.size
    image = np.array(image.convert("RGB").resize((round(w * HEIGHT / h), HEIGHT), Image.BICUBIC))
    extra = WIDTH - image.shape[1]
    image = np.pad(image, ((0, 0), (extra // 2, extra - extra // 2), (0, 0)), mode="edge")
    return Image.fromarray(image)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    masker = ClothMasker("cuda")
    avatars = []
    for row in csv.DictReader(open(f"{SRC}/avatar_index.csv")):
        avatar_id = f"{row['body']}_{row['skin']}_{row['hair_length']}_{row['hair_color']}"
        image = to_canvas(Image.open(f"{SRC}/{row['image']}"))
        image.save(f"{OUT}/{avatar_id}.png")
        for cloth_type in ["upper", "overall"]:
            masker(image, cloth_type).save(f"{OUT}/{avatar_id}_{cloth_type}_mask.png")
        avatars.append({"id": avatar_id, "body": row["body"], "skin": row["skin"],
                        "hair_length": row["hair_length"], "hair_color": row["hair_color"]})
    json.dump(avatars, open(f"{OUT}/avatars.json", "w"), indent=2)
    print(len(avatars), "avatars")
