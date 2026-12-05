"""Prepares the avatar set: 108 half-body, front-facing avatars (body x skin x hair length x hair color).

The framing (head to thighs, plain background, fitted t-shirt) matches the VITON-HD photos the model was
trained on. Each image is center-cropped to 3:4 (only background is cut) and resized to 384x512,
then its garment mask is precomputed. We use the loose mask the model was trained with: a tight,
body-shaped mask keeps the body width but is unlike any training mask, and the model then erases the arms.
"""
import csv
import json
import os

from PIL import Image

from app.masking import ClothMasker
from app.tryon_model import fit_person

SRC = "data/avatars_src"
OUT = "data/avatars"

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    masker = ClothMasker("cuda")
    avatars = []
    for row in csv.DictReader(open(f"{SRC}/avatar_index.csv")):
        avatar_id = f"{row['body']}_{row['skin']}_{row['hair_length']}_{row['hair_color']}"
        image = fit_person(Image.open(f"{SRC}/{row['image']}"))
        image.save(f"{OUT}/{avatar_id}.png")
        masker(image).save(f"{OUT}/{avatar_id}_mask.png")
        avatars.append({"id": avatar_id, "body": row["body"], "skin": row["skin"],
                        "hair_length": row["hair_length"], "hair_color": row["hair_color"]})
    json.dump(avatars, open(f"{OUT}/avatars.json", "w"), indent=2)
    print(len(avatars), "avatars")
