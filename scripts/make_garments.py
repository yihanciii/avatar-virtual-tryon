"""Builds the garment catalog: dresses generated with SD-Turbo plus a few real tops from the VITON-HD test set."""
import json
import os

from PIL import Image

from app.stylist import GarmentGenerator

OUT = "data/garments"
DRESSES = ["red floral summer dress", "black sleeveless midi dress", "white lace dress",
           "navy blue polka dot dress", "green satin slip dress", "yellow linen dress"]
N_TOPS = 6

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    garments = []

    generator = GarmentGenerator("cuda")
    for i, dress in enumerate(DRESSES):
        generator(dress, seed=i, steps=4).save(f"{OUT}/dress_{i}.png")
        garments.append({"id": f"dress_{i}", "name": dress, "type": "overall"})

    tops = open("data/vitonhd/test.txt").read().split()[:N_TOPS]
    for i, name in enumerate(tops):
        Image.open(f"data/vitonhd/test/cloth/{name}").save(f"{OUT}/top_{i}.png")
        garments.append({"id": f"top_{i}", "name": f"VITON-HD top {name}", "type": "upper"})

    json.dump(garments, open(f"{OUT}/garments.json", "w"), indent=2)
