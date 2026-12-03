"""Builds the garment catalog: real tops from the VITON-HD test set (product photos on a white background)."""
import json
import os

from PIL import Image

OUT = "data/garments"
N_TOPS = 12

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    garments = []
    tops = open("data/vitonhd/test.txt").read().split()[-N_TOPS:]  # not among the 4 shown in the comparison figure
    for i, name in enumerate(tops):
        Image.open(f"data/vitonhd/test/cloth/{name}").save(f"{OUT}/top_{i}.png")
        garments.append({"id": f"top_{i}", "name": f"VITON-HD top {name}"})
    json.dump(garments, open(f"{OUT}/garments.json", "w"), indent=2)
