"""Gallery for the report and slides: every catalog top on nine avatars (3 body shapes x 3 skin tones),
with the official weights the app uses. Saves every image and one big grid."""
import json
import os

import matplotlib.pyplot as plt
from PIL import Image, ImageFilter

from app.tryon_model import TryOnPipeline, load_models

AVATARS = ["slim_light_long_blonde", "slim_medium_short_black", "slim_dark_buzz_black",
           "average_light_long_red", "average_medium_long_brown", "average_dark_short_black",
           "curvy_light_short_blonde", "curvy_medium_long_black", "curvy_dark_long_brown"]

os.makedirs("gallery", exist_ok=True)
pipe = TryOnPipeline(*load_models("vitonhd"), device="cuda")
garments = json.load(open("data/garments/garments.json"))


def try_on(avatar_id, garment):
    person = Image.open(f"data/avatars/{avatar_id}.png").convert("RGB")
    mask = Image.open(f"data/avatars/{avatar_id}_mask.png").convert("L")
    result = pipe(person, garment, mask)
    return Image.composite(result, person, mask.filter(ImageFilter.GaussianBlur(5)))  # same as the API


fig, axes = plt.subplots(len(garments), len(AVATARS) + 1, figsize=(2 * (len(AVATARS) + 1), 2.7 * len(garments)))
for row, g in enumerate(garments):
    garment = Image.open(f"data/garments/{g['id']}.png").convert("RGB")
    images = [garment]
    for avatar_id in AVATARS:
        image = try_on(avatar_id, garment)
        image.save(f"gallery/{g['id']}_{avatar_id}.png")
        images.append(image)
    for col, image in enumerate(images):
        axes[row, col].imshow(image)
        axes[row, col].axis("off")
    axes[row, 0].set_title(g["id"], fontsize=9)
    print(g["id"], "done")
for col, avatar_id in enumerate(AVATARS):
    axes[0, col + 1].set_title(avatar_id.replace("_", " "), fontsize=8)
plt.tight_layout()
plt.savefig("gallery/gallery.png", dpi=100)
