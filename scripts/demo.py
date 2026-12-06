"""Demo figures for the report and slides, all on the avatars:
our model vs the official CatVTON checkpoint, then (with the official weights the app uses) Best-of-N,
the mask and body-shape figures, one top on six avatars, and the stylist."""
import json
import os

import matplotlib.pyplot as plt
from PIL import Image, ImageFilter

from app.masking import ClothMasker
from app.reward import GarmentReward
from app.stylist import GarmentGenerator, Stylist
from app.tryon_model import TryOnPipeline, load_models

DEVICE = "cuda"
AVATARS = ["slim_light_long_blonde", "average_medium_short_black", "curvy_dark_long_brown",
           "slim_dark_buzz_black", "average_light_short_red", "curvy_medium_long_black"]
TOPS = ["top_0", "top_1", "top_2", "top_3", "top_4", "top_5"]
REQUESTS = ["a top for a summer garden party", "something for a casual coffee date",
            "something elegant for a winter evening dinner"]

os.makedirs("figures", exist_ok=True)
ours = TryOnPipeline(*load_models("checkpoints/finetuned.pt"), device=DEVICE)
official = TryOnPipeline(*load_models("vitonhd"), device=DEVICE)
reward = GarmentReward(DEVICE)


def try_on(pipe, avatar_id, garment, seed=42, mask=None):
    person = Image.open(f"data/avatars/{avatar_id}.png").convert("RGB")
    if mask is None:
        mask = Image.open(f"data/avatars/{avatar_id}_mask.png").convert("L")
    result = pipe(person, garment, mask, seed=seed)
    return Image.composite(result, person, mask.filter(ImageFilter.GaussianBlur(5)))  # same as the API


def show(axes, images, titles):
    for ax, image, title in zip(axes, images, titles):
        ax.imshow(image)
        ax.set_title(title, fontsize=9)
        ax.axis("off")


# 1. six tops on six avatars: avatar, garment, ours, official
fig, axes = plt.subplots(len(AVATARS), 4, figsize=(8, 3.4 * len(AVATARS)))
for row, (avatar_id, top) in enumerate(zip(AVATARS, TOPS)):
    garment = Image.open(f"data/garments/{top}.png")
    person = Image.open(f"data/avatars/{avatar_id}.png")
    show(axes[row], [person, garment, try_on(ours, avatar_id, garment), try_on(official, avatar_id, garment)],
         [avatar_id.replace("_", " "), top, "Trained samples", "Full-scale CatVTON"])
plt.tight_layout()
plt.savefig("figures/avatar_grid.png", dpi=150)

# 2. Best-of-N with the app's weights: four seeds and their reward scores
garment = Image.open("data/garments/top_0.png")
mask = Image.open("data/avatars/average_medium_long_black_mask.png")
candidates = [try_on(official, "average_medium_long_black", garment, seed=42 + i) for i in range(4)]
scores = reward(candidates, garment, mask)
fig, axes = plt.subplots(1, 4, figsize=(10, 3.6))
show(axes, candidates, [f"reward {s:.3f}" + (" (kept)" if s == max(scores) else "") for s in scores])
plt.tight_layout()
plt.savefig("figures/best_of_n.png", dpi=150)

# 3. masks: the loose mask (as for VITON-HD) lets the model guess the body and it slims it down;
#    the tight avatar mask keeps the body shape
def overlay(person, mask):
    red = Image.new("RGB", person.size, (220, 40, 40))
    return Image.composite(Image.blend(person, red, 0.5), person, mask)


masker = ClothMasker(DEVICE)
garment = Image.open("data/garments/top_2.png")
fig, axes = plt.subplots(3, 5, figsize=(11, 10.5))
for row, avatar_id in enumerate(["curvy_dark_long_brown", "curvy_medium_long_black", "curvy_light_short_blonde"]):
    person = Image.open(f"data/avatars/{avatar_id}.png").convert("RGB")
    loose, tight = masker(person), masker(person, keep_shape=True)
    show(axes[row], [person, overlay(person, loose), try_on(official, avatar_id, garment, mask=loose),
                     overlay(person, tight), try_on(official, avatar_id, garment, mask=tight)],
         ["avatar", "loose mask", "try-on, loose mask", "tight mask", "try-on, tight mask"])
plt.tight_layout()
plt.savefig("figures/mask_body_shape.png", dpi=150)

# 4. one top on six different avatars
SHOWCASE = ["slim_light_long_blonde", "average_dark_short_black", "curvy_medium_long_brown",
            "slim_medium_buzz_black", "average_light_long_red", "curvy_dark_short_black"]
garment = Image.open("data/garments/top_1.png")
fig, axes = plt.subplots(1, 7, figsize=(16, 3.4))
show(axes, [garment] + [try_on(official, a, garment) for a in SHOWCASE],
     ["garment"] + [a.replace("_", " ") for a in SHOWCASE])
plt.tight_layout()
plt.savefig("figures/one_top_six_avatars.png", dpi=150)

# 5. stylist: request -> LLM suggestion -> generated top -> try-on with the app's weights
del ours
stylist, generator = Stylist(DEVICE), GarmentGenerator(DEVICE)
examples = []
fig, axes = plt.subplots(len(REQUESTS), 2, figsize=(5, 3.4 * len(REQUESTS)))
for row, request in enumerate(REQUESTS):
    suggestion = stylist.suggest(request)
    garment = generator(suggestion["garment"], seed=row, steps=4)
    show(axes[row], [garment, try_on(official, "average_medium_long_black", garment)],
         [suggestion["garment"][:40], request[:40]])
    examples.append({"request": request} | suggestion)
plt.tight_layout()
plt.savefig("figures/stylist_demo.png", dpi=150)
json.dump(examples, open("figures/stylist_demo.json", "w"), indent=2)
print(json.dumps(examples, indent=2))
