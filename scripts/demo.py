"""Demo figures for the report and slides: avatar grid, Best-of-N candidates, stylist examples."""
import json
import os

import matplotlib.pyplot as plt
from PIL import Image

from app.reward import GarmentReward
from app.stylist import GarmentGenerator, Stylist
from app.tryon_model import TryOnPipeline, load_models

DEVICE = "cuda"
AVATARS = ["slim_light_long_blonde", "average_medium_short_black", "curvy_dark_long_brown",
           "slim_dark_buzz_black", "average_light_short_red", "curvy_medium_long_black"]
REQUESTS = ["a dress for a summer garden wedding", "an outfit top for a casual coffee date",
            "something elegant for a winter evening party"]

os.makedirs("figures", exist_ok=True)
pipe = TryOnPipeline(*load_models("mix"), device=DEVICE)
reward = GarmentReward(DEVICE)


def avatar(avatar_id, cloth_type):
    return (Image.open(f"data/avatars/{avatar_id}.png"),
            Image.open(f"data/avatars/{avatar_id}_{cloth_type}_mask.png"))


def show_row(axes, images, titles):
    for ax, image, title in zip(axes, images, titles):
        ax.imshow(image)
        ax.set_title(title, fontsize=9)
        ax.axis("off")


# 1. one dress on six avatars
dress = Image.open("data/garments/dress_0.png")
results = []
for avatar_id in AVATARS:
    person, mask = avatar(avatar_id, "overall")
    results.append(pipe(person, dress, mask))
fig, axes = plt.subplots(1, 7, figsize=(16, 3.4))
show_row(axes, [dress] + results, ["garment"] + [a.replace("_", " ") for a in AVATARS])
plt.tight_layout()
plt.savefig("figures/avatar_grid.png", dpi=150)

# 2. Best-of-N: four seeds and their reward scores
person, mask = avatar("average_medium_long_black", "overall")
candidates = [pipe(person, dress, mask, seed=42 + i) for i in range(4)]
scores = reward(candidates, dress, mask)
fig, axes = plt.subplots(1, 4, figsize=(10, 3.6))
show_row(axes, candidates, [f"reward {s:.3f}" + (" (kept)" if s == max(scores) else "") for s in scores])
plt.tight_layout()
plt.savefig("figures/best_of_n.png", dpi=150)

# 3. stylist: request -> LLM suggestion -> generated garment -> try-on
stylist, generator = Stylist(DEVICE), GarmentGenerator(DEVICE)
examples = []
fig, axes = plt.subplots(len(REQUESTS), 2, figsize=(5, 3.4 * len(REQUESTS)))
for row, request in enumerate(REQUESTS):
    suggestion = stylist.suggest(request)
    garment = generator(suggestion["garment"], seed=row)
    person, mask = avatar("average_medium_long_black", suggestion["type"])
    show_row(axes[row], [garment, pipe(person, garment, mask)], [suggestion["garment"][:40], request[:40]])
    examples.append({"request": request} | suggestion)
plt.tight_layout()
plt.savefig("figures/stylist_demo.png", dpi=150)
json.dump(examples, open("figures/stylist_demo.json", "w"), indent=2)
print(json.dumps(examples, indent=2))
