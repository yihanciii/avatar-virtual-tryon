"""Best-of-N sampling with a reward model (Module 11 idea, applied at inference time).

The reward is the CLIP image similarity between the garment and the try-on area of each candidate,
so the candidate that keeps the garment's look best is returned.
"""
import torch
import torch.nn.functional as F
from PIL import ImageOps
from transformers import CLIPImageProcessor, CLIPModel

CLIP_MODEL = "openai/clip-vit-base-patch32"


class GarmentReward:
    def __init__(self, device="cpu"):
        self.device = device
        self.processor = CLIPImageProcessor.from_pretrained(CLIP_MODEL)
        self.model = CLIPModel.from_pretrained(CLIP_MODEL).to(device).eval()

    @torch.no_grad()
    def embed(self, images):
        # pad to a square first: CLIP center-crops, which would cut off the neckline and hem
        images = [ImageOps.pad(im.convert("RGB"), (max(im.size), max(im.size)), color="white") for im in images]
        pixels = self.processor(images=images, return_tensors="pt").pixel_values.to(self.device)
        features = self.model.visual_projection(self.model.vision_model(pixel_values=pixels).pooler_output)
        return F.normalize(features, dim=-1)

    def __call__(self, results, garment, mask):
        box = mask.convert("L").getbbox()  # try-on area
        crops = [r.crop(box) for r in results]
        return (self.embed(crops) @ self.embed([garment]).T).squeeze(1).tolist()


def best_of_n(pipe, reward, person, garment, mask, n=4, seed=42, **kwargs):
    """Generate n candidates with different seeds and keep the one with the highest reward."""
    candidates = [pipe(person, garment, mask, seed=seed + i, **kwargs) for i in range(n)]
    if n == 1:
        return candidates[0], [None]
    scores = reward(candidates, garment, mask.resize(candidates[0].size))
    best = max(range(n), key=lambda i: scores[i])
    return candidates[best], scores
