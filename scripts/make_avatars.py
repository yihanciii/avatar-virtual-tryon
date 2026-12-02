"""Generates a fixed set of front-facing avatars (same pose) with Stable Diffusion + ControlNet OpenPose,
then precomputes their garment masks."""
import itertools
import json
import os

import torch
from diffusers import ControlNetModel, StableDiffusionControlNetPipeline
from PIL import Image, ImageDraw

from app.masking import ClothMasker
from app.tryon_model import fit_person

OUT = "data/avatars"
W, H = 576, 768

BODY = {"slim": "slim", "average": "average build", "curvy": "curvy plus-size"}
SKIN = {"light": "fair skin", "medium": "tan skin", "dark": "dark brown skin"}
HAIR = {"black": "long black hair", "blonde": "long blonde hair"}

PROMPT = ("full body photo of a {body} woman with {skin} and {hair}, wearing a fitted white t-shirt "
          "and black shorts, standing straight, front view, plain light gray background, studio lighting")
NEGATIVE = "lowres, blurry, deformed, extra limbs, cropped, multiple people"

# OpenPose (COCO 18) keypoints of one standing, front-facing person on a 576x768 canvas
KEYPOINTS = [(288, 120), (288, 190), (218, 195), (200, 320), (195, 440), (358, 195), (376, 320), (381, 440),
             (250, 440), (248, 590), (246, 730), (326, 440), (328, 590), (330, 730),
             (276, 108), (300, 108), (264, 116), (312, 116)]
LIMBS = [(1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13),
         (1, 0), (0, 14), (14, 16), (0, 15), (15, 17)]
COLORS = [(255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0), (85, 255, 0), (0, 255, 0),
          (0, 255, 85), (0, 255, 170), (0, 255, 255), (0, 170, 255), (0, 85, 255), (0, 0, 255), (85, 0, 255),
          (170, 0, 255), (255, 0, 255), (255, 0, 170), (255, 0, 85)]


def draw_pose():
    canvas = Image.new("RGB", (W, H))
    draw = ImageDraw.Draw(canvas)
    for (a, b), color in zip(LIMBS, COLORS):
        draw.line([KEYPOINTS[a], KEYPOINTS[b]], fill=tuple(int(c * 0.6) for c in color), width=8)
    for (x, y), color in zip(KEYPOINTS, COLORS):
        draw.ellipse([x - 4, y - 4, x + 4, y + 4], fill=color)
    return canvas


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    controlnet = ControlNetModel.from_pretrained("lllyasviel/sd-controlnet-openpose", torch_dtype=torch.float16)
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        "stable-diffusion-v1-5/stable-diffusion-v1-5", controlnet=controlnet,
        torch_dtype=torch.float16, safety_checker=None).to("cuda")
    masker = ClothMasker("cuda")
    pose = draw_pose()
    pose.save(f"{OUT}/pose.png")

    avatars = []
    for body, skin, hair in itertools.product(BODY, SKIN, HAIR):
        avatar_id = f"{body}_{skin}_{hair}"
        prompt = PROMPT.format(body=BODY[body], skin=SKIN[skin], hair=HAIR[hair])
        generator = torch.Generator("cuda").manual_seed(0)
        image = pipe(prompt, pose, negative_prompt=NEGATIVE, num_inference_steps=30,
                     generator=generator).images[0]
        image = fit_person(image)
        image.save(f"{OUT}/{avatar_id}.png")
        for cloth_type in ["upper", "overall"]:
            masker(image, cloth_type).save(f"{OUT}/{avatar_id}_{cloth_type}_mask.png")
        avatars.append({"id": avatar_id, "body": body, "skin": skin, "hair": hair})
        print(avatar_id)

    json.dump(avatars, open(f"{OUT}/avatars.json", "w"), indent=2)
