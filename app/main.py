import json
import os
import threading
import uuid

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, ImageFilter
from pydantic import BaseModel, Field

from app.reward import GarmentReward, best_of_n
from app.stylist import GarmentGenerator, Stylist
from app.tryon_model import TryOnPipeline, fit_person, load_models

DATA = "data"
RESULTS = "outputs"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# official CatVTON weights by default; "checkpoints/finetuned.pt" = the model we trained
WEIGHTS = os.getenv("TRYON_WEIGHTS", "vitonhd")
USE_STYLIST = os.getenv("STYLIST", "1") == "1"  # the stylist needs about 4 GB more memory

app = FastAPI(title="Avatar Virtual Try-On")
pipe = TryOnPipeline(*load_models(WEIGHTS), device=DEVICE)
reward = GarmentReward(DEVICE)
if USE_STYLIST:
    stylist = Stylist(DEVICE)
    garment_generator = GarmentGenerator(DEVICE)

avatars = {a["id"]: a for a in json.load(open(f"{DATA}/avatars/avatars.json"))}
garments = {g["id"]: g for g in json.load(open(f"{DATA}/garments/garments.json"))}
os.makedirs(RESULTS, exist_ok=True)
lock = threading.Lock()  # one generation at a time: the scheduler and GPU are shared

# CPU mode: fewer sampling steps and a single candidate
DEFAULT_STEPS = 30 if DEVICE == "cuda" else 10
DEFAULT_CANDIDATES = 4 if DEVICE == "cuda" else 1


class AvatarChoice(BaseModel):
    body: str = "average"
    skin: str = "medium"
    hair_length: str = "long"
    hair_color: str = "black"
    steps: int = Field(DEFAULT_STEPS, ge=1, le=50)
    guidance: float = Field(2.5, ge=1.0, le=10.0)
    candidates: int = Field(DEFAULT_CANDIDATES, ge=1, le=4)
    seed: int = 42


class TryOnRequest(AvatarChoice):
    garment_id: str = "top_0"


class StylistRequest(AvatarChoice):
    request: str = "a top for a summer garden party"


def run_tryon(choice, garment):
    avatar_id = f"{choice.body}_{choice.skin}_{choice.hair_length}_{choice.hair_color}"
    if avatar_id not in avatars:
        raise HTTPException(404, "unknown avatar")
    person = Image.open(f"{DATA}/avatars/{avatar_id}.png")
    mask = Image.open(f"{DATA}/avatars/{avatar_id}_mask.png")

    with lock:
        result, scores = best_of_n(pipe, reward, person, garment, mask, n=choice.candidates, seed=choice.seed,
                                   steps=choice.steps, guidance=choice.guidance)
    # keep the original avatar outside the mask
    result = Image.composite(result, fit_person(person), mask.convert("L").filter(ImageFilter.GaussianBlur(5)))

    result_id = uuid.uuid4().hex[:8]
    result.save(f"{RESULTS}/{result_id}.png")
    return {"result_id": result_id, "avatar": avatar_id, "url": f"/results/{result_id}", "reward_scores": scores}


@app.get("/")
def read_root():
    return {"message": "Avatar virtual try-on API", "device": DEVICE, "weights": WEIGHTS, "stylist": USE_STYLIST}


@app.get("/avatars")
def list_avatar_options():
    return {key: sorted({a[key] for a in avatars.values()}) for key in ["body", "skin", "hair_length", "hair_color"]}


@app.get("/garments")
def list_garments():
    return list(garments.values())


@app.get("/garments/{garment_id}/image")
def garment_image(garment_id: str):
    if garment_id not in garments:
        raise HTTPException(404, "unknown garment")
    return FileResponse(f"{DATA}/garments/{garment_id}.png")


@app.post("/tryon")
def try_on(request: TryOnRequest):
    if request.garment_id not in garments:
        raise HTTPException(404, "unknown garment")
    garment = Image.open(f"{DATA}/garments/{request.garment_id}.png")
    return run_tryon(request, garment) | {"garment": request.garment_id}


@app.post("/tryon/upload")
def try_on_upload(garment: UploadFile = File(...), body: str = Form("average"), skin: str = Form("medium"),
                  hair_length: str = Form("long"), hair_color: str = Form("black"),
                  steps: int = Form(DEFAULT_STEPS, ge=1, le=50), guidance: float = Form(2.5, ge=1.0, le=10.0),
                  candidates: int = Form(DEFAULT_CANDIDATES, ge=1, le=4), seed: int = Form(42)):
    # best with a flat-lay photo of a top on a white background, like the catalog images
    choice = AvatarChoice(body=body, skin=skin, hair_length=hair_length, hair_color=hair_color,
                          steps=steps, guidance=guidance, candidates=candidates, seed=seed)
    image = Image.open(garment.file).convert("RGB")
    result = run_tryon(choice, image)
    image.save(f"{RESULTS}/{result['result_id']}_garment.png")
    return result | {"garment": garment.filename, "garment_url": f"/results/{result['result_id']}_garment"}


@app.post("/stylist")
def style_me(request: StylistRequest):
    if not USE_STYLIST:
        raise HTTPException(503, "stylist is turned off (STYLIST=0)")
    with lock:
        suggestion = stylist.suggest(request.request)
        garment = garment_generator(suggestion["garment"], seed=request.seed)
    result = run_tryon(request, garment)
    garment.save(f"{RESULTS}/{result['result_id']}_garment.png")
    return result | suggestion | {"garment_url": f"/results/{result['result_id']}_garment"}


@app.get("/results/{result_id}")
def get_result(result_id: str):
    path = f"{RESULTS}/{os.path.basename(result_id)}.png"
    if not os.path.exists(path):
        raise HTTPException(404, "result not found")
    return FileResponse(path)
