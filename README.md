# Avatar Virtual Try-On

Applied Generative AI final project. Xiaoxuan Fan (xf2305), Xueying Zhang (xz3505), Yihan Wang (yw4669)

Users pick an avatar (body shape, skin tone, hair length and color) and a top, or describe what they want in words,
and the API returns an image of that avatar wearing it. No personal photo is needed.

Scope: tops only. Our model is trained on VITON-HD, which has upper-body garments only, so the app
shows what the model was trained for.

| Part | What it does | Course module |
|---|---|---|
| Try-on model | CatVTON-style latent diffusion: person and garment latents stacked into one image, denoised by an SD inpainting UNet with cross attention removed | 8 (diffusion), 9 (attention) |
| Our training | Own training loop; only the self-attention layers (about 50M of 860M UNet parameters) are trained, on 2,000 VITON-HD pairs | 8 |
| VAE upper bound | Encode and decode the real photo only, to see how much error the VAE alone adds | 5 (VAE) |
| Sampling ablation | DDIM steps and guidance scale against quality and speed | 8 |
| Best-of-N with a reward model | Several candidates per request; CLIP similarity between garment and try-on area picks the best | 11 (reward modeling) |
| AI stylist | A small LLM (Qwen2.5-0.5B-Instruct) turns a text request into a top; SD-Turbo draws it; the avatar tries it on | 9 (LLMs) |
| Avatars | 108 half-body, front-facing avatars (3 body shapes × 3 skin tones × 3 hair lengths × 4 hair colors), framed like the VITON-HD photos; masks precomputed with SegFormer | |

## Repository

```
app/
  main.py           FastAPI app
  tryon_model.py    try-on pipeline (shared by API, training and evaluation)
  masking.py        garment mask from clothes segmentation
  reward.py         CLIP reward and Best-of-N sampling
  stylist.py        LLM stylist and SD-Turbo garment generator
scripts/
  prepare_data.py   VITON-HD subset + masks
  train.py          fine-tuning loop
  evaluate.py       FID, KID, SSIM, LPIPS on 200 held-out pairs (also the VAE upper bound)
  ablation.py       steps, guidance and Best-of-N on 50 pairs
  make_avatars.py   crop and resize the avatars in data/avatars_src and precompute their masks
  make_garments.py  catalog of 12 real VITON-HD tops
  demo.py           ours vs official on avatars, Best-of-N, mask and stylist figures
  gallery.py        all 12 tops on 9 avatars (3 body shapes x 3 skin tones)
  make_figures.py   loss curve, comparison grid, ablation plot, tables
notebooks/
  kaggle_gpu.ipynb  runs all GPU steps in order
data/avatars_src.zip  the 108 source avatars
data/assets.zip       prepared avatars, masks and tops used by the API (made by the Kaggle notebook)
```

## GPU steps (Kaggle)

Open `notebooks/kaggle_gpu.ipynb` on Kaggle with a T4 GPU and internet on, add the VITON-HD dataset
("High Resolution VITON-Zalando Dataset") as input and run all cells (about 4 to 5 hours). If the dataset is
mounted under a different path, change `--src` in the data cell. Download `outputs.zip` and `assets.zip`; put `assets.zip` in `data/`.

## Run the API

```bash
python -m zipfile -e data/assets.zip .
uv sync
uv run fastapi dev app/main.py
```

Docs: http://127.0.0.1:8000/docs. The first start downloads the model weights from Hugging Face (about 7 GB).
Without a GPU the API runs in CPU mode: 10 sampling steps and one candidate (about 1 to 2 minutes per image).
The stylist needs about 4 GB of extra memory; start with `STYLIST=0` to turn it off.

The API uses the official CatVTON weights (Chong et al., 2024; downloaded on first start), which generalize better
to our generated avatars. To use the model we trained instead (`checkpoints/finetuned.pt`, about 200 MB, from the
Releases page or the Kaggle output):

```bash
TRYON_WEIGHTS=checkpoints/finetuned.pt uv run fastapi dev app/main.py
```

## Docker

```bash
docker build -t avatar-tryon .
docker run -p 8000:80 -v ~/.cache/huggingface:/root/.cache/huggingface avatar-tryon
```

The volume keeps the downloaded weights between runs. Give Docker 12 GB of memory, or 8 GB with `-e STYLIST=0`.

## Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/avatars` | available body shapes, skin tones, hair lengths and hair colors |
| GET | `/garments` | catalog of tops |
| GET | `/garments/{id}/image` | garment image |
| POST | `/tryon` | try a catalog top on an avatar |
| POST | `/stylist` | describe what you want; get a top, a styling tip and the try-on |
| GET | `/results/{id}` | view a result |

```bash
curl -X POST http://127.0.0.1:8000/tryon -H "Content-Type: application/json" \
  -d '{"body": "curvy", "skin": "dark", "hair_length": "long", "hair_color": "black", "garment_id": "top_0"}'

curl -X POST http://127.0.0.1:8000/stylist -H "Content-Type: application/json" \
  -d '{"request": "a top for a summer garden party", "body": "slim", "skin": "light", "hair_length": "long", "hair_color": "blonde"}'
```

Both accept `steps`, `guidance`, `candidates` (Best-of-N) and `seed`.

## Results

| Model | FID ↓ | KID ↓ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|---|
| SD inpainting, no try-on training | | | | |
| Ours (2,000 steps) | | | | |
| Official CatVTON VITON-HD (reference) | | | | |
| VAE reconstruction (upper bound) | | | | |

## References

- Chong et al., CatVTON: Concatenation Is All You Need for Virtual Try-On with Diffusion Models, 2024
- Choi et al., VITON-HD: High-Resolution Virtual Try-On via Misalignment-Aware Normalization, CVPR 2021
- Zhang et al., Adding Conditional Control to Text-to-Image Diffusion Models (ControlNet), ICCV 2023
- Rombach et al., High-Resolution Image Synthesis with Latent Diffusion Models, CVPR 2022
- Radford et al., Learning Transferable Visual Models From Natural Language Supervision (CLIP), ICML 2021
- Sauer et al., Adversarial Diffusion Distillation (SD-Turbo), 2023
- Qwen Team, Qwen2.5 Technical Report, 2024
