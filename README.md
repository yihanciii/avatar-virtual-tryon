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
  demo.py           our model vs full-scale CatVTON on avatars, Best-of-N, mask and stylist figures
  gallery.py        all 12 tops on 9 avatars (3 body shapes x 3 skin tones)
  make_figures.py   loss curve, comparison grid, ablation plot, tables
notebooks/
  kaggle_gpu.ipynb  runs all GPU steps in order
data/avatars_src.zip  the 108 source avatars
data/assets.zip       prepared avatars, masks and tops used by the API (made by the Kaggle notebook)
```

## GPU steps (Kaggle)

`notebooks/kaggle_gpu.ipynb` runs the whole project end to end and produces every result and figure in the report
and slides. Open it on Kaggle with a T4 GPU and internet on, add the VITON-HD dataset uploaded by marquis03
(`high-resolution-viton-zalando-dataset`) as input and run all cells (about 5 to 6 hours). If the dataset is mounted
under a different path, change `--src` in the data cell. Download `outputs.zip` and `assets.zip`; put `assets.zip`
in `data/`.

| Output | Made by | Shows |
|---|---|---|
| `results/metrics.csv` | `evaluate.py` | FID, KID, SSIM, LPIPS of the four models |
| `results/ablation.csv`, `figures/ablation.png` | `ablation.py`, `make_figures.py` | steps, guidance and Best-of-N |
| `figures/loss_curve.png`, `figures/comparison.png` | `make_figures.py` | training loss; four test pairs, all models |
| `figures/avatar_grid.png` | `demo.py` | our model vs full-scale CatVTON on six avatars |
| `figures/best_of_n.png` | `demo.py` | four candidates and their rewards |
| `figures/mask_body_shape.png` | `demo.py` | loose vs tight mask on fuller avatars |
| `figures/one_top_six_avatars.png` | `demo.py` | one top on six avatars |
| `figures/stylist_demo.png`, `.json` | `demo.py` | three stylist requests |
| `gallery/` | `gallery.py` | all 12 tops on 9 avatars |

The figures in the report's development-history section come from earlier runs with the bugs described there
(see the commit history); the final code does not reproduce those bugs.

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
| POST | `/tryon/upload` | upload your own top (flat-lay photo, white background works best) |
| POST | `/stylist` | describe what you want; get a top, a styling tip and the try-on |
| GET | `/results/{id}` | view a result |

```bash
curl -X POST http://127.0.0.1:8000/tryon -H "Content-Type: application/json" \
  -d '{"body": "curvy", "skin": "dark", "hair_length": "long", "hair_color": "black", "garment_id": "top_0"}'

curl -X POST http://127.0.0.1:8000/tryon/upload \
  -F "body=average" -F "skin=light" -F "hair_length=short" -F "hair_color=blonde" -F "garment=@my_top.jpg"

curl -X POST http://127.0.0.1:8000/stylist -H "Content-Type: application/json" \
  -d '{"request": "a top for a summer garden party", "body": "slim", "skin": "light", "hair_length": "long", "hair_color": "blonde"}'
```

All three accept `steps`, `guidance`, `candidates` (Best-of-N) and `seed`.

## Results

200 held-out VITON-HD pairs, 30 DDIM steps, guidance 2.5. "Trained samples" is the model we trained;
"Full-scale CatVTON" is the authors' released checkpoint, which we did not train.

| Model | FID ↓ | KID ↓ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|---|
| SD inpainting, no try-on training | 123.6 | 0.071 | 0.770 | 0.341 |
| Trained samples (ours, 2,000 steps) | 41.4 | 0.004 | 0.786 | 0.176 |
| Full-scale CatVTON (reference) | 43.0 | 0.008 | 0.800 | 0.192 |
| VAE reconstruction (upper bound) | 5.6 | 0.000 | 0.936 | 0.017 |

On the generated avatars, full-scale CatVTON reproduces all six test tops and our model three, so the app serves the
full-scale weights by default.

## References

- Chong et al., CatVTON: Concatenation Is All You Need for Virtual Try-On with Diffusion Models, 2024
- Choi et al., VITON-HD: High-Resolution Virtual Try-On via Misalignment-Aware Normalization, CVPR 2021
- Zhang et al., Adding Conditional Control to Text-to-Image Diffusion Models (ControlNet), ICCV 2023
- Rombach et al., High-Resolution Image Synthesis with Latent Diffusion Models, CVPR 2022
- Radford et al., Learning Transferable Visual Models From Natural Language Supervision (CLIP), ICML 2021
- Sauer et al., Adversarial Diffusion Distillation (SD-Turbo), 2023
- Qwen Team, Qwen2.5 Technical Report, 2024
