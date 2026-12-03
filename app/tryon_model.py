import glob

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
from diffusers.models.attention_processor import AttnProcessor2_0
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

BASE_MODEL = "booksforcharlie/stable-diffusion-inpainting"
VAE_MODEL = "stabilityai/sd-vae-ft-mse"
CATVTON_REPO = "zhengchong/CatVTON"
CATVTON_VERSIONS = {"mix": "mix-48k-1024", "vitonhd": "vitonhd-16k-512", "dresscode": "dresscode-16k-512"}
HEIGHT, WIDTH = 512, 384


# Both processors are nn.Modules, as in the official CatVTON code. This matters: the official checkpoints
# store the self-attention layers as one numbered module list, and the processors take up places in it.
class SkipAttnProcessor(torch.nn.Module):
    """CatVTON has no text prompt, so cross attention is skipped."""

    def forward(self, attn, hidden_states, *args, **kwargs):
        return hidden_states


class SelfAttnProcessor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.inner = AttnProcessor2_0()

    def forward(self, attn, hidden_states, *args, **kwargs):
        return self.inner(attn, hidden_states, *args, **kwargs)


def remove_cross_attention(unet):
    procs = {}
    for name in unet.attn_processors:
        procs[name] = SelfAttnProcessor() if name.endswith("attn1.processor") else SkipAttnProcessor()
    unet.set_attn_processor(procs)


def self_attention_modules(unet):
    # same module list as the official CatVTON checkpoints
    return torch.nn.ModuleList([m for name, m in unet.named_modules() if "attn1" in name])


def load_attention_weights(unet, weights):
    """weights: 'none', a CatVTON version name, or a path to our fine-tuned .pt file"""
    if weights == "none":
        return
    if weights in CATVTON_VERSIONS:
        sub = CATVTON_VERSIONS[weights]
        folder = snapshot_download(CATVTON_REPO, allow_patterns=f"{sub}/attention/*")
        state = load_file(glob.glob(f"{folder}/{sub}/attention/*.safetensors")[0])
        result = self_attention_modules(unet).load_state_dict(state, strict=False)
        assert not result.unexpected_keys, f"checkpoint does not match the UNet: {result.unexpected_keys[:3]}"
    else:
        result = unet.load_state_dict(torch.load(weights, map_location="cpu"), strict=False)
        assert not result.unexpected_keys, f"weights do not match the UNet: {result.unexpected_keys[:3]}"
        assert not [k for k in result.missing_keys if "attn1" in k], "self-attention weights missing"


def load_models(weights="mix"):
    unet = UNet2DConditionModel.from_pretrained(BASE_MODEL, subfolder="unet")
    vae = AutoencoderKL.from_pretrained(VAE_MODEL)
    remove_cross_attention(unet)
    load_attention_weights(unet, weights)
    return unet, vae


# image helpers
def fit_person(image):
    return ImageOps.fit(image.convert("RGB"), (WIDTH, HEIGHT))


def fit_garment(image):
    return ImageOps.pad(image.convert("RGB"), (WIDTH, HEIGHT), color="white")


def to_tensor(image):
    x = torch.from_numpy(np.array(image)).float() / 127.5 - 1
    return x.permute(2, 0, 1).unsqueeze(0)


def mask_to_tensor(mask):
    x = torch.from_numpy(np.array(mask.convert("L"))).float() / 255
    return (x > 0.5).float()[None, None]


def to_pil(x):
    x = (x[0].float().clamp(-1, 1) + 1) * 127.5
    return Image.fromarray(x.permute(1, 2, 0).cpu().numpy().astype(np.uint8))


def encode(vae, x, sample=False):
    """sample=True in training; the mean (mode) at inference so a seed gives the same image."""
    dist = vae.encode(x).latent_dist
    return (dist.sample() if sample else dist.mode()) * vae.config.scaling_factor


def build_condition(vae, person, garment, mask, sample=False):
    """Person and garment latents are stacked along the height axis (CatVTON concatenation)."""
    masked_latent = encode(vae, person * (mask < 0.5), sample)
    garment_latent = encode(vae, garment, sample)
    mask_latent = F.interpolate(mask, size=masked_latent.shape[-2:], mode="nearest")
    cond = torch.cat([masked_latent, garment_latent], dim=-2)
    mask_cat = torch.cat([mask_latent, torch.zeros_like(mask_latent)], dim=-2)
    return cond, mask_cat, masked_latent, garment_latent


class TryOnPipeline:
    def __init__(self, unet, vae, device="cuda"):
        self.device = device
        self.dtype = torch.float16 if device == "cuda" else torch.float32
        self.unet = unet.to(device, self.dtype).eval()
        self.vae = vae.to(device, self.dtype).eval()
        self.scheduler = DDIMScheduler.from_pretrained(BASE_MODEL, subfolder="scheduler")

    @torch.no_grad()
    def __call__(self, person, garment, mask, steps=30, guidance=2.5, seed=42):
        person = to_tensor(fit_person(person)).to(self.device, self.dtype)
        garment = to_tensor(fit_garment(garment)).to(self.device, self.dtype)
        mask = mask_to_tensor(ImageOps.fit(mask, (WIDTH, HEIGHT))).to(self.device, self.dtype)

        cond, mask_cat, masked_latent, garment_latent = build_condition(self.vae, person, garment, mask)
        use_cfg = guidance > 1
        if use_cfg:
            # unconditional branch: garment latent replaced by zeros
            uncond = torch.cat([masked_latent, torch.zeros_like(garment_latent)], dim=-2)
            cond = torch.cat([uncond, cond])
            mask_cat = torch.cat([mask_cat, mask_cat])

        generator = torch.Generator(self.device).manual_seed(seed)
        h, w = masked_latent.shape[-2:]
        latents = torch.randn((1, 4, h * 2, w), generator=generator, device=self.device, dtype=self.dtype)
        self.scheduler.set_timesteps(steps, device=self.device)
        latents = latents * self.scheduler.init_noise_sigma

        for t in self.scheduler.timesteps:
            x = torch.cat([latents, latents]) if use_cfg else latents
            x = self.scheduler.scale_model_input(x, t)
            x = torch.cat([x, mask_cat, cond], dim=1)
            noise = self.unet(x, t, encoder_hidden_states=None, return_dict=False)[0]
            if use_cfg:
                noise_uncond, noise_cond = noise.chunk(2)
                noise = noise_uncond + guidance * (noise_cond - noise_uncond)
            latents = self.scheduler.step(noise, t, latents, eta=1.0, generator=generator).prev_sample

        latents = latents.split(latents.shape[-2] // 2, dim=-2)[0]  # keep the person half
        image = self.vae.decode(latents / self.vae.config.scaling_factor).sample
        return to_pil(image)
