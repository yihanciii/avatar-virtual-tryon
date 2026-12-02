"""Fine-tunes only the self-attention layers of the inpainting UNet, following the CatVTON paper."""
import argparse
import os

import torch
import torch.nn.functional as F
from diffusers import DDPMScheduler
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from app.tryon_model import BASE_MODEL, build_condition, encode, load_models, mask_to_tensor, to_tensor

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="data/vitonhd")
parser.add_argument("--init", default="none", help="'none' = plain SD inpainting weights")
parser.add_argument("--steps", type=int, default=2000)
parser.add_argument("--batch_size", type=int, default=4)
parser.add_argument("--accum", type=int, default=2)
parser.add_argument("--lr", type=float, default=1e-5)
parser.add_argument("--drop_prob", type=float, default=0.1, help="garment dropout for classifier-free guidance")
parser.add_argument("--out", default="checkpoints")
args = parser.parse_args()


class PairDataset(Dataset):
    def __init__(self, root, split="train"):
        self.root = f"{root}/{split}"
        self.names = open(f"{root}/{split}.txt").read().split()

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        name = self.names[i]
        person = to_tensor(Image.open(f"{self.root}/image/{name}"))[0]
        garment = to_tensor(Image.open(f"{self.root}/cloth/{name}"))[0]
        mask = mask_to_tensor(Image.open(f"{self.root}/mask/{name.replace('.jpg', '.png')}"))[0]
        return person, garment, mask


def train(unet, vae, loader, steps, device):
    scheduler = DDPMScheduler.from_pretrained(BASE_MODEL, subfolder="scheduler")
    unet.requires_grad_(False)
    params = [p for name, p in unet.named_parameters() if "attn1" in name]
    for p in params:
        p.requires_grad_(True)
    print(f"trainable params: {sum(p.numel() for p in params) / 1e6:.1f}M")

    optimizer = torch.optim.AdamW(params, lr=args.lr)
    scaler = torch.amp.GradScaler()
    losses = []
    step, it, step_loss = 0, 0, 0.0
    while step < steps:
        for person, garment, mask in loader:
            person, garment, mask = [x.to(device, vae.dtype) for x in (person, garment, mask)]
            with torch.no_grad():
                cond, mask_cat, _, garment_latent = build_condition(vae, person, garment, mask, sample=True)
                target = torch.cat([encode(vae, person, sample=True), garment_latent], dim=-2)
                # randomly drop the garment so the model also learns the unconditional case
                drop = (torch.rand(len(person), device=device) < args.drop_prob).view(-1, 1, 1, 1)
                h = garment_latent.shape[2]
                cond[:, :, h:] = cond[:, :, h:] * ~drop

            noise = torch.randn_like(target)
            t = torch.randint(0, scheduler.config.num_train_timesteps, (len(person),), device=device)
            noisy = scheduler.add_noise(target, noise, t)
            with torch.autocast(device, dtype=torch.float16):
                pred = unet(torch.cat([noisy, mask_cat, cond], dim=1), t, encoder_hidden_states=None).sample
            loss = F.mse_loss(pred.float(), noise.float()) / args.accum
            scaler.scale(loss).backward()
            step_loss += loss.item()  # average over the micro-batches of one step

            it += 1
            if it % args.accum == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                step += 1
                losses.append(step_loss)
                step_loss = 0.0
                if step % 50 == 0:
                    print(f"step {step}  loss {sum(losses[-50:]) / 50:.4f}")
                if step % 500 == 0 or step == steps:
                    save(unet, losses, step)
                if step == steps:
                    break


def save(unet, losses, step):
    os.makedirs(args.out, exist_ok=True)
    weights = {k: v for k, v in unet.state_dict().items() if "attn1" in k}
    torch.save(weights, f"{args.out}/finetuned.pt")
    with open(f"{args.out}/loss.csv", "w") as f:
        f.write("step,loss\n" + "\n".join(f"{i + 1},{l}" for i, l in enumerate(losses)))
    print("saved at step", step)


if __name__ == "__main__":
    device = "cuda"
    unet, vae = load_models(args.init)
    unet.enable_gradient_checkpointing()
    unet.to(device).train()
    vae.to(device, torch.float16).eval()
    loader = DataLoader(PairDataset(args.data), batch_size=args.batch_size, shuffle=True, num_workers=2, drop_last=True)
    train(unet, vae, loader, args.steps, device)
