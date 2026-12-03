import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModelForSemanticSegmentation, SegformerImageProcessor

SEG_MODEL = "mattmdjaga/segformer_b2_clothes"

# label ids of segformer_b2_clothes
HEAD = [1, 2, 3, 11]  # hat, hair, sunglasses, face
UPPER = [4, 7, 14, 15, 17]  # upper clothes, dress, arms, scarf
OVERALL = [4, 5, 6, 7, 8, 12, 13, 17]  # upper clothes, skirt, pants, dress, belt, legs, scarf; arms stay


class ClothMasker:
    """Builds the inpainting mask: the area the new garment is allowed to cover."""

    def __init__(self, device="cpu"):
        self.device = device
        self.processor = SegformerImageProcessor.from_pretrained(SEG_MODEL)
        self.model = AutoModelForSemanticSegmentation.from_pretrained(SEG_MODEL).to(device).eval()

    @torch.no_grad()
    def parse(self, image):
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        logits = self.model(**inputs).logits
        logits = F.interpolate(logits, size=image.size[::-1], mode="bilinear")
        return logits.argmax(dim=1)[0].cpu().numpy()

    def __call__(self, image, cloth_type="upper"):
        labels = self.parse(image.convert("RGB"))
        mask = torch.from_numpy(np.isin(labels, UPPER if cloth_type == "upper" else OVERALL)).float()
        mask = F.max_pool2d(mask[None, None], 25, stride=1, padding=12)[0, 0].numpy()  # dilate

        # fill each row between its first and last pixel so the old garment shape is not kept
        for row in mask:
            idx = np.where(row > 0)[0]
            if len(idx):
                row[idx[0]:idx[-1] + 1] = 1
        mask[np.isin(labels, HEAD)] = 0
        return Image.fromarray((mask * 255).astype(np.uint8))
