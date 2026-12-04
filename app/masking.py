import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModelForSemanticSegmentation, SegformerImageProcessor

SEG_MODEL = "mattmdjaga/segformer_b2_clothes"

# label ids of segformer_b2_clothes
HEAD = [1, 2, 3, 11]  # hat, hair, sunglasses, face
UPPER = [4, 7, 14, 15, 17]  # upper clothes, dress, arms, scarf


class ClothMasker:
    """Builds the inpainting mask for a top: the area the new garment is allowed to cover."""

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

    def __call__(self, image):
        labels = self.parse(image.convert("RGB"))
        mask = torch.from_numpy(np.isin(labels, UPPER)).float()
        mask = F.max_pool2d(mask[None, None], 25, stride=1, padding=12)[0, 0].numpy()  # dilate

        # fill each row between its first and last pixel so the old garment shape is not kept,
        # but only down to the hem: below it the arms hang beside the trousers, which must stay
        hem = np.where(np.isin(labels, [4, 7]).any(axis=1))[0].max() + 12
        for row in mask[:hem]:
            idx = np.where(row > 0)[0]
            if len(idx):
                row[idx[0]:idx[-1] + 1] = 1
        mask[np.isin(labels, HEAD)] = 0
        return Image.fromarray((mask * 255).astype(np.uint8))
