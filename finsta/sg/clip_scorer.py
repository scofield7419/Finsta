"""Thin CLIP wrapper used during scene-graph construction (DSG attributes / relations, HSG Eq. 7)."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ..utils.misc import auto_device


class ClipScorer:
    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", device: Optional[str] = None,
                 dtype: torch.dtype = torch.float32):
        from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizer

        self.device = torch.device(device) if device else auto_device()
        self.model = CLIPModel.from_pretrained(model_name, dtype=dtype).to(self.device).eval()
        self.tokenizer = CLIPTokenizer.from_pretrained(model_name)
        self.image_processor = CLIPImageProcessor.from_pretrained(model_name)
        self._text_cache: Dict[str, torch.Tensor] = {}
        self.dim = self.model.config.projection_dim

    @property
    def logit_scale(self) -> float:
        return float(self.model.logit_scale.detach().exp().clamp(max=100))

    @torch.no_grad()
    def text_embed(self, texts: Sequence[str], batch_size: int = 256) -> torch.Tensor:
        missing = [t for t in dict.fromkeys(texts) if t not in self._text_cache]
        for i in range(0, len(missing), batch_size):
            chunk = missing[i:i + batch_size]
            tok = self.tokenizer(chunk, padding=True, truncation=True, max_length=77, return_tensors="pt").to(self.device)
            out = self.model.text_model(input_ids=tok.input_ids, attention_mask=tok.attention_mask)
            emb = F.normalize(self.model.text_projection(out.pooler_output).float(), dim=-1).cpu()
            for t, e in zip(chunk, emb):
                self._text_cache[t] = e
        if not texts:
            return torch.zeros(0, self.dim)
        return torch.stack([self._text_cache[t] for t in texts])

    @torch.no_grad()
    def image_embed(self, images: List, batch_size: int = 64) -> torch.Tensor:
        outs = []
        for i in range(0, len(images), batch_size):
            px = self.image_processor(images=images[i:i + batch_size], return_tensors="pt").pixel_values
            out = self.model.vision_model(pixel_values=px.to(self.device, self.model.dtype))
            outs.append(F.normalize(self.model.visual_projection(out.pooler_output).float(), dim=-1).cpu())
        return torch.cat(outs) if outs else torch.zeros(0, self.dim)

    def crop_embed(self, frame: np.ndarray, boxes: Sequence[Sequence[float]], pad: float = 0.05) -> torch.Tensor:
        return self.image_embed([crop(frame, b, pad) for b in boxes]) if len(boxes) else torch.zeros(0, self.dim)


def crop(frame: np.ndarray, box: Sequence[float], pad: float = 0.05, min_size: int = 8) -> Image.Image:
    """Crop a normalised ``[x1, y1, x2, y2]`` box (with relative padding)."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    x1, x2 = max(0.0, x1 - pad * bw), min(1.0, x2 + pad * bw)
    y1, y2 = max(0.0, y1 - pad * bh), min(1.0, y2 + pad * bh)
    l, t = int(x1 * w), int(y1 * h)
    r, b = max(l + min_size, int(round(x2 * w))), max(t + min_size, int(round(y2 * h)))
    return Image.fromarray(frame[t:min(b, h), l:min(r, w)])
