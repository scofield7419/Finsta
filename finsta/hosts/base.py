"""Host-VLM interface for plugging Finsta into an existing video-language model (paper Sec. V-B).

A host exposes up to three encoders -- text (T), video (V) and cross-modal / multimodal (C) --
the "dual-stream-sum" architecture.  For each available encoder Finsta needs

* the *first-layer* representations ``R^{l1}`` (token / patch level), imported into Finsta as
  the initial SG node features: ``H^{l0} <- X + R^{l1}``;
* the *instance-level* output ``R`` ([CLS]-like; per frame for video and multimodal), into which
  the Finsta features are distilled by ``L_TRS`` (Eq. 41);
* the host's own pre-training objectives (``L_VLA``, ``L_MLM`` or a captioning LM loss), kept
  during post-training (Eq. 42).

Missing encoders are simply reported as ``None`` and the corresponding terms are dropped, exactly
as described in the paper's Remark (e.g. CLIP4Clip / VideoCLIP have no cross-modal encoder).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn


@dataclass
class HostOutputs:
    # text encoder
    text_l1: Optional[torch.Tensor] = None            # [B, Lt, Dt1]  first-layer token states
    text_offsets: Optional[torch.Tensor] = None       # [B, Lt, 2]    char offsets (-1 = special token)
    text_cls: Optional[torch.Tensor] = None           # [B, Dt]       R^T
    # video encoder
    video_l1: Optional[torch.Tensor] = None           # [B, Th, P, Dv1] first-layer patch tokens
    video_grid: Optional[Tuple[int, int]] = None      # (gh, gw) with gh * gw == P
    video_frame_cls: Optional[torch.Tensor] = None    # [B, Th, Dv]   R^D_t
    # cross-modal encoder
    mm_text_l1: Optional[torch.Tensor] = None         # [B, Lm, Dc1]
    mm_text_offsets: Optional[torch.Tensor] = None    # [B, Lm, 2]
    mm_video_l1: Optional[torch.Tensor] = None        # [B, Th, Pm, Dc1]
    mm_video_grid: Optional[Tuple[int, int]] = None
    mm_cls_l1: Optional[torch.Tensor] = None          # [B, Dc1]  used when token states are unavailable
    mm_frame_cls: Optional[torch.Tensor] = None       # [B, Th, Dc]   R^C_t
    mm_cls: Optional[torch.Tensor] = None             # [B, Dc]       R^C (global)
    # retrieval embeddings and standard objectives
    text_embed: Optional[torch.Tensor] = None
    video_embed: Optional[torch.Tensor] = None
    losses: Dict[str, torch.Tensor] = field(default_factory=dict)


class HostVLM(nn.Module):
    """Base class. Subclasses implement ``preprocess`` and ``forward``."""

    name: str = "host"
    has_text: bool = True
    has_video: bool = True
    has_cross: bool = False
    num_frames: int = 8
    crop_mode: str = "center"          # how raw frames are mapped to the encoder input (center | resize)
    image_size: int = 224

    def feature_dims(self) -> Dict[str, Optional[int]]:
        """Dimensions of ``text_l1, text_cls, video_l1, video_cls, mm_l1, mm_cls`` (None if absent)."""
        raise NotImplementedError

    preprocessor = None   # picklable callable(frames, texts) -> dict of tensors

    def preprocess(self, frames: Sequence[np.ndarray], texts: Sequence[str]) -> Dict[str, torch.Tensor]:
        """``frames``: list of ``[Th, H, W, 3]`` uint8 arrays; delegates to ``self.preprocessor``."""
        return self.preprocessor(frames, texts)

    def forward(self, inputs: Dict[str, torch.Tensor], need_l1: bool = True,
                compute_losses: bool = True) -> HostOutputs:
        raise NotImplementedError

    # ---- evaluation helpers
    @torch.no_grad()
    def encode_text(self, texts: Sequence[str]) -> torch.Tensor:
        raise NotImplementedError

    @torch.no_grad()
    def encode_video(self, frames: Sequence[np.ndarray]) -> torch.Tensor:
        raise NotImplementedError

    def similarity(self, text_embed: torch.Tensor, video_embed: torch.Tensor) -> torch.Tensor:
        t = torch.nn.functional.normalize(text_embed, dim=-1)
        v = torch.nn.functional.normalize(video_embed, dim=-1)
        return t @ v.T

    def save_pretrained(self, path: str) -> None:
        raise NotImplementedError

    def set_trainable(self, mode: str = "full", patterns: Sequence[str] = ()) -> None:
        """``full`` | ``frozen`` | ``patterns`` (only parameters whose name contains a pattern)."""
        for n, p in self.named_parameters():
            if mode == "full":
                p.requires_grad_(True)
            elif mode == "frozen":
                p.requires_grad_(False)
            else:
                p.requires_grad_(any(s in n for s in patterns))


def pixel_tensor(processed) -> torch.Tensor:
    """Pick the pixel tensor of an HF image/video processor output, whatever its key name."""
    for k in ("pixel_values", "pixel_values_images", "pixel_values_videos"):
        if k in processed:
            return processed[k]
    raise KeyError(f"no pixel values in {list(processed.keys())}")


def sample_frame_indices(n: int, k: int) -> np.ndarray:
    if n <= 0:
        return np.zeros(0, dtype=int)
    return np.linspace(0, n - 1, k).round().astype(int)


def contrastive_loss(t: torch.Tensor, v: torch.Tensor, logit_scale: torch.Tensor) -> torch.Tensor:
    t = torch.nn.functional.normalize(t, dim=-1)
    v = torch.nn.functional.normalize(v, dim=-1)
    logits = logit_scale * t @ v.T
    target = torch.arange(len(t), device=t.device)
    return 0.5 * (torch.nn.functional.cross_entropy(logits, target) +
                  torch.nn.functional.cross_entropy(logits.T, target))


class VideoTextPreprocessor:
    """Picklable frames + text preprocessing (runs in data-loader workers, independent of the model).

    ``pixel_mode='images'`` processes the sampled frames as an image batch (CLIP / LLaVA style),
    ``'video'`` calls a video processor (X-CLIP).  Text is tokenised with character offsets so that
    the first-layer token states can be pooled onto TSG node spans.
    """

    def __init__(self, tokenizer, image_processor, num_frames: int, max_text_len: int = 32,
                 pixel_mode: str = "images", padding: str = "max_length"):
        self.tokenizer, self.image_processor = tokenizer, image_processor
        self.num_frames, self.max_text_len = num_frames, max_text_len
        self.pixel_mode, self.padding = pixel_mode, padding

    def pixels(self, frames: np.ndarray) -> torch.Tensor:
        idx = sample_frame_indices(len(frames), self.num_frames)
        clip = list(frames[idx])
        if self.pixel_mode == "video":
            try:
                return pixel_tensor(self.image_processor(videos=[clip], return_tensors="pt"))[0]
            except (TypeError, ValueError):
                return pixel_tensor(self.image_processor(clip, return_tensors="pt"))[0]
        return pixel_tensor(self.image_processor(images=clip, return_tensors="pt"))

    def __call__(self, frames: Optional[Sequence[np.ndarray]], texts: Optional[Sequence[str]]) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        if frames is not None:
            out["pixel_values"] = torch.stack([self.pixels(fr) for fr in frames])
            out["frame_hw"] = torch.tensor([fr.shape[1:3] for fr in frames])
        if texts is not None:
            tok = self.tokenizer(list(texts), padding=self.padding, truncation=True, max_length=self.max_text_len,
                                 return_offsets_mapping=True, return_tensors="pt")
            out["input_ids"], out["attention_mask"] = tok.input_ids, tok.attention_mask
            out["text_offsets"] = pad_offsets(tok.offset_mapping.tolist(), tok.input_ids.shape[1])
        return out


def pad_offsets(offsets: List[List[Tuple[int, int]]], length: int) -> torch.Tensor:
    out = torch.full((len(offsets), length, 2), -1, dtype=torch.long)
    for b, offs in enumerate(offsets):
        for i, (s, e) in enumerate(offs[:length]):
            if e > s:
                out[b, i, 0], out[b, i, 1] = s, e
    return out
