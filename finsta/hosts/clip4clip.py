"""CLIP4Clip host (Luo et al. 2022): CLIP text encoder + per-frame CLIP image encoder with mean
pooling ("meanP").  It has no cross-modal encoder, so the HSG transfer term is dropped (paper
Table X: T ✓, V ✓, C ✗).

Any CLIP checkpoint in HF format works, e.g. ``openai/clip-vit-base-patch32`` (CLIP4Clip
initialisation) or ``Searchium-ai/clip4clip-webvid150k`` (CLIP4Clip trained on WebVid-150k).
Checkpoints of the official CLIP4Clip repository can be converted with
``tools/convert_clip4clip_checkpoint.py``.
"""
from __future__ import annotations

import torch

from .base import HostOutputs, HostVLM, VideoTextPreprocessor, contrastive_loss


class CLIP4ClipHost(HostVLM):
    name = "clip4clip"
    has_text, has_video, has_cross = True, True, False

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", num_frames: int = 12,
                 max_text_len: int = 32, dtype: torch.dtype = torch.float32):
        super().__init__()
        from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizerFast

        self.model_name = model_name
        self.clip = CLIPModel.from_pretrained(model_name, dtype=dtype)
        self.tokenizer = CLIPTokenizerFast.from_pretrained(model_name)
        self.image_processor = CLIPImageProcessor.from_pretrained(model_name)
        self.num_frames, self.max_text_len = num_frames, max_text_len
        self.image_size = self.clip.config.vision_config.image_size
        self.patch = self.clip.config.vision_config.patch_size
        self.preprocessor = VideoTextPreprocessor(self.tokenizer, self.image_processor, num_frames, max_text_len)

    @classmethod
    def from_config(cls, clip_config, num_frames: int = 4, tokenizer_name: str = "openai/clip-vit-base-patch32"):
        """Randomly initialised host (unit tests / offline smoke tests)."""
        from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizerFast

        self = cls.__new__(cls)
        HostVLM.__init__(self)
        self.model_name = "random"
        self.clip = CLIPModel(clip_config)
        self.tokenizer = CLIPTokenizerFast.from_pretrained(tokenizer_name)
        size = clip_config.vision_config.image_size
        self.image_processor = CLIPImageProcessor(size={"shortest_edge": size}, crop_size={"height": size, "width": size})
        self.num_frames, self.max_text_len = num_frames, 32
        self.image_size, self.patch = size, clip_config.vision_config.patch_size
        self.preprocessor = VideoTextPreprocessor(self.tokenizer, self.image_processor, num_frames, 32)
        return self

    def feature_dims(self):
        tc, vc = self.clip.config.text_config, self.clip.config.vision_config
        p = self.clip.config.projection_dim
        return dict(text_l1=tc.hidden_size, text_cls=p, video_l1=vc.hidden_size, video_cls=p, mm_l1=None, mm_cls=None)

    @property
    def grid(self):
        g = self.image_size // self.patch
        return (g, g)

    def _text(self, inputs, need_l1):
        o = self.clip.text_model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                                 output_hidden_states=need_l1)
        emb = self.clip.text_projection(o.pooler_output)
        return emb, (o.hidden_states[1] if need_l1 else None)

    def _video(self, inputs, need_l1):
        px = inputs["pixel_values"]
        b, t = px.shape[:2]
        o = self.clip.vision_model(pixel_values=px.flatten(0, 1).to(self.clip.dtype), output_hidden_states=need_l1)
        frame = self.clip.visual_projection(o.pooler_output).view(b, t, -1)
        l1 = o.hidden_states[1][:, 1:].reshape(b, t, -1, o.hidden_states[1].shape[-1]) if need_l1 else None
        return frame, l1

    def forward(self, inputs, need_l1: bool = True, compute_losses: bool = True) -> HostOutputs:
        temb, tl1 = self._text(inputs, need_l1)
        frame, vl1 = self._video(inputs, need_l1)
        vemb = frame.mean(1)                                         # meanP temporal pooling
        out = HostOutputs(text_l1=tl1, text_offsets=inputs.get("text_offsets"), text_cls=temb,
                          video_l1=vl1, video_grid=self.grid, video_frame_cls=frame,
                          text_embed=temb, video_embed=vemb)
        if compute_losses:
            out.losses["vla"] = contrastive_loss(temb, vemb, self.clip.logit_scale.exp().clamp(max=100))
        return out

    @torch.no_grad()
    def encode_text(self, texts):
        dev = next(self.parameters()).device
        inp = {k: v.to(dev) for k, v in self.preprocess(None, texts).items()}
        return self._text(inp, False)[0]

    @torch.no_grad()
    def encode_video(self, frames):
        dev = next(self.parameters()).device
        inp = {k: v.to(dev) for k, v in self.preprocess(frames, None).items()}
        return self._video(inp, False)[0].mean(1)

    def save_pretrained(self, path: str) -> None:
        self.clip.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        self.image_processor.save_pretrained(path)
