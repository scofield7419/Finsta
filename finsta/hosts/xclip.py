"""X-CLIP host (Ni et al. 2022), e.g. ``microsoft/xclip-base-patch32``.

X-CLIP has all three encoders: a CLIP text encoder (T), a cross-frame video encoder followed by
the multi-frame integration Transformer (V), and the video-specific prompt generator, a
cross-attention decoder in which the text attends to the video tokens (C).  The prompt generator
works on global text embeddings, so the cross-modal first-layer feature is instance-level
(``mm_cls_l1``) and is broadcast to all HSG nodes.
"""
from __future__ import annotations

import torch

from .base import HostOutputs, HostVLM, VideoTextPreprocessor


class XCLIPHost(HostVLM):
    name = "xclip"
    has_text, has_video, has_cross = True, True, True

    def __init__(self, model_name: str = "microsoft/xclip-base-patch32", max_text_len: int = 32,
                 dtype: torch.dtype = torch.float32, num_frames=None):
        super().__init__()
        from transformers import CLIPTokenizerFast, VideoMAEImageProcessor, XCLIPModel

        self.model_name = model_name
        self.xclip = XCLIPModel.from_pretrained(model_name, dtype=dtype)
        self.tokenizer = CLIPTokenizerFast.from_pretrained(model_name)
        try:
            from transformers import AutoImageProcessor

            self.image_processor = AutoImageProcessor.from_pretrained(model_name)
        except Exception:  # pragma: no cover
            self.image_processor = VideoMAEImageProcessor.from_pretrained(model_name)
        vc = self.xclip.config.vision_config
        self.num_frames = vc.num_frames
        if num_frames is not None and int(num_frames) != self.num_frames:
            raise ValueError(f"{model_name} is built for {self.num_frames} frames (cross-frame attention); got {num_frames}")
        self.image_size, self.patch = vc.image_size, vc.patch_size
        self.max_text_len = max_text_len
        self.preprocessor = VideoTextPreprocessor(self.tokenizer, self.image_processor, self.num_frames,
                                                  max_text_len, pixel_mode="video")

    def feature_dims(self):
        c = self.xclip.config
        p = c.projection_dim
        return dict(text_l1=c.text_config.hidden_size, text_cls=p, video_l1=c.vision_config.hidden_size,
                    video_cls=p, mm_l1=p, mm_cls=p)

    @property
    def grid(self):
        g = self.image_size // self.patch
        return (g, g)

    def _text(self, inputs, need_l1):
        o = self.xclip.text_model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                                  output_hidden_states=need_l1)
        return self.xclip.text_projection(o.pooler_output), (o.hidden_states[1] if need_l1 else None)

    def _video(self, inputs, need_l1):
        px = inputs["pixel_values"]
        b, t = px.shape[:2]
        vo = self.xclip.vision_model(pixel_values=px.flatten(0, 1).to(self.xclip.dtype), output_hidden_states=need_l1)
        frame = self.xclip.visual_projection(vo.pooler_output).view(b, t, -1)
        video = self.xclip.mit(frame).pooler_output
        img = vo.last_hidden_state[:, 1:, :]
        img = self.xclip.prompts_visual_layernorm(img) @ self.xclip.prompts_visual_projection
        img = img.view(b, t, -1, video.shape[-1]).mean(1)
        l1 = None
        if need_l1:
            h1 = vo.hidden_states[1][:, 1:]
            l1 = h1.reshape(b, t, -1, h1.shape[-1])[:, :, : self.grid[0] * self.grid[1]]
        return frame, video, img, l1

    def _prompts(self, text_emb, img, first_layer_only=False):
        pg = self.xclip.prompts_generator
        visual = pg.layernorm(img)
        x = text_emb
        for layer in (pg.decoder[:1] if first_layer_only else pg.decoder):
            x = layer(x, visual)
        return pg.alpha * x

    def forward(self, inputs, need_l1: bool = True, compute_losses: bool = True) -> HostOutputs:
        temb, tl1 = self._text(inputs, need_l1)
        frame, video, img, vl1 = self._video(inputs, need_l1)
        paired = temb.unsqueeze(1)                                   # each video with its own caption
        mm = (paired + self._prompts(paired, img)).squeeze(1)        # R^C
        mm_l1 = self._prompts(paired, img, first_layer_only=True).squeeze(1) if need_l1 else None
        out = HostOutputs(text_l1=tl1, text_offsets=inputs.get("text_offsets"), text_cls=temb,
                          video_l1=vl1, video_grid=self.grid, video_frame_cls=frame,
                          mm_cls_l1=mm_l1, mm_cls=mm, text_embed=temb, video_embed=video)
        if compute_losses:
            out.losses["vla"] = self._vla(temb, video, img)
        return out

    def _vla(self, temb, video, img):
        b = temb.shape[0]
        t = temb.unsqueeze(0).expand(b, -1, -1)
        t = t + self._prompts(t, img)                                 # [B_video, B_text, d]
        t = torch.nn.functional.normalize(t, dim=-1)
        v = torch.nn.functional.normalize(video, dim=-1)
        logits = self.xclip.logit_scale.exp().clamp(max=100) * torch.einsum("bd,bkd->bk", v, t)
        tgt = torch.arange(b, device=logits.device)
        return 0.5 * (torch.nn.functional.cross_entropy(logits, tgt) + torch.nn.functional.cross_entropy(logits.T, tgt))

    @torch.no_grad()
    def encode_text(self, texts):
        dev = next(self.parameters()).device
        inp = {k: v.to(dev) for k, v in self.preprocess(None, texts).items()}
        return self._text(inp, False)[0]

    @torch.no_grad()
    def encode_video(self, frames):
        dev = next(self.parameters()).device
        inp = {k: v.to(dev) for k, v in self.preprocess(frames, None).items()}
        return self._video(inp, False)[1]

    @torch.no_grad()
    def similarity_matrix(self, texts, frames, chunk: int = 64) -> torch.Tensor:
        """Full X-CLIP scoring with video-specific prompts (text x video)."""
        dev = next(self.parameters()).device
        t = self.encode_text(texts)
        inp = {k: v.to(dev) for k, v in self.preprocess(frames, None).items()}
        _, video, img, _ = self._video(inp, False)
        rows = []
        for i in range(len(video)):
            tt = t.unsqueeze(0)
            tt = tt + self._prompts(tt, img[i:i + 1])
            rows.append((torch.nn.functional.normalize(tt[0], dim=-1) @
                         torch.nn.functional.normalize(video[i], dim=-1)))
        return torch.stack(rows, 1)

    def save_pretrained(self, path: str) -> None:
        self.xclip.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        self.image_processor.save_pretrained(path)
