"""Video-LLaVA host (Lin et al. 2023), HF checkpoint ``LanguageBind/Video-LLaVA-7B-hf``.

LVLM mapping (paper Table X, LVLMs marked with *): the LanguageBind video tower is the video
encoder (V); the Vicuna LLM is both the text encoder (T, text-only pass) and the cross-modal
encoder (C, pass over ``[video tokens; text]``).  The host objective is the captioning LM loss.

The prompt is assembled at the embedding level (prefix, video features, instruction, caption),
which keeps the adapter independent of the processor's placeholder-expansion logic and works
across transformers versions.  Use ``enable_lora`` for parameter-efficient post-training.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .base import HostOutputs, HostVLM, VideoTextPreprocessor, pad_offsets, sample_frame_indices


def _get(module, paths: Sequence[str]):
    """Resolve the first existing dotted attribute path (raises LookupError, not AttributeError, so that
    nn.Module.__getattr__ does not mask the message when called from a property)."""
    for p in paths:
        m = module
        ok = True
        for a in p.split("."):
            if not hasattr(m, a):
                ok = False
                break
            m = getattr(m, a)
        if ok:
            return m
    raise LookupError(f"none of {paths} found on {type(module).__name__}")


class LLaVAPreprocessor(VideoTextPreprocessor):
    """Frames as an image batch; captions tokenised without special tokens and terminated by EOS."""

    def __call__(self, frames, texts) -> Dict[str, torch.Tensor]:
        out = super().__call__(frames, None)
        if texts is not None:
            tok = self.tokenizer(list(texts), add_special_tokens=False, truncation=True, max_length=self.max_text_len,
                                 return_offsets_mapping=True)
            L = max(len(x) for x in tok.input_ids) + 1
            ids = torch.full((len(texts), L), self.tokenizer.pad_token_id or 0, dtype=torch.long)
            mask = torch.zeros(len(texts), L, dtype=torch.long)
            for b, x in enumerate(tok.input_ids):
                ids[b, : len(x)] = torch.tensor(x, dtype=torch.long)
                ids[b, len(x)] = self.tokenizer.eos_token_id
                mask[b, : len(x) + 1] = 1
            out["caption_ids"], out["caption_mask"] = ids, mask
            out["text_offsets"] = pad_offsets(tok.offset_mapping, L)
        return out


class VideoLLaVAHost(HostVLM):
    name = "video_llava"
    has_text, has_video, has_cross = True, True, True

    def __init__(self, model_name: str = "LanguageBind/Video-LLaVA-7B-hf", dtype: torch.dtype = torch.bfloat16,
                 num_frames: int = 8, max_text_len: int = 64,
                 instruction: str = "Describe the video in detail.", vlm=None, processor=None,
                 gradient_checkpointing: bool = False, use_hub_kernels: bool = False):
        super().__init__()
        from transformers import AutoProcessor, VideoLlavaForConditionalGeneration

        self.model_name = model_name
        # transformers>=5 enables hub kernels by default when the `kernels` package is present, which downloads
        # compiled kernels when switching to train mode; keep it opt-in.
        self.vlm = vlm if vlm is not None else VideoLlavaForConditionalGeneration.from_pretrained(
            model_name, dtype=dtype, use_kernels=use_hub_kernels)
        self.processor = processor if processor is not None else AutoProcessor.from_pretrained(model_name)
        self.tokenizer = self.processor.tokenizer
        self.image_processor = self.processor.image_processor
        self.num_frames, self.max_text_len = num_frames, max_text_len
        vc = self.vlm.config.vision_config
        self.image_size, self.patch = vc.image_size, vc.patch_size
        self.feature_layer = self.vlm.config.vision_feature_layer
        self.prefix_ids = self.tokenizer("USER: ", add_special_tokens=True).input_ids
        self.suffix_ids = self.tokenizer(f"\n{instruction} ASSISTANT:", add_special_tokens=False).input_ids
        self.lora = False
        if gradient_checkpointing:
            self.vlm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.preprocessor = LLaVAPreprocessor(self.tokenizer, self.image_processor, num_frames, max_text_len)

    @classmethod
    def from_config(cls, config, processor, num_frames: int = 4):
        from transformers import VideoLlavaForConditionalGeneration

        return cls(model_name="random", vlm=VideoLlavaForConditionalGeneration(config), processor=processor,
                   num_frames=num_frames)

    # ---- module access (transformers v4 and v5 layouts, with or without a peft wrapper)
    @property
    def base(self):
        return self.vlm.get_base_model() if hasattr(self.vlm, "get_base_model") else self.vlm

    @property
    def tower(self):
        return _get(self.base, ["model.video_tower", "video_tower"])

    @property
    def projector(self):
        return _get(self.base, ["model.multi_modal_projector", "multi_modal_projector"])

    @property
    def lm(self):
        return _get(self.base, ["model.language_model", "language_model.model"])

    @property
    def lm_head(self):
        return _get(self.base, ["lm_head", "language_model.lm_head"])

    @property
    def grid(self):
        g = self.image_size // self.patch
        return (g, g)

    def feature_dims(self):
        dl = self.vlm.config.text_config.hidden_size
        dv = self.vlm.config.vision_config.hidden_size
        return dict(text_l1=dl, text_cls=dl, video_l1=dv, video_cls=dv, mm_l1=dl, mm_cls=dl)

    def enable_lora(self, r: int = 16, alpha: int = 32, dropout: float = 0.05,
                    target_modules=("q_proj", "k_proj", "v_proj", "o_proj")) -> None:
        from peft import LoraConfig, get_peft_model

        cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=list(target_modules))
        self.vlm = get_peft_model(self.vlm, cfg)
        self.lora = True

    # ---- encoders
    def _video(self, px, need_l1):
        b, t = px.shape[:2]
        tw = self.tower
        o = tw(pixel_values=px.flatten(0, 1).to(tw.dtype), output_hidden_states=True)
        frame_cls = o.pooler_output.view(b, t, -1)
        layer = self.feature_layer if isinstance(self.feature_layer, int) else self.feature_layer[-1]
        feats = self.projector(o.hidden_states[layer])                      # [B*T, n_tok, Dl]
        l1 = o.hidden_states[1][:, 1:].reshape(b, t, -1, o.hidden_states[1].shape[-1]) if need_l1 else None
        return frame_cls, feats.view(b, t, feats.shape[1], feats.shape[2]), l1

    def _embed(self, ids):
        return self.vlm.get_input_embeddings()(ids)

    def forward(self, inputs, need_l1: bool = True, compute_losses: bool = True) -> HostOutputs:
        px, cap, cmask = inputs["pixel_values"], inputs["caption_ids"], inputs["caption_mask"]
        dev = cap.device
        b, lc = cap.shape
        frame_cls, vfeat, vl1 = self._video(px, need_l1)
        t, n_tok, dl = vfeat.shape[1:]
        lengths = cmask.sum(1)

        # text-only pass (T): [BOS] caption
        bos = torch.full((b, 1), self.tokenizer.bos_token_id, device=dev, dtype=torch.long)
        t_emb = self._embed(torch.cat([bos, cap], 1))
        t_mask = torch.cat([torch.ones_like(bos), cmask], 1)
        to = self.lm(inputs_embeds=t_emb, attention_mask=t_mask, output_hidden_states=True, use_cache=False)
        text_cls = to.last_hidden_state[torch.arange(b, device=dev), lengths]       # last caption token
        text_l1 = to.hidden_states[1][:, 1:] if need_l1 else None

        # multimodal pass (C): prefix | video | instruction | caption
        pre = torch.tensor(self.prefix_ids, device=dev).expand(b, -1)
        suf = torch.tensor(self.suffix_ids, device=dev).expand(b, -1)
        p_emb, s_emb, c_emb = self._embed(pre), self._embed(suf), self._embed(cap)
        v_emb = vfeat.reshape(b, t * n_tok, dl).to(p_emb.dtype)
        emb = torch.cat([p_emb, v_emb, s_emb, c_emb], 1)
        n_pre, n_vid, n_suf = pre.shape[1], t * n_tok, suf.shape[1]
        mask = torch.cat([torch.ones(b, n_pre + n_vid + n_suf, device=dev, dtype=cmask.dtype), cmask], 1)
        mo = self.lm(inputs_embeds=emb, attention_mask=mask, output_hidden_states=True, use_cache=False)
        hs = mo.last_hidden_state
        c0 = n_pre + n_vid + n_suf
        vid_final = hs[:, n_pre:n_pre + n_vid].reshape(b, t, n_tok, -1)
        out = HostOutputs(
            text_l1=text_l1, text_offsets=inputs.get("text_offsets"), text_cls=text_cls,
            video_l1=vl1, video_grid=self.grid, video_frame_cls=frame_cls,
            mm_frame_cls=vid_final.mean(2), mm_cls=hs[torch.arange(b, device=dev), c0 + lengths - 1],
            text_embed=text_cls, video_embed=frame_cls.mean(1),
        )
        if need_l1:
            h1 = mo.hidden_states[1]
            mv = h1[:, n_pre:n_pre + n_vid].reshape(b, t, n_tok, -1)
            g = self.grid[0] * self.grid[1]
            out.mm_video_l1 = mv[:, :, -g:] if n_tok >= g else mv
            out.mm_video_grid = self.grid if n_tok >= g else (1, n_tok)
            out.mm_text_l1 = h1[:, c0:]
            out.mm_text_offsets = inputs.get("text_offsets")
        if compute_losses:
            logits = self.lm_head(hs[:, c0 - 1:-1])                      # predict caption tokens
            tgt = cap.masked_fill(cmask == 0, -100)
            out.losses["lm"] = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), tgt.reshape(-1),
                                               ignore_index=-100)
        return out

    @torch.no_grad()
    def generate(self, frames: Sequence[np.ndarray], question: str, max_new_tokens: int = 64) -> List[str]:
        """Free-form answers with the (post-trained) host, for captioning / open-ended QA evaluation."""
        dev = next(self.parameters()).device
        prompt = f"USER: <video>\n{question} ASSISTANT:"
        outs = []
        for fr in frames:
            idx = sample_frame_indices(len(fr), self.num_frames)
            inp = self.processor(text=prompt, videos=list(fr[idx]), return_tensors="pt")
            inp = {k: (v.to(dev, self.vlm.dtype) if v.is_floating_point() else v.to(dev)) for k, v in inp.items()}
            gen = self.vlm.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False)
            outs.append(self.processor.batch_decode(gen[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip())
        return outs

    @torch.no_grad()
    def encode_text(self, texts):
        dev = next(self.parameters()).device
        inp = {k: v.to(dev) for k, v in self.preprocess(None, texts).items()}
        b = inp["caption_ids"].shape[0]
        bos = torch.full((b, 1), self.tokenizer.bos_token_id, device=dev, dtype=torch.long)
        o = self.lm(inputs_embeds=self._embed(torch.cat([bos, inp["caption_ids"]], 1)),
                    attention_mask=torch.cat([torch.ones_like(bos), inp["caption_mask"]], 1))
        return o.last_hidden_state[torch.arange(b, device=dev), inp["caption_mask"].sum(1)]

    @torch.no_grad()
    def encode_video(self, frames):
        dev = next(self.parameters()).device
        px = self.preprocess(frames, None)["pixel_values"].to(dev)
        return self._video(px, False)[0].mean(1)

    def save_pretrained(self, path: str) -> None:
        vlm = self.vlm.merge_and_unload() if self.lora else self.vlm
        vlm.save_pretrained(path)
        self.processor.save_pretrained(path)
