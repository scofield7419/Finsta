# Plugging Finsta into your own VLM

Finsta talks to a host VLM through `finsta.hosts.HostVLM`. A host reports which of the three
encoders it has (text **T**, video **V**, cross-modal **C**) and returns, per batch, a
`HostOutputs` with

| field | shape | used for |
|---|---|---|
| `text_l1`, `text_offsets` | `[B, L, D]`, `[B, L, 2]` | import into TSG nodes (H^{l0} ← X + R^{l1}) |
| `text_cls` | `[B, D]` | Rᵀ in L_TRS |
| `video_l1`, `video_grid` | `[B, T_h, P, D]`, `(gh, gw)` | import into DSG nodes (boxes → patches) |
| `video_frame_cls` | `[B, T_h, D]` | Rᴰₜ in L_TRS |
| `mm_text_l1` / `mm_video_l1` (or `mm_cls_l1`) | as above | import into HSG nodes |
| `mm_frame_cls` and/or `mm_cls` | `[B, T_h, D]` / `[B, D]` | Rᶜ(ₜ) in L_TRS |
| `losses` | dict | the host's own objectives (`vla`, `mlm`, `lm`, `vtm`) |

Leave a field `None` when the encoder does not exist; the corresponding import and transfer
terms are dropped automatically (paper Sec. V-B, Remark). "First layer" means the output of the
first Transformer block of that encoder (`hidden_states[1]` in HF models).

## Minimal template

```python
import torch
from finsta.hosts.base import HostOutputs, HostVLM, VideoTextPreprocessor, contrastive_loss


class MyVLMHost(HostVLM):
    name = "my_vlm"
    has_text, has_video, has_cross = True, True, True
    crop_mode = "center"                          # how raw frames are mapped to the model input

    def __init__(self, ckpt: str, num_frames: int = 8):
        super().__init__()
        self.model = load_my_vlm(ckpt)            # your code base
        self.num_frames = num_frames
        self.preprocessor = VideoTextPreprocessor(my_tokenizer, my_image_processor, num_frames)

    def feature_dims(self):
        return dict(text_l1=768, text_cls=768, video_l1=768, video_cls=768, mm_l1=768, mm_cls=768)

    def forward(self, inputs, need_l1=True, compute_losses=True) -> HostOutputs:
        t = self.model.text_encoder(inputs["input_ids"], inputs["attention_mask"], output_hidden_states=True)
        v = self.model.video_encoder(inputs["pixel_values"], output_hidden_states=True)   # [B, T, 1+P, D]
        c = self.model.cross_encoder(t.last_hidden_state, v.last_hidden_state, output_hidden_states=True)
        out = HostOutputs(
            text_l1=t.hidden_states[1], text_offsets=inputs["text_offsets"], text_cls=t.last_hidden_state[:, 0],
            video_l1=v.hidden_states[1][:, :, 1:], video_grid=(14, 14), video_frame_cls=v.last_hidden_state[:, :, 0],
            mm_cls=c.last_hidden_state[:, 0], text_embed=..., video_embed=...,
        )
        if compute_losses:
            out.losses["vla"] = contrastive_loss(out.text_embed, out.video_embed, self.model.logit_scale.exp())
            out.losses["mlm"] = self.model.mlm_loss(...)
        return out

    def save_pretrained(self, path):
        torch.save(self.model.state_dict(), f"{path}/model.pt")
```

Use it with `host.name: my_package.my_module:MyVLMHost` in the YAML config (any importable
class path works) and `host.kwargs` for its constructor arguments.

## Backbones of the paper

| VLM | T | V | C | official code | adapter in this repo |
|---|:-:|:-:|:-:|---|---|
| UniVL | ✓ | ✓ | ✓ | [microsoft/UniVL](https://github.com/microsoft/UniVL) | template above |
| VIOLET | ✓ | ✓ | ✓ | [tsujuifu/pytorch_violet](https://github.com/tsujuifu/pytorch_violet) | template above |
| VideoCLIP | ✓ | ✓ | ✗ | [fairseq/examples/MMPT](https://github.com/facebookresearch/fairseq/tree/main/examples/MMPT) | template above |
| CLIP4Clip | ✓ | ✓ | ✗ | [ArrowLuo/CLIP4Clip](https://github.com/ArrowLuo/CLIP4Clip) | **`clip4clip`** (+ checkpoint converter) |
| MCQ | ✓ | ✓ | ✓ | [TencentARC/MCQ](https://github.com/TencentARC/MCQ) | template above |
| HD-VILA | ✓ | ✓ | ✓ | [microsoft/XPretrain/hd-vila](https://github.com/microsoft/XPretrain/tree/main/hd-vila) | template above |
| Clover | ✓ | ✓ | ✓ | [LeeYN-43/Clover](https://github.com/LeeYN-43/Clover) | template above |
| LF-VILA | ✓ | ✓ | ✓ | [microsoft/XPretrain/LF-VILA](https://github.com/microsoft/XPretrain/tree/main/LF-VILA) | template above |
| All-in-one | ✗ | ✗ | ✓ | [showlab/all-in-one](https://github.com/showlab/all-in-one) | template above (C only) |
| InternVideo | ✓ | ✓ | ✓ | [OpenGVLab/InternVideo](https://github.com/OpenGVLab/InternVideo) | template above |
| Video-LLaMA | ✓* | ✓ | ✓* | [DAMO-NLP-SG/Video-LLaMA](https://github.com/DAMO-NLP-SG/Video-LLaMA) | follow `video_llava.py` |
| Video-ChatGPT | ✓* | ✓ | ✓* | [mbzuai-oryx/Video-ChatGPT](https://github.com/mbzuai-oryx/Video-ChatGPT) | follow `video_llava.py` |
| Video-LLaVA | ✓* | ✓ | ✓* | [PKU-YuanGroup/Video-LLaVA](https://github.com/PKU-YuanGroup/Video-LLaVA) | **`video_llava`** (HF `LanguageBind/Video-LLaVA-7B-hf`) |
| X-CLIP (extra) | ✓ | ✓ | ✓ | [microsoft/VideoX](https://github.com/microsoft/VideoX) | **`xclip`** (HF `microsoft/xclip-base-patch32`) |

(*) For LVLMs the LLM is both the text and the cross-modal encoder: run it once on the text
alone (T) and once on `[video tokens; text]` (C), and use the captioning LM loss as the host
objective — exactly what `finsta/hosts/video_llava.py` does.

Notes for single-encoder models such as All-in-one: set `has_text = has_video = False`; Finsta
then only imports / distills through the HSG branch (the paper reports the smallest gains for
this case, Sec. VI-B).
