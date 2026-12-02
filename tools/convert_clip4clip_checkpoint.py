#!/usr/bin/env python
"""Convert an official CLIP4Clip checkpoint (``pytorch_model.bin.*`` of ArrowLuo/CLIP4Clip, OpenAI
CLIP parameter names under the ``clip.`` prefix) into an HF ``CLIPModel`` directory usable as
``--model`` / ``host.kwargs.model_name`` for the ``clip4clip`` host.

    python tools/convert_clip4clip_checkpoint.py --ckpt ckpts/msrvtt/pytorch_model.bin.4 \
        --base openai/clip-vit-base-patch32 --out ckpts/clip4clip_msrvtt_hf

Only the CLIP weights are converted (the meanP head has no parameters); seqTransf / tightTransf
temporal modules are reported and skipped.
"""
import argparse
import re

import torch
from transformers import CLIPModel, CLIPProcessor


def convert(sd, prefix="clip."):
    sd = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
    out = {}
    for k, v in sd.items():
        if k == "logit_scale":
            out["logit_scale"] = v
            continue
        if k == "text_projection":
            out["text_projection.weight"] = v.t()
            continue
        if k == "visual.proj":
            out["visual_projection.weight"] = v.t()
            continue
        tower, k2 = ("vision_model", k[len("visual."):]) if k.startswith("visual.") else ("text_model", k)
        if k2 == "conv1.weight":
            out[f"{tower}.embeddings.patch_embedding.weight"] = v
        elif k2 == "class_embedding":
            out[f"{tower}.embeddings.class_embedding"] = v
        elif k2 == "positional_embedding":
            out[f"{tower}.embeddings.position_embedding.weight"] = v
        elif k2 == "token_embedding.weight":
            out[f"{tower}.embeddings.token_embedding.weight"] = v
        elif k2.startswith("ln_pre."):
            out[f"{tower}.pre_layrnorm.{k2[7:]}"] = v
        elif k2.startswith("ln_post."):
            out[f"{tower}.post_layernorm.{k2[8:]}"] = v
        elif k2.startswith("ln_final."):
            out[f"{tower}.final_layer_norm.{k2[9:]}"] = v
        else:
            m = re.match(r"transformer\.resblocks\.(\d+)\.(.*)", k2)
            if not m:
                continue
            i, rest = m.groups()
            pre = f"{tower}.encoder.layers.{i}"
            if rest in ("attn.in_proj_weight", "attn.in_proj_bias"):
                kind = rest.split("_")[-1]
                q, kk, vv = v.chunk(3, dim=0)
                out[f"{pre}.self_attn.q_proj.{kind}"] = q
                out[f"{pre}.self_attn.k_proj.{kind}"] = kk
                out[f"{pre}.self_attn.v_proj.{kind}"] = vv
            else:
                rest = (rest.replace("attn.out_proj", "self_attn.out_proj").replace("ln_1", "layer_norm1")
                        .replace("ln_2", "layer_norm2").replace("mlp.c_fc", "mlp.fc1").replace("mlp.c_proj", "mlp.fc2"))
                out[f"{pre}.{rest}"] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--base", default="openai/clip-vit-base-patch32")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sd = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = sd.get("state_dict", sd)
    extra = sorted({k.split(".")[0] for k in sd if not k.startswith("clip.")})
    if extra:
        print(f"skipping non-CLIP modules: {extra}")
    model = CLIPModel.from_pretrained(args.base)
    missing, unexpected = model.load_state_dict(convert(sd), strict=False)
    missing = [m for m in missing if "position_ids" not in m]
    print(f"missing={missing}\nunexpected={unexpected}")
    model.save_pretrained(args.out)
    CLIPProcessor.from_pretrained(args.base).save_pretrained(args.out)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
