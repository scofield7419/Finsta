import importlib.util
import os

import torch
from transformers import CLIPConfig, CLIPModel, CLIPTextConfig, CLIPVisionConfig


def _load_converter():
    path = os.path.join(os.path.dirname(__file__), "..", "tools", "convert_clip4clip_checkpoint.py")
    spec = importlib.util.spec_from_file_location("conv", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.convert


def _to_openai(sd):
    """HF CLIPModel state dict -> OpenAI CLIP names with CLIP4Clip's ``clip.`` prefix."""
    out = {}
    for k, v in sd.items():
        if "position_ids" in k:
            continue
        if k == "logit_scale":
            out["clip.logit_scale"] = v
            continue
        if k == "text_projection.weight":
            out["clip.text_projection"] = v.t()
            continue
        if k == "visual_projection.weight":
            out["clip.visual.proj"] = v.t()
            continue
        pre = "clip.visual." if k.startswith("vision_model.") else "clip."
        k2 = k.split(".", 1)[1]
        m = {"embeddings.patch_embedding.weight": "conv1.weight", "embeddings.class_embedding": "class_embedding",
             "embeddings.position_embedding.weight": "positional_embedding",
             "embeddings.token_embedding.weight": "token_embedding.weight"}
        if k2 in m:
            out[pre + m[k2]] = v
            continue
        for a, b in (("pre_layrnorm.", "ln_pre."), ("post_layernorm.", "ln_post."), ("final_layer_norm.", "ln_final.")):
            if k2.startswith(a):
                out[pre + b + k2[len(a):]] = v
                break
        else:
            i, rest = k2.split(".")[2], ".".join(k2.split(".")[3:])
            base = f"{pre}transformer.resblocks.{i}."
            if rest.startswith("self_attn.") and rest.split(".")[1] in ("q_proj", "k_proj", "v_proj"):
                kind = rest.split(".")[-1]
                key = base + f"attn.in_proj_{kind}"
                out.setdefault(key, [None, None, None])["qkv".index(rest.split(".")[1][0])] = v
            else:
                rest = (rest.replace("self_attn.out_proj", "attn.out_proj").replace("layer_norm1", "ln_1")
                        .replace("layer_norm2", "ln_2").replace("mlp.fc1", "mlp.c_fc").replace("mlp.fc2", "mlp.c_proj"))
                out[base + rest] = v
    return {k: torch.cat(v, 0) if isinstance(v, list) else v for k, v in out.items()}


def test_clip4clip_converter_roundtrip():
    torch.manual_seed(0)
    cfg = CLIPConfig(text_config=CLIPTextConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                                num_attention_heads=4).to_dict(),
                     vision_config=CLIPVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                                    num_attention_heads=4, image_size=32, patch_size=16).to_dict(),
                     projection_dim=16)
    src, dst = CLIPModel(cfg).eval(), CLIPModel(cfg).eval()
    missing, unexpected = dst.load_state_dict(_load_converter()(_to_openai(src.state_dict())), strict=False)
    assert not [m for m in missing if "position_ids" not in m] and not unexpected
    ids = torch.randint(0, 100, (2, 7))
    px = torch.randn(2, 3, 32, 32)
    a = src(input_ids=ids, pixel_values=px)
    b = dst(input_ids=ids, pixel_values=px)
    assert torch.allclose(a.logits_per_text, b.logits_per_text, atol=1e-5)
