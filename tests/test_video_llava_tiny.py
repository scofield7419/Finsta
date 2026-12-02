import os

import pytest
import torch
from torch.utils.data import DataLoader

from finsta.data.dataset import Collator, PostTrainDataset
from finsta.modeling.finsta import Finsta, FinstaConfig
from finsta.modeling.system import FinstaSystem
from finsta.sg.vocab import LabelVocab


@pytest.fixture(scope="module")
def tiny_llava():
    pytest.importorskip("peft")
    from transformers import AutoProcessor, CLIPVisionConfig, LlamaConfig, VideoLlavaConfig

    from finsta.hosts.video_llava import VideoLLaVAHost

    try:
        proc = AutoProcessor.from_pretrained("LanguageBind/Video-LLaVA-7B-hf")
        real = VideoLlavaConfig.from_pretrained("LanguageBind/Video-LLaVA-7B-hf")
    except OSError as e:
        pytest.skip(f"Video-LLaVA processor unavailable: {e}")
    vc = CLIPVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                          image_size=224, patch_size=56)
    tc = LlamaConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                     num_key_value_heads=4, vocab_size=real.text_config.vocab_size)
    cfg = VideoLlavaConfig(vision_config=vc.to_dict(), text_config=tc.to_dict(), image_token_index=real.image_token_index,
                           video_token_index=real.video_token_index, vision_feature_layer=-2)
    return VideoLLaVAHost.from_config(cfg, proc, num_frames=4)


def test_video_llava_lora_step(toy_root, tiny_llava):
    vocab = LabelVocab.load(os.path.join(toy_root, "vocab.json"))
    ds = PostTrainDataset(toy_root, vocab, num_host_frames=4)
    batch = next(iter(DataLoader(ds, batch_size=2, collate_fn=Collator(32, tiny_llava.preprocessor))))
    system = FinstaSystem(Finsta(FinstaConfig(vocab_size=len(vocab), feat_dim=32, d_model=32, heads=4, tsg_layers=1,
                                              dsg_layers=1, hsg_layers=1)), tiny_llava)
    w = {"osc": 0.5, "ptc": 0.5, "trs": 0.2, "lm": 0.3}
    _, logs, fo = system(batch, stage=2, weights=w)
    assert {"trs_t", "trs_d", "trs_c", "lm"} <= set(logs) and fo.hsg_cls is not None
    tiny_llava.enable_lora(r=4)
    system.train()
    loss, _, _ = system(batch, stage=2, weights=w)
    loss.backward()
    lora = [p for n, p in tiny_llava.named_parameters() if "lora_" in n]
    assert lora and any(p.grad is not None for p in lora)
