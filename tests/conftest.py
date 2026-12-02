import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


@pytest.fixture(scope="session")
def tsg_parser():
    from finsta.sg.tsg_parser import TSGParser

    return TSGParser()


@pytest.fixture(scope="session")
def toy_root(tmp_path_factory, tsg_parser):
    from finsta.data.toy import write_toy_dataset
    from finsta.sg.vocab import build_vocab_from_dir

    root = str(tmp_path_factory.mktemp("toy"))
    write_toy_dataset(root, n=12, num_frames=8, write_videos=False, tsg_parser=tsg_parser)
    vocab, _ = build_vocab_from_dir(root, 1, 1)
    vocab.save(os.path.join(root, "vocab.json"))
    return root


@pytest.fixture(scope="session")
def tiny_clip_host():
    from transformers import CLIPConfig, CLIPTextConfig, CLIPVisionConfig

    from finsta.hosts.clip4clip import CLIP4ClipHost

    cc = CLIPConfig(
        text_config=CLIPTextConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4).to_dict(),
        vision_config=CLIPVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                                       image_size=64, patch_size=16).to_dict(),
        projection_dim=24)
    try:
        return CLIP4ClipHost.from_config(cc, num_frames=4)
    except OSError as e:  # tokenizer not downloadable (offline)
        pytest.skip(f"CLIP tokenizer unavailable: {e}")


def rng():
    return np.random.default_rng(0)
