import os

import torch
from torch.utils.data import DataLoader

from finsta.data.dataset import Collator, PostTrainDataset, drop_nodes, subsample_frames
from finsta.eval.metrics import retrieval_metrics, topk_accuracy
from finsta.modeling.finsta import Finsta, FinstaConfig
from finsta.modeling.system import FinstaSystem, map_boxes, pool_text
from finsta.sg.vocab import LabelVocab


def _system(toy_root, host, **kw):
    host.to("cpu")                       # the post-training test may have moved the shared host to an accelerator
    vocab = LabelVocab.load(os.path.join(toy_root, "vocab.json"))
    cfg = FinstaConfig(vocab_size=len(vocab), feat_dim=32, d_model=32, heads=4, tsg_layers=1, dsg_layers=1, hsg_layers=1)
    ds = PostTrainDataset(toy_root, vocab, num_host_frames=4, **kw)
    loader = DataLoader(ds, batch_size=4, collate_fn=Collator(32, host.preprocessor))
    return FinstaSystem(Finsta(cfg), host), next(iter(loader)), ds


def test_stage1_and_stage2(toy_root, tiny_clip_host):
    system, batch, _ = _system(toy_root, tiny_clip_host)
    loss1, logs1, _ = system(batch, stage=1, weights={"osc": 0.5, "ptc": 0.5})
    assert set(logs1) >= {"osc", "ptc"} and "trs" not in logs1 and "vla" not in logs1
    loss1.backward()
    assert all(p.grad is None for p in tiny_clip_host.parameters())        # host frozen in stage 1
    system.zero_grad()
    loss2, logs2, _ = system(batch, stage=2, weights={"osc": 0.5, "ptc": 0.5, "trs": 0.2, "vla": 0.3})
    assert {"trs", "trs_t", "trs_d", "vla"} <= set(logs2) and "trs_c" not in logs2   # CLIP4Clip has no C encoder
    loss2.backward()
    assert any(p.grad is not None for p in tiny_clip_host.parameters())
    # CLIP4Clip has no cross-modal encoder: the HSG branch is skipped (paper Sec. V-B remark)
    assert all(p.grad is None for p in system.finsta.hsg_encoder.parameters())


def test_injection_pools_text_spans(toy_root, tiny_clip_host):
    system, batch, _ = _system(toy_root, tiny_clip_host)
    ho = tiny_clip_host(batch["host_inputs"], need_l1=True, compute_losses=False)
    pooled = pool_text(ho.text_l1, ho.text_offsets, batch["graphs"].tsg)
    has_span = batch["graphs"].tsg.span[:, 0] >= 0
    assert (pooled[has_span].abs().sum(1) > 0).all()
    box = torch.tensor([[0.0, 0.0, 0.5, 1.0]])
    out = map_boxes(box, torch.tensor([[100, 200]]), "center")             # wide frame -> centre crop
    assert torch.allclose(out, torch.tensor([[0.0, 0.0, 0.5, 1.0]]))
    out = map_boxes(torch.tensor([[0.25, 0.0, 0.75, 1.0]]), torch.tensor([[100, 200]]), "center")
    assert torch.allclose(out, torch.tensor([[0.0, 0.0, 1.0, 1.0]]))


def test_ablation_switches(toy_root, tiny_clip_host):
    _, batch, ds = _system(toy_root, tiny_clip_host, use_temporal_coref=False, use_cross_coref=False)
    g = batch["graphs"]
    assert (g.cross_pred < 0).all()
    assert (g.dsg.pred[g.dsg.ntype != 0] < 0).all()                         # only [CLS] chain remains
    import json

    from finsta.sg.structures import HolisticSceneGraph

    rec = json.load(open(ds.files[0]))
    hsg = HolisticSceneGraph.from_dict(rec["hsg"])
    import numpy as np

    dropped = drop_nodes(hsg, 0.5, np.random.default_rng(0))
    assert sum(len(f.nodes) for f in dropped.dsg.frames) < sum(len(f.nodes) for f in hsg.dsg.frames)
    sub = subsample_frames(hsg, [0, 2, 4])
    assert sub.dsg.num_frames == 3


def test_posttraining_loop_and_export(toy_root, tiny_clip_host, tmp_path):
    from finsta.engine.trainer import run_posttraining

    cfg = {"output_dir": str(tmp_path), "data": {"sg_root": toy_root, "vocab": os.path.join(toy_root, "vocab.json"),
                                                 "batch_size": 4, "num_host_frames": 4},
           "finsta": {"d_model": 32, "heads": 4, "tsg_layers": 1, "dsg_layers": 1, "hsg_layers": 1},
           "host": {"name": "clip4clip"},
           "train": {"stage1_epochs": 1, "stage2_epochs": 1, "log_every": 1, "finsta_lr": 1e-3, "host_lr": 1e-4}}
    _, hist = run_posttraining(cfg, host=tiny_clip_host)
    assert hist["stage1"] and hist["stage2"]
    assert os.path.exists(tmp_path / "stage2" / "finsta.pt")
    assert os.path.exists(tmp_path / "stage2" / "host" / "config.json")


def test_metrics():
    sim = torch.eye(5) + 0.01 * torch.randn(5, 5)
    m = retrieval_metrics(sim)
    assert m["R@1"] == 100.0 and m["MdR"] == 1.0
    acc = topk_accuracy(torch.tensor([[0.1, 0.9], [0.8, 0.2]]), [1, 1], ks=(1, 2))
    assert acc["Top-1"] == 50.0 and acc["Top-2"] == 100.0


def test_bf16_host_features(toy_root, tiny_clip_host):
    """LVLM hosts run in bf16 while Finsta stays fp32: projections must cast host features."""
    system, batch, _ = _system(toy_root, tiny_clip_host)
    tiny_clip_host.to(torch.bfloat16)
    try:
        loss, logs, _ = system(batch, stage=2, weights={"osc": 0.5, "ptc": 0.5, "trs": 0.2, "vla": 0.3})
        assert torch.isfinite(loss) and "trs_d" in logs
    finally:
        tiny_clip_host.to(torch.float32)
