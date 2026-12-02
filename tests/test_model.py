import numpy as np
import pytest
import torch

from finsta.data.graph_batch import AlignConfig, build_sample, collate_samples, merge_hsg
from finsta.data.toy import make_toy_sample
from finsta.modeling.alignment import structural_contrast
from finsta.modeling.encoders import frame_groups, motion_ratio
from finsta.modeling.finsta import Finsta, FinstaConfig
from finsta.modeling.graph_ops import scatter_softmax
from finsta.modeling.layers import GTrmLayer, RGTrmLayer, STGDBlock
from finsta.sg.hsg import HSGBuilder
from finsta.sg.vocab import VocabBuilder


@pytest.fixture(scope="module")
def batch(tsg_parser):
    rng = np.random.default_rng(1)
    hb, vb, items, proto = HSGBuilder(None, gamma_c=0.5), VocabBuilder(), [], {}
    for _ in range(3):
        _, _, cap, dsg, feats = make_toy_sample(rng, 6, proto=proto)
        h = hb.build(tsg_parser.parse(cap), dsg)
        vb.update(h.tsg.graph, "tsg")
        for g in h.dsg.frames:
            vb.update(g, "dsg")
        items.append((h, feats))
    vocab = vb.build(1, 1)
    b = collate_samples([build_sample(h, vocab, f, AlignConfig()) for h, f in items], 32)
    return b, vocab


def test_batch_structure(batch):
    b, _ = batch
    assert b.dsg.cls_index.shape == (3, 6) and (b.dsg.cls_index >= 0).all()
    assert (b.dsg.pred[b.dsg.pred >= 0] < b.dsg.num_nodes).all()
    has = b.dsg.pred >= 0
    assert (b.dsg.frame[b.dsg.pred[has]] == b.dsg.frame[has] - 1).all()      # predecessor = previous frame
    assert (b.dsg.sample[b.dsg.pred[has]] == b.dsg.sample[has]).all()
    hsg = merge_hsg(b.tsg, b.dsg, b.cross_pred)
    assert hsg.cls_index.shape == (3, 7)
    first_dsg_cls = hsg.cls_index[:, 1]
    assert torch.equal(hsg.pred[first_dsg_cls], hsg.cls_index[:, 0])        # TSG frame 0 -> DSG frame 1
    cross = torch.nonzero(b.cross_pred >= 0, as_tuple=True)[0] + b.tsg.num_nodes
    assert (hsg.frame[hsg.pred[cross]] == 0).all()                          # cross-modal links to TSG
    al = b.align
    assert al.osc_anchor_sample.numel() > 0 and al.ptc_cand_sample.numel() > 0


def test_scatter_softmax_normalises():
    score = torch.randn(10, 3)
    idx = torch.tensor([0, 0, 1, 1, 1, 2, 2, 2, 2, 3])
    p = scatter_softmax(score, idx, 4)
    s = torch.zeros(4, 3).index_add_(0, idx, p)
    assert torch.allclose(s, torch.ones(4, 3), atol=1e-6)


def _graph(n=6):
    src = torch.arange(n).repeat_interleave(n)
    dst = torch.arange(n).repeat(n)
    return torch.stack([src, dst]), torch.randn(n * n, 16)


def test_gtrm_permutation_equivariance():
    torch.manual_seed(0)
    layer = GTrmLayer(16, 4, dropout=0.0).eval()
    ei, e = _graph()
    h = torch.randn(6, 16)
    perm = torch.randperm(6)
    inv = torch.argsort(perm)
    out, _ = layer(h, e, ei)
    eperm = e.view(6, 6, 16)[perm][:, perm].reshape(36, 16)
    out_p, _ = layer(h[perm], eperm, ei)
    assert torch.allclose(out[perm], out_p, atol=1e-5)
    assert torch.allclose(out, out_p[inv], atol=1e-5)


def test_rgtrm_reduces_to_gtrm_without_tracks():
    torch.manual_seed(0)
    layer = RGTrmLayer(16, 4, dropout=0.0).eval()
    ei, e = _graph()
    h = torch.randn(6, 16)
    pred = torch.full((6,), -1)
    a, _ = layer(h, e, ei, pred=pred, motion=torch.zeros(6), frame_groups=[])
    b, _ = GTrmLayer.forward(layer, h, e, ei)
    assert torch.allclose(a, b, atol=1e-6)


def test_rgtrm_recurrent_gate_uses_predecessor():
    # 4 frames x 3 nodes, fully connected inside each frame; node k of frame t tracks node k of t-1.
    # The fused query (Eq. 23/34) only modulates attention weights, hence >1 neighbour per node.
    torch.manual_seed(0)
    layer = RGTrmLayer(16, 4, dropout=0.0, use_stgd=True).eval()
    T, n = 4, 3
    ei = torch.cat([torch.stack(torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")).reshape(2, -1) + t * n
                    for t in range(T)], 1)
    e = torch.randn(ei.shape[1], 16)
    h = torch.randn(T * n, 16, requires_grad=True)
    pred = torch.tensor([-1] * n + list(range(0, (T - 1) * n)))
    groups = [torch.arange(t * n, (t + 1) * n) for t in range(1, T)]
    motion = torch.rand(T * n)
    w = torch.randn(16)                                   # (LayerNorm outputs sum to a constant)
    out, _ = layer(h, e, ei, pred=pred, motion=motion, frame_groups=groups)
    (out[(T - 1) * n] * w).sum().backward()
    assert h.grad[0].abs().sum() > 0                    # frame 0 reaches frame 3 within one layer
    layer.recurrent = False
    h.grad = None
    out, _ = layer(h, e, ei, pred=pred, motion=motion, frame_groups=groups)
    (out[(T - 1) * n] * w).sum().backward()
    assert h.grad[:n].abs().sum() == 0 and h.grad[(T - 2) * n].abs().sum() > 0


def test_stgd_kernel_is_gaussian_in_motion():
    blk = STGDBlock(16, 4)
    k = blk.kernel(torch.tensor([0.0, 1.0, 10.0]))
    assert torch.allclose(k[0], torch.ones_like(k[0]))
    assert (k[1] > k[2]).all()
    sig = blk.log_sigma.exp()
    assert torch.allclose(k[1], torch.exp(-1.0 / sig), atol=1e-6)


def test_motion_ratio_separates_moving_from_static(batch):
    b, _ = batch
    r = motion_ratio(b.dsg)
    assert torch.isfinite(r).all() and (r >= 0).all()
    assert (r[b.dsg.pred < 0] == 0).all()
    assert r.max() > 1.0


def test_frame_groups_sorted(batch):
    b, _ = batch
    groups = frame_groups(b.dsg)
    frames = [int(b.dsg.frame[g[0]]) for g in groups]
    assert frames == sorted(frames) and frames[0] >= 1


def test_structural_contrast_prefers_matching_regions():
    torch.manual_seed(0)
    ht = torch.randn(4, 8)
    hv = torch.cat([ht + 0.01 * torch.randn(4, 8), torch.randn(4, 8)])
    members = (torch.arange(4), torch.arange(4))
    cmem = (torch.arange(8), torch.arange(8))
    loss_good, st = structural_contrast(ht, hv, members, torch.zeros(4, dtype=torch.long), cmem,
                                        torch.tensor([0, 0, 0, 0, 1, 1, 1, 1]), torch.tensor([0, 1, 2, 3, 4, 5, 6, 7]),
                                        tau=0.1, rho=0.9)
    assert st["pos_rate"] > 0 and torch.isfinite(loss_good)
    loss_bad, _ = structural_contrast(ht, hv.flip(0), members, torch.zeros(4, dtype=torch.long), cmem,
                                      torch.tensor([0, 0, 0, 0, 1, 1, 1, 1]), torch.tensor([0, 1, 2, 3, 4, 5, 6, 7]),
                                      tau=0.1, rho=0.9)
    assert loss_good < loss_bad


@pytest.mark.parametrize("enc", [("gtrm", "rgtrm"), ("gat", "rgnn")])
def test_finsta_forward_backward(batch, enc):
    b, vocab = batch
    cfg = FinstaConfig(vocab_size=len(vocab), feat_dim=32, d_model=32, heads=4, tsg_layers=2, dsg_layers=2,
                       hsg_layers=1, tsg_encoder=enc[0], dsg_encoder=enc[1], hsg_encoder=enc[1])
    m = Finsta(cfg)
    out = m(b)
    assert out.tsg_cls.shape == (3, 32) and out.dsg_cls.shape == (3, 6, 32) and out.hsg_cls.shape == (3, 7, 32)
    loss = out.losses["osc"] + out.losses["ptc"] + out.hsg_cls.pow(2).mean()
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    assert any(p.grad is not None for p in m.hsg_encoder.parameters())
    out = m(b, compute_hsg=False)
    assert out.hsg_cls is None and "osc" in out.losses
