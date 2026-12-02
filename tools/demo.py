#!/usr/bin/env python
"""End-to-end Finsta demo on a single (video, caption) pair with real pretrained models.

    python tools/demo.py --video path/to/video.mp4 --caption "a man quickly eats spaghetti with a fork"

Without ``--video`` the HF demo clip ``nielsr/video-demo/eating_spaghetti.mp4`` is downloaded.
Steps: keyframes -> DSG (OWL-ViT + CLIP) -> TSG (spaCy) -> HSG (CLIP) -> Finsta forward with the
host VLM (feature import + OSC/PTC + transfer losses).  Outputs a visualisation of the keyframes
with the DSG boxes, the scene graphs as JSON, and the TSG<->DSG alignment scores.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from finsta.data.dataset import Collator, move_batch  # noqa: E402
from finsta.data.graph_batch import AlignConfig, build_sample  # noqa: E402
from finsta.engine.trainer import build_host_from_cfg, init_label_embeddings  # noqa: E402
from finsta.modeling.finsta import Finsta, FinstaConfig  # noqa: E402
from finsta.modeling.system import FinstaSystem  # noqa: E402
from finsta.sg.dsg_parser import OpenVocabDSGParser  # noqa: E402
from finsta.sg.hsg import HSGBuilder  # noqa: E402
from finsta.sg.pipeline import SceneGraphPipeline  # noqa: E402
from finsta.sg.tsg_parser import TSGParser  # noqa: E402
from finsta.sg.vocab import VocabBuilder  # noqa: E402
from finsta.utils.misc import auto_device, count_parameters  # noqa: E402


def draw(frame, graph, path):
    im = Image.fromarray(frame).convert("RGB")
    dr = ImageDraw.Draw(im)
    w, h = im.size
    for n in graph.nodes:
        if n.type == "object" and n.box:
            x1, y1, x2, y2 = n.box[0] * w, n.box[1] * h, n.box[2] * w, n.box[3] * h
            dr.rectangle([x1, y1, x2, y2], outline=(255, 60, 60), width=3)
            dr.text((x1 + 3, y1 + 2), n.label, fill=(255, 255, 0))
    im.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video")
    ap.add_argument("--caption", default="A man is eating spaghetti with a fork and slowly puts the food into his mouth.")
    ap.add_argument("--host", default="clip4clip")
    ap.add_argument("--host-model", default="Searchium-ai/clip4clip-webvid150k")
    ap.add_argument("--detector", default="google/owlvit-base-patch32")
    ap.add_argument("--clip", default="openai/clip-vit-base-patch32")
    ap.add_argument("--num-host-frames", type=int, default=8)
    ap.add_argument("--min-keyframes", type=int, default=6)
    ap.add_argument("--max-keyframes", type=int, default=12)
    ap.add_argument("--gamma-c", type=float, default=0.9)
    ap.add_argument("--out", default="outputs/demo")
    ap.add_argument("--paper-size", action="store_true", help="12/12/6 layers, d=768 (default: small)")
    args = ap.parse_args()

    if args.video is None:
        from huggingface_hub import hf_hub_download

        args.video = hf_hub_download("nielsr/video-demo", "eating_spaghetti.mp4", repo_type="dataset")
    os.makedirs(args.out, exist_ok=True)
    dev = auto_device()

    print("[1/4] scene graphs ...")
    dsg_parser = OpenVocabDSGParser(args.detector, args.clip, device=str(dev))
    pipe = SceneGraphPipeline(TSGParser(), dsg_parser, HSGBuilder(dsg_parser.clip, gamma_c=args.gamma_c),
                              min_keyframes=args.min_keyframes, max_keyframes=args.max_keyframes,
                              seconds_per_keyframe=1.0)
    frames, ts = pipe.keyframes(args.video)
    hsg, feats = pipe.annotate(frames, ts, args.caption)
    for t, (fr, g) in enumerate(zip(frames, hsg.dsg.frames)):
        draw(fr, g, os.path.join(args.out, f"keyframe_{t:02d}.jpg"))
    with open(os.path.join(args.out, "scene_graphs.json"), "w") as f:
        json.dump(hsg.to_dict(), f, indent=1)
    np.save(os.path.join(args.out, "dsg_features.npy"), feats)
    print(f"  keyframes: {len(frames)} at t={np.round(ts, 2).tolist()}")
    print(f"  TSG triplets: {hsg.tsg.graph.triplets()}")
    print(f"  TSG adverbs : {[n.label for n in hsg.tsg.graph.nodes if n.type == 'adverb']}")
    for t, g in enumerate(hsg.dsg.frames[:3]):
        print(f"  DSG frame {t}: objects={[n.label for n in g.nodes if n.type == 'object']} triplets={g.triplets()[:4]}")
    print(f"  temporal coref edges: {len(hsg.dsg.temporal_edges)}   cross-modal edges: "
          f"{[(hsg.tsg.graph.nodes[a].label, t, hsg.dsg.frames[t].nodes[j].label, round(s, 3)) for a, t, j, s in hsg.cross_edges]}")

    print("[2/4] host VLM + Finsta ...")
    vb = VocabBuilder()
    vb.update(hsg.tsg.graph, "tsg")
    for g in hsg.dsg.frames:
        vb.update(g, "dsg")
    vocab = vb.build(1, 1)
    host = build_host_from_cfg({"name": args.host, "kwargs": {"model_name": args.host_model}}).to(dev)
    small = dict(d_model=256, heads=8, tsg_layers=4, dsg_layers=4, hsg_layers=2)
    fcfg = FinstaConfig(vocab_size=len(vocab), feat_dim=feats.shape[1], **({} if args.paper_size else small))
    system = FinstaSystem(Finsta(fcfg), host).to(dev)
    init_label_embeddings(system.finsta, host, vocab)
    print(f"  host={args.host} ({count_parameters(host) / 1e6:.0f}M params, T/V/C = "
          f"{host.has_text}/{host.has_video}/{host.has_cross})  finsta={count_parameters(system.finsta) / 1e6:.1f}M")

    print("[3/4] forward pass (feature import, R-GTrm/STGD, OSC/PTC, TRS) ...")
    sample = build_sample(hsg, vocab, feats, AlignConfig())
    sel = np.linspace(0, len(frames) - 1, args.num_host_frames).round().astype(int)
    item = {"id": "demo", "caption": args.caption, "graphs": sample, "frames": frames[sel], "host_times": ts[sel]}
    batch = move_batch(Collator(feats.shape[1], host.preprocessor)([item]), dev)
    system.eval()
    with torch.no_grad():
        total, logs, fo = system(batch, stage=2, weights={"osc": 0.5, "ptc": 0.5, "trs": 0.2, "vla": 0.3})
    print("  losses:", {k: round(v, 4) for k, v in logs.items() if isinstance(v, float) and "/" not in k})
    hc = tuple(fo.hsg_cls.shape) if fo.hsg_cls is not None else "skipped (host has no cross-modal encoder)"
    print(f"  H^T {tuple(fo.tsg_cls.shape)}  H^D {tuple(fo.dsg_cls.shape)}  H^C {hc}")

    print("[4/4] object-level TSG -> DSG similarity (n = 0, i.e. node itself) ...")
    g = batch["graphs"]
    t_obj = torch.nonzero(g.tsg.ntype == 1, as_tuple=True)[0]
    d_obj = torch.nonzero(g.dsg.ntype == 1, as_tuple=True)[0]
    if len(t_obj) and len(d_obj):
        a = torch.nn.functional.normalize(fo.h_tsg[t_obj], dim=-1)
        c = torch.nn.functional.normalize(fo.h_dsg[d_obj], dim=-1)
        sim = (a @ c.T).cpu()
        t_lab = [vocab.itos[i] for i in g.tsg.label[t_obj].tolist()]
        d_lab = [vocab.itos[i] for i in g.dsg.label[d_obj].tolist()]
        d_frame = g.dsg.frame[d_obj].tolist()
        for i, lab in enumerate(t_lab):
            j = int(sim[i].argmax())
            print(f"  '{lab}' -> best DSG node '{d_lab[j]}' @frame {d_frame[j]} (cos={sim[i, j]:.3f})")
    print(f"outputs written to {args.out}")


if __name__ == "__main__":
    main()
