#!/usr/bin/env python
"""Annotate (video, text) pairs with TSG / DSG / HSG for Finsta post-training.

Input: JSONL with ``{"id", "video", "caption"[, "start", "end"]}`` per line.

Examples
--------
# open-vocabulary DSG backend (OWL-ViT + CLIP), runs on GPU / Apple silicon / CPU
python tools/build_scene_graphs.py --ann data/posttrain/webvid_hdvila_50k.jsonl --out data/sg/short

# paper setting (FasterRCNN + MOTIFS from Scene-Graph-Benchmark.pytorch):
python tools/build_scene_graphs.py --ann ... --out data/sg/short --keyframes-only        # 1) keyframes
#   2) run SGB SGDet on data/sg/short/keyframes (see docs/DATA.md)
python tools/build_scene_graphs.py --ann ... --out data/sg/short --dsg-backend sgb \
    --sgb-pred custom_prediction.json --sgb-info custom_data_info.json                   # 3) graphs

Sharding for clusters: ``--shard 3/16`` processes every 16th sample starting at index 3.
"""
import argparse
import json
import os
import sys
import traceback

import numpy as np
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from finsta.sg.dsg_parser import OpenVocabDSGParser, SGBenchmarkDSGParser, attach_clip_features  # noqa: E402
from finsta.sg.hsg import HSGBuilder  # noqa: E402
from finsta.sg.pipeline import SceneGraphPipeline, save_sample  # noqa: E402
from finsta.sg.structures import DynamicSceneGraph  # noqa: E402
from finsta.sg.tracking import build_temporal_coreference  # noqa: E402
from finsta.sg.tsg_parser import TSGParser  # noqa: E402
from finsta.utils.misc import iter_jsonl  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ann", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dsg-backend", default="owl", choices=["owl", "sgb"])
    ap.add_argument("--detector", default="google/owlvit-base-patch32")
    ap.add_argument("--clip", default="openai/clip-vit-base-patch32")
    ap.add_argument("--spacy", default="en_core_web_sm")
    ap.add_argument("--device", default=None)
    ap.add_argument("--sample-fps", type=float, default=2.0)
    ap.add_argument("--min-keyframes", type=int, default=10)
    ap.add_argument("--max-keyframes", type=int, default=50)
    ap.add_argument("--seconds-per-keyframe", type=float, default=2.0)
    ap.add_argument("--gamma-d", type=float, default=0.6, help="IoU threshold of temporal coreference (Eq. 1)")
    ap.add_argument("--gamma-c", type=float, default=0.9, help="threshold of cross-modal coreference (Eq. 7)")
    ap.add_argument("--hsg-score", default="softmax", choices=["softmax", "clipscore", "cosine"])
    ap.add_argument("--max-objects", type=int, default=10)
    ap.add_argument("--max-relations", type=int, default=12)
    ap.add_argument("--det-threshold", type=float, default=0.1)
    ap.add_argument("--no-adverbs", action="store_true", help="original TSG definition (ablation)")
    ap.add_argument("--keyframes-only", action="store_true")
    ap.add_argument("--sgb-pred")
    ap.add_argument("--sgb-info")
    ap.add_argument("--sgb-box-mode", default="abs", choices=["abs", "resized"])
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    k, n = (int(x) for x in args.shard.split("/"))
    rows = [r for i, r in enumerate(iter_jsonl(args.ann)) if i % n == k]
    os.makedirs(args.out, exist_ok=True)
    tsg = TSGParser(args.spacy, keep_adverbs=not args.no_adverbs)

    if args.keyframes_only:
        pipe = SceneGraphPipeline(tsg, None, None, args.sample_fps, args.min_keyframes, args.max_keyframes,
                                  args.seconds_per_keyframe)
        for r in tqdm(rows, desc="keyframes"):
            d = os.path.join(args.out, "keyframes", r["id"])
            if args.skip_existing and os.path.isdir(d):
                continue
            try:
                frames, ts = pipe.keyframes(r["video"], r.get("start"), r.get("end"))
            except Exception:
                traceback.print_exc()
                continue
            os.makedirs(d, exist_ok=True)
            for j, fr in enumerate(frames):
                Image.fromarray(fr).save(os.path.join(d, f"{j:03d}.jpg"), quality=92)
            with open(os.path.join(d, "times.json"), "w") as f:
                json.dump([float(t) for t in ts], f)
        return

    if args.dsg_backend == "owl":
        dsg = OpenVocabDSGParser(args.detector, args.clip, device=args.device, det_threshold=args.det_threshold,
                                 max_objects=args.max_objects, max_relations=args.max_relations)
        clip = dsg.clip
    else:
        dsg = SGBenchmarkDSGParser(args.sgb_pred, args.sgb_info, box_mode=args.sgb_box_mode,
                                   max_objects=args.max_objects, max_relations=args.max_relations)
        from finsta.sg.clip_scorer import ClipScorer

        clip = ClipScorer(args.clip, device=args.device)
    hsg = HSGBuilder(clip, gamma_c=args.gamma_c, score_mode=args.hsg_score)
    pipe = SceneGraphPipeline(tsg, dsg, hsg, args.sample_fps, args.min_keyframes, args.max_keyframes,
                              args.seconds_per_keyframe, gamma_d=args.gamma_d,
                              features_in_clip_space=args.dsg_backend == "owl")
    ok = 0
    for r in tqdm(rows, desc="scene graphs"):
        if args.skip_existing and os.path.exists(os.path.join(args.out, "graphs", f"{r['id']}.json")):
            continue
        try:
            if args.dsg_backend == "owl":
                pipe.process(r["id"], r["video"], r["caption"], args.out, r.get("start"), r.get("end"))
            else:
                d = os.path.join(args.out, "keyframes", r["id"])
                files = sorted(f for f in os.listdir(d) if f.endswith(".jpg"))
                frames = [np.asarray(Image.open(os.path.join(d, f)).convert("RGB")) for f in files]
                with open(os.path.join(d, "times.json")) as f:
                    ts = json.load(f)
                graphs = dsg.parse_files([os.path.join(d, f) for f in files], [fr.shape[:2] for fr in frames])
                for g, t in zip(graphs, ts):
                    g.timestamp = float(t)
                feats = attach_clip_features(graphs, frames, clip)
                dg = DynamicSceneGraph(graphs, build_temporal_coreference(graphs, args.gamma_d),
                                       image_size=frames[0].shape[:2], feature_dim=feats.shape[1])
                h = hsg.build(tsg.parse(r["caption"]), dg, frames=frames, features=feats)
                save_sample(args.out, r["id"], h, feats, frames, ts, video=r["video"], caption=r["caption"])
            ok += 1
        except Exception:
            print(f"[warn] failed on {r['id']}", file=sys.stderr)
            traceback.print_exc()
    print(f"done: {ok}/{len(rows)} samples -> {args.out}")


if __name__ == "__main__":
    main()
