#!/usr/bin/env python
"""Zero-shot evaluation of a (Finsta-enhanced) host VLM (cf. paper Table VII).

    # text-video retrieval (MSR-VTT 1k-A / DiDeMo / LSMDC in JSONL, see docs/DATA.md)
    python tools/eval_zeroshot.py retrieval --host clip4clip --model outputs/clip4clip/stage2/host \
        --ann data/eval/msrvtt_1ka.jsonl --frames 12

    # action recognition (Kinetics-400)
    python tools/eval_zeroshot.py classification --host xclip --model outputs/xclip/stage2/host \
        --ann data/eval/k400_val.jsonl --labels data/eval/k400_labels.txt

    # multiple-choice QA (MSR-VTT MC / LSMDC MC)
    python tools/eval_zeroshot.py mcqa --host clip4clip --model ... --ann data/eval/msrvtt_mc.jsonl

``--model`` accepts a hub id (raw backbone) or an exported Finsta-enhanced host directory, so the
same command gives the "VLM" and "Finsta-VLM" rows.
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from finsta.eval.runner import eval_classification, eval_multiple_choice, eval_retrieval  # noqa: E402
from finsta.hosts import build_host  # noqa: E402
from finsta.utils.misc import auto_device  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=["retrieval", "classification", "mcqa"])
    ap.add_argument("--host", default="clip4clip")
    ap.add_argument("--model", default=None, help="hub id or exported host directory")
    ap.add_argument("--ann", required=True)
    ap.add_argument("--labels", help="label list (one per line) for classification")
    ap.add_argument("--template", default="a video of a person {}.")
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--out", default=None, help="write metrics as JSON")
    args = ap.parse_args()

    kw = {"dtype": getattr(torch, args.dtype)}
    if args.model:
        kw["model_name"] = args.model
    if args.host == "clip4clip":
        kw["num_frames"] = args.frames
    host = build_host(args.host, **kw).to(auto_device()).eval()
    if args.task == "retrieval":
        res = eval_retrieval(host, args.ann, args.frames, args.limit)
    elif args.task == "classification":
        with open(args.labels) as f:
            labels = [line.strip() for line in f if line.strip()]
        res = eval_classification(host, args.ann, labels, args.template, args.frames, args.limit)
    else:
        res = eval_multiple_choice(host, args.ann, args.frames, args.limit)
    print(json.dumps(res, indent=1))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
