#!/usr/bin/env python
"""Create the synthetic moving-shapes post-training set (oracle DSGs, parsed TSGs) and its vocab.

    python tools/make_toy_data.py --out data/toy --n 256
    python tools/posttrain.py --config configs/posttrain/toy_clip4clip.yaml
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from finsta.data.toy import write_toy_dataset  # noqa: E402
from finsta.sg.vocab import build_vocab_from_dir  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/toy")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-videos", action="store_true")
    args = ap.parse_args()
    write_toy_dataset(args.out, n=args.n, num_frames=args.frames, seed=args.seed, write_videos=not args.no_videos)
    vocab, stats = build_vocab_from_dir(args.out, 1, 1)
    vocab.save(os.path.join(args.out, "vocab.json"))
    print(f"{args.n} samples -> {args.out}; vocab size {len(vocab)} {stats}")


if __name__ == "__main__":
    main()
