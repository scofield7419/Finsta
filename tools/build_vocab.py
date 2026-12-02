#!/usr/bin/env python
"""Build the SG label vocabulary from the scene-graph directory.

The paper keeps TSG labels occurring >= 5 times and DSG labels occurring >= 500 times.

    python tools/build_vocab.py --sg-root data/sg/short --out data/sg/short/vocab.json
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from finsta.sg.vocab import build_vocab_from_dir  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sg-root", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--tsg-min-freq", type=int, default=5)
    ap.add_argument("--dsg-min-freq", type=int, default=500)
    ap.add_argument("--max-size", type=int, default=None)
    args = ap.parse_args()
    vocab, stats = build_vocab_from_dir(args.sg_root, args.tsg_min_freq, args.dsg_min_freq, args.max_size)
    out = args.out or os.path.join(args.sg_root, "vocab.json")
    vocab.save(out)
    print(json.dumps({"size": len(vocab), "kept_per_type": stats}, indent=1))
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
