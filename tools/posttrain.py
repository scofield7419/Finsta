#!/usr/bin/env python
"""Post-train a host VLM with Finsta.

    python tools/posttrain.py --config configs/posttrain/clip4clip_short.yaml
    accelerate launch --num_processes 8 tools/posttrain.py --config configs/posttrain/xclip_short.yaml \
        train.stage2_epochs=5 data.batch_size=32

Any config entry can be overridden with ``key.sub=value``.  The enhanced host is exported to
``<output_dir>/stage2/host`` (HF ``save_pretrained`` format) and can be fine-tuned / evaluated with
the host's original code base, without Finsta or scene graphs.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from finsta.config import load_config  # noqa: E402
from finsta.engine.trainer import run_posttraining  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--max-steps", type=int, default=None, help="debug: stop each stage after N steps")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    run_posttraining(cfg, max_steps=args.max_steps)


if __name__ == "__main__":
    main()
