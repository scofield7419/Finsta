#!/usr/bin/env python
"""Convert dataset metadata (CSV / TSV / JSON / JSONL) into Finsta JSONL files, with optional
random sub-sampling (the paper post-trains on 25K WebVid + 25K HD-VILA pairs, or 30K LF-VILA pairs).

Presets
-------
webvid      results_2M_train.csv  (videoid, contentUrl, duration, page_dir, name)
            -> {"id": "webvid_<videoid>", "video": <root>/<page_dir>/<videoid>.mp4, "caption": name}
msrvtt1ka   MSRVTT_JSFUSION_test.csv (key, vid_key, video_id, sentence) -> retrieval file
k400        kinetics400 val.csv (label, youtube_id, time_start, time_end, split) -> classification file
generic     any table: choose columns with --id-col / --caption-col / --video-col or --path-template

Examples
--------
python tools/data/make_jsonl.py --preset webvid --meta results_2M_train.csv --video-root /data/webvid \
    --n 25000 --seed 0 --prefix webvid --out data/posttrain/webvid_25k.jsonl
python tools/data/make_jsonl.py --preset generic --meta hdvila_clips.jsonl --id-col clip_id \
    --caption-col text --path-template "{clip_id}.mp4" --video-root /data/hdvila/clips \
    --n 25000 --prefix hdvila --out data/posttrain/hdvila_25k.jsonl
cat data/posttrain/webvid_25k.jsonl data/posttrain/hdvila_25k.jsonl > data/posttrain/short_50k.jsonl
"""
import argparse
import csv
import json
import os
import random
import sys

PRESETS = {
    "webvid": dict(id_col="videoid", caption_col="name", path_template="{page_dir}/{videoid}.mp4"),
    "msrvtt1ka": dict(id_col="video_id", caption_col="sentence", path_template="{video_id}.mp4"),
    "k400": dict(id_col="youtube_id", label_col="label",
                 path_template="{label}/{youtube_id}_{time_start:06d}_{time_end:06d}.mp4"),
    "generic": dict(),
}


def read_table(path):
    if path.endswith(".jsonl"):
        with open(path) as f:
            return [json.loads(x) for x in f if x.strip()]
    if path.endswith(".json"):
        with open(path) as f:
            data = json.load(f)
        return data if isinstance(data, list) else list(data.values())
    delim = "\t" if path.endswith(".tsv") else ","
    with open(path, newline="") as f:
        return list(csv.DictReader(f, delimiter=delim))


def _fmt(template, row):
    vals = {}
    for k, v in row.items():
        try:
            vals[k] = int(v) if isinstance(v, str) and v.lstrip("-").isdigit() else v
        except ValueError:
            vals[k] = v
    return template.format(**vals)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", default="generic", choices=list(PRESETS))
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--video-root", default="")
    ap.add_argument("--id-col")
    ap.add_argument("--caption-col")
    ap.add_argument("--label-col")
    ap.add_argument("--video-col")
    ap.add_argument("--start-col")
    ap.add_argument("--end-col")
    ap.add_argument("--path-template")
    ap.add_argument("--prefix", default="")
    ap.add_argument("--n", type=int, default=None, help="random sub-sample size")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check-exists", action="store_true")
    args = ap.parse_args()
    p = dict(PRESETS[args.preset])
    for k in ("id_col", "caption_col", "label_col", "video_col", "path_template"):
        if getattr(args, k) is not None:
            p[k] = getattr(args, k)

    rows = read_table(args.meta)
    if args.n is not None and args.n < len(rows):
        rows = random.Random(args.seed).sample(rows, args.n)
    out, missing = [], 0
    for i, r in enumerate(rows):
        rid = str(r[p["id_col"]]) if p.get("id_col") else str(i)
        if p.get("video_col"):
            video = r[p["video_col"]]
        else:
            video = _fmt(p.get("path_template", "{" + p["id_col"] + "}.mp4"), r)
        video = os.path.join(args.video_root, video) if args.video_root else video
        if args.check_exists and not os.path.exists(video):
            missing += 1
            continue
        rec = {"id": f"{args.prefix}_{rid}" if args.prefix else rid, "video": video}
        if p.get("caption_col"):
            rec["caption"] = r[p["caption_col"]]
        if p.get("label_col"):
            rec["label"] = r[p["label_col"]]
        if args.start_col:
            rec["start"] = float(r[args.start_col])
        if args.end_col:
            rec["end"] = float(r[args.end_col])
        out.append(rec)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        for rec in out:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"wrote {len(out)} rows -> {args.out}" + (f" ({missing} missing videos skipped)" if missing else ""),
          file=sys.stderr)


if __name__ == "__main__":
    main()
