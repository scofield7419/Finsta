# Data preparation

Finsta needs scene-graph (SG) annotations **only for post-training** (a few tens of thousands of
video–text pairs). Downstream fine-tuning and inference use the enhanced host VLM alone, with the
host's own data pipeline.

## 1. Post-training corpora (paper Sec. VI-A(4), App. C-B, Table XI)

| Setting | Source | Pairs used | Avg. video | Avg. text |
|---|---|---|---|---|
| short videos (S-Vid) | WebVid-2.5M | 25K (1%) | 18.0 s | 12.0 tokens |
| short videos (S-Vid) | HD-VILA-100M | 25K (0.025%) | 13.4 s | 32.5 tokens |
| long-form (L-Vid, LF-VILA only) | LF-VILA-8M | 30K (0.375%) | 100.2 s | 307.9 tokens |

* **WebVid** — [m-bain/webvid](https://github.com/m-bain/webvid). The authors no longer
  distribute the videos; if you do not have a local copy, any short-clip caption corpus works the
  same way (the pipeline only needs `(video, caption)` pairs).
* **HD-VILA-100M** and **LF-VILA-8M** — metadata (YouTube ids, clip spans, transcripts) at
  [microsoft/XPretrain](https://github.com/microsoft/XPretrain); download the clips with the
  scripts provided there (yt-dlp + ffmpeg).

### 1.1 Build the annotation JSONL

Every tool consumes one JSON object per line:

```json
{"id": "webvid_1066674", "video": "/data/webvid/videos/000001_000050/1066674.mp4", "caption": "Woman quickly walks her dog on a leash."}
```

Optional `"start"` / `"end"` (seconds) cut a clip out of a longer video.

```bash
# 25K random WebVid pairs
python tools/data/make_jsonl.py --preset webvid --meta results_2M_train.csv \
    --video-root /data/webvid/videos --n 25000 --seed 0 --prefix webvid \
    --check-exists --out data/posttrain/webvid_25k.jsonl

# 25K HD-VILA clips: any CSV/JSONL with an id and a text column + a path template
python tools/data/make_jsonl.py --preset generic --meta hdvila_clips.jsonl \
    --id-col clip_id --caption-col text --path-template "{clip_id}.mp4" \
    --video-root /data/hdvila/clips --n 25000 --seed 0 --prefix hdvila \
    --check-exists --out data/posttrain/hdvila_25k.jsonl

cat data/posttrain/webvid_25k.jsonl data/posttrain/hdvila_25k.jsonl > data/posttrain/short_50k.jsonl
```

## 2. Scene-graph annotation

```bash
python tools/build_scene_graphs.py --ann data/posttrain/short_50k.jsonl --out data/sg/short
python tools/build_vocab.py --sg-root data/sg/short --tsg-min-freq 5 --dsg-min-freq 500
```

Per sample this runs: keyframe extraction (clustering, 10–50 keyframes, raw timestamps) → DSG
per keyframe → temporal coreference (IoU > γᴰ = 0.6) → TSG with adverbial-modifier nodes (spaCy)
→ HSG cross-modal edges (CLIP, γᶜ = 0.9). Useful options:

| option | default | meaning |
|---|---|---|
| `--dsg-backend` | `owl` | `owl`: OWL-ViT + CLIP (runs anywhere); `sgb`: import FasterRCNN+MOTIFS predictions |
| `--detector` | `google/owlvit-base-patch32` | any HF zero-shot detector, e.g. `google/owlv2-base-patch16-ensemble` |
| `--min-keyframes / --max-keyframes` | 10 / 50 | keyframe budget per video |
| `--gamma-d`, `--gamma-c` | 0.6, 0.9 | coreference thresholds (Fig. 10) |
| `--hsg-score` | `softmax` | calibration of the CLIP scores in Eq. 7 (see `docs/IMPLEMENTATION.md`) |
| `--no-adverbs` | off | original TSG definition (ablation) |
| `--shard k/n` | `0/1` | process every n-th sample (run n jobs in parallel) |
| `--skip-existing` | off | resume |

Throughput with the `owl` backend is roughly 1–3 s per video on a single GPU / Apple-silicon
laptop with 10 keyframes; use `--shard` to parallelise.

### Paper setting: FasterRCNN + MOTIFS

1. Extract keyframes only:
   `python tools/build_scene_graphs.py --ann ... --out data/sg/short --keyframes-only`
2. Run [Scene-Graph-Benchmark.pytorch](https://github.com/KaihuaTang/Scene-Graph-Benchmark.pytorch)
   in SGDet mode with a VG-trained FasterRCNN + MOTIFS checkpoint on the image folder
   `data/sg/short/keyframes/**` (its custom-image inference writes `custom_prediction.json` and
   `custom_data_info.json`).
3. Build the graphs from those predictions:
   ```bash
   python tools/build_scene_graphs.py --ann ... --out data/sg/short --dsg-backend sgb \
       --sgb-pred custom_prediction.json --sgb-info custom_data_info.json
   ```
   Check the box convention of your SGB version and pass `--sgb-box-mode resized` if boxes are in
   the resized resolution. CLIP crop embeddings are attached as region features fᵢ.

### Output layout

```
data/sg/short/
├── graphs/<id>.json        # HSG = TSG + DSG + cross-modal edges, keyframe paths & timestamps, caption
├── features/<id>.npy       # DSG node features f_i (float16)
├── keyframes/<id>/NNN.jpg  # keyframes; host-VLM frames are sampled from these during post-training
└── vocab.json              # tools/build_vocab.py
```

## 3. Synthetic data for smoke tests

```bash
python tools/make_toy_data.py --out data/toy --n 256
```

Moving coloured shapes with captions such as "an orange box slowly moves up while a purple kite
stays still" and oracle DSGs (exact boxes, tracks, relations). This is only meant to exercise the
pipeline end-to-end in minutes.

## 4. Downstream evaluation data

Fine-tuning on the 12 downstream datasets of the paper (K400, SSV2, YouCook2, MSR-VTT, MSVD,
LSMDC, DiDeMo, MSR-VTT-QA, MSVD-QA, TGIF-Frame, QuerYD, ActivityNet, How2QA, VIOLIN) is done with the
host's own code base and data preparation, starting from the exported enhanced weights
(`<output_dir>/stage2/host`). For zero-shot evaluation (Table VII) this repo ships
`tools/eval_zeroshot.py`, which reads:

```text
retrieval        {"video": ..., "caption": ...}
classification   {"video": ..., "label": ...}     + a label list (one per line)
multiple choice  {"video": ..., "options": [...], "answer": k}
```

Converters:

```bash
# MSR-VTT 1k-A (CLIP4Clip's MSRVTT_JSFUSION_test.csv)
python tools/data/make_jsonl.py --preset msrvtt1ka --meta MSRVTT_JSFUSION_test.csv \
    --video-root /data/msrvtt/videos --out data/eval/msrvtt_1ka.jsonl
# Kinetics-400 validation csv (label, youtube_id, time_start, time_end, split)
python tools/data/make_jsonl.py --preset k400 --meta kinetics400/validate.csv \
    --video-root /data/k400/val --check-exists --out data/eval/k400_val.jsonl
```
