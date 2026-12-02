<div align="center">

# Finsta: Enhancing Video-Language Representations with Structural Spatio-Temporal Alignment

**Hao Fei, Shengqiong Wu, Meishan Zhang, Min Zhang, Tat-Seng Chua, Shuicheng Yan**

*IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI), vol. 46, no. 12, pp. 7701–7719, 2024*

[![Paper](https://img.shields.io/badge/IEEE-TPAMI%202024-blue)](https://doi.org/10.1109/TPAMI.2024.3393452)
[![arXiv](https://img.shields.io/badge/arXiv-2406.19255-b31b1b)](https://arxiv.org/abs/2406.19255)
[![License](https://img.shields.io/badge/license-BSD--3--Clause-green)](LICENSE)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/pytorch-2.x-ee4c2c)

</div>

Finsta is a **plug-and-play post-training method** that enhances *existing, already pre-trained*
video-language models (VLMs) with **fine-grained structural spatio-temporal alignment**. Text and
video are represented as scene graphs (SGs); Finsta encodes them with graph Transformers that model
spatial structure, object tracking over time and motion, aligns them at the object level (spatial)
and at the predicate level (temporal), and finally **distills the aligned features into the host
VLM**. After post-training, the host is used exactly as before: no scene graphs and no Finsta module
are needed for fine-tuning or inference.

<p align="center"><img src="assets/framework.png" width="92%"></p>

This repository contains the complete system: scene-graph construction (TSG / DSG / HSG), the
Finsta encoders (GTrm, R-GTrm, STGD-GTrm), the OSC / PTC alignment objectives, feature import and
knowledge distillation into host VLMs, the two-stage post-training engine, adapters for host VLMs
used in the paper, zero-shot evaluation tools, data-preparation scripts and tests.

---

## Contents

- [Highlights](#highlights)
- [Method in brief](#method-in-brief)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Full pipeline](#full-pipeline)
- [Supported host VLMs](#supported-host-vlms)
- [Configuration and hyper-parameters](#configuration-and-hyper-parameters)
- [Ablations](#ablations)
- [Repository structure](#repository-structure)
- [Verified runs](#verified-runs)
- [Notes on this release](#notes-on-this-release)
- [Citation](#citation)

## Highlights

- **Three structured views of a video–text pair.** A textual SG (TSG) retrofitted with
  *adverbial-modifier* nodes for predicates ("quickly drink"), a dynamic SG (DSG) of keyframe SGs
  linked by *temporal coreference* edges (object tracking), and a holistic SG (HSG) that joins both
  through *cross-modal coreference* edges.
- **Graph Transformers for space and time.** GTrm for the TSG; the recurrent graph Transformer
  **R-GTrm** that gates each node's query with that of its tracked predecessor; and the
  spatial-temporal Gaussian differential graph Transformer **STGD-GTrm** that senses moving vs.
  stationary objects.
- **Fine-grained alignment without labels.** High-order object-centred spatial contrast (OSC) and
  high-order predicate-centred temporal contrast (PTC) between TSG and DSG regions.
- **Plug and play.** Host first-layer features are imported into Finsta (warm start), Finsta's
  aligned features are distilled back into the host (L_TRS); absent encoders are simply skipped.
  Post-training uses only 50K pairs (0.037% of HD-VILA's pre-training data in the paper).
- **Runs end to end on real models.** Built-in hosts: **CLIP4Clip**, **Video-LLaVA-7B** (LVLM, with
  LoRA) and **X-CLIP**; a ~100-line template covers the other backbones of the paper.

## Method in brief

| | |
|---|---|
| <img src="assets/hsg.png" width="100%"> | **Scene graphs (Sec. III).** Keyframes are selected by clustering (10–50 per video, raw timestamps kept). Each keyframe gets a visual SG; same-label objects of consecutive keyframes with IoU > γᴰ = 0.6 are linked (Eq. 1). The caption is parsed into a TSG with adverb nodes. TSG objects are linked to the first occurrence of their DSG counterparts when the CLIP score of Eq. 7 exceeds γᶜ = 0.9, forming the HSG. |
| <img src="assets/stgd.png" width="100%"> | **Encoders (Sec. IV).** GTrm (Eq. 11–18) updates node and edge states with edge-aware attention. R-GTrm (Eq. 19–27) runs GTrm on every keyframe and fuses each query with the query of the tracked node in the previous keyframe through a learned gate (Eq. 23). STGD-GTrm (Eq. 30–36) adds a Gaussian-kernel attention over neighbour-normalised displacements so that moving and stationary objects are told apart. The HSG R-GTrm is initialised from the TSG / DSG outputs (Eq. 29). |
| <img src="assets/ptc.png" width="100%"> | **Alignment (Sec. V-A).** OSC contrasts n-order TSG regions centred on objects with DSG object regions of every keyframe (Eq. 37–38); PTC contrasts TSG regions centred on dynamic predicates with DSG predicate regions tracked over temporal intervals t:t+m (Eq. 39–40). Positives are discovered with confidence thresholds ρ. |
| <img src="assets/register.png" width="100%"> | **Registration into a host VLM (Sec. V-B).** The host's first-layer text / video / multimodal representations initialise Finsta's TSG / DSG / HSG nodes (H⁰ ← X + R^{l1}); Finsta's [CLS] features are distilled into the host's instance-level outputs (L_TRS, Eq. 41). Training: Finsta warm-up with OSC + PTC, then joint post-training with Eq. 42. |

A line-by-line map from equations to code, and the decisions taken where the paper leaves details
open, are in [docs/IMPLEMENTATION.md](docs/IMPLEMENTATION.md).

## Installation

```bash
git clone https://github.com/scofield7419/Finsta.git
cd Finsta
conda create -n finsta python=3.11 -y
conda activate finsta
# install the PyTorch build matching your CUDA first, e.g.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

Optional: `pip install -e .` to import `finsta` from anywhere. `peft` (in `requirements.txt`) is only
needed for LoRA post-training of LVLM hosts. All pretrained models are pulled from the Hugging Face
Hub on first use (public, ungated checkpoints).

## Quick start

**1. End-to-end demo on a real video** (keyframes → DSG with OWL-ViT + CLIP → TSG → HSG → Finsta
forward pass with a CLIP4Clip host, including feature import, OSC/PTC and the transfer loss):

```bash
python tools/demo.py --out outputs/demo                       # downloads a short demo clip
python tools/demo.py --video my.mp4 --caption "a man quickly drinks coffee and hastily sits down on a bench"
python tools/demo.py --host xclip --host-model microsoft/xclip-base-patch32 --paper-size
```

It writes the keyframes with DSG boxes, `scene_graphs.json`, and prints the TSG triplets, adverb
nodes, DSG triplets, temporal / cross-modal edges and all loss terms.

**2. Two-stage post-training in minutes on synthetic data** (moving shapes with oracle DSGs):

```bash
python tools/make_toy_data.py --out data/toy --n 256
python tools/posttrain.py --config configs/posttrain/toy_clip4clip.yaml
python tools/eval_zeroshot.py retrieval --host clip4clip \
    --model outputs/toy-clip4clip/stage2/host --ann data/toy/annotations.jsonl --frames 4
```

**3. Tests** (tiny random models, CPU, < 1 min): `python -m pytest -q`

## Full pipeline

```text
(video, caption) pairs ──► tools/build_scene_graphs.py ──► tools/build_vocab.py ──► tools/posttrain.py ──► <out>/stage2/host
                              keyframes, DSG, TSG, HSG        label vocabulary         stage 1 + stage 2      enhanced host VLM
```

**Step 1 — post-training pairs.** The paper uses 25K WebVid-2.5M + 25K HD-VILA-100M pairs for
normal videos and 30K LF-VILA-8M pairs for long-form videos. Build a JSONL with
`{"id", "video", "caption"}` per line; see [docs/DATA.md](docs/DATA.md) for converters and sampling.

**Step 2 — scene graphs.**

```bash
python tools/build_scene_graphs.py --ann data/posttrain/short_50k.jsonl --out data/sg/short   # add --shard k/n to parallelise
python tools/build_vocab.py --sg-root data/sg/short --tsg-min-freq 5 --dsg-min-freq 500
```

The default DSG backend (OWL-ViT detector over the Visual Genome VG-150 classes, CLIP attributes,
CLIP-reranked predicate proposals) runs on any GPU or CPU. To reproduce the paper's parser
(FasterRCNN + MOTIFS), extract keyframes with `--keyframes-only`, run
[Scene-Graph-Benchmark.pytorch](https://github.com/KaihuaTang/Scene-Graph-Benchmark.pytorch) on
them and import its predictions with `--dsg-backend sgb` ([docs/DATA.md](docs/DATA.md)).

**Step 3 — post-training.**

```bash
# single GPU
python tools/posttrain.py --config configs/posttrain/clip4clip_short.yaml
# multi-GPU (the paper used 16 A100s and a total batch size of 300)
accelerate launch --num_processes 8 tools/posttrain.py --config configs/posttrain/xclip_short.yaml data.batch_size=38
# LVLM host with LoRA
accelerate launch --num_processes 8 tools/posttrain.py --config configs/posttrain/video_llava_short.yaml
```

Any config entry can be overridden on the command line (`key.sub=value`). Stage 1 trains Finsta
alone (host frozen, used for feature import); stage 2 trains both with L_OSC + L_PTC + L_TRS + the
host's own objectives. Checkpoints: `<output_dir>/stage{1,2}/finsta.pt`; the enhanced host is
exported to `<output_dir>/stage2/host` in its native Hugging Face format.

**Step 4 — downstream use.** Fine-tune / evaluate the exported host with its original code base
(as in the paper, Finsta is not used after post-training). For the zero-shot protocol of Table VII:

```bash
python tools/eval_zeroshot.py retrieval      --host clip4clip --model <host dir or hub id> --ann msrvtt_1ka.jsonl --frames 12
python tools/eval_zeroshot.py classification --host xclip     --model <...> --ann k400_val.jsonl --labels k400_labels.txt
python tools/eval_zeroshot.py mcqa           --host clip4clip --model <...> --ann msrvtt_mc.jsonl
```

Running the same command with the raw hub id and with the exported directory gives the "VLM" and
"Finsta-VLM" rows. LVLM hosts additionally expose `host.generate(frames, question)` for captioning
and open-ended QA.

## Supported host VLMs

Finsta needs, for each encoder the host has, its first-layer representations and its
instance-level output (see [docs/ADD_A_HOST.md](docs/ADD_A_HOST.md)).

| Host | Encoders (T / V / C) | In the paper | Adapter | Default checkpoint |
|---|:-:|:-:|---|---|
| CLIP4Clip | ✓ / ✓ / ✗ | ✓ | `clip4clip` | `openai/clip-vit-base-patch32`, `Searchium-ai/clip4clip-webvid150k`; official checkpoints via `tools/convert_clip4clip_checkpoint.py` |
| Video-LLaVA | ✓* / ✓ / ✓* | ✓ (LVLM) | `video_llava` | `LanguageBind/Video-LLaVA-7B-hf` (LoRA, gradient checkpointing) |
| X-CLIP | ✓ / ✓ / ✓ | – | `xclip` | `microsoft/xclip-base-patch32` |
| UniVL, VIOLET, MCQ, HD-VILA, Clover, LF-VILA, InternVideo | ✓ / ✓ / ✓ | ✓ | template | official repositories |
| VideoCLIP | ✓ / ✓ / ✗ | ✓ | template | official repository |
| All-in-one | ✗ / ✗ / ✓ | ✓ | template | official repository |
| Video-LLaMA, Video-ChatGPT | ✓* / ✓ / ✓* | ✓ (LVLM) | follow `video_llava` | official repositories |

(*) In LVLMs the LLM serves as both the text and the cross-modal encoder. Custom hosts are
selected with `host.name: package.module:ClassName`.

## Configuration and hyper-parameters

Paper values (Sec. VI-A) are the defaults in `configs/finsta/paper.yaml` and
`configs/posttrain/_short_videos.yaml`.

| Paper | Value | Config key |
|---|---|---|
| layers of GTrm / R-GTrm (DSG) / R-GTrm (HSG) | 12 / 12 / 6 | `finsta.tsg_layers / dsg_layers / hsg_layers` |
| heads, hidden size | 8, 768 | `finsta.heads`, `finsta.d_model` |
| τᵒ, τᵖ (initial) | 0.8 | `finsta.tau_osc / tau_ptc`, schedule `train.tau` |
| ρᵒ, ρᵖ | 0.7, 0.6 | `finsta.rho_osc / rho_ptc` |
| n-order neighbourhood OSC / PTC | 3 / 4 | `align.osc_order / ptc_order` |
| γᴰ, γᶜ | 0.6, 0.9 | `--gamma-d`, `--gamma-c` of `build_scene_graphs.py` |
| λᵀ, λᴰ, λᶜ | video→text 0.2/0.5/0.3 · VL co-comprehension 0.3/0.35/0.35 · text→video 0.35/0.3/0.35 | `system.trs_lambdas` |
| λ^OSC, λ^PTC | 0.5 → 0.15 (linear) | `train.loss_weights.osc / ptc` |
| λ^TRS | 0.2 → 0.5 (linear) | `train.loss_weights.trs` |
| λ^VLA, λ^MLM | 0.3 | `train.loss_weights.vla / mlm` (`lm` for LVLMs) |
| warm-up of Finsta alone | 2 epochs | `train.stage1_epochs` |
| optimiser | AdamW, wd 5e-3, β (0.9, 0.98), lr warmed up for 1 epoch to 5e-3 | `train.*` |
| keyframes per video | 10–50 | `--min-keyframes / --max-keyframes` |

`configs/finsta/small.yaml` (d = 256, 4/4/2 layers, ≈ 20M parameters) is convenient for quick
experiments; see [docs/IMPLEMENTATION.md](docs/IMPLEMENTATION.md) for parameter counts.

## Ablations

Every row of the paper's ablation (Table VIII) and the robustness studies (App. D) is a switch:

| Ablation | Switch |
|---|---|
| w/o adverbial-modifier nodes in TSG | `align.drop_adverbs=true` (or build SGs with `--no-adverbs`) |
| w/o temporal coreference edges (DSG) | `data.use_temporal_coref=false` |
| w/o cross-modal coreference edges (HSG) | `data.use_cross_coref=false` |
| GTrm → GAT for the TSG | `finsta.tsg_encoder=gat` |
| R-GTrm → RGNN for DSG / HSG | `finsta.dsg_encoder=rgnn finsta.hsg_encoder=rgnn` |
| w/o STGD-GTrm | `finsta.use_stgd=false` |
| w/o L_OSC / w/o L_PTC | `train.loss_weights.osc=0` / `train.loss_weights.ptc=0` |
| first-order instead of high-order regions | `align.osc_order=1 align.ptc_order=1` |
| incomplete SG annotations (10/30/50% nodes dropped) | `data.node_drop_rate=0.1` |
| without one of the host encoders (Fig. 15) | e.g. `system.trs_lambdas=[0,0.5,0.5]`, `system.inject=false` |
| γᴰ, γᶜ, n, ρ sweeps (Fig. 10–12) | `--gamma-d`, `--gamma-c`, `align.*_order`, `finsta.rho_*` |
| post-training data amount (Fig. 13) | `data.train_ids=<id list file>` |

## Repository structure

```text
finsta/
├── sg/              scene graphs: structures, TSG parser (+adverbs), keyframes, DSG backends,
│                    temporal coreference, HSG builder, end-to-end pipeline, vocabulary
├── data/            graph tensorisation & batching, high-order regions, post-training dataset,
│                    video I/O, synthetic toy data
├── modeling/        GTrm / R-GTrm / STGD-GTrm layers, SG encoders, OSC/PTC, Finsta module,
│                    feature import + transfer (FinstaSystem)
├── hosts/           HostVLM interface and adapters (CLIP4Clip, X-CLIP, Video-LLaVA)
├── engine/          two-stage post-training loop (accelerate), schedules
└── eval/            zero-shot retrieval / classification / multiple-choice QA
tools/               demo, build_scene_graphs, build_vocab, posttrain, eval_zeroshot,
                     make_toy_data, convert_clip4clip_checkpoint, data/make_jsonl
configs/             finsta/{paper,small}.yaml, posttrain/*.yaml
docs/                IMPLEMENTATION.md, DATA.md, ADD_A_HOST.md
tests/               unit and integration tests
```

## Verified runs

The release was checked end to end with real pretrained checkpoints on a single NVIDIA TITAN RTX
(24 GB; PyTorch 2.8, transformers 5.25). These are functional checks; no post-training at the
paper's scale was run.

| Check | Models | Outcome |
|---|---|---|
| unit / integration tests (27) | tiny random models | all pass (also on CPU) |
| real-video demo | DSG: OWL-ViT B/32 + CLIP B/32; host: CLIP4Clip (WebVid-150k) | 10 keyframes; TSG with the adverb node "slowly"; temporal and cross-modal edges; OSC, PTC, TRS (T, D) computed |
| real-video demo, paper-size Finsta (12/12/6 layers, d = 768, 482M) | host: X-CLIP B/32 (T/V/C) | all three TRS terms (T, D, C) computed |
| `build_scene_graphs.py` → `build_vocab.py` → `posttrain.py` | CLIP4Clip host on the real-video scene graphs | both stages complete, enhanced host exported |
| two-stage post-training on synthetic data | CLIP4Clip; X-CLIP; paper-size Finsta with CLIP4Clip | complete |
| `eval_zeroshot.py retrieval` | raw and exported CLIP4Clip | metrics written |
| LVLM host | Video-LLaVA-7B (bf16, gradient checkpointing) | forward with feature import, OSC/PTC, TRS (T, D, C) and LM loss in 4.7 s; generation; one LoRA training step at 16.9 GiB peak memory |

## Notes on this release

- This repository is a clean re-implementation of Finsta. We do **not** release post-trained
  checkpoints; the numbers reported in the paper were obtained with the original internal code,
  scene-graph parser (FasterRCNN + MOTIFS) and compute (16 A100 GPUs). Post-training at the paper's
  scale requires the WebVid / HD-VILA / LF-VILA subsets described in [docs/DATA.md](docs/DATA.md).
- Where the paper leaves implementation details open (e.g. calibration of the CLIP score in Eq. 7,
  the exact form of the STGD attention head, temperature annealing), our choices are documented
  in [docs/IMPLEMENTATION.md](docs/IMPLEMENTATION.md).

## Citation

If you find this work useful, please cite:

```bibtex
@article{fei2024finsta,
  title   = {Enhancing Video-Language Representations with Structural Spatio-Temporal Alignment},
  author  = {Fei, Hao and Wu, Shengqiong and Zhang, Meishan and Zhang, Min and Chua, Tat-Seng and Yan, Shuicheng},
  journal = {IEEE Transactions on Pattern Analysis and Machine Intelligence},
  volume  = {46},
  number  = {12},
  pages   = {7701--7719},
  year    = {2024},
  doi     = {10.1109/TPAMI.2024.3393452}
}
```

## Acknowledgements

This project builds on [Hugging Face Transformers](https://github.com/huggingface/transformers),
[CLIP](https://github.com/openai/CLIP), [OWL-ViT](https://huggingface.co/google/owlvit-base-patch32),
[spaCy](https://spacy.io), [Scene-Graph-Benchmark.pytorch](https://github.com/KaihuaTang/Scene-Graph-Benchmark.pytorch),
and the host VLMs [CLIP4Clip](https://github.com/ArrowLuo/CLIP4Clip),
[Video-LLaVA](https://github.com/PKU-YuanGroup/Video-LLaVA) and [X-CLIP](https://github.com/microsoft/VideoX).
We thank their authors for releasing their code and models.

## License

Released under the [BSD 3-Clause License](LICENSE).
