# Implementation notes

This page maps every component of the paper to the code and records the decisions taken where
the paper leaves room for interpretation. Equation numbers refer to the TPAMI / arXiv version
([arXiv:2406.19255](https://arxiv.org/abs/2406.19255)).

## 1. Paper ↔ code map

| Paper | What | Code |
|---|---|---|
| Sec. III-A | clustering-based keyframe extraction (10–50 keyframes, raw timestamps τ) | `finsta/sg/keyframes.py` |
| Sec. III-A | per-keyframe visual SG (detector → objects, relation classifier, attribute classifier) | `finsta/sg/dsg_parser.py` |
| Eq. 1 | temporal coreference edges, IoU > γᴰ between same-label objects of consecutive keyframes | `finsta/sg/tracking.py::build_temporal_coreference` |
| Eq. 2–4 | DSG = keyframe SGs + temporal edges | `finsta/sg/structures.py::DynamicSceneGraph` |
| Sec. III-B, Eq. 5–6 | TSG from a dependency parse (Schuster et al. rules) **+ adverbial-modifier (predicate attribute) nodes** | `finsta/sg/tsg_parser.py` |
| Eq. 7 | cross-modal score ½(CLIP(cᵀ,cᴰ) + CLIP(cᵀ,fᴰ)) > γᶜ, linked to the first occurrence only | `finsta/sg/hsg.py::HSGBuilder` |
| Eq. 8–10 | HSG = TSG as frame 0 + DSG frames 1..T + cross-modal edges | `finsta/data/graph_batch.py::merge_hsg` |
| Eq. 11–18 | GTrm: edge-aware multi-head graph attention, node & edge streams, Add&Norm, FFN | `finsta/modeling/layers.py::GraphAttention, GTrmLayer` |
| Eq. 19–27 | R-GTrm: per-frame GTrm whose query is gated with the predecessor's query (Eq. 23–24) | `finsta/modeling/layers.py::RGTrmLayer` |
| Sec. IV-B | DSG node init = [fᵢ ; emb(cᵢ) ; emb(τᵢ)] | `finsta/modeling/encoders.py::NodeEmbedding` |
| Eq. 28–29 | HSG R-GTrm initialised with the last-layer TSG / DSG node states | `finsta/modeling/finsta.py::Finsta.forward` |
| Eq. 30 | Gaussian kernel of the neighbour-normalised displacement of a tracked node | `finsta/modeling/encoders.py::motion_ratio`, `layers.py::STGDBlock.kernel` |
| Eq. 31–33 | STGD-GTrm Gaussian-kernel attention head, O_z, FFN, Add&Norm | `finsta/modeling/layers.py::STGDBlock` |
| Eq. 34–36 | three-way gated query fusion (previous frame / current / STGD) | `finsta/modeling/layers.py::RGTrmLayer._fuse` |
| App. A | n-order neighbourhood regions (3 for OSC, 4 for PTC) | `finsta/data/graph_batch.py::build_alignment_index` |
| Eq. 37–38 | high-order object-centred spatial contrast (OSC) | `finsta/modeling/alignment.py::structural_contrast` |
| Eq. 39–40, Fig. 5 | high-order predicate-centred temporal contrast (PTC) over tubes t:t+m | same function, PTC candidates in `build_alignment_index` |
| Sec. V-B, Fig. 6 | importing host first-layer features: H^{l0} ← X + R^{l1} | `finsta/modeling/system.py::FeatureInjector` |
| Eq. 41 | transfer (KD) loss on [CLS] features, λᵀ/λᴰ/λᶜ | `finsta/modeling/system.py::TransferHead` |
| Remark, Sec. V-B | hosts with absent encoders: drop the corresponding terms | `HostVLM.has_text / has_video / has_cross` |
| Eq. 42 | total objective with linearly scheduled coefficients | `finsta/modeling/system.py::FinstaSystem`, `finsta/engine/schedule.py` |
| Sec. V-C, App. C-B | warm-up (Finsta alone, OSC+PTC) then joint post-training | `finsta/engine/trainer.py::run_posttraining` |
| Sec. VI-A | hyper-parameters | `configs/finsta/paper.yaml`, `configs/posttrain/_short_videos.yaml` |
| Table VIII, App. D | ablations (see README) | config switches |

## 2. Decisions where the paper is under-specified

**Graph representation.** Relations are nodes (Fig. 2). Edges are typed and directed
(`subj`: subject→relation, `obj`: relation→object, `attr`: object→attribute,
`adv`: relation→adverb); message passing uses both directions with separate `*_rev` edge
types, plus self-loops. Every frame (and the TSG) has a virtual `[CLS]` node connected to all
nodes; its output is the instance-level representation required by Eq. 41 ("we take the
output representation of the `[CLS]` token"). Frame `[CLS]` nodes are temporally chained, so
they carry a recurrent frame summary; the TSG `[CLS]` precedes the first DSG `[CLS]` in the HSG.

**GTrm attention (Eq. 11, 14).** Per head, wᵢⱼ = softmaxⱼ(QᵢKⱼ/√dₖ) ⊙ Eᵢⱼ is a dₖ-vector;
the node message is Σⱼ wᵢⱼ ⊙ V hⱼ (Eq. 11 writes V hᵢ, which we read as the neighbour's value)
and the edge update is O_e ‖ₖ wᵢⱼ (Eq. 16). Eq. 18 adds the residual of the current layer.
The edge stream of the last HSG layer is dropped because its output is never consumed.

**R-GTrm recurrence (Eq. 23).** "Q^{t−1}" is the query of the node's *temporal predecessor*
(the node it is co-referred with in the previous keyframe). By default the fused query of the
predecessor is carried (`recurrent_query: true`), so one layer propagates information along the
whole track, as in a recurrent network; `false` uses the raw predecessor query (parallel
over frames). Nodes without a predecessor keep their own query. The gate is a scalar per
head, η = σ(w·(Q ⊙ K) + b). Temporal coreference is computed for objects (Eq. 1) and, by
default, propagated to attributes and relations whose owners/arguments are co-referred, so every
node type has a recurrent state.

**STGD-GTrm (Eq. 30–36).** κ is computed per node from the bounding-box centroid displacement
along its track, normalised by the displacement of its adjacent nodes (Eq. 30); nodes without
tracked neighbours are normalised by the mean displacement of the frame (camera-motion
reference). Each head owns dₖ learnable scales σᶻ, so κᵢᵏ ∈ ℝ^{dₖ} is a multi-scale Gaussian
embedding used as the key of Eq. 31: zᵢᵏ = Σⱼ softmaxⱼ(Q_{pred(i)}ᵏ·κⱼᵏ/√dₖ) V_{pred(j)}ᵏ over the
neighbourhood of i. The sum of Eq. 32 is read as this neighbourhood sum, giving one Z per node.
The resulting Zᵢ enters Eq. 34 for node i. Like Eq. 23, the fused query only modulates
attention weights, so it has an effect for nodes with more than one neighbour (always true with
the `[CLS]` node).

**HSG (Eq. 7).** Raw CLIP text–image cosines lie in ≈[0.15, 0.35], which makes γᶜ = 0.9
unreachable on a raw scale. `score_mode: softmax` (default) turns both CLIP terms into
matching probabilities (text–text: softmax over the video's DSG labels plus a "no match"
option; text–image: softmax over the caption's TSG labels plus a "no match" option).
`clipscore` (2.5·cos) and `cosine` are available. The visual evidence of a DSG object is
averaged over its track; the edge is attached to the first occurrence. Cross-modal edges become
the predecessors of the linked DSG track heads in the HSG recurrence.

**OSC / PTC (Eq. 37–40).** Regions are n-hop neighbourhoods (ignoring `[CLS]`) mean-pooled
over node states. Positives are candidates of the paired video with S > ρ (computed without
gradient); if an anchor has none, its most similar candidate is used (`fallback_argmax`).
The partition 𝒵 of a term (anchor i, group g) contains the candidates of group g of the paired
video and all candidates of the other videos in the batch. OSC groups are keyframes; PTC
groups are (t, m) pairs, where the tube of a DSG predicate follows the tracks of its region nodes
from t to t+m (m ∈ {1, 2, 4}). PTC anchors are the *dynamic* (verb) predicates of the TSG.
Terms are averaged rather than summed so that the loss scale does not depend on the batch
content. τ starts at 0.8 (paper) and is annealed linearly to 0.3 (our choice; the paper only
gives the initial value).

**Feature import (Sec. V-B).** The host's first-layer token states are mean-pooled onto TSG
nodes through character offsets; first-layer patch tokens of the host frame closest in time to
the keyframe are pooled inside each DSG node's box (after mapping the box through the host's
centre crop); multimodal token states, when available, are pooled the same way onto the HSG,
otherwise the instance-level first-layer multimodal feature is broadcast. A LayerNorm + linear
map projects each into Finsta's space.

**Transfer loss (Eq. 41).** A linear map on the host side projects Rᵀ/Rᴰₜ/Rᶜₜ into Finsta's
space; distances are squared L2 between L2-normalised vectors, averaged over frames.
TSG/DSG features are teachers (stop-gradient) because OSC/PTC shape them; the HSG term is
two-way (`detach_teacher: tsg_dsg`), which is what trains the HSG encoder. When the host has no
cross-modal encoder, the HSG encoder is skipped entirely.

**Training.** Stage 1 trains Finsta alone (host frozen, used for feature import) with OSC + PTC
for 2 epochs, learning rate warmed up over 1 epoch to 5e-3, AdamW (wd 5e-3, β = (0.9, 0.98)).
Stage 2 adds the host (its own learning rate) with L_TRS and its native objectives;
λ^OSC, λ^PTC go 0.5 → 0.15, λ^TRS 0.2 → 0.5, λ^VLA = λ^MLM = 0.3 (Eq. 42). For LVLM hosts the
captioning LM loss takes the place of the host objective (`lm`). Label embeddings are
warm-started from the host's text encoder.

**DSG parser.** The paper uses FasterRCNN + MOTIFS + an attribute classifier (VG labels). We
ship an open-vocabulary backend that runs anywhere (OWL-ViT detector over the VG-150 classes,
CLIP attribute classification, rule-based predicate proposals re-ranked by CLIP, CLIP crop
embeddings as fᵢ) and an importer for Scene-Graph-Benchmark.pytorch predictions to reproduce the
paper setting (`--dsg-backend sgb`).

**Model size.** With the reported hyper-parameters (d = 768, 8 heads, 12/12/6 layers) and an
FFN ratio of 4 on both the node and the edge stream, Finsta has ≈ 489M parameters
(≈ 216M with `ffn_ratio: 1.0`); the paper reports ≈ 87M additional parameters without
specifying the FFN widths. `configs/finsta/small.yaml` (d = 256, 4/4/2 layers) has ≈ 20M.
