"""Two-stage post-training of a host VLM with Finsta (paper Sec. V-C, VI-A(4), App. C-B).

Stage 1 (warm-up): Finsta alone is trained with L_OSC + L_PTC on the SG-annotated pairs while the
host is frozen and only provides the imported first-layer features.
Stage 2 (joint):   Finsta keeps learning the alignment while the host is trained with
L_TRS (distillation of Finsta's features) plus its own objectives (L_VLA / L_MLM / LM), with the
linearly scheduled coefficients of Eq. 42.

Single process, multi-GPU (``accelerate launch``) and Apple-silicon (MPS) are supported.
"""
from __future__ import annotations

import json
import math
import os
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..config import save_config
from ..data.dataset import Collator, PostTrainDataset, move_batch
from ..data.graph_batch import AlignConfig
from ..hosts import build_host
from ..modeling.finsta import Finsta, FinstaConfig
from ..modeling.system import FinstaSystem, SystemConfig
from ..sg.vocab import LabelVocab
from ..utils.misc import count_parameters, seed_everything
from .schedule import LossWeights, linear, warmup_decay

DEFAULT_WEIGHTS = {"osc": [0.5, 0.15], "ptc": [0.5, 0.15], "trs": [0.2, 0.5], "vla": 0.3, "mlm": 0.3, "lm": 0.3,
                   "vtm": 0.3}


def _dtype(v):
    return getattr(torch, v) if isinstance(v, str) else v


def build_host_from_cfg(hcfg: Dict[str, Any]):
    kw = dict(hcfg.get("kwargs", {}))
    if "dtype" in kw:
        kw["dtype"] = _dtype(kw["dtype"])
    host = build_host(hcfg["name"], **kw)
    if hcfg.get("lora"):
        host.enable_lora(**hcfg["lora"])
    return host


def detect_feat_dim(sg_root: str) -> int:
    import glob

    for f in sorted(glob.glob(os.path.join(sg_root, "graphs", "*.json")))[:50]:
        with open(f) as fh:
            rec = json.load(fh)
        if rec.get("features"):
            return int(np.load(os.path.join(sg_root, rec["features"]), mmap_mode="r").shape[1])
    return 0


@torch.no_grad()
def init_label_embeddings(finsta: Finsta, host, vocab: LabelVocab, batch: int = 256, seed: int = 0) -> None:
    """Warm-start label embeddings from the host text encoder (random orthogonal map if dims differ)."""
    labels = vocab.itos[3:]
    if not labels:
        return
    embs = torch.cat([host.encode_text(labels[i:i + batch]).float().cpu() for i in range(0, len(labels), batch)])
    d = finsta.cfg.d_model
    if embs.shape[1] != d:
        g = torch.Generator().manual_seed(seed)
        q, _ = torch.linalg.qr(torch.randn(max(d, embs.shape[1]), max(d, embs.shape[1]), generator=g))
        embs = embs @ q[: embs.shape[1], :d]
    embs = torch.nn.functional.normalize(embs, dim=-1) * (0.02 * math.sqrt(d))
    finsta.node_embed.init_labels(embs, torch.arange(3, len(vocab)))


def build_system(cfg: Dict[str, Any], vocab: LabelVocab, feat_dim: int, host=None) -> FinstaSystem:
    fcfg = FinstaConfig.from_dict({**cfg.get("finsta", {}), "vocab_size": len(vocab), "feat_dim": feat_dim})
    finsta = Finsta(fcfg)
    host = host if host is not None else build_host_from_cfg(cfg["host"])
    scfg = cfg.get("system", {})
    system = FinstaSystem(finsta, host, SystemConfig(
        inject=scfg.get("inject", True), trs_lambdas=tuple(scfg.get("trs_lambdas", (0.3, 0.35, 0.35))),
        trs_normalize=scfg.get("trs_normalize", True), detach_teacher=scfg.get("detach_teacher", "tsg_dsg")))
    return system


def build_dataset(cfg: Dict[str, Any], vocab: LabelVocab, split: str = "train") -> PostTrainDataset:
    d = cfg["data"]
    ids = d.get(f"{split}_ids")
    if isinstance(ids, str):
        with open(ids) as f:
            ids = [line.strip() for line in f if line.strip()]
    acfg = AlignConfig(**{**cfg.get("align", {}),
                          "ptc_intervals": tuple(cfg.get("align", {}).get("ptc_intervals", (1, 2, 4)))})
    return PostTrainDataset(
        d["sg_root"], vocab, ids=ids, align_cfg=acfg, num_host_frames=d.get("num_host_frames", 8),
        use_temporal_coref=d.get("use_temporal_coref", True), use_cross_coref=d.get("use_cross_coref", True),
        node_drop_rate=d.get("node_drop_rate", 0.0), max_dsg_frames=d.get("max_dsg_frames"), seed=cfg.get("seed", 0))


def _optimizer(system: FinstaSystem, tcfg: Dict[str, Any], with_host: bool) -> torch.optim.Optimizer:
    groups = [{"params": [p for p in system.finsta_parameters() if p.requires_grad], "lr": tcfg.get("finsta_lr", 5e-3)}]
    if with_host:
        hp = [p for p in system.host.parameters() if p.requires_grad]
        if hp:
            groups.append({"params": hp, "lr": tcfg.get("host_lr", 1e-5)})
    for g in groups:
        g["initial_lr"] = g["lr"]
    return torch.optim.AdamW(groups, weight_decay=tcfg.get("weight_decay", 5e-3),
                             betas=tuple(tcfg.get("betas", (0.9, 0.98))))


def save_checkpoint(system: FinstaSystem, cfg: Dict[str, Any], out_dir: str, export_host: bool = True) -> None:
    os.makedirs(out_dir, exist_ok=True)
    torch.save({
        "finsta": system.finsta.state_dict(), "injector": system.injector.state_dict(),
        "transfer": system.transfer.state_dict(), "finsta_cfg": system.finsta.cfg.to_dict(), "config": cfg,
    }, os.path.join(out_dir, "finsta.pt"))
    if export_host:
        system.host.save_pretrained(os.path.join(out_dir, "host"))


def load_checkpoint(system: FinstaSystem, path: str, strict: bool = True) -> Dict[str, Any]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    system.finsta.load_state_dict(ck["finsta"], strict=strict)
    system.injector.load_state_dict(ck["injector"], strict=strict)
    system.transfer.load_state_dict(ck["transfer"], strict=strict)
    return ck


def run_posttraining(cfg: Dict[str, Any], host=None, max_steps: Optional[int] = None) -> Tuple[FinstaSystem, Dict]:
    from accelerate import Accelerator
    from accelerate.utils import DistributedDataParallelKwargs

    tcfg = cfg.get("train", {})
    acc = Accelerator(mixed_precision=tcfg.get("mixed_precision", "no"),
                      gradient_accumulation_steps=tcfg.get("grad_accum", 1),
                      kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)])
    seed_everything(cfg.get("seed", 42))
    out_dir = cfg.get("output_dir", "outputs/finsta")
    if acc.is_main_process:
        save_config(cfg, os.path.join(out_dir, "config.yaml"))
    vocab = LabelVocab.load(cfg["data"]["vocab"])
    feat_dim = cfg.get("finsta", {}).get("feat_dim") or detect_feat_dim(cfg["data"]["sg_root"])
    system = build_system(cfg, vocab, feat_dim, host)
    if tcfg.get("label_init", "host") == "host":
        system.host.to(acc.device)
        init_label_embeddings(system.finsta, system.host, vocab)
    if cfg.get("resume"):
        load_checkpoint(system, cfg["resume"], strict=False)
    acc.print(f"[finsta] params: finsta={count_parameters(system.finsta) / 1e6:.1f}M "
              f"inject+transfer={(count_parameters(system.injector) + count_parameters(system.transfer)) / 1e6:.1f}M "
              f"host={count_parameters(system.host) / 1e6:.1f}M | vocab={len(vocab)} feat_dim={feat_dim}")

    ds = build_dataset(cfg, vocab)
    dcfg = cfg["data"]
    loader = DataLoader(ds, batch_size=dcfg.get("batch_size", 8), shuffle=True, drop_last=len(ds) > dcfg.get("batch_size", 8),
                        num_workers=dcfg.get("num_workers", 0), collate_fn=Collator(feat_dim, system.host.preprocessor),
                        persistent_workers=dcfg.get("num_workers", 0) > 0)
    weights = LossWeights({**DEFAULT_WEIGHTS, **tcfg.get("loss_weights", {})})
    tau0, tau1 = tcfg.get("tau", [cfg.get("finsta", {}).get("tau_osc", 0.8), 0.3])
    e1, e2 = tcfg.get("stage1_epochs", 2), tcfg.get("stage2_epochs", 3)
    steps_per_epoch = math.ceil(len(loader) / acc.num_processes) if acc.num_processes > 1 else len(loader)
    total_all = max(1, (e1 + e2) * steps_per_epoch)
    log_path = os.path.join(out_dir, "log.jsonl")
    history: Dict[str, list] = {"stage1": [], "stage2": []}
    gstep = 0

    for stage, epochs in ((1, e1), (2, e2)):
        if epochs <= 0:
            continue
        if stage == 1:
            system.host.set_trainable("frozen")
        else:
            h = cfg["host"]
            if not getattr(system.host, "lora", False):
                system.host.set_trainable(h.get("trainable", "full"), h.get("patterns", ()))
        opt = _optimizer(system, tcfg, with_host=stage == 2)
        total = epochs * steps_per_epoch
        warm = int(tcfg.get("warmup_epochs", 1) * steps_per_epoch) if stage == 1 else int(tcfg.get("stage2_warmup_ratio", 0.1) * total)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: warmup_decay(s, warm, total, tcfg.get("lr_decay", "cosine")))
        model, opt_p, loader_p, sched_p = acc.prepare(system, opt, loader, sched)
        model.train()
        step = 0
        for ep in range(epochs):
            ds.set_epoch(ep + (0 if stage == 1 else e1))
            t0 = time.time()
            for batch in loader_p:
                prog = step / max(1, total - 1)
                w = weights(prog if stage == 2 else 0.0)
                if stage == 1:
                    w = {k: w[k] for k in ("osc", "ptc")}
                tau = linear(tau0, tau1, gstep / max(1, total_all - 1))
                acc.unwrap_model(model).finsta.set_temperature(tau, tau)
                batch = move_batch(batch, acc.device)
                with acc.accumulate(model):
                    loss, logs, _ = model(batch, stage=stage, weights=w)
                    acc.backward(loss)
                    if acc.sync_gradients and tcfg.get("grad_clip", 1.0):
                        acc.clip_grad_norm_(model.parameters(), tcfg.get("grad_clip", 1.0))
                    opt_p.step()
                    sched_p.step()
                    opt_p.zero_grad(set_to_none=True)
                logs.update(stage=stage, epoch=ep, step=step, tau=tau, lr=sched_p.get_last_lr()[0])
                history[f"stage{stage}"].append(logs)
                if step % tcfg.get("log_every", 10) == 0 and acc.is_main_process:
                    msg = " ".join(f"{k}={v:.4f}" for k, v in logs.items() if isinstance(v, float) and not k.endswith("n_terms"))
                    acc.print(f"[stage{stage} ep{ep} it{step}] {msg}")
                    with open(log_path, "a") as f:
                        f.write(json.dumps(logs) + "\n")
                step += 1
                gstep += 1
                if max_steps is not None and step >= max_steps:
                    break
            acc.print(f"[stage{stage}] epoch {ep} done in {time.time() - t0:.1f}s")
            if max_steps is not None and step >= max_steps:
                break
        system = acc.unwrap_model(model)
        if acc.is_main_process and tcfg.get("save", True):
            save_checkpoint(system, cfg, os.path.join(out_dir, f"stage{stage}"), export_host=stage == 2)
    acc.wait_for_everyone()
    return system, history
