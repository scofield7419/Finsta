"""Host VLM adapters.

=============  ============================  =====  =====  =====
name           default checkpoint            T      V      C
=============  ============================  =====  =====  =====
clip4clip      openai/clip-vit-base-patch32  yes    yes    no
xclip          microsoft/xclip-base-patch32  yes    yes    yes
video_llava    LanguageBind/Video-LLaVA-7B-hf yes*  yes    yes*
=============  ============================  =====  =====  =====

(*) for LVLMs the LLM serves as both text and cross-modal encoder.  Other VLMs from the paper
(HD-VILA, LF-VILA, Clover, VIOLET, UniVL, VideoCLIP, MCQ, All-in-one, InternVideo, Video-LLaMA,
Video-ChatGPT) live in their own repositories; subclass ``HostVLM`` as shown in
``docs/ADD_A_HOST.md`` (about 100 lines).
"""
from .base import HostOutputs, HostVLM


def build_host(name: str, **kwargs) -> HostVLM:
    """Build a host by short name, or by import path ``package.module:ClassName``."""
    if ":" in name:
        import importlib

        mod, cls = name.split(":")
        return getattr(importlib.import_module(mod), cls)(**kwargs)
    name = name.lower().replace("-", "_")
    if name in ("clip4clip", "clip"):
        from .clip4clip import CLIP4ClipHost

        return CLIP4ClipHost(**kwargs)
    if name in ("xclip", "x_clip"):
        from .xclip import XCLIPHost

        return XCLIPHost(**kwargs)
    if name in ("video_llava", "videollava"):
        from .video_llava import VideoLLaVAHost

        if isinstance(kwargs.get("dtype"), str):
            import torch

            kwargs["dtype"] = getattr(torch, kwargs["dtype"])
        return VideoLLaVAHost(**kwargs)
    raise ValueError(f"unknown host {name!r}")


__all__ = ["HostVLM", "HostOutputs", "build_host"]
