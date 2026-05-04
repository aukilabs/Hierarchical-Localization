"""Select inference device for hloc (CUDA, MPS on Apple Silicon, or CPU).

Override with env ``HLOC_DEVICE`` = ``cuda`` | ``mps`` | ``cpu`` (case-insensitive).
See discussion in https://github.com/cvg/LightGlue/issues (MPS in user scripts) and
https://github.com/cvg/Hierarchical-Localization/issues/491 (OpenMP / workers on Mac).
"""

from __future__ import annotations

import os
from contextlib import contextmanager

import torch

@contextmanager
def use_hloc_device(forced: str | None):
    """Temporarily set ``HLOC_DEVICE`` (``cpu`` | ``mps`` | ``cuda``) for hloc imports."""
    if not forced:
        yield
        return
    prev = os.environ.get("HLOC_DEVICE")
    os.environ["HLOC_DEVICE"] = forced
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("HLOC_DEVICE", None)
        else:
            os.environ["HLOC_DEVICE"] = prev

def select_inference_device() -> str:
    forced = os.environ.get("HLOC_DEVICE", "").strip().lower()
    if forced:
        if forced == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("HLOC_DEVICE=cuda but torch.cuda.is_available() is False")
            return "cuda"
        if forced == "mps":
            mps = getattr(torch.backends, "mps", None)
            if mps is None or not mps.is_available():
                raise RuntimeError("HLOC_DEVICE=mps but MPS is not available")
            return "mps"
        if forced == "cpu":
            return "cpu"
        raise ValueError(f"Invalid HLOC_DEVICE={forced!r} (expected cuda, mps, or cpu)")

    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def tensor_non_blocking(device: str) -> bool:
    return device == "cuda"


def dataloader_pin_memory(device: str) -> bool:
    return device == "cuda"


def dataloader_num_workers_extract(device: str) -> int:
    return 0 if device in ("mps", "cpu") else 1


def dataloader_num_workers_match(device: str) -> int:
    return 0 if device in ("mps", "cpu") else 5


def dataloader_num_workers_dense(device: str) -> int:
    return 0 if device in ("mps", "cpu") else 16
