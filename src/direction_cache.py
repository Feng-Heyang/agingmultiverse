"""Lazy cache for precomputed aging direction .pth files (CPU-backed)."""

from __future__ import annotations

import os

import torch


def get_direction_tensor(
    cache: dict[str, torch.Tensor],
    path: str,
    device: torch.device,
) -> torch.Tensor | None:
    if not os.path.exists(path):
        return None
    if path not in cache:
        cache[path] = torch.load(path, map_location="cpu", weights_only=True).to(torch.bfloat16)
    tensor = cache[path]
    if tensor.device != device:
        return tensor.to(device, non_blocking=True)
    return tensor
