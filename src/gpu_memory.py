"""Small helpers for staying under a single-GPU memory budget."""

from __future__ import annotations

import gc

import torch


def release_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def move_prepare_tensors(prepare_dict: dict, device: torch.device) -> None:
    """Move FLUX prepare() outputs to *device* in place."""
    for key in ("img", "img_ids", "txt", "txt_ids", "vec"):
        if key in prepare_dict and torch.is_tensor(prepare_dict[key]):
            prepare_dict[key] = prepare_dict[key].to(device, non_blocking=True)


def stash_prepare_tensors(prepare_dict: dict) -> None:
    """Offload text embeddings to CPU; keep image latents on their current device."""
    for key in ("txt", "txt_ids", "vec"):
        if key in prepare_dict and torch.is_tensor(prepare_dict[key]):
            prepare_dict[key] = prepare_dict[key].cpu()
    release_cuda()
