"""FP32 squared L2 reduction over contiguous CUDA gradient shards."""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

_BLOCK = 4096


@triton.jit
def _grad_l2_kernel(ptrs, tiles, partial, BF16: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    shard = tl.load(tiles + pid * 3)
    first = tl.load(tiles + pid * 3 + 1)
    count = tl.load(tiles + pid * 3 + 2)
    addr = tl.load(ptrs + shard)
    base = addr.to(tl.pointer_type(tl.bfloat16)) if BF16 else addr.to(tl.pointer_type(tl.float32))
    cols = tl.arange(0, BLOCK)
    g = tl.load(base + first + cols, mask=cols < count, other=0.0).to(tl.float32)
    tl.store(partial + pid, tl.sum(g * g, axis=0))


@functools.lru_cache(maxsize=8)
def _schedule(device, stream_id, sizes):
    # Cache only immutable offsets on their creation stream. FSDP replaces grad storage each step.
    tiles = [(i, first, min(_BLOCK, n - first)) for i, n in enumerate(sizes) for first in range(0, n, _BLOCK)]
    return torch.tensor(tiles, dtype=torch.int32, device=device)


def fused_grad_norm_sq(shards: list[torch.Tensor]) -> torch.Tensor | None:
    """Return None on unsupported layouts so callers retain their native norm path."""
    device, dtype = shards[0].device, shards[0].dtype
    if device.type != "cuda" or dtype not in (torch.bfloat16, torch.float32):
        return None
    if torch.cuda.is_current_stream_capturing() or any(
        type(t) is not torch.Tensor or t.device != device or t.dtype != dtype or not t.is_contiguous()
        or t.numel() >= 2**31 or t.requires_grad or t.is_neg() for t in shards
    ):
        return None
    sizes = tuple(t.numel() for t in shards)
    tiles = _schedule(device, torch.cuda.current_stream(device).cuda_stream, sizes)
    if not tiles.numel():
        return torch.zeros((), dtype=torch.float32, device=device)
    # The pinned allocator tracks the async copy's lifetime. Never overwrite in-flight pointer tables.
    host = torch.tensor([t.data_ptr() for t in shards], dtype=torch.int64, device="cpu", pin_memory=True)
    ptrs = host.to(device, non_blocking=True)
    partial = torch.empty(tiles.shape[0], dtype=torch.float32, device=device)
    _grad_l2_kernel[(partial.numel(),)](ptrs, tiles, partial, dtype == torch.bfloat16, _BLOCK, num_warps=4)
    return partial.sum()
