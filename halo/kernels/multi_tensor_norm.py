"""FP32 squared L2 of dense local gradients. Cache the block map, never assume stable gradient addresses."""

import functools
from itertools import accumulate

import torch
import triton
import triton.language as tl

_BLOCK = 8192


@triton.jit
def _sum_squares(addresses, owners, starts, sizes, partials, BF16: tl.constexpr, BLOCK: tl.constexpr):
    bid = tl.program_id(0)
    owner = tl.load(owners + bid)
    address = tl.load(addresses + owner)
    ptr = address.to(tl.pointer_type(tl.bfloat16)) if BF16 else address.to(tl.pointer_type(tl.float32))
    offset = (bid - tl.load(starts + owner)).to(tl.int64) * BLOCK
    ix = offset + tl.arange(0, BLOCK)
    values = tl.load(ptr + ix, mask=ix < tl.load(sizes + owner), other=0.0).to(tl.float32)
    tl.store(partials + bid, tl.sum(values * values, axis=0))


class _BlockMap:
    def __init__(self, sizes, device):
        counts = [triton.cdiv(n, _BLOCK) for n in sizes]
        starts = list(accumulate(counts, initial=0))
        self.blocks = starts[-1]
        self.starts = torch.tensor(starts[:-1], dtype=torch.int32, device=device)
        self.sizes = torch.tensor(sizes, dtype=torch.int64, device=device)
        self.owners = torch.repeat_interleave(
            torch.arange(len(sizes), dtype=torch.int32, device=device),
            torch.tensor(counts, dtype=torch.int32, device=device),
            output_size=self.blocks,
        )
        self.ring = [(torch.empty(len(sizes), dtype=torch.int64, pin_memory=True), torch.cuda.Event()) for _ in range(4)]
        self.slot = 0
        self.last = None

    def pointers(self, tensors, stream):
        addresses = tuple(g.data_ptr() for g in tensors)
        if self.last is not None and self.last[0] == addresses:
            return self.last[1]
        host, done = self.ring[self.slot]
        if not done.query():
            # The CPU got ahead of DMA. The caching host allocator retires the old buffer after its copy.
            host = torch.empty_like(host, pin_memory=True)
            self.ring[self.slot] = host, done
        host.copy_(torch.tensor(addresses, dtype=torch.int64, device="cpu"))
        dev = host.to(self.sizes.device, non_blocking=True)
        self.last = addresses, dev
        done.record(stream)
        self.slot = (self.slot + 1) % len(self.ring)
        return dev


@functools.lru_cache(maxsize=16)
def _layout(device, stream, sizes):
    return _BlockMap(sizes, device)


def multi_tensor_norm_sq(shards):
    """Return None to delegate unsupported layouts and precisions to PyTorch."""
    device = shards[0].device
    if device.type != "cuda" or torch.cuda.is_current_stream_capturing():
        return None
    groups = {torch.bfloat16: [], torch.float32: []}
    for g in shards:
        if g.device != device or g.dtype not in groups or not g.is_contiguous() or g.is_neg():
            return None
        if g.numel():
            groups[g.dtype].append(g)
    stream = torch.cuda.current_stream(device)
    result = None
    for dtype, tensors in groups.items():
        if not tensors:
            continue
        layout = _layout(device, stream.cuda_stream, tuple(t.numel() for t in tensors))
        addresses = layout.pointers(tensors, stream)
        partials = torch.empty(layout.blocks, device=device, dtype=torch.float32)
        _sum_squares[(layout.blocks,)](
            addresses, layout.owners, layout.starts, layout.sizes, partials, dtype == torch.bfloat16, _BLOCK, num_warps=8
        )
        # Fixed-order final reduction. Atomics would change the optimizer coefficient between replays.
        value = partials.sum()
        result = value if result is None else result + value
    return result if result is not None else torch.zeros((), device=device, dtype=torch.float32)
