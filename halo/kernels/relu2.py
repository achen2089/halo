"""Fused Triton squared-ReLU (``relu2``) activation for gateless MoE experts such as Nemotron-H."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_flag

_RELU2_BLOCK = 1024
_RELU2_UNROLL = 4
_RELU2_NUM_WARPS = 8


def fused_relu2_enabled() -> bool:
    """Whether the fused Triton ``relu2`` activation kernel is enabled."""
    return env_flag("HALO_FUSED_GLU", True)


@triton.jit(do_not_specialize=["n_elements"])
def _relu2_fwd_kernel(x_ptr, y_ptr, n_elements, BLOCK: tl.constexpr, UNROLL: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    base = pid * (BLOCK * UNROLL)
    out_ty: tl.constexpr = y_ptr.dtype.element_ty
    for u in tl.static_range(UNROLL):
        offs = base + u * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        r = tl.maximum(x, 0.0)
        tl.store(y_ptr + offs, (r * r).to(out_ty), mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _relu2_bwd_kernel(x_ptr, dy_ptr, dx_ptr, n_elements, BLOCK: tl.constexpr, UNROLL: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    base = pid * (BLOCK * UNROLL)
    out_ty: tl.constexpr = dx_ptr.dtype.element_ty
    for u in tl.static_range(UNROLL):
        offs = base + u * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dx = tl.where(x > 0.0, 2.0 * x * dy, 0.0)
        tl.store(dx_ptr + offs, dx.to(out_ty), mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _relu2_bwd_from_y_kernel(y_ptr, dy_ptr, dx_ptr, n_elements, BLOCK: tl.constexpr, UNROLL: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    base = pid * (BLOCK * UNROLL)
    out_ty: tl.constexpr = dx_ptr.dtype.element_ty
    for u in tl.static_range(UNROLL):
        offs = base + u * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        y = tl.load(y_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dx = tl.where(y > 0.0, 2.0 * tl.sqrt(y) * dy, 0.0)
        tl.store(dx_ptr + offs, dx.to(out_ty), mask=mask)


class _FusedRelu2SaveY(torch.autograd.Function):
    """Zero-extra-memory ``relu2`` for bf16/fp32: saves ``y`` (shared with downstream ``down_proj``) and recovers
    ``x = sqrt(y)`` in backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        x_flat = x.contiguous()
        y = torch.empty_like(x_flat)
        n_elements = x_flat.numel()
        if n_elements > 0:
            grid = (triton.cdiv(n_elements, _RELU2_BLOCK * _RELU2_UNROLL),)
            _relu2_fwd_kernel[grid](
                x_flat,
                y,
                n_elements,
                BLOCK=_RELU2_BLOCK,
                UNROLL=_RELU2_UNROLL,
                num_warps=_RELU2_NUM_WARPS,
            )
        ctx.save_for_backward(y)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        (y,) = ctx.saved_tensors
        dy_flat = dy.contiguous()
        dx = torch.empty_like(y)
        n_elements = y.numel()
        if n_elements > 0:
            grid = (triton.cdiv(n_elements, _RELU2_BLOCK * _RELU2_UNROLL),)
            _relu2_bwd_from_y_kernel[grid](
                y,
                dy_flat,
                dx,
                n_elements,
                BLOCK=_RELU2_BLOCK,
                UNROLL=_RELU2_UNROLL,
                num_warps=_RELU2_NUM_WARPS,
            )
        return dx


class _FusedRelu2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        x_flat = x.contiguous()
        y = torch.empty_like(x_flat)
        n_elements = x_flat.numel()
        if n_elements > 0:
            grid = (triton.cdiv(n_elements, _RELU2_BLOCK * _RELU2_UNROLL),)
            _relu2_fwd_kernel[grid](
                x_flat,
                y,
                n_elements,
                BLOCK=_RELU2_BLOCK,
                UNROLL=_RELU2_UNROLL,
                num_warps=_RELU2_NUM_WARPS,
            )
        ctx.save_for_backward(x_flat)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        (x_flat,) = ctx.saved_tensors
        dy_flat = dy.contiguous()
        dx = torch.empty_like(x_flat)
        n_elements = x_flat.numel()
        if n_elements > 0:
            grid = (triton.cdiv(n_elements, _RELU2_BLOCK * _RELU2_UNROLL),)
            _relu2_bwd_kernel[grid](
                x_flat,
                dy_flat,
                dx,
                n_elements,
                BLOCK=_RELU2_BLOCK,
                UNROLL=_RELU2_UNROLL,
                num_warps=_RELU2_NUM_WARPS,
            )
        return dx


_PROBE_INPUT = (-4.0, -1.0, 0.0, 0.5, 2.0)


def is_relu2_activation(act_fn: object) -> bool:
    """Whether ``act_fn`` computes ``relu(x)^2`` bit-for-bit on a CPU probe vector."""
    if not callable(act_fn):
        return False
    try:
        probe = torch.tensor(_PROBE_INPUT, dtype=torch.float32)
        expected = torch.nn.functional.relu(probe).square()
        with torch.no_grad():
            out = act_fn(probe)
        return isinstance(out, torch.Tensor) and out.shape == expected.shape and torch.equal(out, expected)
    except Exception:
        return False


def fused_relu2(x: torch.Tensor) -> torch.Tensor:
    """Compute ``relu(x)^2`` in fp32 and store back in ``x.dtype`` in a single Triton pass."""
    if not x.is_cuda or not fused_relu2_enabled():
        return torch.nn.functional.relu(x).square()
    if x.dtype in (torch.bfloat16, torch.float32):
        return _FusedRelu2SaveY.apply(x)
    return _FusedRelu2.apply(x)


def warm_relu2_kernel(device: torch.device, dtype: torch.dtype) -> None:
    """Compile the forward and backward ``relu2`` Triton kernels for ``dtype``."""
    if device.type != "cuda" or dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return
    x = torch.zeros((64,), device=device, dtype=dtype, requires_grad=True)
    torch.autograd.grad(fused_relu2(x).sum(), x)
