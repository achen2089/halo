"""Fused Triton grouped gated RMSNorm (forward and backward) for ``NemotronHRMSNormGated``.

Computes ``weight * rms_norm_per_group(x * silu(gate), eps).to(x.dtype)`` in one pass per ``(row, group)`` tile,
avoiding the six intermediate fp32 allocations of the eager PyTorch implementation across every Mamba-2 layer.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_flag


def grouped_gated_rmsnorm_enabled() -> bool:
    """Whether the fused Triton grouped gated RMSNorm kernel is enabled."""
    return env_flag("HALO_GROUPED_GATED_RMSNORM", True)


@triton.jit(do_not_specialize=["n_rows"])
def _grouped_gated_rmsnorm_fwd_kernel(
    x_ptr,
    gate_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    n_rows,
    group_size: tl.constexpr,
    n_groups: tl.constexpr,
    stride_x_row,
    stride_g_row,
    stride_y_row,
    eps,
    HAS_GATE: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    grp = tl.program_id(1)
    offs = tl.arange(0, BLOCK_G)
    mask = offs < group_size
    col = grp * group_size + offs

    x = tl.load(x_ptr + row * stride_x_row + col, mask=mask, other=0.0).to(tl.float32)
    if HAS_GATE:
        g = tl.load(gate_ptr + row * stride_g_row + col, mask=mask, other=0.0).to(tl.float32)
        h = x * (g * tl.sigmoid(g))
    else:
        h = x

    var = tl.sum(h * h, axis=0) / group_size
    rstd = tl.rsqrt(var + eps)
    tl.store(rstd_ptr + row * n_groups + grp, rstd)

    w = tl.load(w_ptr + col, mask=mask, other=0.0)
    normed = (h * rstd).to(x_ptr.dtype.element_ty)
    y = normed * w
    tl.store(y_ptr + row * stride_y_row + col, y, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _grouped_gated_rmsnorm_bwd_kernel(
    x_ptr,
    gate_ptr,
    w_ptr,
    dy_ptr,
    rstd_ptr,
    dx_ptr,
    dgate_ptr,
    dw_partial_ptr,
    n_rows,
    group_size: tl.constexpr,
    n_groups: tl.constexpr,
    stride_x_row,
    stride_g_row,
    stride_dy_row,
    stride_dx_row,
    stride_dg_row,
    stride_dw_blk,
    ROWS_PER_BLK: tl.constexpr,
    HAS_GATE: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    blk = tl.program_id(0).to(tl.int64)
    grp = tl.program_id(1)
    offs = tl.arange(0, BLOCK_G)
    mask = offs < group_size
    col = grp * group_size + offs

    w = tl.load(w_ptr + col, mask=mask, other=0.0).to(tl.float32)
    dw_acc = tl.zeros((BLOCK_G,), dtype=tl.float32)

    row_start = blk * ROWS_PER_BLK
    row_end = tl.minimum(row_start + ROWS_PER_BLK, n_rows)

    for row in range(row_start, row_end):
        x = tl.load(x_ptr + row * stride_x_row + col, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row * stride_dy_row + col, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row * n_groups + grp).to(tl.float32)

        if HAS_GATE:
            g = tl.load(gate_ptr + row * stride_g_row + col, mask=mask, other=0.0).to(tl.float32)
            sig = tl.sigmoid(g)
            silu_g = g * sig
            h = x * silu_g
        else:
            g = tl.zeros((BLOCK_G,), dtype=tl.float32)
            sig = tl.zeros((BLOCK_G,), dtype=tl.float32)
            silu_g = tl.zeros((BLOCK_G,), dtype=tl.float32)
            h = x

        normed = h * rstd
        dw_acc += dy * normed

        # Chain rule through rms_norm: dh = rstd * (dy*w - normed * mean(dy*w * normed))
        dy_w = dy * w
        c = tl.sum(dy_w * normed, axis=0) / group_size
        dh = rstd * (dy_w - normed * c)

        if HAS_GATE:
            dx = dh * silu_g
            dsilu = sig * (1.0 + g * (1.0 - sig))
            dgate = dh * x * dsilu
            tl.store(dgate_ptr + row * stride_dg_row + col, dgate, mask=mask)
        else:
            dx = dh
        tl.store(dx_ptr + row * stride_dx_row + col, dx, mask=mask)

    tl.store(dw_partial_ptr + blk * stride_dw_blk + col, dw_acc, mask=mask)


class _GroupedGatedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, x: torch.Tensor, gate: torch.Tensor | None, weight: torch.Tensor, group_size: int, eps: float
    ) -> torch.Tensor:
        orig_shape = x.shape
        hidden_size = orig_shape[-1]
        n_groups = hidden_size // group_size
        x_2d = x.reshape(-1, hidden_size)
        if x_2d.stride(-1) != 1:
            x_2d = x_2d.contiguous()
        n_rows = x_2d.shape[0]
        has_gate = gate is not None
        if has_gate:
            gate_2d = gate.reshape(-1, hidden_size)
            if gate_2d.stride(-1) != 1:
                gate_2d = gate_2d.contiguous()
        else:
            gate_2d = x_2d

        out_dtype = torch.result_type(x_2d, weight)
        y = torch.empty((n_rows, hidden_size), device=x.device, dtype=out_dtype)
        rstd = torch.empty((n_rows, n_groups), device=x.device, dtype=torch.float32)
        block_g = triton.next_power_of_2(group_size)

        _grouped_gated_rmsnorm_fwd_kernel[(n_rows, n_groups)](
            x_2d,
            gate_2d,
            weight,
            y,
            rstd,
            n_rows,
            group_size,
            n_groups,
            x_2d.stride(0),
            gate_2d.stride(0) if has_gate else 0,
            y.stride(0),
            eps,
            has_gate,
            block_g,
        )

        ctx.save_for_backward(x_2d, gate_2d if has_gate else None, weight, rstd)
        ctx.group_size = group_size
        ctx.orig_shape = orig_shape
        ctx.has_gate = has_gate
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_2d, gate_2d, weight, rstd = ctx.saved_tensors
        n_rows, hidden_size = x_2d.shape
        group_size = ctx.group_size
        n_groups = hidden_size // group_size
        has_gate = ctx.has_gate

        dy_2d = dy.reshape(-1, hidden_size)
        if dy_2d.stride(-1) != 1:
            dy_2d = dy_2d.contiguous()

        dx = torch.empty_like(x_2d)
        dgate = torch.empty_like(gate_2d) if has_gate else x_2d

        rows_per_blk = 64
        num_blks = triton.cdiv(n_rows, rows_per_blk)
        dw_partial = torch.empty((num_blks, hidden_size), device=x_2d.device, dtype=torch.float32)
        block_g = triton.next_power_of_2(group_size)

        _grouped_gated_rmsnorm_bwd_kernel[(num_blks, n_groups)](
            x_2d,
            gate_2d if has_gate else x_2d,
            weight,
            dy_2d,
            rstd,
            dx,
            dgate,
            dw_partial,
            n_rows,
            group_size,
            n_groups,
            x_2d.stride(0),
            gate_2d.stride(0) if has_gate else 0,
            dy_2d.stride(0),
            dx.stride(0),
            dgate.stride(0) if has_gate else 0,
            dw_partial.stride(0),
            rows_per_blk,
            has_gate,
            block_g,
            num_warps=4,
        )

        dw = dw_partial.sum(dim=0).to(weight.dtype)
        return dx.view(ctx.orig_shape), (dgate.view(ctx.orig_shape) if has_gate else None), dw, None, None


def supports_grouped_gated_rmsnorm(x: torch.Tensor, group_size: int) -> bool:
    """Whether the fused grouped gated RMSNorm kernel supports ``x`` and ``group_size``."""
    return (
        x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and group_size > 0
        and group_size <= 2048
        and x.shape[-1] % group_size == 0
    )


def grouped_gated_rmsnorm(
    x: torch.Tensor, gate: torch.Tensor | None, weight: torch.Tensor, group_size: int, eps: float
) -> torch.Tensor:
    """Apply fused grouped gated RMSNorm matching ``NemotronHRMSNormGated``."""
    return _GroupedGatedRMSNorm.apply(x, gate, weight, group_size, eps)


def warm_grouped_gated_rmsnorm_kernel(
    device: torch.device,
    x_dtype: torch.dtype,
    weight_dtype: torch.dtype,
    hidden_size: int,
    group_size: int,
    eps: float,
) -> None:
    """Compile forward and backward grouped gated RMSNorm kernels at ``hidden_size`` and ``group_size``."""
    if device.type != "cuda" or x_dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return
    x = torch.zeros((16, hidden_size), device=device, dtype=x_dtype, requires_grad=True)
    gate = torch.zeros((16, hidden_size), device=device, dtype=weight_dtype, requires_grad=True)
    weight = torch.ones((hidden_size,), device=device, dtype=weight_dtype, requires_grad=True)
    out = grouped_gated_rmsnorm(x, gate, weight, group_size, eps)
    torch.autograd.grad(out.sum(), (x, gate, weight))
