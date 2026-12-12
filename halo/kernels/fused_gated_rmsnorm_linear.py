"""Zero-save fused grouped gated RMSNorm + linear / frozen-base LoRA projection for Nemotron-H Mamba-2 mixers.

Drops the redundant ``[T, 4096]`` normalized activation between ``NemotronHRMSNormGated`` and ``out_proj`` while
recomputing bit-identical normalized inputs in place during backward (with optional zero-byte Philox LoRA dropout)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels.grouped_gated_rmsnorm import _grouped_gated_rmsnorm_fwd_kernel
from halo.kernels.sonic_moe import _draw_philox_seed, add_philox_dropout_inplace_, apply_philox_dropout_inplace_


@triton.jit(do_not_specialize=["n_rows"])
def _grouped_gated_rmsnorm_bwd_recomp_kernel(
    x_ptr,
    gate_ptr,
    w_ptr,
    dy_ptr,
    rstd_ptr,
    dx_ptr,
    dgate_ptr,
    dw_partial_ptr,
    y_recomp_ptr,
    n_rows,
    group_size: tl.constexpr,
    n_groups: tl.constexpr,
    stride_x_row,
    stride_g_row,
    stride_dy_row,
    stride_dx_row,
    stride_dg_row,
    stride_dw_blk,
    stride_yr_row,
    ROWS_PER_BLK: tl.constexpr,
    HAS_GATE: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    """Backward of grouped gated RMSNorm plus exact in-place recomputation of ``y = (h * rstd).to(x_ty) * w``."""
    blk = tl.program_id(0).to(tl.int64)
    grp = tl.program_id(1)
    offs = tl.arange(0, BLOCK_G)
    mask = offs < group_size
    col = grp * group_size + offs

    w_raw = tl.load(w_ptr + col, mask=mask, other=0.0)
    w = w_raw.to(tl.float32)
    dw_acc = tl.zeros((BLOCK_G,), dtype=tl.float32)
    x_ty: tl.constexpr = x_ptr.dtype.element_ty
    y_ty: tl.constexpr = y_recomp_ptr.dtype.element_ty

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

        # Exact recomputed forward output (may alias dy_ptr in-place once dy is loaded into registers!).
        y_recomp = ((h * rstd).to(x_ty) * w_raw).to(y_ty)
        tl.store(y_recomp_ptr + row * stride_yr_row + col, y_recomp, mask=mask)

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


class _FusedGatedRMSNormLinear(torch.autograd.Function):
    """Fuses ``out_proj(grouped_gated_rmsnorm(x, gate, w_norm))`` for plain ``nn.Linear`` without saving ``normed``."""

    @staticmethod
    def forward(ctx, x, gate, w_norm, w_proj, b_proj, group_size: int, eps: float, elide_output: bool = False):
        orig_shape = x.shape
        hidden = orig_shape[-1]
        n_groups = hidden // group_size
        x_2d = x.reshape(-1, hidden)
        if x_2d.stride(-1) != 1:
            x_2d = x_2d.contiguous()
        n_rows = x_2d.shape[0]
        has_gate = gate is not None
        if has_gate:
            gate_2d = gate.reshape(-1, hidden)
            if gate_2d.stride(-1) != 1:
                gate_2d = gate_2d.contiguous()
        else:
            gate_2d = x_2d

        norm_dtype = torch.result_type(x_2d, w_norm)
        normed = torch.empty((n_rows, hidden), device=x.device, dtype=norm_dtype)
        rstd = torch.empty((n_rows, n_groups), device=x.device, dtype=torch.float32)
        block_g = triton.next_power_of_2(group_size)
        _grouped_gated_rmsnorm_fwd_kernel[(n_rows, n_groups)](
            x_2d,
            gate_2d,
            w_norm,
            normed,
            rstd,
            n_rows,
            group_size,
            n_groups,
            x_2d.stride(0),
            gate_2d.stride(0) if has_gate else 0,
            normed.stride(0),
            eps,
            has_gate,
            block_g,
        )
        if elide_output:
            del normed
            ctx.save_for_backward(x_2d, gate_2d if has_gate else None, w_norm, rstd, w_proj)
            ctx.group_size = group_size
            ctx.orig_shape = orig_shape
            ctx.has_gate = has_gate
            ctx.b_needs_grad = b_proj is not None and b_proj.requires_grad
            return torch.zeros((1,), device=x.device, dtype=w_proj.dtype).expand(*orig_shape[:-1], w_proj.shape[0])
        proj_in = normed if normed.dtype == w_proj.dtype else normed.to(w_proj.dtype)
        out = torch.nn.functional.linear(proj_in, w_proj, b_proj)
        del normed, proj_in
        ctx.save_for_backward(x_2d, gate_2d if has_gate else None, w_norm, rstd, w_proj)
        ctx.group_size = group_size
        ctx.orig_shape = orig_shape
        ctx.has_gate = has_gate
        ctx.b_needs_grad = b_proj is not None and b_proj.requires_grad
        return out.view(*orig_shape[:-1], w_proj.shape[0])

    @staticmethod
    def backward(ctx, grad_out):
        x_2d, gate_2d, w_norm, rstd, w_proj = ctx.saved_tensors
        n_rows, hidden = x_2d.shape
        group_size = ctx.group_size
        n_groups = hidden // group_size
        has_gate = ctx.has_gate

        dy_2d = grad_out.reshape(-1, grad_out.shape[-1])
        if not dy_2d.is_contiguous():
            dy_2d = dy_2d.contiguous()

        d_normed = torch.mm(dy_2d, w_proj)
        dx = torch.empty_like(x_2d)
        dgate = torch.empty_like(gate_2d) if has_gate else x_2d
        rows_per_blk = 64
        num_blks = triton.cdiv(n_rows, rows_per_blk)
        dw_partial = torch.empty((num_blks, hidden), device=x_2d.device, dtype=torch.float32)
        block_g = triton.next_power_of_2(group_size)

        _grouped_gated_rmsnorm_bwd_recomp_kernel[(num_blks, n_groups)](
            x_2d,
            gate_2d if has_gate else x_2d,
            w_norm,
            d_normed,
            rstd,
            dx,
            dgate,
            dw_partial,
            d_normed,
            n_rows,
            group_size,
            n_groups,
            x_2d.stride(0),
            gate_2d.stride(0) if has_gate else 0,
            d_normed.stride(0),
            dx.stride(0),
            dgate.stride(0) if has_gate else 0,
            dw_partial.stride(0),
            d_normed.stride(0),
            rows_per_blk,
            has_gate,
            block_g,
            num_warps=4,
        )
        grad_w_proj = torch.mm(dy_2d.t(), d_normed) if ctx.needs_input_grad[3] else None
        del d_normed
        dw_norm = dw_partial.sum(dim=0).to(w_norm.dtype) if ctx.needs_input_grad[2] else None
        grad_b = dy_2d.sum(dim=0) if ctx.b_needs_grad else None
        return (
            dx.view(ctx.orig_shape),
            dgate.view(ctx.orig_shape) if has_gate else None,
            dw_norm,
            grad_w_proj,
            grad_b,
            None,
            None,
            None,
        )


class _FusedGatedRMSNormFrozenLoRA(torch.autograd.Function):
    """Fuses ``out_proj_lora(grouped_gated_rmsnorm(x, gate, w_norm))`` without saving ``[T, 4096]`` ``normed``,
    supporting optional zero-byte Philox LoRA dropout with exact forward/backward mask parity."""

    @staticmethod
    def forward(
        ctx,
        x,
        gate,
        w_norm,
        wb,
        wa,
        wbl,
        scaling: float,
        group_size: int,
        eps: float,
        elide_output: bool = False,
        dropout_p: float = 0.0,
    ):
        orig_shape = x.shape
        hidden = orig_shape[-1]
        n_groups = hidden // group_size
        x_2d = x.reshape(-1, hidden)
        if x_2d.stride(-1) != 1:
            x_2d = x_2d.contiguous()
        n_rows = x_2d.shape[0]
        has_gate = gate is not None
        if has_gate:
            gate_2d = gate.reshape(-1, hidden)
            if gate_2d.stride(-1) != 1:
                gate_2d = gate_2d.contiguous()
        else:
            gate_2d = x_2d

        seed = _draw_philox_seed() if dropout_p > 0.0 else 0
        norm_dtype = torch.result_type(x_2d, w_norm)
        normed = torch.empty((n_rows, hidden), device=x.device, dtype=norm_dtype)
        rstd = torch.empty((n_rows, n_groups), device=x.device, dtype=torch.float32)
        block_g = triton.next_power_of_2(group_size)
        _grouped_gated_rmsnorm_fwd_kernel[(n_rows, n_groups)](
            x_2d,
            gate_2d,
            w_norm,
            normed,
            rstd,
            n_rows,
            group_size,
            n_groups,
            x_2d.stride(0),
            gate_2d.stride(0) if has_gate else 0,
            normed.stride(0),
            eps,
            has_gate,
            block_g,
        )
        proj_in = normed if normed.dtype == wb.dtype else normed.to(wb.dtype)
        if elide_output:
            if dropout_p > 0.0:
                apply_philox_dropout_inplace_(proj_in, dropout_p, seed)
            h = torch.mm(proj_in, wa.t())
            if scaling != 1.0:
                h.mul_(scaling)
            del normed, proj_in
            ctx.save_for_backward(x_2d, gate_2d if has_gate else None, w_norm, rstd, h, wb, wa, wbl)
            ctx.scaling = scaling
            ctx.group_size = group_size
            ctx.orig_shape = orig_shape
            ctx.has_gate = has_gate
            ctx.dropout_p = dropout_p
            ctx.seed = seed
            return torch.zeros((1,), device=x.device, dtype=wb.dtype).expand(*orig_shape[:-1], wb.shape[0])

        out = torch.mm(proj_in, wb.t())
        if dropout_p > 0.0:
            apply_philox_dropout_inplace_(proj_in, dropout_p, seed)
        h = torch.mm(proj_in, wa.t())
        if scaling != 1.0:
            h.mul_(scaling)
        torch.addmm(out, h, wbl.t(), beta=1.0, alpha=1.0, out=out)
        del normed, proj_in
        ctx.save_for_backward(x_2d, gate_2d if has_gate else None, w_norm, rstd, h, wb, wa, wbl)
        ctx.scaling = scaling
        ctx.group_size = group_size
        ctx.orig_shape = orig_shape
        ctx.has_gate = has_gate
        ctx.dropout_p = dropout_p
        ctx.seed = seed
        return out.view(*orig_shape[:-1], wb.shape[0])

    @staticmethod
    def backward(ctx, grad_out):
        x_2d, gate_2d, w_norm, rstd, h, wb, wa, wbl = ctx.saved_tensors
        n_rows, hidden = x_2d.shape
        group_size = ctx.group_size
        n_groups = hidden // group_size
        has_gate = ctx.has_gate
        scaling = ctx.scaling
        drop_p = ctx.dropout_p
        seed = ctx.seed

        dy_2d = grad_out.reshape(-1, grad_out.shape[-1])
        if not dy_2d.is_contiguous():
            dy_2d = dy_2d.contiguous()

        dh = torch.mm(dy_2d, wbl)
        if scaling != 1.0:
            dh.mul_(scaling)
        grad_wbl = torch.mm(dy_2d.t(), h) if ctx.needs_input_grad[5] else None
        d_normed = torch.mm(dy_2d, wb)
        if drop_p > 0.0:
            d_normed_lora = torch.mm(dh, wa)
            add_philox_dropout_inplace_(d_normed, d_normed_lora, drop_p, seed)
            del d_normed_lora
        else:
            torch.addmm(d_normed, dh, wa, beta=1.0, alpha=1.0, out=d_normed)

        dx = torch.empty_like(x_2d)
        dgate = torch.empty_like(gate_2d) if has_gate else x_2d
        rows_per_blk = 64
        num_blks = triton.cdiv(n_rows, rows_per_blk)
        dw_partial = torch.empty((num_blks, hidden), device=x_2d.device, dtype=torch.float32)
        block_g = triton.next_power_of_2(group_size)

        _grouped_gated_rmsnorm_bwd_recomp_kernel[(num_blks, n_groups)](
            x_2d,
            gate_2d if has_gate else x_2d,
            w_norm,
            d_normed,
            rstd,
            dx,
            dgate,
            dw_partial,
            d_normed,
            n_rows,
            group_size,
            n_groups,
            x_2d.stride(0),
            gate_2d.stride(0) if has_gate else 0,
            d_normed.stride(0),
            dx.stride(0),
            dgate.stride(0) if has_gate else 0,
            dw_partial.stride(0),
            d_normed.stride(0),
            rows_per_blk,
            has_gate,
            block_g,
            num_warps=4,
        )
        grad_wa = None
        if ctx.needs_input_grad[4]:
            if drop_p > 0.0:
                apply_philox_dropout_inplace_(d_normed, drop_p, seed)
            grad_wa = torch.mm(dh.t(), d_normed)
        del d_normed
        dw_norm = dw_partial.sum(dim=0).to(w_norm.dtype) if ctx.needs_input_grad[2] else None
        return (
            dx.view(ctx.orig_shape),
            dgate.view(ctx.orig_shape) if has_gate else None,
            dw_norm,
            None,
            grad_wa,
            grad_wbl,
            None,
            None,
            None,
            None,
            None,
        )
