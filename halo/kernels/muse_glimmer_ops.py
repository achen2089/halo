"""Fused Triton kernels for Meta's Muse-Glimmer family: centered sandwich RMSNorms, QK-norm + RoPE + layout transpose,
sigmoid attention gating, and chunked softcapped linear cross-entropy without materializing full logits."""

from __future__ import annotations

import functools

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

from halo.env import env_flag

_IGNORE_INDEX = -100
_LOG2E = tl.constexpr(1.4426950408889634)
_LN2 = tl.constexpr(0.6931471805599453)


def muse_glimmer_kernels_enabled() -> bool:
    """Whether the fused Triton Muse-Glimmer kernels are enabled."""
    return env_flag("HALO_MUSE_GLIMMER_KERNELS", True)


# ---------------------------------------------------------------------------
# 1. Centered RMSNorm & Sandwich Residual Norms
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_rows"])
def _centered_rmsnorm_fwd_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    n_rows,
    D: tl.constexpr,
    stride_x_row,
    stride_y_row,
    eps,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    x = tl.load(x_ptr + row * stride_x_row + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    tl.store(rstd_ptr + row, rstd)
    y = x * rstd * (1.0 + w)
    tl.store(y_ptr + row * stride_y_row + offs, y.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _centered_rmsnorm_bwd_nodw_kernel(
    x_ptr,
    w_ptr,
    dy_ptr,
    rstd_ptr,
    dx_ptr,
    n_rows,
    D: tl.constexpr,
    stride_x_row,
    stride_dy_row,
    stride_dx_row,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    x = tl.load(x_ptr + row * stride_x_row + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + row * stride_dy_row + offs, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row).to(tl.float32)
    normed = x * rstd
    g = dy * (1.0 + w)
    c = tl.sum(g * normed, axis=0) / D
    dx = rstd * (g - normed * c)
    tl.store(dx_ptr + row * stride_dx_row + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _centered_rmsnorm_bwd_dw_kernel(
    x_ptr,
    w_ptr,
    dy_ptr,
    rstd_ptr,
    dx_ptr,
    dw_partial_ptr,
    n_rows,
    D: tl.constexpr,
    stride_x_row,
    stride_dy_row,
    stride_dx_row,
    stride_dw_blk,
    ROWS_PER_BLK: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    blk = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    scale = 1.0 + w
    dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    row_start = blk * ROWS_PER_BLK
    row_end = tl.minimum(row_start + ROWS_PER_BLK, n_rows)
    for row in range(row_start, row_end):
        x = tl.load(x_ptr + row * stride_x_row + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row * stride_dy_row + offs, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row).to(tl.float32)
        normed = x * rstd
        dw_acc += dy * normed
        g = dy * scale
        c = tl.sum(g * normed, axis=0) / D
        dx = rstd * (g - normed * c)
        tl.store(dx_ptr + row * stride_dx_row + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)
    tl.store(dw_partial_ptr + blk * stride_dw_blk + offs, dw_acc, mask=mask)


class _FusedCenteredRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        orig_shape = x.shape
        D = orig_shape[-1]
        x_2d = x.reshape(-1, D)
        if x_2d.stride(-1) != 1:
            x_2d = x_2d.contiguous()
        n_rows = x_2d.shape[0]
        y = torch.empty((n_rows, D), device=x.device, dtype=x.dtype)
        rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        block_d = triton.next_power_of_2(D)
        if n_rows > 0:
            _centered_rmsnorm_fwd_kernel[(n_rows,)](
                x_2d, weight, y, rstd, n_rows, D=D, stride_x_row=x_2d.stride(0), stride_y_row=y.stride(0), eps=eps, BLOCK_D=block_d
            )
        ctx.save_for_backward(x_2d, weight, rstd)
        ctx.orig_shape = orig_shape
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_2d, weight, rstd = ctx.saved_tensors
        n_rows, D = x_2d.shape
        dy_2d = dy.reshape(-1, D)
        if dy_2d.stride(-1) != 1:
            dy_2d = dy_2d.contiguous()
        dx = torch.empty_like(x_2d)
        block_d = triton.next_power_of_2(D)
        need_dw = ctx.needs_input_grad[1]
        if n_rows == 0:
            dw = torch.zeros_like(weight) if need_dw else None
            return dx.view(ctx.orig_shape), dw, None
        if not need_dw:
            _centered_rmsnorm_bwd_nodw_kernel[(n_rows,)](
                x_2d,
                weight,
                dy_2d,
                rstd,
                dx,
                n_rows,
                D=D,
                stride_x_row=x_2d.stride(0),
                stride_dy_row=dy_2d.stride(0),
                stride_dx_row=dx.stride(0),
                BLOCK_D=block_d,
            )
            return dx.view(ctx.orig_shape), None, None
        rows_per_blk = 64
        num_blks = triton.cdiv(n_rows, rows_per_blk)
        dw_partial = torch.empty((num_blks, D), device=x_2d.device, dtype=torch.float32)
        _centered_rmsnorm_bwd_dw_kernel[(num_blks,)](
            x_2d,
            weight,
            dy_2d,
            rstd,
            dx,
            dw_partial,
            n_rows,
            D=D,
            stride_x_row=x_2d.stride(0),
            stride_dy_row=dy_2d.stride(0),
            stride_dx_row=dx.stride(0),
            stride_dw_blk=dw_partial.stride(0),
            ROWS_PER_BLK=rows_per_blk,
            BLOCK_D=block_d,
        )
        dw = dw_partial.sum(dim=0).to(weight.dtype)
        return dx.view(ctx.orig_shape), dw, None


@triton.jit(do_not_specialize=["n_rows"])
def _postnorm_residual_prenorm_fwd_kernel(
    x_ptr,
    res_ptr,
    w_post_ptr,
    w_pre_ptr,
    new_res_ptr,
    out_pre_ptr,
    rstd_post_ptr,
    rstd_pre_ptr,
    n_rows,
    D: tl.constexpr,
    stride_x_row,
    stride_r_row,
    stride_nr_row,
    stride_op_row,
    eps_post,
    eps_pre,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    x = tl.load(x_ptr + row * stride_x_row + offs, mask=mask, other=0.0).to(tl.float32)
    res = tl.load(res_ptr + row * stride_r_row + offs, mask=mask, other=0.0)
    w_post = tl.load(w_post_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    w_pre = tl.load(w_pre_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    rstd_post = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps_post)
    tl.store(rstd_post_ptr + row, rstd_post)
    norm_post = (x * rstd_post * (1.0 + w_post)).to(new_res_ptr.dtype.element_ty)
    new_res = res + norm_post
    tl.store(new_res_ptr + row * stride_nr_row + offs, new_res, mask=mask)

    nr_f = new_res.to(tl.float32)
    rstd_pre = tl.rsqrt(tl.sum(nr_f * nr_f, axis=0) / D + eps_pre)
    tl.store(rstd_pre_ptr + row, rstd_pre)
    out_pre = (nr_f * rstd_pre * (1.0 + w_pre)).to(out_pre_ptr.dtype.element_ty)
    tl.store(out_pre_ptr + row * stride_op_row + offs, out_pre, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _postnorm_residual_prenorm_bwd_nodw_kernel(
    x_ptr,
    new_res_ptr,
    w_post_ptr,
    w_pre_ptr,
    d_nr_ptr,
    d_op_ptr,
    rstd_post_ptr,
    rstd_pre_ptr,
    dx_ptr,
    d_res_ptr,
    n_rows,
    D: tl.constexpr,
    stride_x_row,
    stride_nr_row,
    stride_dnr_row,
    stride_dop_row,
    stride_dx_row,
    stride_dr_row,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D

    nr = tl.load(new_res_ptr + row * stride_nr_row + offs, mask=mask, other=0.0).to(tl.float32)
    d_op = tl.load(d_op_ptr + row * stride_dop_row + offs, mask=mask, other=0.0).to(tl.float32)
    d_nr = tl.load(d_nr_ptr + row * stride_dnr_row + offs, mask=mask, other=0.0).to(tl.float32)
    w_pre = tl.load(w_pre_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    rstd_pre = tl.load(rstd_pre_ptr + row).to(tl.float32)

    y_pre = nr * rstd_pre
    g_pre = d_op * (1.0 + w_pre)
    c_pre = tl.sum(g_pre * y_pre, axis=0) / D
    d_res_tot = d_nr + rstd_pre * (g_pre - y_pre * c_pre)
    tl.store(d_res_ptr + row * stride_dr_row + offs, d_res_tot.to(d_res_ptr.dtype.element_ty), mask=mask)

    x = tl.load(x_ptr + row * stride_x_row + offs, mask=mask, other=0.0).to(tl.float32)
    w_post = tl.load(w_post_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    rstd_post = tl.load(rstd_post_ptr + row).to(tl.float32)

    y_post = x * rstd_post
    g_post = d_res_tot * (1.0 + w_post)
    c_post = tl.sum(g_post * y_post, axis=0) / D
    dx = rstd_post * (g_post - y_post * c_post)
    tl.store(dx_ptr + row * stride_dx_row + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _postnorm_residual_prenorm_bwd_dw_kernel(
    x_ptr,
    new_res_ptr,
    w_post_ptr,
    w_pre_ptr,
    d_nr_ptr,
    d_op_ptr,
    rstd_post_ptr,
    rstd_pre_ptr,
    dx_ptr,
    d_res_ptr,
    dw_post_partial_ptr,
    dw_pre_partial_ptr,
    n_rows,
    D: tl.constexpr,
    stride_x_row,
    stride_nr_row,
    stride_dnr_row,
    stride_dop_row,
    stride_dx_row,
    stride_dr_row,
    stride_dw_blk,
    ROWS_PER_BLK: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    blk = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D

    s_pre = 1.0 + tl.load(w_pre_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    s_post = 1.0 + tl.load(w_post_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dw_pre_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    dw_post_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

    row_start = blk * ROWS_PER_BLK
    row_end = tl.minimum(row_start + ROWS_PER_BLK, n_rows)
    for row in range(row_start, row_end):
        nr = tl.load(new_res_ptr + row * stride_nr_row + offs, mask=mask, other=0.0).to(tl.float32)
        d_op = tl.load(d_op_ptr + row * stride_dop_row + offs, mask=mask, other=0.0).to(tl.float32)
        d_nr = tl.load(d_nr_ptr + row * stride_dnr_row + offs, mask=mask, other=0.0).to(tl.float32)
        rstd_pre = tl.load(rstd_pre_ptr + row).to(tl.float32)

        y_pre = nr * rstd_pre
        dw_pre_acc += d_op * y_pre
        g_pre = d_op * s_pre
        c_pre = tl.sum(g_pre * y_pre, axis=0) / D
        d_res_tot = d_nr + rstd_pre * (g_pre - y_pre * c_pre)
        tl.store(d_res_ptr + row * stride_dr_row + offs, d_res_tot.to(d_res_ptr.dtype.element_ty), mask=mask)

        x = tl.load(x_ptr + row * stride_x_row + offs, mask=mask, other=0.0).to(tl.float32)
        rstd_post = tl.load(rstd_post_ptr + row).to(tl.float32)

        y_post = x * rstd_post
        dw_post_acc += d_res_tot * y_post
        g_post = d_res_tot * s_post
        c_post = tl.sum(g_post * y_post, axis=0) / D
        dx = rstd_post * (g_post - y_post * c_post)
        tl.store(dx_ptr + row * stride_dx_row + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)

    tl.store(dw_post_partial_ptr + blk * stride_dw_blk + offs, dw_post_acc, mask=mask)
    tl.store(dw_pre_partial_ptr + blk * stride_dw_blk + offs, dw_pre_acc, mask=mask)


class _FusedPostNormResidualPreNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        residual: torch.Tensor,
        w_post: torch.Tensor,
        w_pre: torch.Tensor,
        eps_post: float,
        eps_pre: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        D = orig_shape[-1]
        x_2d = x.reshape(-1, D)
        res_2d = residual.reshape(-1, D)
        if x_2d.stride(-1) != 1:
            x_2d = x_2d.contiguous()
        if res_2d.stride(-1) != 1:
            res_2d = res_2d.contiguous()
        n_rows = x_2d.shape[0]
        new_res = torch.empty((n_rows, D), device=x.device, dtype=x.dtype)
        out_pre = torch.empty((n_rows, D), device=x.device, dtype=x.dtype)
        rstd_post = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        rstd_pre = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        block_d = triton.next_power_of_2(D)
        if n_rows > 0:
            _postnorm_residual_prenorm_fwd_kernel[(n_rows,)](
                x_2d,
                res_2d,
                w_post,
                w_pre,
                new_res,
                out_pre,
                rstd_post,
                rstd_pre,
                n_rows,
                D=D,
                stride_x_row=x_2d.stride(0),
                stride_r_row=res_2d.stride(0),
                stride_nr_row=new_res.stride(0),
                stride_op_row=out_pre.stride(0),
                eps_post=eps_post,
                eps_pre=eps_pre,
                BLOCK_D=block_d,
            )
        ctx.save_for_backward(x_2d, new_res, w_post, w_pre, rstd_post, rstd_pre)
        ctx.orig_shape = orig_shape
        return new_res.view(orig_shape), out_pre.view(orig_shape)

    @staticmethod
    def backward(ctx, d_nr: torch.Tensor | None, d_op: torch.Tensor | None):
        x_2d, new_res, w_post, w_pre, rstd_post, rstd_pre = ctx.saved_tensors
        n_rows, D = x_2d.shape
        d_nr_2d = torch.zeros_like(new_res) if d_nr is None else d_nr.reshape(-1, D)
        d_op_2d = torch.zeros_like(new_res) if d_op is None else d_op.reshape(-1, D)
        if d_nr_2d.stride(-1) != 1:
            d_nr_2d = d_nr_2d.contiguous()
        if d_op_2d.stride(-1) != 1:
            d_op_2d = d_op_2d.contiguous()
        dx = torch.empty_like(x_2d)
        d_res = torch.empty_like(new_res)
        block_d = triton.next_power_of_2(D)
        need_dw = ctx.needs_input_grad[2] or ctx.needs_input_grad[3]
        if n_rows == 0:
            dw_post = torch.zeros_like(w_post) if ctx.needs_input_grad[2] else None
            dw_pre = torch.zeros_like(w_pre) if ctx.needs_input_grad[3] else None
            return dx.view(ctx.orig_shape), d_res.view(ctx.orig_shape), dw_post, dw_pre, None, None
        if not need_dw:
            _postnorm_residual_prenorm_bwd_nodw_kernel[(n_rows,)](
                x_2d,
                new_res,
                w_post,
                w_pre,
                d_nr_2d,
                d_op_2d,
                rstd_post,
                rstd_pre,
                dx,
                d_res,
                n_rows,
                D=D,
                stride_x_row=x_2d.stride(0),
                stride_nr_row=new_res.stride(0),
                stride_dnr_row=d_nr_2d.stride(0),
                stride_dop_row=d_op_2d.stride(0),
                stride_dx_row=dx.stride(0),
                stride_dr_row=d_res.stride(0),
                BLOCK_D=block_d,
            )
            return dx.view(ctx.orig_shape), d_res.view(ctx.orig_shape), None, None, None, None

        rows_per_blk = 64
        num_blks = triton.cdiv(n_rows, rows_per_blk)
        dw_post_partial = torch.empty((num_blks, D), device=x_2d.device, dtype=torch.float32)
        dw_pre_partial = torch.empty((num_blks, D), device=x_2d.device, dtype=torch.float32)
        _postnorm_residual_prenorm_bwd_dw_kernel[(num_blks,)](
            x_2d,
            new_res,
            w_post,
            w_pre,
            d_nr_2d,
            d_op_2d,
            rstd_post,
            rstd_pre,
            dx,
            d_res,
            dw_post_partial,
            dw_pre_partial,
            n_rows,
            D=D,
            stride_x_row=x_2d.stride(0),
            stride_nr_row=new_res.stride(0),
            stride_dnr_row=d_nr_2d.stride(0),
            stride_dop_row=d_op_2d.stride(0),
            stride_dx_row=dx.stride(0),
            stride_dr_row=d_res.stride(0),
            stride_dw_blk=dw_post_partial.stride(0),
            ROWS_PER_BLK=rows_per_blk,
            BLOCK_D=block_d,
        )
        dw_post = dw_post_partial.sum(dim=0).to(w_post.dtype) if ctx.needs_input_grad[2] else None
        dw_pre = dw_pre_partial.sum(dim=0).to(w_pre.dtype) if ctx.needs_input_grad[3] else None
        return dx.view(ctx.orig_shape), d_res.view(ctx.orig_shape), dw_post, dw_pre, None, None


@triton.jit(do_not_specialize=["n_rows"])
def _postnorm_residual_add_fwd_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    out_ptr,
    rstd_ptr,
    n_rows,
    D: tl.constexpr,
    stride_x_row,
    stride_r_row,
    stride_o_row,
    eps,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    x = tl.load(x_ptr + row * stride_x_row + offs, mask=mask, other=0.0).to(tl.float32)
    res = tl.load(res_ptr + row * stride_r_row + offs, mask=mask, other=0.0)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    tl.store(rstd_ptr + row, rstd)
    norm_x = (x * rstd * (1.0 + w)).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * stride_o_row + offs, res + norm_x, mask=mask)


class _FusedPostNormResidualAdd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, residual: torch.Tensor, w_post: torch.Tensor, eps_post: float) -> torch.Tensor:
        orig_shape = x.shape
        D = orig_shape[-1]
        x_2d = x.reshape(-1, D)
        res_2d = residual.reshape(-1, D)
        if x_2d.stride(-1) != 1:
            x_2d = x_2d.contiguous()
        if res_2d.stride(-1) != 1:
            res_2d = res_2d.contiguous()
        n_rows = x_2d.shape[0]
        out = torch.empty((n_rows, D), device=x.device, dtype=x.dtype)
        rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        block_d = triton.next_power_of_2(D)
        if n_rows > 0:
            _postnorm_residual_add_fwd_kernel[(n_rows,)](
                x_2d,
                res_2d,
                w_post,
                out,
                rstd,
                n_rows,
                D=D,
                stride_x_row=x_2d.stride(0),
                stride_r_row=res_2d.stride(0),
                stride_o_row=out.stride(0),
                eps=eps_post,
                BLOCK_D=block_d,
            )
        ctx.save_for_backward(x_2d, w_post, rstd)
        ctx.orig_shape = orig_shape
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        x_2d, w_post, rstd = ctx.saved_tensors
        n_rows, D = x_2d.shape
        dout_2d = dout.reshape(-1, D)
        if dout_2d.stride(-1) != 1:
            dout_2d = dout_2d.contiguous()
        dx = torch.empty_like(x_2d)
        block_d = triton.next_power_of_2(D)
        need_dw = ctx.needs_input_grad[2]
        if n_rows == 0:
            dw = torch.zeros_like(w_post) if need_dw else None
            return dx.view(ctx.orig_shape), dout, dw, None
        if not need_dw:
            _centered_rmsnorm_bwd_nodw_kernel[(n_rows,)](
                x_2d,
                w_post,
                dout_2d,
                rstd,
                dx,
                n_rows,
                D=D,
                stride_x_row=x_2d.stride(0),
                stride_dy_row=dout_2d.stride(0),
                stride_dx_row=dx.stride(0),
                BLOCK_D=block_d,
            )
            return dx.view(ctx.orig_shape), dout, None, None
        rows_per_blk = 64
        num_blks = triton.cdiv(n_rows, rows_per_blk)
        dw_partial = torch.empty((num_blks, D), device=x_2d.device, dtype=torch.float32)
        _centered_rmsnorm_bwd_dw_kernel[(num_blks,)](
            x_2d,
            w_post,
            dout_2d,
            rstd,
            dx,
            dw_partial,
            n_rows,
            D=D,
            stride_x_row=x_2d.stride(0),
            stride_dy_row=dout_2d.stride(0),
            stride_dx_row=dx.stride(0),
            stride_dw_blk=dw_partial.stride(0),
            ROWS_PER_BLK=rows_per_blk,
            BLOCK_D=block_d,
        )
        dw = dw_partial.sum(dim=0).to(w_post.dtype)
        return dx.view(ctx.orig_shape), dout, dw, None


# ---------------------------------------------------------------------------
# 2. Fused QK-RMSNorm + Scale + RoPE + [B, S, H, D] -> [B, H, S, D] Transpose
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["batch", "seqlen"])
def _qk_norm_rope_fwd_kernel(
    q_in_ptr,
    k_in_ptr,
    cos_ptr,
    sin_ptr,
    q_out_ptr,
    k_out_ptr,
    rstd_ptr,
    batch,
    seqlen,
    H_q: tl.constexpr,
    H_k: tl.constexpr,
    D: tl.constexpr,
    HALF_D: tl.constexpr,
    stride_qi_b,
    stride_qi_s,
    stride_qi_h,
    stride_ki_b,
    stride_ki_s,
    stride_ki_h,
    stride_c_b,
    stride_c_s,
    stride_qo_b,
    stride_qo_h,
    stride_qo_s,
    stride_ko_b,
    stride_ko_h,
    stride_ko_s,
    qk_scale,
    eps,
    HAS_ROPE: tl.constexpr,
):
    bs = tl.program_id(0)
    h_idx = tl.program_id(1)
    b = bs // seqlen
    s = bs - b * seqlen

    is_q = h_idx < H_q
    h = h_idx if is_q else (h_idx - H_q)

    offs_half = tl.arange(0, HALF_D)
    if is_q:
        in_base = q_in_ptr + b * stride_qi_b + s * stride_qi_s + h * stride_qi_h
    else:
        in_base = k_in_ptr + b * stride_ki_b + s * stride_ki_s + h * stride_ki_h

    x_lo = tl.load(in_base + offs_half).to(tl.float32)
    x_hi = tl.load(in_base + HALF_D + offs_half).to(tl.float32)

    mean_sq = (tl.sum(x_lo * x_lo, axis=0) + tl.sum(x_hi * x_hi, axis=0)) / D
    rstd = tl.rsqrt(mean_sq + eps)
    tl.store(rstd_ptr + bs * (H_q + H_k) + h_idx, rstd)

    scale = qk_scale if is_q else 1.0
    y_lo = x_lo * rstd * scale
    y_hi = x_hi * rstd * scale

    if HAS_ROPE:
        c_base = cos_ptr + b * stride_c_b + s * stride_c_s
        s_base = sin_ptr + b * stride_c_b + s * stride_c_s
        cos_lo = tl.load(c_base + offs_half).to(tl.float32)
        cos_hi = tl.load(c_base + HALF_D + offs_half).to(tl.float32)
        sin_lo = tl.load(s_base + offs_half).to(tl.float32)
        sin_hi = tl.load(s_base + HALF_D + offs_half).to(tl.float32)
        out_lo = y_lo * cos_lo - y_hi * sin_lo
        out_hi = y_hi * cos_hi + y_lo * sin_hi
    else:
        out_lo = y_lo
        out_hi = y_hi

    if is_q:
        out_base = q_out_ptr + b * stride_qo_b + h * stride_qo_h + s * stride_qo_s
        tl.store(out_base + offs_half, out_lo.to(q_out_ptr.dtype.element_ty))
        tl.store(out_base + HALF_D + offs_half, out_hi.to(q_out_ptr.dtype.element_ty))
    else:
        out_base = k_out_ptr + b * stride_ko_b + h * stride_ko_h + s * stride_ko_s
        tl.store(out_base + offs_half, out_lo.to(k_out_ptr.dtype.element_ty))
        tl.store(out_base + HALF_D + offs_half, out_hi.to(k_out_ptr.dtype.element_ty))


@triton.jit(do_not_specialize=["batch", "seqlen"])
def _qk_norm_rope_bwd_kernel(
    q_in_ptr,
    k_in_ptr,
    cos_ptr,
    sin_ptr,
    dq_out_ptr,
    dk_out_ptr,
    rstd_ptr,
    dq_in_ptr,
    dk_in_ptr,
    batch,
    seqlen,
    H_q: tl.constexpr,
    H_k: tl.constexpr,
    D: tl.constexpr,
    HALF_D: tl.constexpr,
    stride_qi_b,
    stride_qi_s,
    stride_qi_h,
    stride_ki_b,
    stride_ki_s,
    stride_ki_h,
    stride_c_b,
    stride_c_s,
    stride_dqo_b,
    stride_dqo_h,
    stride_dqo_s,
    stride_dko_b,
    stride_dko_h,
    stride_dko_s,
    stride_dqi_b,
    stride_dqi_s,
    stride_dqi_h,
    stride_dki_b,
    stride_dki_s,
    stride_dki_h,
    qk_scale,
    HAS_ROPE: tl.constexpr,
):
    bs = tl.program_id(0)
    h_idx = tl.program_id(1)
    b = bs // seqlen
    s = bs - b * seqlen

    is_q = h_idx < H_q
    h = h_idx if is_q else (h_idx - H_q)
    offs_half = tl.arange(0, HALF_D)

    if is_q:
        do_base = dq_out_ptr + b * stride_dqo_b + h * stride_dqo_h + s * stride_dqo_s
        in_base = q_in_ptr + b * stride_qi_b + s * stride_qi_s + h * stride_qi_h
    else:
        do_base = dk_out_ptr + b * stride_dko_b + h * stride_dko_h + s * stride_dko_s
        in_base = k_in_ptr + b * stride_ki_b + s * stride_ki_s + h * stride_ki_h

    do_lo = tl.load(do_base + offs_half).to(tl.float32)
    do_hi = tl.load(do_base + HALF_D + offs_half).to(tl.float32)

    if HAS_ROPE:
        c_base = cos_ptr + b * stride_c_b + s * stride_c_s
        s_base = sin_ptr + b * stride_c_b + s * stride_c_s
        cos_lo = tl.load(c_base + offs_half).to(tl.float32)
        cos_hi = tl.load(c_base + HALF_D + offs_half).to(tl.float32)
        sin_lo = tl.load(s_base + offs_half).to(tl.float32)
        sin_hi = tl.load(s_base + HALF_D + offs_half).to(tl.float32)
        dy_lo = do_lo * cos_lo + do_hi * sin_hi
        dy_hi = do_hi * cos_hi - do_lo * sin_lo
    else:
        dy_lo = do_lo
        dy_hi = do_hi

    scale = qk_scale if is_q else 1.0
    g_lo = dy_lo * scale
    g_hi = dy_hi * scale

    x_lo = tl.load(in_base + offs_half).to(tl.float32)
    x_hi = tl.load(in_base + HALF_D + offs_half).to(tl.float32)
    rstd = tl.load(rstd_ptr + bs * (H_q + H_k) + h_idx).to(tl.float32)

    n_lo = x_lo * rstd
    n_hi = x_hi * rstd
    c = (tl.sum(g_lo * n_lo, axis=0) + tl.sum(g_hi * n_hi, axis=0)) / D
    dx_lo = rstd * (g_lo - n_lo * c)
    dx_hi = rstd * (g_hi - n_hi * c)

    if is_q:
        di_base = dq_in_ptr + b * stride_dqi_b + s * stride_dqi_s + h * stride_dqi_h
        tl.store(di_base + offs_half, dx_lo.to(dq_in_ptr.dtype.element_ty))
        tl.store(di_base + HALF_D + offs_half, dx_hi.to(dq_in_ptr.dtype.element_ty))
    else:
        di_base = dk_in_ptr + b * stride_dki_b + s * stride_dki_s + h * stride_dki_h
        tl.store(di_base + offs_half, dx_lo.to(dk_in_ptr.dtype.element_ty))
        tl.store(di_base + HALF_D + offs_half, dx_hi.to(dk_in_ptr.dtype.element_ty))


class _FusedQKNormRoPE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        qk_scale: float,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, seqlen, H_q, D = q.shape
        H_k = k.shape[2]
        if q.stride(-1) != 1:
            q = q.contiguous()
        if k.stride(-1) != 1:
            k = k.contiguous()
        has_rope = cos is not None and sin is not None
        if has_rope:
            if cos.stride(-1) != 1:
                cos = cos.contiguous()
            if sin.stride(-1) != 1:
                sin = sin.contiguous()
            cos_b_stride = cos.stride(0) if cos.shape[0] > 1 else 0
            cos_s_stride = cos.stride(1)
        else:
            cos_b_stride = 0
            cos_s_stride = 0

        q_out = torch.empty((batch, H_q, seqlen, D), device=q.device, dtype=q.dtype)
        k_out = torch.empty((batch, H_k, seqlen, D), device=k.device, dtype=k.dtype)
        rstd = torch.empty((batch * seqlen, H_q + H_k), device=q.device, dtype=torch.float32)

        cos_arg = cos if has_rope else q
        sin_arg = sin if has_rope else q
        if batch * seqlen > 0:
            _qk_norm_rope_fwd_kernel[(batch * seqlen, H_q + H_k)](
                q,
                k,
                cos_arg,
                sin_arg,
                q_out,
                k_out,
                rstd,
                batch,
                seqlen,
                H_q=H_q,
                H_k=H_k,
                D=D,
                HALF_D=D // 2,
                stride_qi_b=q.stride(0),
                stride_qi_s=q.stride(1),
                stride_qi_h=q.stride(2),
                stride_ki_b=k.stride(0),
                stride_ki_s=k.stride(1),
                stride_ki_h=k.stride(2),
                stride_c_b=cos_b_stride,
                stride_c_s=cos_s_stride,
                stride_qo_b=q_out.stride(0),
                stride_qo_h=q_out.stride(1),
                stride_qo_s=q_out.stride(2),
                stride_ko_b=k_out.stride(0),
                stride_ko_h=k_out.stride(1),
                stride_ko_s=k_out.stride(2),
                qk_scale=qk_scale,
                eps=eps,
                HAS_ROPE=has_rope,
            )

        ctx.save_for_backward(q, k, cos if has_rope else None, sin if has_rope else None, rstd)
        ctx.qk_scale = qk_scale
        ctx.has_rope = has_rope
        return q_out, k_out

    @staticmethod
    def backward(ctx, dq_out: torch.Tensor, dk_out: torch.Tensor):
        q, k, cos, sin, rstd = ctx.saved_tensors
        batch, seqlen, H_q, D = q.shape
        H_k = k.shape[2]
        if dq_out.stride(-1) != 1:
            dq_out = dq_out.contiguous()
        if dk_out.stride(-1) != 1:
            dk_out = dk_out.contiguous()
        dq_in = torch.empty((batch, seqlen, H_q, D), device=q.device, dtype=q.dtype)
        dk_in = torch.empty((batch, seqlen, H_k, D), device=k.device, dtype=k.dtype)
        has_rope = ctx.has_rope
        cos_b_stride = (cos.stride(0) if cos.shape[0] > 1 else 0) if has_rope else 0
        cos_s_stride = cos.stride(1) if has_rope else 0
        cos_arg = cos if has_rope else q
        sin_arg = sin if has_rope else q
        if batch * seqlen > 0:
            _qk_norm_rope_bwd_kernel[(batch * seqlen, H_q + H_k)](
                q,
                k,
                cos_arg,
                sin_arg,
                dq_out,
                dk_out,
                rstd,
                dq_in,
                dk_in,
                batch,
                seqlen,
                H_q=H_q,
                H_k=H_k,
                D=D,
                HALF_D=D // 2,
                stride_qi_b=q.stride(0),
                stride_qi_s=q.stride(1),
                stride_qi_h=q.stride(2),
                stride_ki_b=k.stride(0),
                stride_ki_s=k.stride(1),
                stride_ki_h=k.stride(2),
                stride_c_b=cos_b_stride,
                stride_c_s=cos_s_stride,
                stride_dqo_b=dq_out.stride(0),
                stride_dqo_h=dq_out.stride(1),
                stride_dqo_s=dq_out.stride(2),
                stride_dko_b=dk_out.stride(0),
                stride_dko_h=dk_out.stride(1),
                stride_dko_s=dk_out.stride(2),
                stride_dqi_b=dq_in.stride(0),
                stride_dqi_s=dq_in.stride(1),
                stride_dqi_h=dq_in.stride(2),
                stride_dki_b=dk_in.stride(0),
                stride_dki_s=dk_in.stride(1),
                stride_dki_h=dk_in.stride(2),
                qk_scale=ctx.qk_scale,
                HAS_ROPE=has_rope,
            )
        return dq_in, dk_in, None, None, None, None


# ---------------------------------------------------------------------------
# 3. Fused Gated Attention Output (x * sigmoid(gate))
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_elements"])
def _sigmoid_mul_fwd_kernel(x_ptr, g_ptr, y_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = x * tl.sigmoid(g)
    tl.store(y_ptr + offs, y.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _sigmoid_mul_bwd_kernel(x_ptr, g_ptr, dy_ptr, dx_ptr, dg_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    s = tl.sigmoid(g)
    dx = dy * s
    dg = dy * x * s * (1.0 - s)
    tl.store(dx_ptr + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)
    tl.store(dg_ptr + offs, dg.to(dg_ptr.dtype.element_ty), mask=mask)


class _FusedSigmoidMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        x_c = x.contiguous()
        g_c = gate.contiguous()
        y = torch.empty_like(x_c)
        n_elements = x_c.numel()
        if n_elements > 0:
            block = 1024
            _sigmoid_mul_fwd_kernel[(triton.cdiv(n_elements, block),)](x_c, g_c, y, n_elements, BLOCK=block)
        ctx.save_for_backward(x_c, g_c)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_c, g_c = ctx.saved_tensors
        dy_c = dy.contiguous()
        dx = torch.empty_like(x_c)
        dg = torch.empty_like(g_c)
        n_elements = x_c.numel()
        if n_elements > 0:
            block = 1024
            _sigmoid_mul_bwd_kernel[(triton.cdiv(n_elements, block),)](x_c, g_c, dy_c, dx, dg, n_elements, BLOCK=block)
        return dx, dg


# ---------------------------------------------------------------------------
# 4. Fused Chunked Softcapped Linear Cross-Entropy
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_rows", "vocab_size", "stride_z_row"])
def _softcap_ce_inplace_kernel(
    z_ptr,
    target_ptr,
    loss_ptr,
    correct_ptr,
    inv_norm_ptr,
    n_rows,
    vocab_size,
    stride_z_row,
    output_multiplier,
    softcap,
    scale_over_cap,
    ignore_index,
    COMPUTE_GRAD: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Per token row: online logsumexp + argmax over ``softcap * tanh(z * output_multiplier / softcap)``, then write
    exact ``dz = (p - 1_y) * inv_norm * output_multiplier * (1 - tanh^2(z * scale_over_cap))`` in-place into ``z``."""
    row = tl.program_id(0).to(tl.int64)
    row_ptr = z_ptr + row * stride_z_row
    target = tl.load(target_ptr + row).to(tl.int64)

    if target == ignore_index:
        tl.store(loss_ptr + row, 0.0)
        tl.store(correct_ptr + row, 0)
        if COMPUTE_GRAD:
            zeros = tl.zeros((BLOCK_V,), dtype=z_ptr.dtype.element_ty)
            for v0 in range(0, vocab_size, BLOCK_V):
                cols = v0 + tl.arange(0, BLOCK_V)
                tl.store(row_ptr + cols, zeros, mask=cols < vocab_size)
        return

    # Pass 1: branchless online logsumexp + target logit + argmax
    row_max = tl.full((), -float("inf"), dtype=tl.float32)
    lse_sum = tl.full((), 0.0, dtype=tl.float32)
    max_raw = tl.full((), -float("inf"), dtype=tl.float32)
    argmax_idx = tl.full((), -1, dtype=tl.int64)
    target_s = tl.full((), 0.0, dtype=tl.float32)

    for v0 in range(0, vocab_size, BLOCK_V):
        cols = v0 + tl.arange(0, BLOCK_V)
        mask = cols < vocab_size
        z = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)

        # Argmax on raw z (equivalent to softcapped z since output_multiplier > 0 and tanh is strictly monotone)
        tile_max_raw = tl.max(z, axis=0)
        tile_arg = tl.min(tl.where(mask & (z == tile_max_raw), cols.to(tl.int64), vocab_size), axis=0)
        better = tile_max_raw > max_raw
        argmax_idx = tl.where(better, tile_arg, argmax_idx)
        max_raw = tl.maximum(max_raw, tile_max_raw)

        t = tanh(z * scale_over_cap)
        s = tl.where(mask, t * softcap, -float("inf"))
        tile_max = tl.max(s, axis=0)
        new_max = tl.maximum(row_max, tile_max)
        lse_sum = lse_sum * tl.math.exp2((row_max - new_max) * _LOG2E) + tl.sum(
            tl.where(mask, tl.math.exp2((s - new_max) * _LOG2E), 0.0), axis=0
        )
        row_max = new_max

        is_target_elem = mask & (cols.to(tl.int64) == target)
        target_s = target_s + tl.sum(tl.where(is_target_elem, t * softcap, 0.0), axis=0)

    lse = row_max + tl.math.log2(lse_sum) * _LN2
    tl.store(loss_ptr + row, lse - target_s)
    tl.store(correct_ptr + row, tl.where(argmax_idx == target, 1, 0))

    if COMPUTE_GRAD:
        inv_norm = tl.load(inv_norm_ptr).to(tl.float32)
        lse_l2 = lse * _LOG2E
        for v0 in range(0, vocab_size, BLOCK_V):
            cols = v0 + tl.arange(0, BLOCK_V)
            mask = cols < vocab_size
            z = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            t = tanh(z * scale_over_cap)
            s = t * softcap
            p = tl.math.exp2(s * _LOG2E - lse_l2)
            is_t = (cols.to(tl.int64) == target).to(tl.float32)
            ds = (p - is_t) * inv_norm
            dz = ds * output_multiplier * (1.0 - t * t)
            tl.store(row_ptr + cols, dz.to(z_ptr.dtype.element_ty), mask=mask)


@functools.lru_cache(maxsize=1)
def _quack_gemm_tuned_fn():
    try:
        from quack.gemm_config import GemmConfig  # noqa: PLC0415
        from quack.gemm_interface import gemm_tuned  # noqa: PLC0415
    except ImportError:
        return None
    return gemm_tuned.fn, GemmConfig


@functools.lru_cache(maxsize=32)
def _quack_config(tm: int, tn: int, cm: int, cn: int, swap: bool):
    _, config = _quack_gemm_tuned_fn()
    return config(
        tile_m=tm, tile_n=tn, pingpong=tm == 128, is_dynamic_persistent=False,
        cluster_m=cm, cluster_n=cn, cluster_k=1, split_k=1, swap_ab=swap,
        max_swizzle_size=8, device_capacity=9, use_tma_gather=False,
    )


def _lm_mm(a, b, *, out=None):
    """Use only measured BF16 vocabulary GEMMs. Compacted tails retain the native path."""
    m, k = a.shape
    if (
        m in (512, 1024, 2048, 4096)
        and a.is_cuda and a.dtype == b.dtype == torch.bfloat16 and a.is_contiguous()
        and torch.cuda.get_device_capability(a.device)[0] == 9
        and env_flag("HALO_MUSE_QUACK_LM", True)
        and (ops := _quack_gemm_tuned_fn()) is not None
    ):
        cfg = None
        if k == 202048 and b.shape == (202048, 6656) and b.is_contiguous():
            if m == 512:
                cfg = _quack_config(256, 128, 1, 2, False)
            elif m == 4096:
                cfg = _quack_config(256, 208, 1, 2, True)
            else:
                cfg = _quack_config(256, 208, 2, 1, False)
        elif k == 6656 and b.shape == (6656, 202048) and b.t().is_contiguous() and m != 1024:
            cfg = _quack_config(256 if m == 4096 else 128, 208 if m == 512 else 192, 2, 1, False)
        if cfg is not None and (out is None or out.is_contiguous()):
            if out is None:
                out = a.new_empty((m, b.shape[1]))
            ops[0](a, b, out, C=None, config=cfg)
            return out
    return torch.mm(a, b, out=out)


class _FusedChunkedSoftcappedCE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        targets: torch.Tensor,
        output_multiplier: float,
        softcap: float,
        ignore_index: int,
        num_items_in_batch: torch.Tensor | int | None,
        chunk_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = hidden_states.shape
        hidden_size = orig_shape[-1]
        vocab_size = weight.shape[0]
        h_2d = hidden_states.reshape(-1, hidden_size)
        if h_2d.stride(-1) != 1:
            h_2d = h_2d.contiguous()
        t_1d = targets.reshape(-1).contiguous()
        n_rows = h_2d.shape[0]
        device = h_2d.device

        need_dh = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        need_db = bias is not None and ctx.needs_input_grad[2]
        compute_grad = need_dh or need_dw or need_db

        # Compact out ignored prompt tokens (target == ignore_index) before projecting through the 202k-vocab head.
        valid_idx = torch.nonzero(t_1d != ignore_index, as_tuple=False).squeeze(-1)
        n_valid = int(valid_idx.shape[0])

        if n_valid == 0:
            loss = torch.zeros((), device=device, dtype=torch.float32)
            acc = torch.zeros((), device=device, dtype=torch.float32)
            d_hidden = torch.zeros_like(h_2d) if need_dh else None
            d_weight = torch.zeros_like(weight) if need_dw else None
            d_bias = torch.zeros_like(bias) if need_db else None
            ctx.save_for_backward(d_hidden, d_weight, d_bias)
            ctx.orig_shape = orig_shape
            ctx.mark_non_differentiable(acc)
            return loss, acc

        if num_items_in_batch is not None:
            if isinstance(num_items_in_batch, torch.Tensor):
                denom = num_items_in_batch.to(device=device, dtype=torch.float32).clamp_min(1.0)
            else:
                denom = torch.tensor(max(float(num_items_in_batch), 1.0), device=device, dtype=torch.float32)
        else:
            denom = torch.tensor(float(n_valid), device=device, dtype=torch.float32)
        inv_norm = 1.0 / denom

        compacted = n_valid < n_rows
        if compacted:
            h_active = h_2d.index_select(0, valid_idx)
            t_active = t_1d.index_select(0, valid_idx)
        else:
            h_active = h_2d
            t_active = t_1d

        d_h_active = torch.empty_like(h_active) if need_dh else None
        d_weight = torch.zeros_like(weight, dtype=torch.float32) if need_dw else None
        d_bias = torch.zeros_like(bias, dtype=torch.float32) if need_db else None

        total_loss = torch.zeros((), device=device, dtype=torch.float32)
        total_correct = torch.zeros((), device=device, dtype=torch.int64)
        scale_over_cap = float(output_multiplier) / float(softcap)

        w_compute = weight if weight.dtype == h_active.dtype else weight.to(h_active.dtype)
        b_compute = None if bias is None else (bias if bias.dtype == h_active.dtype else bias.to(h_active.dtype))
        cur_chunk = min(chunk_size, n_valid)
        loss_buf = torch.empty((cur_chunk,), device=device, dtype=torch.float32)
        correct_buf = torch.empty((cur_chunk,), device=device, dtype=torch.int32)

        for start in range(0, n_valid, chunk_size):
            end = min(start + chunk_size, n_valid)
            m = end - start
            h_c = h_active[start:end]
            t_c = t_active[start:end]
            z_c = _lm_mm(h_c, w_compute.t()) if b_compute is None else F.linear(h_c, w_compute, b_compute)

            _softcap_ce_inplace_kernel[(m,)](
                z_c,
                t_c,
                loss_buf,
                correct_buf,
                inv_norm,
                m,
                vocab_size,
                z_c.stride(0),
                float(output_multiplier),
                float(softcap),
                scale_over_cap,
                ignore_index,
                COMPUTE_GRAD=compute_grad,
                BLOCK_V=4096,
                num_warps=8,
            )

            total_loss = total_loss + loss_buf[:m].sum()
            total_correct = total_correct + correct_buf[:m].sum(dtype=torch.int64)

            if need_dh:
                _lm_mm(z_c, w_compute, out=d_h_active[start:end])
            if need_dw:
                d_weight.add_(torch.mm(z_c.t(), h_c))
            if need_db:
                d_bias.add_(z_c.sum(dim=0, dtype=torch.float32))

        if need_dh:
            if compacted:
                d_hidden = torch.zeros_like(h_2d)
                d_hidden.index_copy_(0, valid_idx, d_h_active)
            else:
                d_hidden = d_h_active
        else:
            d_hidden = None

        loss = total_loss * inv_norm
        token_accuracy = total_correct.to(torch.float32) / float(n_valid)

        ctx.save_for_backward(
            d_hidden,
            None if d_weight is None else d_weight.to(weight.dtype),
            None if d_bias is None else d_bias.to(bias.dtype),
        )
        ctx.orig_shape = orig_shape
        ctx.mark_non_differentiable(token_accuracy)
        return loss, token_accuracy

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor, _grad_acc=None):
        d_hidden, d_weight, d_bias = ctx.saved_tensors
        scale = grad_loss.to(torch.float32)
        dh = None if d_hidden is None else (d_hidden * scale.to(d_hidden.dtype)).view(ctx.orig_shape)
        dw = None if d_weight is None else d_weight * scale.to(d_weight.dtype)
        db = None if d_bias is None else d_bias * scale.to(d_bias.dtype)
        return dh, dw, db, None, None, None, None, None, None


# ---------------------------------------------------------------------------
# Public helpers & warmups
# ---------------------------------------------------------------------------


def supports_muse_glimmer_norm(x: torch.Tensor) -> bool:
    """Whether the fused centered RMSNorm Triton kernels support ``x``."""
    return x.is_cuda and x.dtype in (torch.bfloat16, torch.float16, torch.float32) and x.shape[-1] <= 16384


def supports_muse_glimmer_qk_rope(q: torch.Tensor, k: torch.Tensor) -> bool:
    """Whether ``fused_qk_norm_rope`` supports ``q`` and ``k`` (power-of-two even ``head_dim <= 256``)."""
    D = q.shape[-1]
    return (
        q.is_cuda
        and q.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and k.dtype == q.dtype
        and D >= 16
        and D <= 256
        and (D & (D - 1)) == 0
    )


def fused_centered_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Compute ``(1 + weight) * rms_norm(x, eps)`` in fp32 and cast back to ``x.dtype``."""
    return _FusedCenteredRMSNorm.apply(x, weight, eps)


def fused_postnorm_residual_prenorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    w_post: torch.Tensor,
    w_pre: torch.Tensor,
    eps_post: float,
    eps_pre: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``new_res = residual + post_norm(x)`` and ``pre_norm(new_res)`` in one Triton pass."""
    return _FusedPostNormResidualPreNorm.apply(x, residual, w_post, w_pre, eps_post, eps_pre)


def fused_postnorm_residual_add(
    x: torch.Tensor, residual: torch.Tensor, w_post: torch.Tensor, eps_post: float
) -> torch.Tensor:
    """Compute ``residual + post_norm(x)`` in one Triton pass."""
    return _FusedPostNormResidualAdd.apply(x, residual, w_post, eps_post)


def fused_qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    qk_scale: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused QK-RMSNorm + ``qk_scale`` on Q + optional RoPE + ``[B, S, H, D] -> [B, H, S, D]`` transpose."""
    return _FusedQKNormRoPE.apply(q, k, cos, sin, float(qk_scale), float(eps))


def fused_sigmoid_mul(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Compute ``x * sigmoid(gate)`` in one Triton pass without saving ``sigmoid(gate)``."""
    return _FusedSigmoidMul.apply(x, gate)


def fused_chunked_softcapped_ce_loss(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    labels: torch.Tensor | None,
    output_multiplier: float,
    softcap: float,
    *,
    shift_labels: torch.Tensor | None = None,
    ignore_index: int = _IGNORE_INDEX,
    num_items_in_batch: torch.Tensor | int | None = None,
    chunk_size: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute shifted softcapped causal-LM cross-entropy and token accuracy without full ``[N, V]`` logits."""
    if shift_labels is None:
        if labels is None:
            raise ValueError("Either labels or shift_labels must be provided.")
        targets = torch.full_like(labels, ignore_index)
        targets[..., :-1] = labels[..., 1:]
    else:
        targets = shift_labels
    return _FusedChunkedSoftcappedCE.apply(
        hidden_states,
        weight,
        bias,
        targets,
        float(output_multiplier),
        float(softcap),
        ignore_index,
        num_items_in_batch,
        chunk_size,
    )


def warm_muse_glimmer_ops(
    device: torch.device,
    dtype: torch.dtype,
    hidden_size: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    vocab_size: int,
    *,
    norms_trainable: bool = False,
    head_trainable: bool = False,
) -> None:
    """Compile all Muse-Glimmer Triton forward and backward kernels once at model load."""
    if device.type != "cuda" or dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return
    x = torch.zeros((1, 8, hidden_size), device=device, dtype=dtype, requires_grad=True)
    res = torch.zeros((1, 8, hidden_size), device=device, dtype=dtype, requires_grad=True)
    w1 = torch.zeros((hidden_size,), device=device, dtype=dtype, requires_grad=norms_trainable)
    w2 = torch.zeros((hidden_size,), device=device, dtype=dtype, requires_grad=norms_trainable)

    y = fused_centered_rmsnorm(x, w1, 1e-6)
    torch.autograd.grad(y.sum(), [t for t in (x, w1) if t.requires_grad])

    nr, op = fused_postnorm_residual_prenorm(x, res, w1, w2, 1e-6, 1e-6)
    torch.autograd.grad((nr.sum() + op.sum()), [t for t in (x, res, w1, w2) if t.requires_grad])

    out = fused_postnorm_residual_add(x, res, w1, 1e-6)
    torch.autograd.grad(out.sum(), [t for t in (x, res, w1) if t.requires_grad])

    q = torch.zeros((1, 8, num_heads, head_dim), device=device, dtype=dtype, requires_grad=True)
    k = torch.zeros((1, 8, num_kv_heads, head_dim), device=device, dtype=dtype, requires_grad=True)
    cos = torch.ones((1, 8, head_dim), device=device, dtype=dtype)
    sin = torch.zeros((1, 8, head_dim), device=device, dtype=dtype)
    for c_arg, s_arg in ((cos, sin), (None, None)):
        qo, ko = fused_qk_norm_rope(q, k, c_arg, s_arg, 3.87, 1e-6)
        torch.autograd.grad(qo.sum() + ko.sum(), (q, k))

    g = torch.zeros((1, 8, num_heads * head_dim), device=device, dtype=dtype, requires_grad=True)
    a = torch.zeros((1, 8, num_heads * head_dim), device=device, dtype=dtype, requires_grad=True)
    torch.autograd.grad(fused_sigmoid_mul(a, g).sum(), (a, g))

    h = torch.zeros((1, 8, hidden_size), device=device, dtype=dtype, requires_grad=True)
    w_lm = torch.zeros((min(vocab_size, 4096), hidden_size), device=device, dtype=dtype, requires_grad=head_trainable)
    lbl = torch.ones((1, 8), device=device, dtype=torch.long)
    loss, _ = fused_chunked_softcapped_ce_loss(h, w_lm, None, lbl, 0.2, 20.0, chunk_size=8)
    torch.autograd.grad(loss, [t for t in (h, w_lm) if t.requires_grad])
