"""LoRAFusion (arXiv:2510.00206) vectorized graph-splitting Triton kernels with packed base-weight GEMMs
and zero-copy double-buffered streaming support for SwiGLU MLP, Quad Attention, and SigmoidMul outputs."""

from __future__ import annotations

import functools
import weakref

import torch
import triton
import triton.language as tl

from halo.env import env_flag
from halo.kernels.fused_lora import _sigmoid_mul_fwd_kernel, fused_lora_enabled
from halo.kernels.muse_glimmer_ops import (
    _centered_rmsnorm_fwd_kernel,
    _quack_config,
    _quack_gemm_tuned_fn,
    supports_muse_glimmer_norm,
)

_WARMED_SHAPES: set[tuple] = set()


@functools.lru_cache(maxsize=1)
def _muse_sm90_gemm_table():
    """Hopper SM90: cold-weight winners gated by whole-step results."""
    if _quack_gemm_tuned_fn() is None:
        return {}

    _c = _quack_config
    # Key: (M, K, N, B_col_major) -> GemmConfig (strict Hopper SM90 winners over cuBLAS).
    table = {
        # M=1024 (1k1)
        (1024, 8704, 6656, False): _c(256, 208, 2, 1, False),
        (1024, 4096, 6656, True): _c(256, 208, 2, 1, False),
        (1024, 6656, 39936, True): _c(256, 208, 2, 1, False),
        (1024, 39936, 6656, False): _c(256, 208, 2, 1, False),
        (1024, 19968, 6656, True): _c(256, 208, 1, 2, False),
        # M=2048 (2k1)
        (2048, 8704, 6656, False): _c(256, 208, 1, 2, True),
        (2048, 4096, 6656, True): _c(256, 208, 1, 2, False),
        (2048, 39936, 6656, False): _c(256, 208, 1, 2, True),
        (2048, 19968, 6656, True): _c(256, 208, 1, 2, True),
        (2048, 6656, 19968, False): _c(256, 208, 1, 2, True),
        # M=4096 (4k1, 2k2)
        (4096, 8704, 6656, False): _c(256, 208, 2, 1, True),
        (4096, 4096, 6656, True): _c(256, 208, 1, 2, True),
        (4096, 6656, 4096, False): _c(256, 128, 1, 2, False),
        (4096, 39936, 6656, False): _c(256, 208, 1, 2, True),
        (4096, 19968, 6656, True): _c(256, 208, 1, 2, False),
        # M=5120: retain the original dispatch under concurrent frozen-weight DMA.
        (5120, 6656, 8704, True): _c(256, 192, 1, 2, False),
        (5120, 6656, 4096, False): _c(256, 160, 1, 2, True),
        (5120, 6656, 19968, False): _c(256, 192, 1, 2, False),
        (8192, 6656, 39936, True): _c(256, 208, 2, 1, False),
    }
    for m in (8192, 16384, 32768):
        table[m, 4096, 6656, True] = _c(128, 208, 2, 1, False)
    for m in (16384, 32768):
        table[m, 6656, 39936, True] = _c(256, 192, 2, 1, False)
        table[m, 39936, 6656, False] = _c(256, 192, 1, 2, True)
    return table


def _frozen_base_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if (
        env_flag("HALO_LORAFUSION_QUACK_GEMM", True)
        and a.is_cuda
        and a.dtype == torch.bfloat16
        and b.dtype == torch.bfloat16
        and torch.cuda.get_device_capability(a.device)[0] == 9
    ):
        cfg = _muse_sm90_gemm_table().get((a.shape[0], a.shape[1], b.shape[1], b.stride(0) == 1))
        if cfg is not None:
            ops = _quack_gemm_tuned_fn()
            if ops is not None:
                out = torch.empty((a.shape[0], b.shape[1]), device=a.device, dtype=a.dtype)
                ops[0](a, b, out, C=None, config=cfg)
                return out
    return torch.mm(a, b)


def lorafusion_enabled() -> bool:
    """Whether LoRAFusion graph-splitting Triton kernels are enabled."""
    return fused_lora_enabled() and env_flag("HALO_LORAFUSION", True)


@triton.jit
def _rank16_diag_kernel(w0, w1, w2, w3, out, D0: tl.constexpr, D1: tl.constexpr, D2: tl.constexpr, R: tl.constexpr):
    first = tl.program_id(0) * 32
    rows = first + tl.arange(0, 32)
    cols = tl.arange(0, R)
    lane = cols % 16
    if first < D0:
        val = tl.load(w0 + rows[:, None] * 16 + lane[None, :], mask=cols[None, :] < 16, other=0)
    elif first < D0 + D1:
        val = tl.load(w1 + (rows[:, None] - D0) * 16 + lane[None, :], mask=cols[None, :] // 16 == 1, other=0)
    elif first < D0 + D1 + D2:
        val = tl.load(w2 + (rows[:, None] - D0 - D1) * 16 + lane[None, :], mask=cols[None, :] // 16 == 2, other=0)
    else:
        val = tl.load(w3 + (rows[:, None] - D0 - D1 - D2) * 16 + lane[None, :], mask=cols[None, :] >= 48, other=0)
    tl.store(out + rows[:, None] * R + cols[None, :], val)


def _packed_rank16_grads(dy, weights, hidden):
    """Two wider GEMMs: dH = dY @ block_diag(B), dB = diagonal blocks of dY.T @ H."""
    widths = tuple(w.shape[0] for w in weights)
    rank = len(weights) * 16
    packed = dy.new_empty((dy.shape[1], rank))
    w0, w1 = weights[:2]
    w2, w3 = weights[2:] if len(weights) == 4 else (w0, w1)
    _rank16_diag_kernel[(dy.shape[1] // 32,)](
        w0, w1, w2, w3, packed, widths[0], widths[1], 0 if rank == 32 else widths[2], rank,
    )
    dh = torch.mm(dy, packed)
    dw = torch.mm(dy.t(), torch.cat(hidden, dim=1))
    return (dh, *(block[:, 16 * i : 16 * (i + 1)].contiguous() for i, block in enumerate(dw.split(widths))))


def _quad_grads(dy, weights, hidden, needs):
    widths = tuple(w.shape[0] for w in weights)
    if (
        dy.dtype == torch.bfloat16 and dy.shape[0] in (1024, 2048, 4096, 8192, 16384, 32768) and all(needs)
        and all(w.shape[1] == 16 and w.is_contiguous() and w.shape[0] % 32 == 0 for w in weights)
        and torch.cuda.get_device_capability(dy.device)[0] == 9
    ):
        return _packed_rank16_grads(dy, weights, hidden)
    ranks = tuple(w.shape[1] for w in weights)
    dh = dy.new_empty((dy.shape[0], sum(ranks)))
    blocks = dy.split(widths, dim=1)
    for x, w, y in zip(blocks, weights, dh.split(ranks, dim=1), strict=True):
        torch.mm(x, w, out=y)
    return (dh, *(torch.mm(x.t(), h) if need else None for x, h, need in zip(blocks, hidden, needs, strict=True)))


def _swiglu_tile(gu, inter, rank):
    """Rows per CTA and backward warp count; forward stays at four warps."""
    if (
        rank == 16 and inter == 19968 and gu.dtype == torch.bfloat16
        and torch.cuda.get_device_capability(gu.device)[0] == 9
    ):
        return 16, 8
    return 32, 4


@triton.jit(do_not_specialize=["T_dim"])
def _lorafusion_swiglu_fwd_kernel(
    g_ptr,
    u_ptr,
    s_ptr,
    h0_ptr,
    b0_ptr,
    h1_ptr,
    b1_ptr,
    T_dim,
    I_dim,
    R0: tl.constexpr,
    R1: tl.constexpr,
    stride_g_t,
    stride_u_t,
    stride_s_t,
    stride_h0_t,
    stride_b0_i,
    stride_h1_t,
    stride_b1_i,
    BLOCK_T: tl.constexpr,
    BLOCK_I: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_i = tl.program_id(1)
    rt = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    ri = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    rr = tl.arange(0, BLOCK_R)
    mt = rt < T_dim
    mi = ri < I_dim
    mr0 = rr < R0
    mr1 = rr < R1
    mask2 = mt[:, None] & mi[None, :]
    out_ty: tl.constexpr = s_ptr.dtype.element_ty
    h0 = tl.load(
        h0_ptr + rt[:, None].to(tl.int64) * stride_h0_t + rr[None, :],
        mask=mt[:, None] & mr0[None, :],
        other=0.0,
    )
    b0 = tl.load(
        b0_ptr + ri[None, :].to(tl.int64) * stride_b0_i + rr[:, None],
        mask=mi[None, :] & mr0[:, None],
        other=0.0,
    )
    dg_lora = tl.dot(h0, b0, out_dtype=tl.float32)
    g_ptrs = g_ptr + rt[:, None].to(tl.int64) * stride_g_t + ri[None, :]
    g = tl.load(g_ptrs, mask=mask2, other=0.0).to(tl.float32) + dg_lora
    tl.store(g_ptrs, g.to(out_ty), mask=mask2)
    silu_g = g * tl.sigmoid(g)
    h1 = tl.load(
        h1_ptr + rt[:, None].to(tl.int64) * stride_h1_t + rr[None, :],
        mask=mt[:, None] & mr1[None, :],
        other=0.0,
    )
    b1 = tl.load(
        b1_ptr + ri[None, :].to(tl.int64) * stride_b1_i + rr[:, None],
        mask=mi[None, :] & mr1[:, None],
        other=0.0,
    )
    du_lora = tl.dot(h1, b1, out_dtype=tl.float32)
    u_ptrs = u_ptr + rt[:, None].to(tl.int64) * stride_u_t + ri[None, :]
    u = tl.load(u_ptrs, mask=mask2, other=0.0).to(tl.float32) + du_lora
    tl.store(u_ptrs, u.to(out_ty), mask=mask2)
    tl.store(s_ptr + rt[:, None].to(tl.int64) * stride_s_t + ri[None, :], (silu_g * u).to(out_ty), mask=mask2)


@triton.jit(do_not_specialize=["T_dim"])
def _lorafusion_dswiglu_bwd_kernel(
    g_ptr,
    u_ptr,
    ds_ptr,
    dg_ptr,
    du_ptr,
    s_ptr,
    dh_ptr,
    wa_ptr,
    T_dim,
    I_dim,
    R_dim: tl.constexpr,
    stride_gu_t,
    stride_s_t,
    stride_dh_t,
    stride_wa_r,
    BLOCK_T: tl.constexpr,
    BLOCK_I: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_i = tl.program_id(1)
    rt = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    ri = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    rr = tl.arange(0, BLOCK_R)
    mt = rt < T_dim
    mi = ri < I_dim
    mr = rr < R_dim
    dh = tl.load(
        dh_ptr + rt[:, None].to(tl.int64) * stride_dh_t + rr[None, :],
        mask=mt[:, None] & mr[None, :],
        other=0.0,
    )
    wa = tl.load(
        wa_ptr + rr[:, None].to(tl.int64) * stride_wa_r + ri[None, :],
        mask=mr[:, None] & mi[None, :],
        other=0.0,
    )
    ds_lora = tl.dot(dh, wa, out_dtype=tl.float32)
    mask2 = mt[:, None] & mi[None, :]
    offs_gu = rt[:, None].to(tl.int64) * stride_gu_t + ri[None, :]
    offs_s = rt[:, None].to(tl.int64) * stride_s_t + ri[None, :]
    out_ty: tl.constexpr = dg_ptr.dtype.element_ty
    # s_ptr may alias ds_ptr in-place: always load ds before storing s_ptr.
    ds = tl.load(ds_ptr + offs_s, mask=mask2, other=0.0, eviction_policy="evict_first").to(tl.float32) + ds_lora
    g = tl.load(g_ptr + offs_gu, mask=mask2, other=0.0, eviction_policy="evict_first").to(tl.float32)
    sig = tl.sigmoid(g)
    silu_g = g * sig
    dsig = sig + silu_g * (1.0 - sig)
    tl.store(du_ptr + offs_gu, (ds * silu_g).to(out_ty), mask=mask2)
    u = tl.load(u_ptr + offs_gu, mask=mask2, other=0.0, eviction_policy="evict_first").to(tl.float32)
    tl.store(s_ptr + offs_s, (silu_g * u).to(out_ty), mask=mask2)
    tl.store(dg_ptr + offs_gu, (ds * u * dsig).to(out_ty), mask=mask2)


@triton.jit(do_not_specialize=["T_dim"])
def _lorafusion_dsigmoid_bwd_kernel(
    x_ptr,
    g_ptr,
    ds_ptr,
    dx_ptr,
    dg_ptr,
    s_ptr,
    dh_ptr,
    wa_ptr,
    T_dim,
    D_dim,
    R_dim: tl.constexpr,
    stride_t,
    stride_dh_t,
    stride_wa_r,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_d = tl.program_id(1)
    rt = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    rd = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    rr = tl.arange(0, BLOCK_R)
    mt = rt < T_dim
    md = rd < D_dim
    mr = rr < R_dim
    dh = tl.load(
        dh_ptr + rt[:, None].to(tl.int64) * stride_dh_t + rr[None, :],
        mask=mt[:, None] & mr[None, :],
        other=0.0,
    )
    wa = tl.load(
        wa_ptr + rr[:, None].to(tl.int64) * stride_wa_r + rd[None, :],
        mask=mr[:, None] & md[None, :],
        other=0.0,
    )
    ds_lora = tl.dot(dh, wa, out_dtype=tl.float32)
    mask2 = mt[:, None] & md[None, :]
    offs = rt[:, None].to(tl.int64) * stride_t + rd[None, :]
    out_ty: tl.constexpr = dx_ptr.dtype.element_ty
    # s_ptr may alias ds_ptr in-place: always load ds before storing s_ptr.
    ds = tl.load(ds_ptr + offs, mask=mask2, other=0.0, eviction_policy="evict_first").to(tl.float32) + ds_lora
    g = tl.load(g_ptr + offs, mask=mask2, other=0.0, eviction_policy="evict_first").to(tl.float32)
    sig = tl.sigmoid(g)
    tl.store(dx_ptr + offs, (ds * sig).to(out_ty), mask=mask2)
    x = tl.load(x_ptr + offs, mask=mask2, other=0.0, eviction_policy="evict_first").to(tl.float32)
    s = x * sig
    tl.store(s_ptr + offs, s.to(out_ty), mask=mask2)
    tl.store(dg_ptr + offs, (ds * s * (1.0 - sig)).to(out_ty), mask=mask2)


@triton.jit(do_not_specialize=["T_dim"])
def _lorafusion_quad_add_split_kernel(
    y_in_ptr,
    y0_ptr,
    y1_ptr,
    y2_ptr,
    y3_ptr,
    h0_ptr,
    b0_ptr,
    h1_ptr,
    b1_ptr,
    h2_ptr,
    b2_ptr,
    h3_ptr,
    b3_ptr,
    T_dim,
    D0: tl.constexpr,
    D1: tl.constexpr,
    D2: tl.constexpr,
    D3: tl.constexpr,
    R_dim: tl.constexpr,
    stride_yin_t,
    stride_y0_t,
    stride_y1_t,
    stride_y2_t,
    stride_y3_t,
    stride_h_t,
    stride_b_n,
    BLOCK_T: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Add 4 LoRA-B slices to packed ``y_in [T, D0+D1+D2+D3]`` and scatter directly into 4 contiguous outputs."""
    pid_t = tl.program_id(0)
    pid_n = tl.program_id(1)
    rt = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    col_start = pid_n * BLOCK_N
    rn = col_start + tl.arange(0, BLOCK_N)
    rr = tl.arange(0, BLOCK_R)
    mt = rt < T_dim
    mr = rr < R_dim
    D01: tl.constexpr = D0 + D1
    D012: tl.constexpr = D01 + D2
    D_TOT: tl.constexpr = D012 + D3

    # Each block of BLOCK_N=128 falls cleanly inside one slice when D0, D1, D2, D3 are multiples of 128.
    if col_start < D0:
        local_n = rn
        mn = rn < D0
        h = tl.load(h0_ptr + rt[:, None].to(tl.int64) * stride_h_t + rr[None, :], mask=mt[:, None] & mr[None, :], other=0.0)
        b = tl.load(b0_ptr + local_n[None, :].to(tl.int64) * stride_b_n + rr[:, None], mask=mn[None, :] & mr[:, None], other=0.0)
        upd = tl.dot(h, b, out_dtype=tl.float32)
        mask2 = mt[:, None] & mn[None, :]
        y_val = tl.load(y_in_ptr + rt[:, None].to(tl.int64) * stride_yin_t + rn[None, :], mask=mask2, other=0.0).to(tl.float32) + upd
        tl.store(y0_ptr + rt[:, None].to(tl.int64) * stride_y0_t + local_n[None, :], y_val.to(y0_ptr.dtype.element_ty), mask=mask2)
    elif col_start < D01:
        local_n = rn - D0
        mn = rn < D01
        h = tl.load(h1_ptr + rt[:, None].to(tl.int64) * stride_h_t + rr[None, :], mask=mt[:, None] & mr[None, :], other=0.0)
        b = tl.load(b1_ptr + local_n[None, :].to(tl.int64) * stride_b_n + rr[:, None], mask=mn[None, :] & mr[:, None], other=0.0)
        upd = tl.dot(h, b, out_dtype=tl.float32)
        mask2 = mt[:, None] & mn[None, :]
        y_val = tl.load(y_in_ptr + rt[:, None].to(tl.int64) * stride_yin_t + rn[None, :], mask=mask2, other=0.0).to(tl.float32) + upd
        tl.store(y1_ptr + rt[:, None].to(tl.int64) * stride_y1_t + local_n[None, :], y_val.to(y1_ptr.dtype.element_ty), mask=mask2)
    elif col_start < D012:
        local_n = rn - D01
        mn = rn < D012
        h = tl.load(h2_ptr + rt[:, None].to(tl.int64) * stride_h_t + rr[None, :], mask=mt[:, None] & mr[None, :], other=0.0)
        b = tl.load(b2_ptr + local_n[None, :].to(tl.int64) * stride_b_n + rr[:, None], mask=mn[None, :] & mr[:, None], other=0.0)
        upd = tl.dot(h, b, out_dtype=tl.float32)
        mask2 = mt[:, None] & mn[None, :]
        y_val = tl.load(y_in_ptr + rt[:, None].to(tl.int64) * stride_yin_t + rn[None, :], mask=mask2, other=0.0).to(tl.float32) + upd
        tl.store(y2_ptr + rt[:, None].to(tl.int64) * stride_y2_t + local_n[None, :], y_val.to(y2_ptr.dtype.element_ty), mask=mask2)
    else:
        local_n = rn - D012
        mn = rn < D_TOT
        h = tl.load(h3_ptr + rt[:, None].to(tl.int64) * stride_h_t + rr[None, :], mask=mt[:, None] & mr[None, :], other=0.0)
        b = tl.load(b3_ptr + local_n[None, :].to(tl.int64) * stride_b_n + rr[:, None], mask=mn[None, :] & mr[:, None], other=0.0)
        upd = tl.dot(h, b, out_dtype=tl.float32)
        mask2 = mt[:, None] & mn[None, :]
        y_val = tl.load(y_in_ptr + rt[:, None].to(tl.int64) * stride_yin_t + rn[None, :], mask=mask2, other=0.0).to(tl.float32) + upd
        tl.store(y3_ptr + rt[:, None].to(tl.int64) * stride_y3_t + local_n[None, :], y_val.to(y3_ptr.dtype.element_ty), mask=mask2)


class _PackedLoRAFusionSwiGLUMLP(torch.autograd.Function):
    """Packed-base SwiGLU frozen-base LoRA MLP: 1 single ``x @ W_gu.T`` forward GEMM, 1 single ``dgu @ W_gu``
    backward GEMM, zero saved ``s`` intermediate, and zero-copy streaming handle support (never saves ``W_*``)."""

    @staticmethod
    def forward(
        ctx,
        x,
        weight_handle,
        wag,
        wblg,
        sg: float,
        wau,
        wblu,
        su: float,
        wad,
        wbld,
        sd: float,
    ):
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        w_gu, w_dn = weight_handle.get_mlp_fwd()
        n_tok = x_2d.shape[0]
        inter = w_gu.shape[0] // 2
        rg, ru = wag.shape[0], wau.shape[0]

        wa_cat = torch.cat((wag, wau), dim=0)
        h_cat = torch.mm(x_2d, wa_cat.t())
        if sg == su:
            if sg != 1.0:
                h_cat.mul_(sg)
            hg = h_cat[:, :rg]
            hu = h_cat[:, rg:]
        else:
            hg = h_cat[:, :rg].contiguous()
            hu = h_cat[:, rg:].contiguous()
            if sg != 1.0:
                hg.mul_(sg)
            if su != 1.0:
                hu.mul_(su)

        gu_2d = _frozen_base_mm(x_2d, w_gu.t())
        g_2d = gu_2d[:, :inter]
        u_2d = gu_2d[:, inter:]
        s_2d = torch.empty((n_tok, inter), device=x_2d.device, dtype=x_2d.dtype)
        if n_tok > 0 and inter > 0:
            block_r = max(16, triton.next_power_of_2(max(rg, ru)))
            block_t, _ = _swiglu_tile(gu_2d, inter, max(rg, ru))
            _lorafusion_swiglu_fwd_kernel[(triton.cdiv(n_tok, block_t), triton.cdiv(inter, 128))](
                g_2d,
                u_2d,
                s_2d,
                hg,
                wblg,
                hu,
                wblu,
                n_tok,
                inter,
                rg,
                ru,
                gu_2d.stride(0),
                gu_2d.stride(0),
                s_2d.stride(0),
                hg.stride(0),
                wblg.stride(0),
                hu.stride(0),
                wblu.stride(0),
                BLOCK_T=block_t,
                BLOCK_I=128,
                BLOCK_R=block_r,
                num_warps=4,
                num_stages=2,
            )
        out = _frozen_base_mm(s_2d, w_dn.t())
        weight_handle.release_fwd()
        hd = torch.mm(s_2d, wad.t())
        if sd != 1.0:
            hd.mul_(sd)
        torch.addmm(out, hd, wbld.t(), beta=1.0, alpha=1.0, out=out)
        del s_2d

        ctx.save_for_backward(x_2d, gu_2d, hg, hu, hd, wa_cat, wblg, wblu, wad, wbld)
        ctx.weight_handle = weight_handle
        ctx.rg = rg
        ctx.scales = (sg, su, sd)
        ctx.orig_shape = orig_shape
        return out.view(*orig_shape[:-1], w_dn.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, gu_2d, hg, hu, hd, wa_cat, wblg, wblu, wad, wbld = ctx.saved_tensors
        sg, su, sd = ctx.scales
        rg = ctx.rg
        w_gu, w_dn = ctx.weight_handle.get_mlp_bwd()
        dy_2d = grad_out.reshape(-1, grad_out.shape[-1])
        if not dy_2d.is_contiguous():
            dy_2d = dy_2d.contiguous()

        dhd = torch.mm(dy_2d, wbld)
        if sd != 1.0:
            dhd.mul_(sd)
        g_wbld = torch.mm(dy_2d.t(), hd) if ctx.needs_input_grad[9] else None
        ds_2d = _frozen_base_mm(dy_2d, w_dn)

        n_tok, two_i = gu_2d.shape
        inter = two_i // 2
        g_2d = gu_2d[:, :inter]
        u_2d = gu_2d[:, inter:]
        dgu_2d = torch.empty_like(gu_2d)
        dg_2d = dgu_2d[:, :inter]
        du_2d = dgu_2d[:, inter:]
        rd = wad.shape[0]
        if n_tok > 0 and inter > 0:
            block_r = max(16, triton.next_power_of_2(rd))
            block_t, warps = _swiglu_tile(gu_2d, inter, rd)
            _lorafusion_dswiglu_bwd_kernel[(triton.cdiv(n_tok, block_t), triton.cdiv(inter, 128))](
                g_2d,
                u_2d,
                ds_2d,
                dg_2d,
                du_2d,
                ds_2d,
                dhd,
                wad,
                n_tok,
                inter,
                rd,
                gu_2d.stride(0),
                ds_2d.stride(0),
                dhd.stride(0),
                wad.stride(0),
                BLOCK_T=block_t,
                BLOCK_I=128,
                BLOCK_R=block_r,
                num_warps=warps,
                num_stages=2,
            )
        g_wad = torch.mm(dhd.t(), ds_2d) if ctx.needs_input_grad[8] else None
        del ds_2d, dhd

        ru = wa_cat.shape[0] - rg
        dh_cat = torch.empty((n_tok, rg + ru), device=dy_2d.device, dtype=dy_2d.dtype)
        torch.mm(dg_2d, wblg, out=dh_cat[:, :rg])
        torch.mm(du_2d, wblu, out=dh_cat[:, rg:])
        g_wblg = torch.mm(dg_2d.t(), hg) if ctx.needs_input_grad[3] else None
        g_wblu = torch.mm(du_2d.t(), hu) if ctx.needs_input_grad[6] else None
        if sg == su:
            if sg != 1.0:
                dh_cat.mul_(sg)
        else:
            if sg != 1.0:
                dh_cat[:, :rg].mul_(sg)
            if su != 1.0:
                dh_cat[:, rg:].mul_(su)

        if ctx.needs_input_grad[2] or ctx.needs_input_grad[5]:
            g_wa_cat = torch.mm(dh_cat.t(), x_2d)
            g_wag = g_wa_cat[:rg] if ctx.needs_input_grad[2] else None
            g_wau = g_wa_cat[rg:] if ctx.needs_input_grad[5] else None
        else:
            g_wag = g_wau = None

        grad_x = None
        if ctx.needs_input_grad[0]:
            grad_x = _frozen_base_mm(dgu_2d, w_gu)
            torch.addmm(grad_x, dh_cat, wa_cat, beta=1.0, alpha=1.0, out=grad_x)
            grad_x = grad_x.view(ctx.orig_shape)

        return grad_x, None, g_wag, g_wblg, None, g_wau, g_wblu, None, g_wad, g_wbld, None


class _PackedLoRAFusionQuadAttn(torch.autograd.Function):
    """Packed-base Quad Attention LoRA (Q, K, V, Gate): 1 single ``x @ W_qkvg.T`` fwd GEMM, 1 fused Triton
    LoRA-B update kernel, 1 single ``dy_qkvg @ W_qkvg`` bwd GEMM, and zero-copy streaming handle release."""

    @staticmethod
    def forward(
        ctx,
        x,
        weight_handle,
        dims: tuple[int, int, int, int],
        wa0,
        wbl0,
        s0: float,
        wa1,
        wbl1,
        s1: float,
        wa2,
        wbl2,
        s2: float,
        wa3,
        wbl3,
        s3: float,
    ):
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        w_qkvg = weight_handle.get_qkvg_fwd()
        n_tok = x_2d.shape[0]
        d0, d1, d2, d3 = dims
        r0, r1, r2, r3 = wa0.shape[0], wa1.shape[0], wa2.shape[0], wa3.shape[0]

        wa_cat = torch.cat((wa0, wa1, wa2, wa3), dim=0)
        h_cat = torch.mm(x_2d, wa_cat.t())
        if s0 == s1 == s2 == s3:
            if s0 != 1.0:
                h_cat.mul_(s0)
            h0 = h_cat[:, :r0]
            h1 = h_cat[:, r0 : r0 + r1]
            h2 = h_cat[:, r0 + r1 : r0 + r1 + r2]
            h3 = h_cat[:, r0 + r1 + r2 :]
        else:
            h0 = h_cat[:, :r0].contiguous()
            h1 = h_cat[:, r0 : r0 + r1].contiguous()
            h2 = h_cat[:, r0 + r1 : r0 + r1 + r2].contiguous()
            h3 = h_cat[:, r0 + r1 + r2 :].contiguous()
            if s0 != 1.0:
                h0.mul_(s0)
            if s1 != 1.0:
                h1.mul_(s1)
            if s2 != 1.0:
                h2.mul_(s2)
            if s3 != 1.0:
                h3.mul_(s3)

        y_cat = _frozen_base_mm(x_2d, w_qkvg.t())
        tot_d = d0 + d1 + d2 + d3
        can_triton = (
            n_tok > 0
            and r0 == r1 == r2 == r3
            and r0 <= 64
            and (d0 % 128 == 0 and d1 % 128 == 0 and d2 % 128 == 0 and d3 % 128 == 0)
            and h0.stride(0) == h1.stride(0) == h2.stride(0) == h3.stride(0)
            and wbl0.stride(1) == 1
            and wbl1.stride(1) == 1
            and wbl2.stride(1) == 1
            and wbl3.stride(1) == 1
        )
        if can_triton:
            y0 = torch.empty((n_tok, d0), device=x_2d.device, dtype=y_cat.dtype)
            y1 = torch.empty((n_tok, d1), device=x_2d.device, dtype=y_cat.dtype)
            y2 = torch.empty((n_tok, d2), device=x_2d.device, dtype=y_cat.dtype)
            y3 = torch.empty((n_tok, d3), device=x_2d.device, dtype=y_cat.dtype)
            _lorafusion_quad_add_split_kernel[(triton.cdiv(n_tok, 64), triton.cdiv(tot_d, 128))](
                y_cat,
                y0,
                y1,
                y2,
                y3,
                h0,
                wbl0,
                h1,
                wbl1,
                h2,
                wbl2,
                h3,
                wbl3,
                n_tok,
                d0,
                d1,
                d2,
                d3,
                r0,
                y_cat.stride(0),
                y0.stride(0),
                y1.stride(0),
                y2.stride(0),
                y3.stride(0),
                h0.stride(0),
                wbl0.stride(0),
                BLOCK_T=64,
                BLOCK_N=128,
                BLOCK_R=max(16, triton.next_power_of_2(r0)),
                num_warps=4,
                num_stages=2,
            )
            del y_cat
        else:
            o1 = d0 + d1
            o2 = o1 + d2
            y0 = y_cat[:, :d0].contiguous()
            y1 = y_cat[:, d0:o1].contiguous()
            y2 = y_cat[:, o1:o2].contiguous()
            y3 = y_cat[:, o2:].contiguous()
            del y_cat
            y0.addmm_(h0, wbl0.t())
            y1.addmm_(h1, wbl1.t())
            y2.addmm_(h2, wbl2.t())
            y3.addmm_(h3, wbl3.t())

        ctx.save_for_backward(x_2d, h0, h1, h2, h3, wa_cat, wbl0, wbl1, wbl2, wbl3)
        ctx.weight_handle = weight_handle
        ctx.dims = dims
        ctx.ranks = (r0, r1, r2, r3)
        ctx.scales = (s0, s1, s2, s3)
        ctx.orig_shape = orig_shape

        b_dims = orig_shape[:-1]
        return (
            y0.view(*b_dims, d0),
            y1.view(*b_dims, d1),
            y2.view(*b_dims, d2),
            y3.view(*b_dims, d3),
        )

    @staticmethod
    def backward(ctx, g0, g1, g2, g3):
        x_2d, h0, h1, h2, h3, wa_cat, wbl0, wbl1, wbl2, wbl3 = ctx.saved_tensors
        s0, s1, s2, s3 = ctx.scales
        d0, d1, d2, d3 = ctx.dims
        r0, r1, r2, r3 = ctx.ranks
        w_qkvg = ctx.weight_handle.get_qkvg_bwd()

        n_tok = x_2d.shape[0]
        dy0 = torch.zeros((n_tok, d0), device=x_2d.device, dtype=x_2d.dtype) if g0 is None else g0.reshape(-1, d0)
        dy1 = torch.zeros((n_tok, d1), device=x_2d.device, dtype=x_2d.dtype) if g1 is None else g1.reshape(-1, d1)
        dy2 = torch.zeros((n_tok, d2), device=x_2d.device, dtype=x_2d.dtype) if g2 is None else g2.reshape(-1, d2)
        dy3 = torch.zeros((n_tok, d3), device=x_2d.device, dtype=x_2d.dtype) if g3 is None else g3.reshape(-1, d3)
        dy_cat = torch.cat((dy0, dy1, dy2, dy3), dim=1)
        grad_x = _frozen_base_mm(dy_cat, w_qkvg) if ctx.needs_input_grad[0] else None
        # Release the streaming ring-buffer slot immediately after reading w_qkvg so comm_stream overlaps LoRA GEMMs.
        ctx.weight_handle.release_bwd()
        dh_cat, g_wbl0, g_wbl1, g_wbl2, g_wbl3 = _quad_grads(
            dy_cat, (wbl0, wbl1, wbl2, wbl3), (h0, h1, h2, h3), ctx.needs_input_grad[4:14:3],
        )

        if s0 == s1 == s2 == s3:
            if s0 != 1.0:
                dh_cat.mul_(s0)
        else:
            if s0 != 1.0:
                dh_cat[:, :r0].mul_(s0)
            if s1 != 1.0:
                dh_cat[:, r0 : r0 + r1].mul_(s1)
            if s2 != 1.0:
                dh_cat[:, r0 + r1 : r0 + r1 + r2].mul_(s2)
            if s3 != 1.0:
                dh_cat[:, r0 + r1 + r2 :].mul_(s3)

        if any(ctx.needs_input_grad[i] for i in (3, 6, 9, 12)):
            g_wa_cat = torch.mm(dh_cat.t(), x_2d)
            g_wa0 = g_wa_cat[:r0] if ctx.needs_input_grad[3] else None
            g_wa1 = g_wa_cat[r0 : r0 + r1] if ctx.needs_input_grad[6] else None
            g_wa2 = g_wa_cat[r0 + r1 : r0 + r1 + r2] if ctx.needs_input_grad[9] else None
            g_wa3 = g_wa_cat[r0 + r1 + r2 :] if ctx.needs_input_grad[12] else None
        else:
            g_wa0 = g_wa1 = g_wa2 = g_wa3 = None

        if grad_x is not None:
            torch.addmm(grad_x, dh_cat, wa_cat, beta=1.0, alpha=1.0, out=grad_x)
            grad_x = grad_x.view(ctx.orig_shape)
        return (
            grad_x,
            None,
            None,
            g_wa0,
            g_wbl0,
            None,
            g_wa1,
            g_wbl1,
            None,
            g_wa2,
            g_wbl2,
            None,
            g_wa3,
            g_wbl3,
            None,
        )


class _PackedLoRAFusionSigmoidMulOut(torch.autograd.Function):
    """Streaming-compatible ``o_proj(x * sigmoid(gate))`` frozen-base LoRA fusing ``dh @ w_a`` into dSigmoidMul."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, gate: torch.Tensor, weight_handle, w_a: torch.Tensor, w_b: torch.Tensor, scaling: float):
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
        g_2d = gate.reshape(-1, orig_shape[-1]).contiguous()
        w_o = weight_handle.get_o_fwd()
        s_2d = torch.empty_like(x_2d)
        n = x_2d.numel()
        if n > 0:
            _sigmoid_mul_fwd_kernel[(triton.cdiv(n, 1024),)](x_2d, g_2d, s_2d, n, BLOCK=1024, num_warps=8)
        out = _frozen_base_mm(s_2d, w_o.t())
        h = torch.mm(s_2d, w_a.t())
        if scaling != 1.0:
            h.mul_(scaling)
        torch.addmm(out, h, w_b.t(), beta=1.0, alpha=1.0, out=out)
        del s_2d
        ctx.save_for_backward(x_2d, g_2d, h, w_a, w_b)
        ctx.weight_handle = weight_handle
        ctx.scaling = scaling
        ctx.orig_shape = orig_shape
        return out.view(*orig_shape[:-1], w_o.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, g_2d, h, w_a, w_b = ctx.saved_tensors
        w_o = ctx.weight_handle.get_o_bwd()
        scaling = ctx.scaling
        dy_2d = grad_out.reshape(-1, grad_out.shape[-1])
        if not dy_2d.is_contiguous():
            dy_2d = dy_2d.contiguous()
        dh = torch.mm(dy_2d, w_b)
        if scaling != 1.0:
            dh.mul_(scaling)
        grad_w_b = torch.mm(dy_2d.t(), h) if ctx.needs_input_grad[4] else None
        ds_2d = _frozen_base_mm(dy_2d, w_o)
        dx_2d = torch.empty_like(x_2d)
        dg_2d = torch.empty_like(g_2d)
        n_tok, dim = x_2d.shape
        rank = w_a.shape[0]
        if n_tok > 0 and dim > 0:
            _lorafusion_dsigmoid_bwd_kernel[(triton.cdiv(n_tok, 32), triton.cdiv(dim, 128))](
                x_2d,
                g_2d,
                ds_2d,
                dx_2d,
                dg_2d,
                ds_2d,
                dh,
                w_a,
                n_tok,
                dim,
                rank,
                x_2d.stride(0),
                dh.stride(0),
                w_a.stride(0),
                BLOCK_T=32,
                BLOCK_D=128,
                BLOCK_R=max(16, triton.next_power_of_2(rank)),
                num_warps=4,
                num_stages=2,
            )
        grad_w_a = torch.mm(dh.t(), ds_2d) if ctx.needs_input_grad[3] else None
        del ds_2d
        return dx_2d.view(ctx.orig_shape), dg_2d.view(ctx.orig_shape), None, grad_w_a, grad_w_b, None


class _ReplayLease(torch.autograd.Function):
    """A retained backward graph must not have its saved activations overwritten."""

    @staticmethod
    def forward(ctx, owner, x):
        marker = x.new_empty(0)
        owner.lease = weakref.ref(marker)
        ctx.save_for_backward(marker)
        return x

    @staticmethod
    def backward(ctx, grad):
        return None, grad


class _ProjectionGraph:
    """Learn the ordered projections in one eager pass; capture their forwards and reverse backwards together."""

    def __init__(self, pool):
        self.pool = pool
        self.specs = []
        self.callables = None
        self.next_idx = 0
        self.lease = None
        self.stream = torch.cuda.current_stream()

    @staticmethod
    def _bind(fn, constants):
        def call(*tensors):
            it = iter(tensors)
            return fn.apply(*(next(it) if c is None else c for c in constants))

        return call

    def _capture(self):
        functions = tuple(self._bind(fn, constants) for fn, constants, _ in self.specs)
        # Never use live FSDP parameter storage as a static input: it can be freed after reshard.
        samples = tuple(
            tuple(torch.zeros(shape, device=device, dtype=dtype, requires_grad=grad)
                  for shape, device, dtype, grad in metadata)
            for _, _, metadata in self.specs
        )
        with torch.autocast("cuda", enabled=False, cache_enabled=False):
            self.callables = torch.cuda.make_graphed_callables(
                functions, samples, num_warmup_iters=1, pool=self.pool,
            )

    def run(self, fn, args):
        tensors = tuple(t for t in args if isinstance(t, torch.Tensor))
        spec = (
            fn,
            tuple(None if isinstance(t, torch.Tensor) else t for t in args),
            tuple((t.shape, t.device, t.dtype, t.requires_grad) for t in tensors),
        )
        if torch.cuda.current_stream() != self.stream or not tensors[0].requires_grad:
            return fn.apply(*args)
        if self.callables is None:
            if not self.specs or spec != self.specs[0]:
                if len(self.specs) < 96:
                    self.specs.append(spec)
                return fn.apply(*args)
            self._capture()
        idx = self.next_idx
        if spec != self.specs[idx]:
            return fn.apply(*args)
        if idx == 0:
            if self.lease is not None and self.lease() is not None:
                return fn.apply(*args)
            tensors = (_ReplayLease.apply(self, tensors[0]), *tensors[1:])
        self.next_idx = (idx + 1) % len(self.specs)
        return self.callables[idx](*tensors)


def _project(fn, handle, *args):
    state = getattr(handle, "graph_state", None)
    x = args[0]
    if (
        state is not None and getattr(handle, "allow_replay", False)
        and torch.is_grad_enabled() and x.requires_grad and x.dtype == torch.bfloat16
        and torch.cuda.get_device_capability(x.device)[0] == 9
        and env_flag("HALO_MUSE_BLOCK_GRAPHS", True) and not torch.cuda.is_current_stream_capturing()
    ):
        tokens = x.numel() // x.shape[-1]
        # Bound static inputs, outputs, and their gradients by the measured free HBM at each length.
        if tokens == 2048 and handle.layer_index < 6:
            if not state:
                state["tokens"] = tokens
                state["graph"] = _ProjectionGraph(torch.cuda.graph_pool_handle())
            if tokens == state["tokens"]:
                return state["graph"].run(fn, args)
    return fn.apply(*args)


def _extract_lora_adapters_only(mod: torch.nn.Module, dtype: torch.dtype):
    """Extract ``(w_a, w_b, scaling)`` for a single-adapter no-dropout PEFT LoRA when base weight is managed externally."""
    if not (hasattr(mod, "lora_A") and hasattr(mod, "active_adapters")):
        return None
    if mod.merged or mod.disable_adapters or len(mod.active_adapters) != 1:
        return None
    if mod._forward_hooks or mod._forward_pre_hooks:
        return None
    adapter = mod.active_adapters[0]
    if adapter not in mod.lora_A or getattr(mod, "use_dora", {}).get(adapter, False):
        return None
    drop = mod.lora_dropout[adapter]
    if isinstance(drop, torch.nn.Dropout) and drop.p > 0.0 and drop.training:
        return None
    if not isinstance(drop, (torch.nn.Identity, torch.nn.Dropout)):
        return None
    ma, mb = mod.lora_A[adapter], mod.lora_B[adapter]
    if (
        type(ma) is not torch.nn.Linear
        or type(mb) is not torch.nn.Linear
        or ma.bias is not None
        or mb.bias is not None
        or ma._forward_hooks
        or mb._forward_hooks
    ):
        return None
    wa, wbl = ma.weight, mb.weight
    if not (wa.is_cuda and wbl.is_cuda and type(wa.data) is torch.Tensor and type(wbl.data) is torch.Tensor):
        return None
    if not (wa.dtype == wbl.dtype == dtype):
        return None
    sc = mod.scaling[adapter]
    if isinstance(sc, torch.Tensor):
        return None
    return (wa, wbl, float(sc))


def try_packed_lorafusion_quad_attn(
    x: torch.Tensor,
    weight_handle,
    q_mod: torch.nn.Module,
    k_mod: torch.nn.Module,
    v_mod: torch.nn.Module,
    g_mod: torch.nn.Module,
):
    """Run packed-base Quad Attention LoRA using ``weight_handle`` (pinned or double-buffered streamed)."""
    if weight_handle is None or not (lorafusion_enabled() and x.is_cuda and x.dtype in (torch.bfloat16, torch.float16)):
        return None
    if torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") != x.dtype:
        return None
    if weight_handle.dtype != x.dtype:
        return None
    p0 = _extract_lora_adapters_only(q_mod, x.dtype)
    p1 = _extract_lora_adapters_only(k_mod, x.dtype)
    p2 = _extract_lora_adapters_only(v_mod, x.dtype)
    p3 = _extract_lora_adapters_only(g_mod, x.dtype)
    if p0 is None or p1 is None or p2 is None or p3 is None:
        return None
    return _project(
        _PackedLoRAFusionQuadAttn, weight_handle,
        x,
        weight_handle,
        weight_handle.qkvg_dims,
        p0[0], p0[1], p0[2],
        p1[0], p1[1], p1[2],
        p2[0], p2[1], p2[2],
        p3[0], p3[1], p3[2],
    )


def try_packed_lorafusion_sigmoid_mul_out(
    x: torch.Tensor, gate: torch.Tensor, weight_handle, o_mod: torch.nn.Module
) -> torch.Tensor | None:
    """Run packed/streamed LoRAFusion ``o_proj(x * sigmoid(gate))``."""
    if weight_handle is None or not (lorafusion_enabled() and x.is_cuda and gate.is_cuda and x.dtype in (torch.bfloat16, torch.float16)):
        return None
    if x.shape != gate.shape or gate.dtype != x.dtype or weight_handle.dtype != x.dtype:
        return None
    if torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") != x.dtype:
        return None
    p = _extract_lora_adapters_only(o_mod, x.dtype)
    if p is None or p[0].shape[0] > 64 or p[0].stride(1) != 1:
        return None
    return _project(_PackedLoRAFusionSigmoidMulOut, weight_handle, x, gate, weight_handle, p[0], p[1], p[2])


def try_packed_lorafusion_swiglu_mlp(
    x: torch.Tensor, weight_handle, gate_mod: torch.nn.Module, up_mod: torch.nn.Module, down_mod: torch.nn.Module
) -> torch.Tensor | None:
    """Run packed/streamed LoRAFusion SwiGLU MLP with 1 single ``W_gu`` GEMM fwd & bwd."""
    if weight_handle is None or not (lorafusion_enabled() and x.is_cuda and x.dtype in (torch.bfloat16, torch.float16)):
        return None
    if weight_handle.dtype != x.dtype:
        return None
    if torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") != x.dtype:
        return None
    pg = _extract_lora_adapters_only(gate_mod, x.dtype)
    pu = _extract_lora_adapters_only(up_mod, x.dtype)
    pd = _extract_lora_adapters_only(down_mod, x.dtype)
    if pg is None or pu is None or pd is None:
        return None
    if max(pg[0].shape[0], pu[0].shape[0], pd[0].shape[0]) > 64:
        return None
    if not (pg[1].stride(1) == 1 and pu[1].stride(1) == 1 and pd[0].stride(1) == 1):
        return None
    return _project(
        _PackedLoRAFusionSwiGLUMLP, weight_handle,
        x, weight_handle, pg[0], pg[1], pg[2], pu[0], pu[1], pu[2], pd[0], pd[1], pd[2]
    )


@triton.jit(do_not_specialize=["n_rows"])
def _centered_rmsnorm_bwd_recomp_nodw_kernel(
    x_ptr,
    w_ptr,
    dy_ptr,
    rstd_ptr,
    dx_ptr,
    y_recomp_ptr,
    n_rows,
    D: tl.constexpr,
    stride_x_row,
    stride_dy_row,
    stride_dx_row,
    stride_yr_row,
    NEED_DX: tl.constexpr,
    NEED_RECOMP: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Fused CenteredRMSNorm backward (frozen ``w``) + exact in-place recomputation of ``y = x * rstd * (1 + w)``."""
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    x = tl.load(x_ptr + row * stride_x_row + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row).to(tl.float32)
    normed = x * rstd
    scale = 1.0 + w
    if NEED_DX:
        dy = tl.load(dy_ptr + row * stride_dy_row + offs, mask=mask, other=0.0).to(tl.float32)
        g = dy * scale
        c = tl.sum(g * normed, axis=0) / D
        dx = rstd * (g - normed * c)
        tl.store(dx_ptr + row * stride_dx_row + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)
    if NEED_RECOMP:
        y_recomp = normed * scale
        tl.store(y_recomp_ptr + row * stride_yr_row + offs, y_recomp.to(y_recomp_ptr.dtype.element_ty), mask=mask)


class _PackedLoRAFusionNormSwiGLUMLP(torch.autograd.Function):
    """Zero-save ``pre_feedforward_layernorm`` + packed-base SwiGLU frozen-base LoRA MLP (drops saved ``mlp_in``)."""

    @staticmethod
    def forward(
        ctx,
        x,
        w_norm,
        eps: float,
        weight_handle,
        wag,
        wblg,
        sg: float,
        wau,
        wblu,
        su: float,
        wad,
        wbld,
        sd: float,
    ):
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        n_tok, hidden = x_2d.shape
        normed = torch.empty_like(x_2d)
        rstd = torch.empty((n_tok,), device=x_2d.device, dtype=torch.float32)
        if n_tok > 0:
            _centered_rmsnorm_fwd_kernel[(n_tok,)](
                x_2d,
                w_norm,
                normed,
                rstd,
                n_tok,
                D=hidden,
                stride_x_row=x_2d.stride(0),
                stride_y_row=normed.stride(0),
                eps=eps,
                BLOCK_D=triton.next_power_of_2(hidden),
            )
        w_gu, w_dn = weight_handle.get_mlp_fwd()
        inter = w_gu.shape[0] // 2
        rg, ru = wag.shape[0], wau.shape[0]

        wa_cat = torch.cat((wag, wau), dim=0)
        h_cat = torch.mm(normed, wa_cat.t())
        if sg == su:
            if sg != 1.0:
                h_cat.mul_(sg)
            hg = h_cat[:, :rg]
            hu = h_cat[:, rg:]
        else:
            hg = h_cat[:, :rg].contiguous()
            hu = h_cat[:, rg:].contiguous()
            if sg != 1.0:
                hg.mul_(sg)
            if su != 1.0:
                hu.mul_(su)

        gu_2d = _frozen_base_mm(normed, w_gu.t())
        del normed
        g_2d = gu_2d[:, :inter]
        u_2d = gu_2d[:, inter:]
        s_2d = torch.empty((n_tok, inter), device=x_2d.device, dtype=x_2d.dtype)
        if n_tok > 0 and inter > 0:
            block_r = max(16, triton.next_power_of_2(max(rg, ru)))
            block_t, _ = _swiglu_tile(gu_2d, inter, max(rg, ru))
            _lorafusion_swiglu_fwd_kernel[(triton.cdiv(n_tok, block_t), triton.cdiv(inter, 128))](
                g_2d,
                u_2d,
                s_2d,
                hg,
                wblg,
                hu,
                wblu,
                n_tok,
                inter,
                rg,
                ru,
                gu_2d.stride(0),
                gu_2d.stride(0),
                s_2d.stride(0),
                hg.stride(0),
                wblg.stride(0),
                hu.stride(0),
                wblu.stride(0),
                BLOCK_T=block_t,
                BLOCK_I=128,
                BLOCK_R=block_r,
                num_warps=4,
                num_stages=2,
            )
        out = _frozen_base_mm(s_2d, w_dn.t())
        weight_handle.release_fwd()
        hd = torch.mm(s_2d, wad.t())
        if sd != 1.0:
            hd.mul_(sd)
        torch.addmm(out, hd, wbld.t(), beta=1.0, alpha=1.0, out=out)
        del s_2d

        ctx.save_for_backward(x_2d, w_norm, rstd, gu_2d, hg, hu, hd, wa_cat, wblg, wblu, wad, wbld)
        ctx.weight_handle = weight_handle
        ctx.rg = rg
        ctx.scales = (sg, su, sd)
        ctx.orig_shape = orig_shape
        return out.view(*orig_shape[:-1], w_dn.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, w_norm, rstd, gu_2d, hg, hu, hd, wa_cat, wblg, wblu, wad, wbld = ctx.saved_tensors
        sg, su, sd = ctx.scales
        rg = ctx.rg
        w_gu, w_dn = ctx.weight_handle.get_mlp_bwd()
        dy_2d = grad_out.reshape(-1, grad_out.shape[-1])
        if not dy_2d.is_contiguous():
            dy_2d = dy_2d.contiguous()

        dhd = torch.mm(dy_2d, wbld)
        if sd != 1.0:
            dhd.mul_(sd)
        g_wbld = torch.mm(dy_2d.t(), hd) if ctx.needs_input_grad[11] else None
        ds_2d = _frozen_base_mm(dy_2d, w_dn)

        n_tok, two_i = gu_2d.shape
        inter = two_i // 2
        g_2d = gu_2d[:, :inter]
        u_2d = gu_2d[:, inter:]
        dgu_2d = torch.empty_like(gu_2d)
        dg_2d = dgu_2d[:, :inter]
        du_2d = dgu_2d[:, inter:]
        rd = wad.shape[0]
        if n_tok > 0 and inter > 0:
            block_r = max(16, triton.next_power_of_2(rd))
            block_t, warps = _swiglu_tile(gu_2d, inter, rd)
            _lorafusion_dswiglu_bwd_kernel[(triton.cdiv(n_tok, block_t), triton.cdiv(inter, 128))](
                g_2d,
                u_2d,
                ds_2d,
                dg_2d,
                du_2d,
                ds_2d,
                dhd,
                wad,
                n_tok,
                inter,
                rd,
                gu_2d.stride(0),
                ds_2d.stride(0),
                dhd.stride(0),
                wad.stride(0),
                BLOCK_T=block_t,
                BLOCK_I=128,
                BLOCK_R=block_r,
                num_warps=warps,
                num_stages=2,
            )
        g_wad = torch.mm(dhd.t(), ds_2d) if ctx.needs_input_grad[10] else None
        del ds_2d, dhd

        ru = wa_cat.shape[0] - rg
        dh_cat = torch.empty((n_tok, rg + ru), device=dy_2d.device, dtype=dy_2d.dtype)
        torch.mm(dg_2d, wblg, out=dh_cat[:, :rg])
        torch.mm(du_2d, wblu, out=dh_cat[:, rg:])
        g_wblg = torch.mm(dg_2d.t(), hg) if ctx.needs_input_grad[5] else None
        g_wblu = torch.mm(du_2d.t(), hu) if ctx.needs_input_grad[8] else None
        if sg == su:
            if sg != 1.0:
                dh_cat.mul_(sg)
        else:
            if sg != 1.0:
                dh_cat[:, :rg].mul_(sg)
            if su != 1.0:
                dh_cat[:, rg:].mul_(su)

        need_dx = ctx.needs_input_grad[0]
        need_wag = ctx.needs_input_grad[4]
        need_wau = ctx.needs_input_grad[7]
        need_wa = need_wag or need_wau
        hidden = x_2d.shape[1]
        block_d = triton.next_power_of_2(hidden)

        grad_x = None
        g_wag = g_wau = None
        if need_dx:
            d_normed = _frozen_base_mm(dgu_2d, w_gu)
            torch.addmm(d_normed, dh_cat, wa_cat, beta=1.0, alpha=1.0, out=d_normed)
            dx_2d = torch.empty_like(x_2d)
            if n_tok > 0:
                _centered_rmsnorm_bwd_recomp_nodw_kernel[(n_tok,)](
                    x_2d,
                    w_norm,
                    d_normed,
                    rstd,
                    dx_2d,
                    d_normed,
                    n_tok,
                    D=hidden,
                    stride_x_row=x_2d.stride(0),
                    stride_dy_row=d_normed.stride(0),
                    stride_dx_row=dx_2d.stride(0),
                    stride_yr_row=d_normed.stride(0),
                    NEED_DX=True,
                    NEED_RECOMP=need_wa,
                    BLOCK_D=block_d,
                )
            grad_x = dx_2d.view(ctx.orig_shape)
            if need_wa:
                g_wa_cat = torch.mm(dh_cat.t(), d_normed)
                g_wag = g_wa_cat[:rg] if need_wag else None
                g_wau = g_wa_cat[rg:] if need_wau else None
            del d_normed
        elif need_wa:
            y_recomp = torch.empty_like(x_2d)
            if n_tok > 0:
                _centered_rmsnorm_bwd_recomp_nodw_kernel[(n_tok,)](
                    x_2d,
                    w_norm,
                    x_2d,
                    rstd,
                    x_2d,
                    y_recomp,
                    n_tok,
                    D=hidden,
                    stride_x_row=x_2d.stride(0),
                    stride_dy_row=x_2d.stride(0),
                    stride_dx_row=x_2d.stride(0),
                    stride_yr_row=y_recomp.stride(0),
                    NEED_DX=False,
                    NEED_RECOMP=True,
                    BLOCK_D=block_d,
                )
            g_wa_cat = torch.mm(dh_cat.t(), y_recomp)
            g_wag = g_wa_cat[:rg] if need_wag else None
            g_wau = g_wa_cat[rg:] if need_wau else None
            del y_recomp

        return grad_x, None, None, None, g_wag, g_wblg, None, g_wau, g_wblu, None, g_wad, g_wbld, None


class _PackedLoRAFusionNormQuadAttn(torch.autograd.Function):
    """Zero-save ``input_layernorm`` + packed-base Quad Attention LoRA (drops saved ``normed``)."""

    @staticmethod
    def forward(
        ctx,
        x,
        w_norm,
        eps: float,
        weight_handle,
        dims: tuple[int, int, int, int],
        wa0,
        wbl0,
        s0: float,
        wa1,
        wbl1,
        s1: float,
        wa2,
        wbl2,
        s2: float,
        wa3,
        wbl3,
        s3: float,
    ):
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        n_tok, hidden = x_2d.shape
        normed = torch.empty_like(x_2d)
        rstd = torch.empty((n_tok,), device=x_2d.device, dtype=torch.float32)
        if n_tok > 0:
            _centered_rmsnorm_fwd_kernel[(n_tok,)](
                x_2d,
                w_norm,
                normed,
                rstd,
                n_tok,
                D=hidden,
                stride_x_row=x_2d.stride(0),
                stride_y_row=normed.stride(0),
                eps=eps,
                BLOCK_D=triton.next_power_of_2(hidden),
            )
        w_qkvg = weight_handle.get_qkvg_fwd()
        d0, d1, d2, d3 = dims
        r0, r1, r2, r3 = wa0.shape[0], wa1.shape[0], wa2.shape[0], wa3.shape[0]

        wa_cat = torch.cat((wa0, wa1, wa2, wa3), dim=0)
        h_cat = torch.mm(normed, wa_cat.t())
        if s0 == s1 == s2 == s3:
            if s0 != 1.0:
                h_cat.mul_(s0)
            h0 = h_cat[:, :r0]
            h1 = h_cat[:, r0 : r0 + r1]
            h2 = h_cat[:, r0 + r1 : r0 + r1 + r2]
            h3 = h_cat[:, r0 + r1 + r2 :]
        else:
            h0 = h_cat[:, :r0].contiguous()
            h1 = h_cat[:, r0 : r0 + r1].contiguous()
            h2 = h_cat[:, r0 + r1 : r0 + r1 + r2].contiguous()
            h3 = h_cat[:, r0 + r1 + r2 :].contiguous()
            if s0 != 1.0:
                h0.mul_(s0)
            if s1 != 1.0:
                h1.mul_(s1)
            if s2 != 1.0:
                h2.mul_(s2)
            if s3 != 1.0:
                h3.mul_(s3)

        y_cat = _frozen_base_mm(normed, w_qkvg.t())
        del normed
        tot_d = d0 + d1 + d2 + d3
        can_triton = (
            n_tok > 0
            and r0 == r1 == r2 == r3
            and r0 <= 64
            and (d0 % 128 == 0 and d1 % 128 == 0 and d2 % 128 == 0 and d3 % 128 == 0)
            and h0.stride(0) == h1.stride(0) == h2.stride(0) == h3.stride(0)
            and wbl0.stride(1) == 1
            and wbl1.stride(1) == 1
            and wbl2.stride(1) == 1
            and wbl3.stride(1) == 1
        )
        if can_triton:
            y0 = torch.empty((n_tok, d0), device=x_2d.device, dtype=y_cat.dtype)
            y1 = torch.empty((n_tok, d1), device=x_2d.device, dtype=y_cat.dtype)
            y2 = torch.empty((n_tok, d2), device=x_2d.device, dtype=y_cat.dtype)
            y3 = torch.empty((n_tok, d3), device=x_2d.device, dtype=y_cat.dtype)
            _lorafusion_quad_add_split_kernel[(triton.cdiv(n_tok, 64), triton.cdiv(tot_d, 128))](
                y_cat,
                y0,
                y1,
                y2,
                y3,
                h0,
                wbl0,
                h1,
                wbl1,
                h2,
                wbl2,
                h3,
                wbl3,
                n_tok,
                d0,
                d1,
                d2,
                d3,
                r0,
                y_cat.stride(0),
                y0.stride(0),
                y1.stride(0),
                y2.stride(0),
                y3.stride(0),
                h0.stride(0),
                wbl0.stride(0),
                BLOCK_T=64,
                BLOCK_N=128,
                BLOCK_R=max(16, triton.next_power_of_2(r0)),
                num_warps=4,
                num_stages=2,
            )
            del y_cat
        else:
            o1 = d0 + d1
            o2 = o1 + d2
            y0 = y_cat[:, :d0].contiguous()
            y1 = y_cat[:, d0:o1].contiguous()
            y2 = y_cat[:, o1:o2].contiguous()
            y3 = y_cat[:, o2:].contiguous()
            del y_cat
            y0.addmm_(h0, wbl0.t())
            y1.addmm_(h1, wbl1.t())
            y2.addmm_(h2, wbl2.t())
            y3.addmm_(h3, wbl3.t())

        ctx.save_for_backward(x_2d, w_norm, rstd, h0, h1, h2, h3, wa_cat, wbl0, wbl1, wbl2, wbl3)
        ctx.weight_handle = weight_handle
        ctx.dims = dims
        ctx.ranks = (r0, r1, r2, r3)
        ctx.scales = (s0, s1, s2, s3)
        ctx.orig_shape = orig_shape

        b_dims = orig_shape[:-1]
        return (
            y0.view(*b_dims, d0),
            y1.view(*b_dims, d1),
            y2.view(*b_dims, d2),
            y3.view(*b_dims, d3),
        )

    @staticmethod
    def backward(ctx, g0, g1, g2, g3):
        x_2d, w_norm, rstd, h0, h1, h2, h3, wa_cat, wbl0, wbl1, wbl2, wbl3 = ctx.saved_tensors
        s0, s1, s2, s3 = ctx.scales
        d0, d1, d2, d3 = ctx.dims
        r0, r1, r2, r3 = ctx.ranks
        w_qkvg = ctx.weight_handle.get_qkvg_bwd()

        n_tok, hidden = x_2d.shape
        dy0 = torch.zeros((n_tok, d0), device=x_2d.device, dtype=x_2d.dtype) if g0 is None else g0.reshape(-1, d0)
        dy1 = torch.zeros((n_tok, d1), device=x_2d.device, dtype=x_2d.dtype) if g1 is None else g1.reshape(-1, d1)
        dy2 = torch.zeros((n_tok, d2), device=x_2d.device, dtype=x_2d.dtype) if g2 is None else g2.reshape(-1, d2)
        dy3 = torch.zeros((n_tok, d3), device=x_2d.device, dtype=x_2d.dtype) if g3 is None else g3.reshape(-1, d3)
        dy_cat = torch.cat((dy0, dy1, dy2, dy3), dim=1)
        d_normed_pre = _frozen_base_mm(dy_cat, w_qkvg) if ctx.needs_input_grad[0] else None
        # Release streaming ring-buffer slot immediately after reading w_qkvg so comm_stream overlaps LoRA GEMMs.
        ctx.weight_handle.release_bwd()
        dh_cat, g_wbl0, g_wbl1, g_wbl2, g_wbl3 = _quad_grads(
            dy_cat, (wbl0, wbl1, wbl2, wbl3), (h0, h1, h2, h3), ctx.needs_input_grad[6:16:3],
        )

        if s0 == s1 == s2 == s3:
            if s0 != 1.0:
                dh_cat.mul_(s0)
        else:
            if s0 != 1.0:
                dh_cat[:, :r0].mul_(s0)
            if s1 != 1.0:
                dh_cat[:, r0 : r0 + r1].mul_(s1)
            if s2 != 1.0:
                dh_cat[:, r0 + r1 : r0 + r1 + r2].mul_(s2)
            if s3 != 1.0:
                dh_cat[:, r0 + r1 + r2 :].mul_(s3)

        need_dx = ctx.needs_input_grad[0]
        need_wa0, need_wa1, need_wa2, need_wa3 = (
            ctx.needs_input_grad[5],
            ctx.needs_input_grad[8],
            ctx.needs_input_grad[11],
            ctx.needs_input_grad[14],
        )
        need_wa = need_wa0 or need_wa1 or need_wa2 or need_wa3
        block_d = triton.next_power_of_2(hidden)

        grad_x = None
        g_wa0 = g_wa1 = g_wa2 = g_wa3 = None
        if need_dx:
            d_normed = d_normed_pre
            assert d_normed is not None
            torch.addmm(d_normed, dh_cat, wa_cat, beta=1.0, alpha=1.0, out=d_normed)
            dx_2d = torch.empty_like(x_2d)
            if n_tok > 0:
                _centered_rmsnorm_bwd_recomp_nodw_kernel[(n_tok,)](
                    x_2d,
                    w_norm,
                    d_normed,
                    rstd,
                    dx_2d,
                    d_normed,
                    n_tok,
                    D=hidden,
                    stride_x_row=x_2d.stride(0),
                    stride_dy_row=d_normed.stride(0),
                    stride_dx_row=dx_2d.stride(0),
                    stride_yr_row=d_normed.stride(0),
                    NEED_DX=True,
                    NEED_RECOMP=need_wa,
                    BLOCK_D=block_d,
                )
            grad_x = dx_2d.view(ctx.orig_shape)
            if need_wa:
                g_wa_cat = torch.mm(dh_cat.t(), d_normed)
                g_wa0 = g_wa_cat[:r0] if need_wa0 else None
                g_wa1 = g_wa_cat[r0 : r0 + r1] if need_wa1 else None
                g_wa2 = g_wa_cat[r0 + r1 : r0 + r1 + r2] if need_wa2 else None
                g_wa3 = g_wa_cat[r0 + r1 + r2 :] if need_wa3 else None
            del d_normed
        elif need_wa:
            y_recomp = torch.empty_like(x_2d)
            if n_tok > 0:
                _centered_rmsnorm_bwd_recomp_nodw_kernel[(n_tok,)](
                    x_2d,
                    w_norm,
                    x_2d,
                    rstd,
                    x_2d,
                    y_recomp,
                    n_tok,
                    D=hidden,
                    stride_x_row=x_2d.stride(0),
                    stride_dy_row=x_2d.stride(0),
                    stride_dx_row=x_2d.stride(0),
                    stride_yr_row=y_recomp.stride(0),
                    NEED_DX=False,
                    NEED_RECOMP=True,
                    BLOCK_D=block_d,
                )
            g_wa_cat = torch.mm(dh_cat.t(), y_recomp)
            g_wa0 = g_wa_cat[:r0] if need_wa0 else None
            g_wa1 = g_wa_cat[r0 : r0 + r1] if need_wa1 else None
            g_wa2 = g_wa_cat[r0 + r1 : r0 + r1 + r2] if need_wa2 else None
            g_wa3 = g_wa_cat[r0 + r1 + r2 :] if need_wa3 else None
            del y_recomp

        return (
            grad_x,
            None,
            None,
            None,
            None,
            g_wa0,
            g_wbl0,
            None,
            g_wa1,
            g_wbl1,
            None,
            g_wa2,
            g_wbl2,
            None,
            g_wa3,
            g_wbl3,
            None,
        )


def try_packed_lorafusion_norm_quad_attn(
    x: torch.Tensor,
    w_norm: torch.Tensor,
    eps: float,
    weight_handle,
    q_mod: torch.nn.Module,
    k_mod: torch.nn.Module,
    v_mod: torch.nn.Module,
    g_mod: torch.nn.Module,
):
    """Run zero-save ``input_layernorm`` + packed-base Quad Attention LoRA."""
    if (
        weight_handle is None
        or not env_flag("HALO_LORAFUSION_NORM", True)
        or not (lorafusion_enabled() and supports_muse_glimmer_norm(x) and x.dtype in (torch.bfloat16, torch.float16))
        or w_norm.requires_grad
        or not w_norm.is_cuda
        or type(w_norm.data) is not torch.Tensor
        or weight_handle.dtype != x.dtype
    ):
        return None
    if torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") != x.dtype:
        return None
    p0 = _extract_lora_adapters_only(q_mod, x.dtype)
    p1 = _extract_lora_adapters_only(k_mod, x.dtype)
    p2 = _extract_lora_adapters_only(v_mod, x.dtype)
    p3 = _extract_lora_adapters_only(g_mod, x.dtype)
    if p0 is None or p1 is None or p2 is None or p3 is None:
        return None
    return _project(
        _PackedLoRAFusionNormQuadAttn, weight_handle,
        x,
        w_norm,
        float(eps),
        weight_handle,
        weight_handle.qkvg_dims,
        p0[0], p0[1], p0[2],
        p1[0], p1[1], p1[2],
        p2[0], p2[1], p2[2],
        p3[0], p3[1], p3[2],
    )


def try_packed_lorafusion_norm_swiglu_mlp(
    x: torch.Tensor,
    w_norm: torch.Tensor,
    eps: float,
    weight_handle,
    gate_mod: torch.nn.Module,
    up_mod: torch.nn.Module,
    down_mod: torch.nn.Module,
) -> torch.Tensor | None:
    """Run zero-save ``pre_feedforward_layernorm`` + packed-base SwiGLU LoRA MLP."""
    if (
        weight_handle is None
        or not env_flag("HALO_LORAFUSION_NORM", True)
        or not (lorafusion_enabled() and supports_muse_glimmer_norm(x) and x.dtype in (torch.bfloat16, torch.float16))
        or w_norm.requires_grad
        or not w_norm.is_cuda
        or type(w_norm.data) is not torch.Tensor
        or weight_handle.dtype != x.dtype
    ):
        return None
    if torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") != x.dtype:
        return None
    pg = _extract_lora_adapters_only(gate_mod, x.dtype)
    pu = _extract_lora_adapters_only(up_mod, x.dtype)
    pd = _extract_lora_adapters_only(down_mod, x.dtype)
    if pg is None or pu is None or pd is None:
        return None
    if max(pg[0].shape[0], pu[0].shape[0], pd[0].shape[0]) > 64:
        return None
    if not (pg[1].stride(1) == 1 and pu[1].stride(1) == 1 and pd[0].stride(1) == 1):
        return None
    return _project(
        _PackedLoRAFusionNormSwiGLUMLP, weight_handle,
        x, w_norm, float(eps), weight_handle, pg[0], pg[1], pg[2], pu[0], pu[1], pu[2], pd[0], pd[1], pd[2]
    )


def warm_packed_lorafusion_kernels(
    device: torch.device,
    dtype: torch.dtype,
    intermediate: int,
    qkvg_dims: tuple[int, int, int, int],
    attn_dim: int,
    rank: int,
    hidden_size: int = 0,
) -> None:
    """Pre-compile packed LoRAFusion Triton kernels at model load so step 1 compiles nothing mid-step."""
    if not (lorafusion_enabled() and device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)):
        return
    if not (1 <= rank <= 64):
        return
    key = (device, dtype, intermediate, qkvg_dims, attn_dim, rank, hidden_size)
    if key in _WARMED_SHAPES:
        return
    _WARMED_SHAPES.add(key)
    t_warm = 64
    block_r = max(16, triton.next_power_of_2(rank))
    if hidden_size > 0 and hidden_size <= 16384:
        xw = torch.zeros((t_warm, hidden_size), device=device, dtype=dtype)
        ww = torch.zeros((hidden_size,), device=device, dtype=dtype)
        rw = torch.ones((t_warm,), device=device, dtype=torch.float32)
        block_d = triton.next_power_of_2(hidden_size)
        for ndx in (True, False):
            _centered_rmsnorm_bwd_recomp_nodw_kernel[(t_warm,)](
                xw, ww, xw, rw, xw, xw, t_warm, D=hidden_size,
                stride_x_row=xw.stride(0), stride_dy_row=xw.stride(0), stride_dx_row=xw.stride(0), stride_yr_row=xw.stride(0),
                NEED_DX=ndx, NEED_RECOMP=True, BLOCK_D=block_d,
            )
    if intermediate > 0:
        gu = torch.zeros((t_warm, 2 * intermediate), device=device, dtype=dtype)
        g, u = gu[:, :intermediate], gu[:, intermediate:]
        s = torch.zeros((t_warm, intermediate), device=device, dtype=dtype)
        h_cat = torch.zeros((t_warm, 2 * rank), device=device, dtype=dtype)
        hg, hu = h_cat[:, :rank], h_cat[:, rank:]
        b = torch.zeros((intermediate, rank), device=device, dtype=dtype)
        _lorafusion_swiglu_fwd_kernel[(1, triton.cdiv(intermediate, 128))](
            g, u, s, hg, b, hu, b, t_warm, intermediate, rank, rank,
            gu.stride(0), gu.stride(0), s.stride(0), hg.stride(0), b.stride(0), hu.stride(0), b.stride(0),
            BLOCK_T=32, BLOCK_I=128, BLOCK_R=block_r, num_warps=4, num_stages=2,
        )
        dh = torch.zeros((t_warm, rank), device=device, dtype=dtype)
        wa = torch.zeros((rank, intermediate), device=device, dtype=dtype)
        _lorafusion_dswiglu_bwd_kernel[(1, triton.cdiv(intermediate, 128))](
            g, u, s, g, u, s, dh, wa, t_warm, intermediate, rank,
            gu.stride(0), s.stride(0), dh.stride(0), wa.stride(0),
            BLOCK_T=32, BLOCK_I=128, BLOCK_R=block_r, num_warps=4, num_stages=2,
        )
    if attn_dim > 0:
        x = torch.zeros((t_warm, attn_dim), device=device, dtype=dtype)
        g = torch.zeros((t_warm, attn_dim), device=device, dtype=dtype)
        s = torch.zeros((t_warm, attn_dim), device=device, dtype=dtype)
        dh = torch.zeros((t_warm, rank), device=device, dtype=dtype)
        wa = torch.zeros((rank, attn_dim), device=device, dtype=dtype)
        _lorafusion_dsigmoid_bwd_kernel[(1, triton.cdiv(attn_dim, 128))](
            x, g, s, x, g, s, dh, wa, t_warm, attn_dim, rank,
            x.stride(0), dh.stride(0), wa.stride(0),
            BLOCK_T=32, BLOCK_D=128, BLOCK_R=block_r, num_warps=4, num_stages=2,
        )
    d0, d1, d2, d3 = qkvg_dims
    if d0 > 0 and all(d % 128 == 0 for d in qkvg_dims):
        y = torch.zeros((t_warm, sum(qkvg_dims)), device=device, dtype=dtype)
        y0 = torch.zeros((t_warm, d0), device=device, dtype=dtype)
        y1 = torch.zeros((t_warm, d1), device=device, dtype=dtype)
        y2 = torch.zeros((t_warm, d2), device=device, dtype=dtype)
        y3 = torch.zeros((t_warm, d3), device=device, dtype=dtype)
        h_cat = torch.zeros((t_warm, 4 * rank), device=device, dtype=dtype)
        b0 = torch.zeros((d0, rank), device=device, dtype=dtype)
        b1 = torch.zeros((d1, rank), device=device, dtype=dtype)
        b2 = torch.zeros((d2, rank), device=device, dtype=dtype)
        b3 = torch.zeros((d3, rank), device=device, dtype=dtype)
        _lorafusion_quad_add_split_kernel[(1, triton.cdiv(sum(qkvg_dims), 128))](
            y,
            y0, y1, y2, y3,
            h_cat[:, :rank], b0,
            h_cat[:, rank : 2 * rank], b1,
            h_cat[:, 2 * rank : 3 * rank], b2,
            h_cat[:, 3 * rank :], b3,
            t_warm, d0, d1, d2, d3, rank,
            y.stride(0), y0.stride(0), y1.stride(0), y2.stride(0), y3.stride(0), h_cat.stride(0), b0.stride(0),
            BLOCK_T=64, BLOCK_N=128, BLOCK_R=block_r, num_warps=4, num_stages=2,
        )
