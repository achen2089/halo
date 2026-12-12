"""Fused Triton Mamba-2 SSD chunk scan (forward and backward) for Nemotron-H.

Computes grouped chunked state-space duality with device-side ``seq_idx`` resets and L2-resident per-group ``CB``
contractions without materializing 5-D ``[B, C, Q, Q, H]`` tensors.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_flag


def mamba2_kernel_enabled() -> bool:
    """Whether the fused Triton Mamba-2 SSD scan is enabled."""
    return env_flag("HALO_MAMBA2_KERNEL", True)


@triton.jit(do_not_specialize=["seqlen", "nchunks", "batch"])
def _chunk_cumsum_fwd_kernel(
    dt_ptr,
    A_ptr,
    dt_bias_ptr,
    dt_out_ptr,
    dA_cs_ptr,
    dA_raw_ptr,
    dt_pre_ptr,
    batch,
    seqlen,
    nchunks,
    H: tl.constexpr,
    Q: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    stride_dt_b,
    stride_dt_l,
    stride_dt_h,
    stride_out_b,
    stride_out_h,
    stride_out_c,
    stride_out_q,
    dt_min,
    dt_max,
    HAS_DT_BIAS: tl.constexpr,
    DT_SOFTPLUS: tl.constexpr,
    SAVE_DA_RAW: tl.constexpr,
):
    pid_bc = tl.program_id(0)
    pid_h = tl.program_id(1)
    b = pid_bc // nchunks
    c = pid_bc - b * nchunks

    offs_q = tl.arange(0, BLOCK_Q)
    pos = c * Q + offs_q
    in_chunk = offs_q < Q
    in_seq = in_chunk & (pos < seqlen)

    dt_raw = tl.load(dt_ptr + b * stride_dt_b + pos * stride_dt_l + pid_h * stride_dt_h, mask=in_seq, other=0.0).to(
        tl.float32
    )
    if HAS_DT_BIAS:
        bias = tl.load(dt_bias_ptr + pid_h).to(tl.float32)
        dt_pre = dt_raw + bias
    else:
        dt_pre = dt_raw

    if DT_SOFTPLUS:
        dt_sp = tl.where(
            dt_pre > 20.0,
            dt_pre,
            tl.where(
                dt_pre < -15.0,
                tl.exp(tl.minimum(dt_pre, -15.0)),
                tl.log(1.0 + tl.exp(tl.minimum(dt_pre, 20.0))),
            ),
        )
    else:
        dt_sp = dt_pre

    dt_val = tl.minimum(tl.maximum(dt_sp, dt_min), dt_max)
    dt_val = tl.where(in_seq, dt_val, 0.0)

    a_val = tl.load(A_ptr + pid_h).to(tl.float32)
    dA_f32 = a_val * dt_val
    if dA_cs_ptr.dtype.element_ty == tl.float64:
        dA_cs_val = tl.cumsum(dA_f32.to(tl.float64), axis=0)
    else:
        dA_cs_val = tl.cumsum(dA_f32, axis=0)

    out_base = b * stride_out_b + pid_h * stride_out_h + c * stride_out_c + offs_q * stride_out_q
    tl.store(dt_out_ptr + out_base, dt_val, mask=in_chunk)
    tl.store(dA_cs_ptr + out_base, dA_cs_val, mask=in_chunk)
    if SAVE_DA_RAW:
        tl.store(dA_raw_ptr + out_base, dA_f32, mask=in_chunk)
    tl.store(dt_pre_ptr + out_base, tl.where(in_seq, dt_pre, 0.0), mask=in_chunk)


@triton.jit(do_not_specialize=["seqlen", "nchunks", "batch"])
def _pack_bc_kernel(
    B_ptr,
    C_ptr,
    B_out_ptr,
    C_out_ptr,
    batch,
    seqlen,
    nchunks,
    G: tl.constexpr,
    N: tl.constexpr,
    Q: tl.constexpr,
    stride_B_b,
    stride_B_l,
    stride_B_g,
    stride_B_n,
    stride_C_b,
    stride_C_l,
    stride_C_g,
    stride_C_n,
    stride_o_bcg,
    stride_o_q,
    stride_o_n,
    BLOCK_Q: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Pack ``B`` and ``C`` from ``[B, L, G, N]`` into contiguous ``[B*nchunks*G, Q, N]`` in a single launch."""
    pid_bc = tl.program_id(0)
    pid_g = tl.program_id(1)
    pid_q = tl.program_id(2)

    b = pid_bc // nchunks
    c = pid_bc - b * nchunks
    offs_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
    offs_n = tl.arange(0, BLOCK_N)
    pos = c * Q + offs_q
    in_q = offs_q < Q
    in_seq = in_q & (pos < seqlen)
    mask_n = offs_n < N

    b_tile = tl.load(
        B_ptr + b * stride_B_b + pos[:, None] * stride_B_l + pid_g * stride_B_g + offs_n[None, :] * stride_B_n,
        mask=in_seq[:, None] & mask_n[None, :],
        other=0.0,
    )
    c_tile = tl.load(
        C_ptr + b * stride_C_b + pos[:, None] * stride_C_l + pid_g * stride_C_g + offs_n[None, :] * stride_C_n,
        mask=in_seq[:, None] & mask_n[None, :],
        other=0.0,
    )
    out_off = (pid_bc * G + pid_g) * stride_o_bcg + offs_q[:, None] * stride_o_q + offs_n[None, :] * stride_o_n
    tl.store(B_out_ptr + out_off, b_tile.to(B_out_ptr.dtype.element_ty), mask=in_q[:, None] & mask_n[None, :])
    tl.store(C_out_ptr + out_off, c_tile.to(C_out_ptr.dtype.element_ty), mask=in_q[:, None] & mask_n[None, :])


@triton.jit(do_not_specialize=["seqlen", "nchunks", "batch"])
def _chunk_state_fwd_kernel(
    x_ptr,
    B_ptr,
    dt_ptr,
    dA_cs_ptr,
    seq_idx_ptr,
    states_ptr,
    batch,
    seqlen,
    nchunks,
    H: tl.constexpr,
    G: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    Q: tl.constexpr,
    stride_x_b,
    stride_x_l,
    stride_x_h,
    stride_x_p,
    stride_B_b,
    stride_B_l,
    stride_B_g,
    stride_B_n,
    stride_dt_b,
    stride_dt_h,
    stride_dt_c,
    stride_dt_q,
    stride_seq_b,
    stride_seq_l,
    stride_st_b,
    stride_st_c,
    stride_st_h,
    stride_st_p,
    stride_st_n,
    HAS_SEQ_IDX: tl.constexpr,
    IS_FP32: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # L2-swizzled grid: (HPG * num_p * num_n, batch * nchunks * G) so all heads of (b, c, g) reuse B_g in L2.
    HPG: tl.constexpr = H // G
    pid_hpn = tl.program_id(0)
    pid_bcg = tl.program_id(1)

    pid_bc = pid_bcg // G
    g = pid_bcg - pid_bc * G
    pid_pn = pid_hpn // HPG
    hg = pid_hpn - pid_pn * HPG
    pid_h = g * HPG + hg

    b = pid_bc // nchunks
    c = pid_bc - b * nchunks

    num_n = tl.cdiv(N, BLOCK_N)
    pid_p = pid_pn // num_n
    pid_n = pid_pn - pid_p * num_n

    offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_p = offs_p < P
    mask_n = offs_n < N

    dA_base = b * stride_dt_b + pid_h * stride_dt_h + c * stride_dt_c
    dA_last = tl.load(dA_cs_ptr + dA_base + (Q - 1) * stride_dt_q)
    dA_last_l2 = dA_last.to(tl.float32) * 1.4426950408889634

    if HAS_SEQ_IDX:
        last_pos = tl.minimum((c + 1) * Q - 1, seqlen - 1)
        last_sid = tl.load(seq_idx_ptr + b * stride_seq_b + last_pos * stride_seq_l)
    else:
        last_sid = 0

    acc = tl.zeros((BLOCK_P, BLOCK_N), dtype=tl.float32)

    for k0 in range(0, Q, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        pos = c * Q + offs_k
        in_k = (offs_k < Q) & (pos < seqlen)

        dt_k = tl.load(dt_ptr + dA_base + offs_k * stride_dt_q, mask=in_k, other=0.0)
        dA_k = tl.load(dA_cs_ptr + dA_base + offs_k * stride_dt_q, mask=in_k, other=0.0)
        if IS_FP32:
            decay = tl.exp(tl.minimum((dA_last - dA_k).to(tl.float32), 0.0))
        else:
            decay = tl.math.exp2(tl.minimum(dA_last_l2 - dA_k.to(tl.float32) * 1.4426950408889634, 0.0))

        if HAS_SEQ_IDX:
            sid_k = tl.load(seq_idx_ptr + b * stride_seq_b + pos * stride_seq_l, mask=in_k, other=-1)
            valid_k = in_k & (sid_k == last_sid)
        else:
            valid_k = in_k

        scale_k = tl.where(valid_k, dt_k * decay, 0.0)

        x_ptrs = (
            x_ptr
            + b * stride_x_b
            + pos[:, None] * stride_x_l
            + pid_h * stride_x_h
            + offs_p[None, :] * stride_x_p
        )
        x_tile_kp = tl.load(x_ptrs, mask=valid_k[:, None] & mask_p[None, :], other=0.0).to(tl.float32)
        x_scaled = tl.trans(x_tile_kp * scale_k[:, None])

        B_ptrs = (
            B_ptr
            + pid_bcg * stride_B_b
            + offs_k[:, None] * stride_B_l
            + offs_n[None, :] * stride_B_n
        )
        B_tile = tl.load(B_ptrs, mask=valid_k[:, None] & mask_n[None, :], other=0.0)

        if IS_FP32:
            acc += tl.dot(x_scaled, B_tile.to(tl.float32), input_precision="ieee")
        else:
            acc += tl.dot(x_scaled.to(tl.bfloat16), B_tile.to(tl.bfloat16), out_dtype=tl.float32)

    st_ptrs = (
        states_ptr
        + b * stride_st_b
        + c * stride_st_c
        + pid_h * stride_st_h
        + offs_p[:, None] * stride_st_p
        + offs_n[None, :] * stride_st_n
    )
    tl.store(st_ptrs, acc.to(states_ptr.dtype.element_ty), mask=mask_p[:, None] & mask_n[None, :])


@triton.jit(do_not_specialize=["seqlen", "nchunks", "batch"])
def _state_passing_fwd_kernel(
    states_ptr,
    dA_cs_ptr,
    init_states_ptr,
    seq_idx_ptr,
    out_states_ptr,
    final_states_ptr,
    batch,
    seqlen,
    nchunks,
    H: tl.constexpr,
    dim_pn: tl.constexpr,
    Q: tl.constexpr,
    stride_st_b,
    stride_st_c,
    stride_st_h,
    stride_st_d,
    stride_dA_b,
    stride_dA_h,
    stride_dA_c,
    stride_dA_q,
    stride_init_b,
    stride_init_h,
    stride_init_d,
    stride_seq_b,
    stride_seq_l,
    stride_out_b,
    stride_out_c,
    stride_out_h,
    stride_out_d,
    stride_fin_b,
    stride_fin_h,
    stride_fin_d,
    HAS_INIT: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_d = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh - b * H

    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < dim_pn

    if HAS_INIT:
        state = tl.load(
            init_states_ptr + b * stride_init_b + h * stride_init_h + offs_d * stride_init_d,
            mask=mask_d,
            other=0.0,
        ).to(tl.float32)
    else:
        state = tl.zeros((BLOCK_D,), dtype=tl.float32)

    prev_sid = tl.load(seq_idx_ptr + b * stride_seq_b) if HAS_SEQ_IDX else 0

    for c in range(0, nchunks):
        tl.store(
            out_states_ptr + b * stride_out_b + c * stride_out_c + h * stride_out_h + offs_d * stride_out_d,
            state.to(out_states_ptr.dtype.element_ty),
            mask=mask_d,
        )
        local_st = tl.load(
            states_ptr + b * stride_st_b + c * stride_st_c + h * stride_st_h + offs_d * stride_st_d,
            mask=mask_d,
            other=0.0,
        ).to(tl.float32)
        dA_last = tl.load(
            dA_cs_ptr + b * stride_dA_b + h * stride_dA_h + c * stride_dA_c + (Q - 1) * stride_dA_q
        ).to(tl.float32)
        scale = tl.exp(tl.minimum(dA_last, 0.0))

        if HAS_SEQ_IDX:
            last_pos = tl.minimum((c + 1) * Q - 1, seqlen - 1)
            cur_sid = tl.load(seq_idx_ptr + b * stride_seq_b + last_pos * stride_seq_l)
            scale = tl.where(cur_sid == prev_sid, scale, 0.0)
            prev_sid = cur_sid

        state = state * scale + local_st

    tl.store(
        final_states_ptr + b * stride_fin_b + h * stride_fin_h + offs_d * stride_fin_d,
        state,
        mask=mask_d,
    )


@triton.jit(do_not_specialize=["seqlen", "nchunks", "batch"])
def _chunk_scan_fwd_kernel(
    x_ptr,
    dt_ptr,
    dA_cs_ptr,
    dA_cs_state_ptr,
    C_ptr,
    CB_ptr,
    prev_states_ptr,
    D_ptr,
    seq_idx_ptr,
    out_ptr,
    batch,
    seqlen,
    nchunks,
    H: tl.constexpr,
    G: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    Q: tl.constexpr,
    stride_x_b,
    stride_x_l,
    stride_x_h,
    stride_x_p,
    stride_dt_b,
    stride_dt_h,
    stride_dt_c,
    stride_dt_q,
    stride_C_b,
    stride_C_l,
    stride_C_g,
    stride_C_n,
    stride_cb_bcg,
    stride_cb_m,
    stride_cb_s,
    stride_st_b,
    stride_st_c,
    stride_st_h,
    stride_st_p,
    stride_st_n,
    stride_seq_b,
    stride_seq_l,
    stride_o_b,
    stride_o_l,
    stride_o_h,
    stride_o_p,
    HAS_D: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    IS_FP32: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    # L2-swizzled grid: (HPG * num_m * num_p, batch * nchunks * G) so all heads of (b, c, g) share CB & C_g in L2.
    HPG: tl.constexpr = H // G
    pid_hmp = tl.program_id(0)
    pid_bcg = tl.program_id(1)

    pid_bc = pid_bcg // G
    g = pid_bcg - pid_bc * G
    pid_mp = pid_hmp // HPG
    hg = pid_hmp - pid_mp * HPG
    pid_h = g * HPG + hg

    b = pid_bc // nchunks
    c = pid_bc - b * nchunks

    num_p = tl.cdiv(P, BLOCK_P)
    pid_m = pid_mp // num_p
    pid_p = pid_mp - pid_m * num_p

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    pos_m = c * Q + offs_m
    mask_m = (offs_m < Q) & (pos_m < seqlen)
    mask_p = offs_p < P

    dA_base = b * stride_dt_b + pid_h * stride_dt_h + c * stride_dt_c
    dA_m = tl.load(dA_cs_ptr + dA_base + offs_m * stride_dt_q, mask=mask_m, other=0.0)
    dA_m_st = tl.load(dA_cs_state_ptr + dA_base + offs_m * stride_dt_q, mask=mask_m, other=0.0)

    if HAS_SEQ_IDX:
        sid_m = tl.load(seq_idx_ptr + b * stride_seq_b + pos_m * stride_seq_l, mask=mask_m, other=-1)
        prev_pos = tl.maximum(c * Q - 1, 0)
        prev_sid = tl.load(seq_idx_ptr + b * stride_seq_b + prev_pos * stride_seq_l)
        same_prev = mask_m & (sid_m == prev_sid)
    else:
        sid_m = tl.zeros((BLOCK_M,), dtype=tl.int32)
        same_prev = mask_m

    # 1. Off-diagonal contribution from previous chunk state
    acc = tl.zeros((BLOCK_M, BLOCK_P), dtype=tl.float32)
    bcg = pid_bcg
    for n0 in range(0, N, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        C_ptrs = C_ptr + bcg * stride_C_b + offs_m[:, None] * stride_C_l + offs_n[None, :] * stride_C_n
        C_tile = tl.load(C_ptrs, mask=mask_m[:, None] & mask_n[None, :], other=0.0)
        st_ptrs = (
            prev_states_ptr
            + b * stride_st_b
            + c * stride_st_c
            + pid_h * stride_st_h
            + offs_p[:, None] * stride_st_p
            + offs_n[None, :] * stride_st_n
        )
        st_tile = tl.trans(tl.load(st_ptrs, mask=mask_p[:, None] & mask_n[None, :], other=0.0))
        if IS_FP32:
            acc += tl.dot(C_tile.to(tl.float32), st_tile.to(tl.float32), input_precision="ieee")
        else:
            acc += tl.dot(C_tile.to(tl.bfloat16), st_tile.to(tl.bfloat16), out_dtype=tl.float32)

    if IS_FP32:
        decay_m = tl.where(same_prev, tl.exp(tl.minimum(dA_m_st.to(tl.float32), 0.0)), 0.0)
    else:
        decay_m = tl.where(same_prev, tl.math.exp2(tl.minimum(dA_m_st.to(tl.float32) * 1.4426950408889634, 0.0)), 0.0)
    acc = acc * decay_m[:, None]

    # 2. Intra-chunk causal contribution reading precomputed group CB[b*C*G, m, s]
    cb_base = CB_ptr + bcg * stride_cb_bcg
    m_end = tl.minimum((pid_m + 1) * BLOCK_M, Q)
    dA_m_l2 = dA_m.to(tl.float32) * 1.4426950408889634
    d_val = tl.load(D_ptr + pid_h).to(tl.float32) if HAS_D else 0.0
    for s0 in range(0, m_end, BLOCK_S):
        offs_s = s0 + tl.arange(0, BLOCK_S)
        pos_s = c * Q + offs_s
        mask_s = (offs_s < Q) & (pos_s < seqlen)

        cb = tl.load(
            cb_base + offs_m[:, None] * stride_cb_m + offs_s[None, :] * stride_cb_s,
            mask=mask_m[:, None] & mask_s[None, :],
            other=0.0,
        ).to(tl.float32)

        dA_s = tl.load(dA_cs_ptr + dA_base + offs_s * stride_dt_q, mask=mask_s, other=0.0)
        causal = offs_m[:, None] >= offs_s[None, :]
        if HAS_SEQ_IDX:
            sid_s = tl.load(seq_idx_ptr + b * stride_seq_b + pos_s * stride_seq_l, mask=mask_s, other=-2)
            causal = causal & (sid_m[:, None] == sid_s[None, :])
        causal = causal & mask_m[:, None] & mask_s[None, :]

        if IS_FP32:
            diff = (dA_m[:, None] - dA_s[None, :]).to(tl.float32)
            decay_ms = tl.where(causal, tl.exp(tl.minimum(diff, 0.0)), 0.0)
        else:
            dA_s_l2 = dA_s.to(tl.float32) * 1.4426950408889634
            decay_ms = tl.where(causal, tl.math.exp2(tl.minimum(dA_m_l2[:, None] - dA_s_l2[None, :], 0.0)), 0.0)
        dt_s = tl.load(dt_ptr + dA_base + offs_s * stride_dt_q, mask=mask_s, other=0.0)
        m_tile = cb * decay_ms

        x_ptrs = (
            x_ptr
            + b * stride_x_b
            + pos_s[:, None] * stride_x_l
            + pid_h * stride_x_h
            + offs_p[None, :] * stride_x_p
        )
        x_raw = tl.load(x_ptrs, mask=mask_s[:, None] & mask_p[None, :], other=0.0).to(tl.float32)
        x_tile = x_raw * dt_s[:, None]
        if IS_FP32:
            acc += tl.dot(m_tile, x_tile, input_precision="ieee")
        else:
            acc += tl.dot(m_tile.to(tl.bfloat16), x_tile.to(tl.bfloat16), out_dtype=tl.float32)
        # Reuse x_raw on the diagonal tile to eliminate the redundant global load for D * x.
        if HAS_D and (BLOCK_M == BLOCK_S) and (s0 == pid_m * BLOCK_M):
            acc += d_val * x_raw

    # 3. Skip residual D * x fallback when BLOCK_M != BLOCK_S
    if HAS_D and (BLOCK_M != BLOCK_S):
        x_cur = tl.load(
            x_ptr
            + b * stride_x_b
            + pos_m[:, None] * stride_x_l
            + pid_h * stride_x_h
            + offs_p[None, :] * stride_x_p,
            mask=mask_m[:, None] & mask_p[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += d_val * x_cur

    o_ptrs = (
        out_ptr
        + b * stride_o_b
        + pos_m[:, None] * stride_o_l
        + pid_h * stride_o_h
        + offs_p[None, :] * stride_o_p
    )
    tl.store(o_ptrs, acc.to(out_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_p[None, :])


@triton.jit(do_not_specialize=["seqlen", "nchunks", "batch"])
def _bwd_dstates_kernel(
    dout_ptr,
    C_ptr,
    dA_cs_ptr,
    seq_idx_ptr,
    dprev_states_ptr,
    batch,
    seqlen,
    nchunks,
    H: tl.constexpr,
    G: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    Q: tl.constexpr,
    stride_do_b,
    stride_do_l,
    stride_do_h,
    stride_do_p,
    stride_C_b,
    stride_C_l,
    stride_C_g,
    stride_C_n,
    stride_dA_b,
    stride_dA_h,
    stride_dA_c,
    stride_dA_q,
    stride_seq_b,
    stride_seq_l,
    stride_ds_b,
    stride_ds_c,
    stride_ds_h,
    stride_ds_p,
    stride_ds_n,
    HAS_SEQ_IDX: tl.constexpr,
    IS_FP32: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_bc = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_pn = tl.program_id(2)

    b = pid_bc // nchunks
    c = pid_bc - b * nchunks
    g = pid_h // (H // G)

    num_n = tl.cdiv(N, BLOCK_N)
    pid_p = pid_pn // num_n
    pid_n = pid_pn - pid_p * num_n

    offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_p = offs_p < P
    mask_n = offs_n < N

    dA_base = b * stride_dA_b + pid_h * stride_dA_h + c * stride_dA_c
    if HAS_SEQ_IDX:
        prev_pos = tl.maximum(c * Q - 1, 0)
        prev_sid = tl.load(seq_idx_ptr + b * stride_seq_b + prev_pos * stride_seq_l)
    else:
        prev_sid = 0

    acc = tl.zeros((BLOCK_P, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, Q, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        pos = c * Q + offs_k
        in_k = (offs_k < Q) & (pos < seqlen)
        dA_k = tl.load(dA_cs_ptr + dA_base + offs_k * stride_dA_q, mask=in_k, other=0.0).to(tl.float32)
        if HAS_SEQ_IDX:
            sid_k = tl.load(seq_idx_ptr + b * stride_seq_b + pos * stride_seq_l, mask=in_k, other=-1)
            valid_k = in_k & (sid_k == prev_sid)
        else:
            valid_k = in_k
        scale_k = tl.where(valid_k, tl.exp(tl.minimum(dA_k, 0.0)), 0.0)

        do_ptrs = (
            dout_ptr
            + b * stride_do_b
            + pos[:, None] * stride_do_l
            + pid_h * stride_do_h
            + offs_p[None, :] * stride_do_p
        )
        do_tile_kp = tl.load(do_ptrs, mask=valid_k[:, None] & mask_p[None, :], other=0.0).to(tl.float32)
        do_scaled = tl.trans(do_tile_kp * scale_k[:, None])

        C_ptrs = (
            C_ptr
            + (pid_bc * G + g) * stride_C_b
            + offs_k[:, None] * stride_C_l
            + offs_n[None, :] * stride_C_n
        )
        C_tile = tl.load(C_ptrs, mask=valid_k[:, None] & mask_n[None, :], other=0.0)
        if IS_FP32:
            acc += tl.dot(do_scaled, C_tile.to(tl.float32), input_precision="ieee")
        else:
            acc += tl.dot(do_scaled.to(tl.bfloat16), C_tile.to(tl.bfloat16), out_dtype=tl.float32)

    ds_ptrs = (
        dprev_states_ptr
        + b * stride_ds_b
        + c * stride_ds_c
        + pid_h * stride_ds_h
        + offs_p[:, None] * stride_ds_p
        + offs_n[None, :] * stride_ds_n
    )
    tl.store(ds_ptrs, acc.to(dprev_states_ptr.dtype.element_ty), mask=mask_p[:, None] & mask_n[None, :])


@triton.jit(do_not_specialize=["seqlen", "nchunks", "batch"])
def _state_passing_bwd_kernel(
    dprev_states_ptr,
    prev_states_ptr,
    dfinal_states_ptr,
    dA_cs_ptr,
    seq_idx_ptr,
    dstates_local_ptr,
    ddA_pass_partial_ptr,
    dinit_states_ptr,
    batch,
    seqlen,
    nchunks,
    H: tl.constexpr,
    dim_pn: tl.constexpr,
    Q: tl.constexpr,
    stride_ds_b,
    stride_ds_c,
    stride_ds_h,
    stride_ds_d,
    stride_ps_b,
    stride_ps_c,
    stride_ps_h,
    stride_ps_d,
    stride_df_b,
    stride_df_h,
    stride_df_d,
    stride_dA_b,
    stride_dA_h,
    stride_dA_c,
    stride_dA_q,
    stride_seq_b,
    stride_seq_l,
    stride_dl_b,
    stride_dl_c,
    stride_dl_h,
    stride_dl_d,
    stride_dp_b,
    stride_dp_h,
    stride_dp_c,
    stride_dp_blk,
    stride_di_b,
    stride_di_h,
    stride_di_d,
    HAS_DFINAL: tl.constexpr,
    HAS_DINIT: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_d = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh - b * H

    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < dim_pn

    if HAS_DFINAL:
        dstate = tl.load(
            dfinal_states_ptr + b * stride_df_b + h * stride_df_h + offs_d * stride_df_d,
            mask=mask_d,
            other=0.0,
        ).to(tl.float32)
    else:
        dstate = tl.zeros((BLOCK_D,), dtype=tl.float32)

    for step in range(0, nchunks):
        c = nchunks - 1 - step
        tl.store(
            dstates_local_ptr + b * stride_dl_b + c * stride_dl_c + h * stride_dl_h + offs_d * stride_dl_d,
            dstate.to(dstates_local_ptr.dtype.element_ty),
            mask=mask_d,
        )
        pstate = tl.load(
            prev_states_ptr + b * stride_ps_b + c * stride_ps_c + h * stride_ps_h + offs_d * stride_ps_d,
            mask=mask_d,
            other=0.0,
        ).to(tl.float32)
        dA_last = tl.load(
            dA_cs_ptr + b * stride_dA_b + h * stride_dA_h + c * stride_dA_c + (Q - 1) * stride_dA_q
        ).to(tl.float32)
        scale = tl.exp(tl.minimum(dA_last, 0.0))

        if HAS_SEQ_IDX:
            last_pos = tl.minimum((c + 1) * Q - 1, seqlen - 1)
            cur_sid = tl.load(seq_idx_ptr + b * stride_seq_b + last_pos * stride_seq_l)
            prev_pos = tl.maximum(c * Q - 1, 0)
            prev_sid = tl.load(seq_idx_ptr + b * stride_seq_b + prev_pos * stride_seq_l)
            scale = tl.where(cur_sid == prev_sid, scale, 0.0)

        ddA_part = tl.sum(dstate * pstate, axis=0) * scale
        tl.store(
            ddA_pass_partial_ptr + b * stride_dp_b + h * stride_dp_h + c * stride_dp_c + pid_d * stride_dp_blk,
            ddA_part,
        )

        dprev_loc = tl.load(
            dprev_states_ptr + b * stride_ds_b + c * stride_ds_c + h * stride_ds_h + offs_d * stride_ds_d,
            mask=mask_d,
            other=0.0,
        ).to(tl.float32)
        dstate = dstate * scale + dprev_loc

    if HAS_DINIT:
        tl.store(
            dinit_states_ptr + b * stride_di_b + h * stride_di_h + offs_d * stride_di_d,
            dstate,
            mask=mask_d,
        )


@triton.jit(do_not_specialize=["seqlen", "nchunks", "batch"])
def _bwd_dx_ddt_ddA_kernel(
    x_ptr,
    dt_ptr,
    dA_cs_ptr,
    dA_cs_state_ptr,
    B_ptr,
    C_ptr,
    CB_ptr,
    prev_states_ptr,
    dstates_local_ptr,
    dout_ptr,
    D_ptr,
    seq_idx_ptr,
    dx_ptr,
    ddt_ptr,
    ddA_cs_ptr,
    dD_partial_ptr,
    batch,
    seqlen,
    nchunks,
    H: tl.constexpr,
    G: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    Q: tl.constexpr,
    stride_x_b,
    stride_x_l,
    stride_x_h,
    stride_x_p,
    stride_dt_b,
    stride_dt_h,
    stride_dt_c,
    stride_dt_q,
    stride_B_b,
    stride_B_l,
    stride_B_g,
    stride_B_n,
    stride_C_b,
    stride_C_l,
    stride_C_g,
    stride_C_n,
    stride_cb_bcg,
    stride_cb_m,
    stride_cb_s,
    stride_ps_b,
    stride_ps_c,
    stride_ps_h,
    stride_ps_p,
    stride_ps_n,
    stride_dl_b,
    stride_dl_c,
    stride_dl_h,
    stride_dl_p,
    stride_dl_n,
    stride_do_b,
    stride_do_l,
    stride_do_h,
    stride_do_p,
    stride_seq_b,
    stride_seq_l,
    stride_dx_b,
    stride_dx_l,
    stride_dx_h,
    stride_dx_p,
    stride_dD_bc,
    stride_dD_h,
    HAS_D: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    IS_FP32: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Lean register-budget kernel computing ``dx``, ``ddt``, state/off-diag ``ddA_cs``, and ``dD_partial``.

    Intra-chunk ``ddA_cs`` is accumulated by ``_bwd_dCB_kernel`` while reusing ``dM * L_ms`` so this kernel keeps only
    a single ``BLOCK_S x BLOCK_P`` accumulator live across its causal loop.
    """
    pid_bc = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_s = tl.program_id(2)

    b = pid_bc // nchunks
    c = pid_bc - b * nchunks
    g = pid_h // (H // G)

    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    offs_p = tl.arange(0, BLOCK_P)
    pos_s = c * Q + offs_s
    mask_s = (offs_s < Q) & (pos_s < seqlen)
    mask_p = offs_p < P

    dA_base = b * stride_dt_b + pid_h * stride_dt_h + c * stride_dt_c
    dA_s = tl.load(dA_cs_ptr + dA_base + offs_s * stride_dt_q, mask=mask_s, other=0.0)
    dA_s_st = tl.load(dA_cs_state_ptr + dA_base + offs_s * stride_dt_q, mask=mask_s, other=0.0)
    dA_last_st = tl.load(dA_cs_state_ptr + dA_base + (Q - 1) * stride_dt_q)
    dt_s = tl.load(dt_ptr + dA_base + offs_s * stride_dt_q, mask=mask_s, other=0.0)

    if HAS_SEQ_IDX:
        sid_s = tl.load(seq_idx_ptr + b * stride_seq_b + pos_s * stride_seq_l, mask=mask_s, other=-1)
        last_pos = tl.minimum((c + 1) * Q - 1, seqlen - 1)
        last_sid = tl.load(seq_idx_ptr + b * stride_seq_b + last_pos * stride_seq_l)
        prev_pos = tl.maximum(c * Q - 1, 0)
        prev_sid = tl.load(seq_idx_ptr + b * stride_seq_b + prev_pos * stride_seq_l)
        same_end = mask_s & (sid_s == last_sid)
        same_prev = mask_s & (sid_s == prev_sid)
    else:
        sid_s = tl.zeros((BLOCK_S,), dtype=tl.int32)
        same_end = mask_s
        same_prev = mask_s

    # 1. Off-diagonal contribution to ddA_s (from prev_states); free y_off_s immediately after reduction
    bcg = pid_bc * G + g
    y_off_s = tl.zeros((BLOCK_S, BLOCK_P), dtype=tl.float32)
    for n0 in range(0, N, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        C_tile = tl.load(
            C_ptr + bcg * stride_C_b + offs_s[:, None] * stride_C_l + offs_n[None, :] * stride_C_n,
            mask=mask_s[:, None] & mask_n[None, :],
            other=0.0,
        )
        ps_tile = tl.trans(
            tl.load(
                prev_states_ptr
                + b * stride_ps_b
                + c * stride_ps_c
                + pid_h * stride_ps_h
                + offs_p[:, None] * stride_ps_p
                + offs_n[None, :] * stride_ps_n,
                mask=mask_p[:, None] & mask_n[None, :],
                other=0.0,
            )
        )
        if IS_FP32:
            y_off_s += tl.dot(C_tile.to(tl.float32), ps_tile.to(tl.float32), input_precision="ieee")
        else:
            y_off_s += tl.dot(C_tile.to(tl.bfloat16), ps_tile.to(tl.bfloat16), out_dtype=tl.float32)

    do_s = tl.load(
        dout_ptr
        + b * stride_do_b
        + pos_s[:, None] * stride_do_l
        + pid_h * stride_do_h
        + offs_p[None, :] * stride_do_p,
        mask=mask_s[:, None] & mask_p[None, :],
        other=0.0,
    ).to(tl.float32)
    decay_prev_s = tl.where(same_prev, tl.exp(tl.minimum(dA_s_st.to(tl.float32), 0.0)), 0.0)
    ddA_acc_ty: tl.constexpr = ddA_cs_ptr.dtype.element_ty
    ddA_s = (tl.sum(do_s * y_off_s, axis=1) * decay_prev_s).to(ddA_acc_ty)

    # 2. State contribution to d(x*dt)_s and ddA_s / ddA_last
    dxdt = tl.zeros((BLOCK_S, BLOCK_P), dtype=tl.float32)
    for n0 in range(0, N, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        B_tile = tl.load(
            B_ptr + bcg * stride_B_b + offs_s[:, None] * stride_B_l + offs_n[None, :] * stride_B_n,
            mask=mask_s[:, None] & mask_n[None, :],
            other=0.0,
        )
        dl_tile = tl.trans(
            tl.load(
                dstates_local_ptr
                + b * stride_dl_b
                + c * stride_dl_c
                + pid_h * stride_dl_h
                + offs_p[:, None] * stride_dl_p
                + offs_n[None, :] * stride_dl_n,
                mask=mask_p[:, None] & mask_n[None, :],
                other=0.0,
            )
        )
        if IS_FP32:
            dxdt += tl.dot(B_tile.to(tl.float32), dl_tile.to(tl.float32), input_precision="ieee")
        else:
            dxdt += tl.dot(B_tile.to(tl.bfloat16), dl_tile.to(tl.bfloat16), out_dtype=tl.float32)

    decay_end = tl.where(same_end, tl.exp(tl.minimum((dA_last_st - dA_s_st).to(tl.float32), 0.0)), 0.0)
    dxdt = dxdt * decay_end[:, None]

    x_s_init = tl.load(
        x_ptr
        + b * stride_x_b
        + pos_s[:, None] * stride_x_l
        + pid_h * stride_x_h
        + offs_p[None, :] * stride_x_p,
        mask=mask_s[:, None] & mask_p[None, :],
        other=0.0,
    ).to(tl.float32)
    ddA_from_state_s = tl.where(mask_s & (offs_s < Q - 1), tl.sum(dxdt * x_s_init, axis=1) * dt_s, 0.0).to(ddA_acc_ty)
    ddA_s -= ddA_from_state_s
    ddA_last_add = tl.sum(ddA_from_state_s, axis=0)

    # 3. Intra-chunk contribution to d(x*dt)_s (m >= s), accumulating directly into dxdt
    cb_base = CB_ptr + (pid_bc * G + g) * stride_cb_bcg
    m_start = pid_s * BLOCK_S
    dA_s_l2 = dA_s.to(tl.float32) * 1.4426950408889634
    for m0 in range(m_start, Q, BLOCK_M):
        offs_m = m0 + tl.arange(0, BLOCK_M)
        pos_m = c * Q + offs_m
        mask_m = (offs_m < Q) & (pos_m < seqlen)

        bc = tl.trans(
            tl.load(
                cb_base + offs_m[:, None] * stride_cb_m + offs_s[None, :] * stride_cb_s,
                mask=mask_m[:, None] & mask_s[None, :],
                other=0.0,
            )
        ).to(tl.float32)

        dA_m = tl.load(dA_cs_ptr + dA_base + offs_m * stride_dt_q, mask=mask_m, other=0.0)
        causal_sm = offs_m[None, :] >= offs_s[:, None]
        if HAS_SEQ_IDX:
            sid_m = tl.load(seq_idx_ptr + b * stride_seq_b + pos_m * stride_seq_l, mask=mask_m, other=-2)
            causal_sm = causal_sm & (sid_m[None, :] == sid_s[:, None])
        causal_sm = causal_sm & mask_m[None, :] & mask_s[:, None]

        if IS_FP32:
            diff_sm = (dA_m[None, :] - dA_s[:, None]).to(tl.float32)
            M_sm = bc * tl.where(causal_sm, tl.exp(tl.minimum(diff_sm, 0.0)), 0.0)
        else:
            dA_m_l2 = dA_m.to(tl.float32) * 1.4426950408889634
            M_sm = bc * tl.where(causal_sm, tl.math.exp2(tl.minimum(dA_m_l2[None, :] - dA_s_l2[:, None], 0.0)), 0.0)

        do_m = tl.load(
            dout_ptr
            + b * stride_do_b
            + pos_m[:, None] * stride_do_l
            + pid_h * stride_do_h
            + offs_p[None, :] * stride_do_p,
            mask=mask_m[:, None] & mask_p[None, :],
            other=0.0,
        )
        if IS_FP32:
            dxdt += tl.dot(M_sm, do_m.to(tl.float32), input_precision="ieee")
        else:
            dxdt += tl.dot(M_sm.to(tl.bfloat16), do_m.to(tl.bfloat16), out_dtype=tl.float32)

    # 4. Reload x_s (and do_s for D) from L2 to compute ddt_s and dx_s without spilling across the m0 loop
    x_s = tl.load(
        x_ptr
        + b * stride_x_b
        + pos_s[:, None] * stride_x_l
        + pid_h * stride_x_h
        + offs_p[None, :] * stride_x_p,
        mask=mask_s[:, None] & mask_p[None, :],
        other=0.0,
    ).to(tl.float32)
    ddt_s = tl.sum(dxdt * x_s, axis=1)
    dx_s = dxdt * dt_s[:, None]
    if HAS_D:
        d_val = tl.load(D_ptr + pid_h).to(tl.float32)
        do_s_end = tl.load(
            dout_ptr
            + b * stride_do_b
            + pos_s[:, None] * stride_do_l
            + pid_h * stride_do_h
            + offs_p[None, :] * stride_do_p,
            mask=mask_s[:, None] & mask_p[None, :],
            other=0.0,
        ).to(tl.float32)
        dx_s += d_val * do_s_end
        dD_blk = tl.sum(tl.sum(do_s_end * x_s, axis=1), axis=0)
        tl.atomic_add(dD_partial_ptr + pid_bc * stride_dD_bc + pid_h * stride_dD_h, dD_blk)

    tl.store(
        dx_ptr
        + b * stride_dx_b
        + pos_s[:, None] * stride_dx_l
        + pid_h * stride_dx_h
        + offs_p[None, :] * stride_dx_p,
        dx_s.to(dx_ptr.dtype.element_ty),
        mask=mask_s[:, None] & mask_p[None, :],
    )
    tl.store(ddt_ptr + dA_base + offs_s * stride_dt_q, tl.where(mask_s, ddt_s, 0.0), mask=offs_s < Q)
    tl.atomic_add(
        ddA_cs_ptr + dA_base + offs_s * stride_dt_q,
        tl.where(mask_s, ddA_s, tl.zeros((BLOCK_S,), dtype=ddA_acc_ty)),
        mask=offs_s < Q,
    )
    tl.atomic_add(ddA_cs_ptr + dA_base + (Q - 1) * stride_dt_q, ddA_last_add)


@triton.jit(do_not_specialize=["seqlen", "nchunks", "batch"])
def _bwd_dCB_and_ddA_kernel(
    x_ptr,
    dt_ptr,
    dA_cs_ptr,
    CB_ptr,
    dout_ptr,
    seq_idx_ptr,
    dCB_ptr,
    ddA_cs_ptr,
    batch,
    seqlen,
    nchunks,
    H: tl.constexpr,
    G: tl.constexpr,
    P: tl.constexpr,
    Q: tl.constexpr,
    stride_x_b,
    stride_x_l,
    stride_x_h,
    stride_x_p,
    stride_dt_b,
    stride_dt_h,
    stride_dt_c,
    stride_dt_q,
    stride_cb_bcg,
    stride_cb_m,
    stride_cb_s,
    stride_do_b,
    stride_do_l,
    stride_do_h,
    stride_do_p,
    stride_seq_b,
    stride_seq_l,
    stride_dcb_bcg,
    stride_dcb_m,
    stride_dcb_s,
    HAS_SEQ_IDX: tl.constexpr,
    IS_FP32: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    """Compute lower-triangular grouped ``dCB[b*C*G, m, s]`` and accumulate intra-chunk ``ddA_cs`` in one pass."""
    pid_bc = tl.program_id(0)
    pid_g = tl.program_id(1)
    pid_ms = tl.program_id(2)

    b = pid_bc // nchunks
    c = pid_bc - b * nchunks
    num_s = tl.cdiv(Q, BLOCK_S)
    pid_m = pid_ms // num_s
    pid_s = pid_ms - pid_m * num_s

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    mask_m_q = offs_m < Q
    mask_s_q = offs_s < Q
    bcg = pid_bc * G + pid_g
    dcb_ptrs = dCB_ptr + bcg * stride_dcb_bcg + offs_m[:, None] * stride_dcb_m + offs_s[None, :] * stride_dcb_s

    if pid_m * BLOCK_M + BLOCK_M - 1 < pid_s * BLOCK_S:
        tl.store(
            dcb_ptrs,
            tl.zeros((BLOCK_M, BLOCK_S), dtype=dCB_ptr.dtype.element_ty),
            mask=mask_m_q[:, None] & mask_s_q[None, :],
        )
        return

    pos_m = c * Q + offs_m
    pos_s = c * Q + offs_s
    mask_m = mask_m_q & (pos_m < seqlen)
    mask_s = mask_s_q & (pos_s < seqlen)
    offs_p = tl.arange(0, BLOCK_P)
    mask_p = offs_p < P

    causal = offs_m[:, None] >= offs_s[None, :]
    if HAS_SEQ_IDX:
        sid_m = tl.load(seq_idx_ptr + b * stride_seq_b + pos_m * stride_seq_l, mask=mask_m, other=-1)
        sid_s = tl.load(seq_idx_ptr + b * stride_seq_b + pos_s * stride_seq_l, mask=mask_s, other=-2)
        causal = causal & (sid_m[:, None] == sid_s[None, :])
    causal = causal & mask_m[:, None] & mask_s[None, :]
    strict_causal = causal & (offs_m[:, None] > offs_s[None, :])

    # Load CB once per group tile and share across all H // G heads
    cb = tl.load(
        CB_ptr + bcg * stride_cb_bcg + offs_m[:, None] * stride_cb_m + offs_s[None, :] * stride_cb_s,
        mask=mask_m[:, None] & mask_s[None, :],
        other=0.0,
    ).to(tl.float32)

    heads_per_group: tl.constexpr = H // G
    dCB_acc = tl.zeros((BLOCK_M, BLOCK_S), dtype=tl.float32)

    for hg in range(0, heads_per_group):
        h = pid_g * heads_per_group + hg
        dA_base = b * stride_dt_b + h * stride_dt_h + c * stride_dt_c
        dA_m = tl.load(dA_cs_ptr + dA_base + offs_m * stride_dt_q, mask=mask_m, other=0.0)
        dA_s = tl.load(dA_cs_ptr + dA_base + offs_s * stride_dt_q, mask=mask_s, other=0.0)
        dt_s = tl.load(dt_ptr + dA_base + offs_s * stride_dt_q, mask=mask_s, other=0.0)

        do_m = tl.load(
            dout_ptr
            + b * stride_do_b
            + pos_m[:, None] * stride_do_l
            + h * stride_do_h
            + offs_p[None, :] * stride_do_p,
            mask=mask_m[:, None] & mask_p[None, :],
            other=0.0,
        )
        x_s_sp = tl.load(
            x_ptr
            + b * stride_x_b
            + pos_s[:, None] * stride_x_l
            + h * stride_x_h
            + offs_p[None, :] * stride_x_p,
            mask=mask_s[:, None] & mask_p[None, :],
            other=0.0,
        ).to(tl.float32)
        x_s = tl.trans(x_s_sp * dt_s[:, None])

        if IS_FP32:
            dM = tl.dot(do_m.to(tl.float32), x_s, input_precision="ieee")
            L_ms = tl.where(causal, tl.exp(tl.minimum((dA_m[:, None] - dA_s[None, :]).to(tl.float32), 0.0)), 0.0)
        else:
            dM = tl.dot(do_m.to(tl.bfloat16), x_s.to(tl.bfloat16), out_dtype=tl.float32)
            dA_m_l2 = dA_m.to(tl.float32) * 1.4426950408889634
            dA_s_l2 = dA_s.to(tl.float32) * 1.4426950408889634
            L_ms = tl.where(causal, tl.math.exp2(tl.minimum(dA_m_l2[:, None] - dA_s_l2[None, :], 0.0)), 0.0)
        dM_L = dM * L_ms
        dCB_acc += dM_L

        dL_L = tl.where(strict_causal, dM_L * cb, 0.0).to(ddA_cs_ptr.dtype.element_ty)
        tl.atomic_add(ddA_cs_ptr + dA_base + offs_m * stride_dt_q, tl.sum(dL_L, axis=1), mask=mask_m)
        tl.atomic_add(ddA_cs_ptr + dA_base + offs_s * stride_dt_q, -tl.sum(dL_L, axis=0), mask=mask_s)

    tl.store(
        dcb_ptrs,
        dCB_acc.to(dCB_ptr.dtype.element_ty),
        mask=mask_m_q[:, None] & mask_s_q[None, :],
    )


@triton.jit(do_not_specialize=["seqlen", "nchunks", "batch"])
def _bwd_dC_state_add_kernel(
    dA_cs_state_ptr,
    prev_states_ptr,
    dout_ptr,
    seq_idx_ptr,
    dC_diag_ptr,
    dC_out_ptr,
    batch,
    seqlen,
    nchunks,
    H: tl.constexpr,
    G: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    Q: tl.constexpr,
    stride_dt_b,
    stride_dt_h,
    stride_dt_c,
    stride_dt_q,
    stride_ps_b,
    stride_ps_c,
    stride_ps_h,
    stride_ps_p,
    stride_ps_n,
    stride_do_b,
    stride_do_l,
    stride_do_h,
    stride_do_p,
    stride_seq_b,
    stride_seq_l,
    stride_dg_bcg,
    stride_dg_q,
    stride_dg_n,
    stride_dC_b,
    stride_dC_l,
    stride_dC_g,
    stride_dC_n,
    HAS_SEQ_IDX: tl.constexpr,
    IS_FP32: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    """Add off-diagonal ``dC`` from ``prev_states`` onto ``dC_diag`` and scatter to ``[B, L, G, N]``."""
    pid_bc = tl.program_id(0)
    pid_g = tl.program_id(1)
    pid_mn = tl.program_id(2)

    b = pid_bc // nchunks
    c = pid_bc - b * nchunks
    heads_per_group: tl.constexpr = H // G

    num_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid_mn // num_n
    pid_n = pid_mn - pid_m * num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_p = tl.arange(0, BLOCK_P)
    pos_m = c * Q + offs_m
    mask_m = (offs_m < Q) & (pos_m < seqlen)
    mask_n = offs_n < N
    mask_p = offs_p < P

    if HAS_SEQ_IDX:
        sid_m = tl.load(seq_idx_ptr + b * stride_seq_b + pos_m * stride_seq_l, mask=mask_m, other=-1)
        prev_pos = tl.maximum(c * Q - 1, 0)
        prev_sid = tl.load(seq_idx_ptr + b * stride_seq_b + prev_pos * stride_seq_l)
        same_prev_m = mask_m & (sid_m == prev_sid)
    else:
        same_prev_m = mask_m

    dg_off = (pid_bc * G + pid_g) * stride_dg_bcg + offs_m[:, None] * stride_dg_q + offs_n[None, :] * stride_dg_n
    dC_acc = tl.load(dC_diag_ptr + dg_off, mask=mask_m[:, None] & mask_n[None, :], other=0.0).to(tl.float32)

    for hg in range(0, heads_per_group):
        h = pid_g * heads_per_group + hg
        dA_base = b * stride_dt_b + h * stride_dt_h + c * stride_dt_c
        dA_m = tl.load(dA_cs_state_ptr + dA_base + offs_m * stride_dt_q, mask=mask_m, other=0.0)

        do_m = tl.load(
            dout_ptr
            + b * stride_do_b
            + pos_m[:, None] * stride_do_l
            + h * stride_do_h
            + offs_p[None, :] * stride_do_p,
            mask=mask_m[:, None] & mask_p[None, :],
            other=0.0,
        ).to(tl.float32)
        decay_prev = tl.where(same_prev_m, tl.exp(tl.minimum(dA_m.to(tl.float32), 0.0)), 0.0)
        do_scaled = do_m * decay_prev[:, None]

        ps_tile = tl.load(
            prev_states_ptr
            + b * stride_ps_b
            + c * stride_ps_c
            + h * stride_ps_h
            + offs_p[:, None] * stride_ps_p
            + offs_n[None, :] * stride_ps_n,
            mask=mask_p[:, None] & mask_n[None, :],
            other=0.0,
        )
        if IS_FP32:
            dC_acc += tl.dot(do_scaled, ps_tile.to(tl.float32), input_precision="ieee")
        else:
            dC_acc += tl.dot(do_scaled.to(tl.bfloat16), ps_tile.to(tl.bfloat16), out_dtype=tl.float32)

    tl.store(
        dC_out_ptr
        + b * stride_dC_b
        + pos_m[:, None] * stride_dC_l
        + pid_g * stride_dC_g
        + offs_n[None, :] * stride_dC_n,
        dC_acc.to(dC_out_ptr.dtype.element_ty),
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit(do_not_specialize=["seqlen", "nchunks", "batch"])
def _bwd_dB_state_add_kernel(
    x_ptr,
    dt_ptr,
    dA_cs_state_ptr,
    dstates_local_ptr,
    seq_idx_ptr,
    dB_diag_ptr,
    dB_out_ptr,
    batch,
    seqlen,
    nchunks,
    H: tl.constexpr,
    G: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    Q: tl.constexpr,
    stride_x_b,
    stride_x_l,
    stride_x_h,
    stride_x_p,
    stride_dt_b,
    stride_dt_h,
    stride_dt_c,
    stride_dt_q,
    stride_dl_b,
    stride_dl_c,
    stride_dl_h,
    stride_dl_p,
    stride_dl_n,
    stride_seq_b,
    stride_seq_l,
    stride_dg_bcg,
    stride_dg_q,
    stride_dg_n,
    stride_dB_b,
    stride_dB_l,
    stride_dB_g,
    stride_dB_n,
    HAS_SEQ_IDX: tl.constexpr,
    IS_FP32: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    """Add chunk-state ``dB`` from ``dstates_local`` onto ``dB_diag`` and scatter to ``[B, L, G, N]``."""
    pid_bc = tl.program_id(0)
    pid_g = tl.program_id(1)
    pid_mn = tl.program_id(2)

    b = pid_bc // nchunks
    c = pid_bc - b * nchunks
    heads_per_group: tl.constexpr = H // G

    num_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid_mn // num_n
    pid_n = pid_mn - pid_m * num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_p = tl.arange(0, BLOCK_P)
    pos_m = c * Q + offs_m
    mask_m = (offs_m < Q) & (pos_m < seqlen)
    mask_n = offs_n < N
    mask_p = offs_p < P

    if HAS_SEQ_IDX:
        sid_m = tl.load(seq_idx_ptr + b * stride_seq_b + pos_m * stride_seq_l, mask=mask_m, other=-1)
        last_pos = tl.minimum((c + 1) * Q - 1, seqlen - 1)
        last_sid = tl.load(seq_idx_ptr + b * stride_seq_b + last_pos * stride_seq_l)
        same_end_m = mask_m & (sid_m == last_sid)
    else:
        same_end_m = mask_m

    dg_off = (pid_bc * G + pid_g) * stride_dg_bcg + offs_m[:, None] * stride_dg_q + offs_n[None, :] * stride_dg_n
    dB_acc = tl.load(dB_diag_ptr + dg_off, mask=mask_m[:, None] & mask_n[None, :], other=0.0).to(tl.float32)

    for hg in range(0, heads_per_group):
        h = pid_g * heads_per_group + hg
        dA_base = b * stride_dt_b + h * stride_dt_h + c * stride_dt_c
        dA_m = tl.load(dA_cs_state_ptr + dA_base + offs_m * stride_dt_q, mask=mask_m, other=0.0)
        dA_last = tl.load(dA_cs_state_ptr + dA_base + (Q - 1) * stride_dt_q)
        dt_m = tl.load(dt_ptr + dA_base + offs_m * stride_dt_q, mask=mask_m, other=0.0)

        x_m = tl.load(
            x_ptr
            + b * stride_x_b
            + pos_m[:, None] * stride_x_l
            + h * stride_x_h
            + offs_p[None, :] * stride_x_p,
            mask=mask_m[:, None] & mask_p[None, :],
            other=0.0,
        ).to(tl.float32)
        decay_end = tl.where(same_end_m, tl.exp(tl.minimum((dA_last - dA_m).to(tl.float32), 0.0)), 0.0)
        x_scaled = x_m * (dt_m * decay_end)[:, None]

        dl_tile = tl.load(
            dstates_local_ptr
            + b * stride_dl_b
            + c * stride_dl_c
            + h * stride_dl_h
            + offs_p[:, None] * stride_dl_p
            + offs_n[None, :] * stride_dl_n,
            mask=mask_p[:, None] & mask_n[None, :],
            other=0.0,
        )
        if IS_FP32:
            dB_acc += tl.dot(x_scaled, dl_tile.to(tl.float32), input_precision="ieee")
        else:
            dB_acc += tl.dot(x_scaled.to(tl.bfloat16), dl_tile.to(tl.bfloat16), out_dtype=tl.float32)

    tl.store(
        dB_out_ptr
        + b * stride_dB_b
        + pos_m[:, None] * stride_dB_l
        + pid_g * stride_dB_g
        + offs_n[None, :] * stride_dB_n,
        dB_acc.to(dB_out_ptr.dtype.element_ty),
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit(do_not_specialize=["seqlen", "nchunks", "batch"])
def _chunk_cumsum_bwd_kernel(
    ddA_cs_ptr,
    ddt_ptr,
    dt_out_ptr,
    dt_pre_ptr,
    A_ptr,
    ddt_raw_ptr,
    dA_partial_ptr,
    ddt_bias_partial_ptr,
    batch,
    seqlen,
    nchunks,
    H: tl.constexpr,
    Q: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    stride_c_b,
    stride_c_h,
    stride_c_c,
    stride_c_q,
    stride_out_b,
    stride_out_l,
    stride_out_h,
    stride_p_bc,
    stride_p_h,
    dt_min,
    dt_max,
    DT_SOFTPLUS: tl.constexpr,
):
    pid_bc = tl.program_id(0)
    pid_h = tl.program_id(1)
    b = pid_bc // nchunks
    c = pid_bc - b * nchunks

    offs_q = tl.arange(0, BLOCK_Q)
    pos = c * Q + offs_q
    in_chunk = offs_q < Q
    in_seq = in_chunk & (pos < seqlen)
    base = b * stride_c_b + pid_h * stride_c_h + c * stride_c_c

    if ddA_cs_ptr.dtype.element_ty == tl.float64:
        ddA_cs = tl.load(ddA_cs_ptr + base + offs_q * stride_c_q, mask=in_chunk, other=0.0).to(tl.float64)
        d_dA = tl.where(in_seq, tl.cumsum(ddA_cs, axis=0, reverse=True).to(tl.float32), 0.0)
    else:
        ddA_cs = tl.load(ddA_cs_ptr + base + offs_q * stride_c_q, mask=in_chunk, other=0.0).to(tl.float32)
        d_dA = tl.where(in_seq, tl.cumsum(ddA_cs, axis=0, reverse=True), 0.0)

    dt_val = tl.load(dt_out_ptr + base + offs_q * stride_c_q, mask=in_seq, other=0.0).to(tl.float32)
    dt_pre = tl.load(dt_pre_ptr + base + offs_q * stride_c_q, mask=in_seq, other=0.0).to(tl.float32)
    ddt_direct = tl.load(ddt_ptr + base + offs_q * stride_c_q, mask=in_seq, other=0.0).to(tl.float32)
    a_val = tl.load(A_ptr + pid_h).to(tl.float32)

    dA_sum = tl.sum(d_dA * dt_val, axis=0)
    ddt_eff = ddt_direct + d_dA * a_val

    if DT_SOFTPLUS:
        dt_sp = tl.where(
            dt_pre > 20.0,
            dt_pre,
            tl.where(
                dt_pre < -15.0,
                tl.exp(tl.minimum(dt_pre, -15.0)),
                tl.log(1.0 + tl.exp(tl.minimum(dt_pre, 20.0))),
            ),
        )
        sp_grad = tl.sigmoid(dt_pre)
    else:
        dt_sp = dt_pre
        sp_grad = 1.0

    in_bounds = (dt_sp >= dt_min) & (dt_sp <= dt_max)
    ddt_pre = tl.where(in_seq & in_bounds, ddt_eff * sp_grad, 0.0)

    tl.store(ddt_raw_ptr + b * stride_out_b + pos * stride_out_l + pid_h * stride_out_h, ddt_pre, mask=in_seq)
    tl.store(dA_partial_ptr + pid_bc * stride_p_bc + pid_h * stride_p_h, dA_sum)
    tl.store(ddt_bias_partial_ptr + pid_bc * stride_p_bc + pid_h * stride_p_h, tl.sum(ddt_pre, axis=0))


def _block_size(dim: int, cap: int) -> int:
    return max(16, min(cap, triton.next_power_of_2(dim)))


def _pack_bc_3d(
    B: torch.Tensor, C: torch.Tensor, nchunks: int, Q: int, compute_dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack ``B`` and ``C`` into contiguous ``[B*nchunks*G, Q, N]`` in a single fused Triton launch."""
    batch, seqlen, G, N = B.shape
    B_g = torch.empty((batch * nchunks * G, Q, N), device=B.device, dtype=compute_dtype)
    C_g = torch.empty((batch * nchunks * G, Q, N), device=C.device, dtype=compute_dtype)
    block_q = _block_size(Q, 64)
    block_n = triton.next_power_of_2(max(16, N))
    _pack_bc_kernel[(batch * nchunks, G, triton.cdiv(Q, block_q))](
        B,
        C,
        B_g,
        C_g,
        batch,
        seqlen,
        nchunks,
        G,
        N,
        Q,
        B.stride(0),
        B.stride(1),
        B.stride(2),
        B.stride(3),
        C.stride(0),
        C.stride(1),
        C.stride(2),
        C.stride(3),
        B_g.stride(0),
        B_g.stride(1),
        B_g.stride(2),
        block_q,
        block_n,
        num_warps=4,
    )
    return B_g, C_g


class _Mamba2SSDChunkScan(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        D: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        initial_states: torch.Tensor | None,
        seq_idx: torch.Tensor | None,
        chunk_size: int,
        dt_softplus: bool,
        dt_min: float,
        dt_max: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, seqlen, H, P = hidden_states.shape
        G, N = B.shape[2], B.shape[3]
        Q = chunk_size
        nchunks = triton.cdiv(seqlen, Q)
        device = hidden_states.device
        is_fp32 = hidden_states.dtype == torch.float32
        compute_dtype = torch.float32 if is_fp32 else torch.bfloat16
        has_seq = seq_idx is not None
        has_dt_bias = dt_bias is not None
        has_D = D is not None
        has_init = initial_states is not None
        match_upstream_fp32_cumsum = is_fp32 and not has_seq

        if has_seq and seq_idx.dtype != torch.int32:
            seq_idx = seq_idx.to(torch.int32)

        if match_upstream_fp32_cumsum:
            dt_pre_3d = dt + dt_bias.to(dt.dtype) if has_dt_bias else dt
            dt_sp = torch.nn.functional.softplus(dt_pre_3d) if dt_softplus else dt_pre_3d
            dt_clamped = torch.clamp(dt_sp, min=dt_min, max=dt_max).float()
            pad = nchunks * Q - seqlen
            if pad > 0:
                dt_pre_pad = torch.nn.functional.pad(dt_pre_3d.float(), (0, 0, 0, pad))
                dt_pad = torch.nn.functional.pad(dt_clamped, (0, 0, 0, pad))
            else:
                dt_pre_pad = dt_pre_3d.float()
                dt_pad = dt_clamped
            dt_out = dt_pad.reshape(batch, nchunks, Q, H).permute(0, 3, 1, 2).contiguous()
            dt_pre = dt_pre_pad.reshape(batch, nchunks, Q, H).permute(0, 3, 1, 2).contiguous()
            dA_f32 = dt_out * A.float().view(1, H, 1, 1)
            dA_cs = torch.cumsum(dA_f32.to(torch.float64), dim=-1)
            dA_cs_state = torch.cumsum(dA_f32, dim=-1).to(torch.float64)
            seq_dummy = dt_out
        else:
            dt_out = torch.empty((batch, H, nchunks, Q), device=device, dtype=torch.float32)
            dA_cs = torch.empty((batch, H, nchunks, Q), device=device, dtype=torch.float64 if is_fp32 else torch.float32)
            dt_pre = torch.empty((batch, H, nchunks, Q), device=device, dtype=torch.float32)
            block_q = triton.next_power_of_2(Q)
            seq_dummy = seq_idx if has_seq else dt_out
            bias_dummy = dt_bias if has_dt_bias else A

            _chunk_cumsum_fwd_kernel[(batch * nchunks, H)](
                dt,
                A,
                bias_dummy,
                dt_out,
                dA_cs,
                dt_out,
                dt_pre,
                batch,
                seqlen,
                nchunks,
                H,
                Q,
                block_q,
                dt.stride(0),
                dt.stride(1),
                dt.stride(2),
                dt_out.stride(0),
                dt_out.stride(1),
                dt_out.stride(2),
                dt_out.stride(3),
                dt_min,
                dt_max,
                has_dt_bias,
                dt_softplus,
                False,
            )
            dA_cs_state = dA_cs

        # Compute compact per-group CB = C @ B^T once via cuBLAS bmm (contiguous 3D, zero extra copies).
        B_g, C_g = _pack_bc_3d(B, C, nchunks, Q, compute_dtype)
        CB = torch.bmm(C_g, B_g.transpose(1, 2))

        state_dtype = torch.float32 if is_fp32 else torch.bfloat16
        states_local = torch.empty((batch, nchunks, H, P, N), device=device, dtype=state_dtype)
        block_p = _block_size(P, 64)
        block_n = _block_size(N, 64)
        block_k = _block_size(Q, 64)
        grid_st = ((H // G) * triton.cdiv(P, block_p) * triton.cdiv(N, block_n), batch * nchunks * G)
        _chunk_state_fwd_kernel[grid_st](
            hidden_states,
            B_g,
            dt_out,
            dA_cs_state,
            seq_dummy,
            states_local,
            batch,
            seqlen,
            nchunks,
            H,
            G,
            P,
            N,
            Q,
            hidden_states.stride(0),
            hidden_states.stride(1),
            hidden_states.stride(2),
            hidden_states.stride(3),
            B_g.stride(0),
            B_g.stride(1),
            0,
            B_g.stride(2),
            dt_out.stride(0),
            dt_out.stride(1),
            dt_out.stride(2),
            dt_out.stride(3),
            seq_idx.stride(0) if has_seq else 0,
            seq_idx.stride(1) if has_seq else 0,
            states_local.stride(0),
            states_local.stride(1),
            states_local.stride(2),
            states_local.stride(3),
            states_local.stride(4),
            has_seq,
            is_fp32,
            block_p,
            block_n,
            block_k,
            num_warps=4,
            num_stages=3,
        )

        prev_states = torch.empty_like(states_local)
        final_states = torch.empty((batch, H, P, N), device=device, dtype=torch.float32)
        dim_pn = P * N
        block_d = min(1024, triton.next_power_of_2(dim_pn))
        init_flat = (
            initial_states.contiguous().view(batch, H, dim_pn) if has_init else final_states.view(batch, H, dim_pn)
        )
        _state_passing_fwd_kernel[(batch * H, triton.cdiv(dim_pn, block_d))](
            states_local.view(batch, nchunks, H, dim_pn),
            dA_cs_state,
            init_flat,
            seq_dummy,
            prev_states.view(batch, nchunks, H, dim_pn),
            final_states.view(batch, H, dim_pn),
            batch,
            seqlen,
            nchunks,
            H,
            dim_pn,
            Q,
            states_local.stride(0),
            states_local.stride(1),
            states_local.stride(2),
            1,
            dA_cs_state.stride(0),
            dA_cs_state.stride(1),
            dA_cs_state.stride(2),
            dA_cs_state.stride(3),
            init_flat.stride(0) if has_init else 0,
            init_flat.stride(1) if has_init else 0,
            1,
            seq_idx.stride(0) if has_seq else 0,
            seq_idx.stride(1) if has_seq else 0,
            prev_states.stride(0),
            prev_states.stride(1),
            prev_states.stride(2),
            1,
            final_states.stride(0),
            final_states.stride(1),
            1,
            has_init,
            has_seq,
            block_d,
            num_warps=4,
        )

        out = torch.empty((batch, seqlen, H, P), device=device, dtype=hidden_states.dtype)
        block_m_scan = _block_size(Q, 64)
        block_s = _block_size(Q, 64)
        d_dummy = D if has_D else A
        grid_scan = ((H // G) * triton.cdiv(Q, block_m_scan) * triton.cdiv(P, block_p), batch * nchunks * G)
        _chunk_scan_fwd_kernel[grid_scan](
            hidden_states,
            dt_out,
            dA_cs,
            dA_cs_state,
            C_g,
            CB,
            prev_states,
            d_dummy,
            seq_dummy,
            out,
            batch,
            seqlen,
            nchunks,
            H,
            G,
            P,
            N,
            Q,
            hidden_states.stride(0),
            hidden_states.stride(1),
            hidden_states.stride(2),
            hidden_states.stride(3),
            dt_out.stride(0),
            dt_out.stride(1),
            dt_out.stride(2),
            dt_out.stride(3),
            C_g.stride(0),
            C_g.stride(1),
            0,
            C_g.stride(2),
            CB.stride(0),
            CB.stride(1),
            CB.stride(2),
            prev_states.stride(0),
            prev_states.stride(1),
            prev_states.stride(2),
            prev_states.stride(3),
            prev_states.stride(4),
            seq_idx.stride(0) if has_seq else 0,
            seq_idx.stride(1) if has_seq else 0,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            out.stride(3),
            has_D,
            has_seq,
            is_fp32,
            block_m_scan,
            block_n,
            block_p,
            block_s,
            num_warps=4 if is_fp32 else 8,
            num_stages=3,
        )

        del CB
        ctx.save_for_backward(hidden_states, dt_out, dA_cs, dA_cs_state, dt_pre, A, B_g, C_g, prev_states, D, seq_idx)
        ctx.chunk_size = Q
        ctx.G = G
        ctx.N = N
        ctx.B_dtype = B.dtype
        ctx.C_dtype = C.dtype
        ctx.dt_softplus = dt_softplus
        ctx.dt_min = dt_min
        ctx.dt_max = dt_max
        ctx.has_dt_bias = has_dt_bias
        ctx.has_init = has_init
        ctx.dt_dtype = dt.dtype
        ctx.dt_bias_dtype = dt_bias.dtype if has_dt_bias else None
        ctx.A_dtype = A.dtype
        ctx.D_dtype = D.dtype if has_D else None
        ctx.init_dtype = initial_states.dtype if has_init else None
        return out, final_states

    @staticmethod
    def backward(ctx, dout: torch.Tensor, dfinal_states: torch.Tensor | None):
        hidden_states, dt_out, dA_cs, dA_cs_state, dt_pre, A, B_g, C_g, prev_states, D, seq_idx = ctx.saved_tensors
        CB = torch.bmm(C_g, B_g.transpose(1, 2))
        batch, seqlen, H, P = hidden_states.shape
        G, N = ctx.G, ctx.N
        Q = ctx.chunk_size
        nchunks = triton.cdiv(seqlen, Q)
        device = hidden_states.device
        is_fp32 = hidden_states.dtype == torch.float32
        compute_dtype = torch.float32 if is_fp32 else torch.bfloat16
        state_dtype = torch.float32 if is_fp32 else torch.bfloat16
        has_seq = seq_idx is not None
        has_D = D is not None
        has_dfinal = dfinal_states is not None
        has_init = ctx.has_init
        seq_dummy = seq_idx if has_seq else dt_out
        d_dummy = D if has_D else A

        block_p = _block_size(P, 64)
        block_n = _block_size(N, 64)
        block_k = _block_size(Q, 64)
        block_m = _block_size(Q, 64)
        block_s = _block_size(Q, 64)
        block_m_state = _block_size(Q, 128 if not is_fp32 else 64)
        block_s_dx = _block_size(Q, 64)
        block_p_full = triton.next_power_of_2(max(16, P))

        # 1. dprev_states_local[b, c, h, p, n]
        dprev_states_local = torch.empty((batch, nchunks, H, P, N), device=device, dtype=state_dtype)
        grid_ds = (batch * nchunks, H, triton.cdiv(P, block_p) * triton.cdiv(N, block_n))
        _bwd_dstates_kernel[grid_ds](
            dout,
            C_g,
            dA_cs_state,
            seq_dummy,
            dprev_states_local,
            batch,
            seqlen,
            nchunks,
            H,
            G,
            P,
            N,
            Q,
            dout.stride(0),
            dout.stride(1),
            dout.stride(2),
            dout.stride(3),
            C_g.stride(0),
            C_g.stride(1),
            0,
            C_g.stride(2),
            dA_cs_state.stride(0),
            dA_cs_state.stride(1),
            dA_cs_state.stride(2),
            dA_cs_state.stride(3),
            seq_idx.stride(0) if has_seq else 0,
            seq_idx.stride(1) if has_seq else 0,
            dprev_states_local.stride(0),
            dprev_states_local.stride(1),
            dprev_states_local.stride(2),
            dprev_states_local.stride(3),
            dprev_states_local.stride(4),
            has_seq,
            is_fp32,
            block_p,
            block_n,
            block_k,
            num_warps=4,
            num_stages=3,
        )

        # 2. Reverse state passing across chunks
        dstates_local = torch.empty_like(dprev_states_local)
        dim_pn = P * N
        block_d = min(1024, triton.next_power_of_2(dim_pn))
        num_d_blks = triton.cdiv(dim_pn, block_d)
        ddA_pass_partial = torch.empty((batch, H, nchunks, num_d_blks), device=device, dtype=torch.float32)
        dinit_states = torch.empty((batch, H, P, N), device=device, dtype=torch.float32) if has_init else None
        dfinal_flat = (
            dfinal_states.contiguous().view(batch, H, dim_pn)
            if has_dfinal
            else dprev_states_local[:, 0].view(batch, H, dim_pn)
        )
        dinit_flat = dinit_states.view(batch, H, dim_pn) if has_init else dfinal_flat

        _state_passing_bwd_kernel[(batch * H, num_d_blks)](
            dprev_states_local.view(batch, nchunks, H, dim_pn),
            prev_states.view(batch, nchunks, H, dim_pn),
            dfinal_flat,
            dA_cs_state,
            seq_dummy,
            dstates_local.view(batch, nchunks, H, dim_pn),
            ddA_pass_partial,
            dinit_flat,
            batch,
            seqlen,
            nchunks,
            H,
            dim_pn,
            Q,
            dprev_states_local.stride(0),
            dprev_states_local.stride(1),
            dprev_states_local.stride(2),
            1,
            prev_states.stride(0),
            prev_states.stride(1),
            prev_states.stride(2),
            1,
            dfinal_flat.stride(0) if has_dfinal else 0,
            dfinal_flat.stride(1) if has_dfinal else 0,
            1,
            dA_cs_state.stride(0),
            dA_cs_state.stride(1),
            dA_cs_state.stride(2),
            dA_cs_state.stride(3),
            seq_idx.stride(0) if has_seq else 0,
            seq_idx.stride(1) if has_seq else 0,
            dstates_local.stride(0),
            dstates_local.stride(1),
            dstates_local.stride(2),
            1,
            ddA_pass_partial.stride(0),
            ddA_pass_partial.stride(1),
            ddA_pass_partial.stride(2),
            ddA_pass_partial.stride(3),
            dinit_flat.stride(0) if has_init else 0,
            dinit_flat.stride(1) if has_init else 0,
            1,
            has_dfinal,
            has_init,
            has_seq,
            block_d,
            num_warps=4,
        )

        # 3. Lean dx, ddt, state/off-diag ddA_cs, dD_partial reading L2-resident CB
        dx = torch.empty((batch, seqlen, H, P), device=device, dtype=hidden_states.dtype)
        ddt = torch.empty((batch, H, nchunks, Q), device=device, dtype=torch.float32)
        ddA_cs = torch.zeros((batch, H, nchunks, Q), device=device, dtype=torch.float64 if is_fp32 else torch.float32)
        ddA_cs[:, :, :, Q - 1] = ddA_pass_partial.sum(dim=-1, dtype=ddA_cs.dtype)
        dD_partial = torch.zeros((batch * nchunks, H), device=device, dtype=torch.float32) if has_D else A

        _bwd_dx_ddt_ddA_kernel[(batch * nchunks, H, triton.cdiv(Q, block_s_dx))](
            hidden_states,
            dt_out,
            dA_cs,
            dA_cs_state,
            B_g,
            C_g,
            CB,
            prev_states,
            dstates_local,
            dout,
            d_dummy,
            seq_dummy,
            dx,
            ddt,
            ddA_cs,
            dD_partial,
            batch,
            seqlen,
            nchunks,
            H,
            G,
            P,
            N,
            Q,
            hidden_states.stride(0),
            hidden_states.stride(1),
            hidden_states.stride(2),
            hidden_states.stride(3),
            dt_out.stride(0),
            dt_out.stride(1),
            dt_out.stride(2),
            dt_out.stride(3),
            B_g.stride(0),
            B_g.stride(1),
            0,
            B_g.stride(2),
            C_g.stride(0),
            C_g.stride(1),
            0,
            C_g.stride(2),
            CB.stride(0),
            CB.stride(1),
            CB.stride(2),
            prev_states.stride(0),
            prev_states.stride(1),
            prev_states.stride(2),
            prev_states.stride(3),
            prev_states.stride(4),
            dstates_local.stride(0),
            dstates_local.stride(1),
            dstates_local.stride(2),
            dstates_local.stride(3),
            dstates_local.stride(4),
            dout.stride(0),
            dout.stride(1),
            dout.stride(2),
            dout.stride(3),
            seq_idx.stride(0) if has_seq else 0,
            seq_idx.stride(1) if has_seq else 0,
            dx.stride(0),
            dx.stride(1),
            dx.stride(2),
            dx.stride(3),
            dD_partial.stride(0) if has_D else 0,
            dD_partial.stride(1) if has_D else 0,
            has_D,
            has_seq,
            is_fp32,
            block_s_dx,
            block_m,
            block_p_full,
            block_n,
            num_warps=4,
            num_stages=3,
        )

        # 4. Lower-triangular grouped dCB + intra-chunk ddA_cs -> cuBLAS bmm dC_diag / dB_diag -> split dC / dB kernels
        dCB = torch.empty((batch * nchunks * G, Q, Q), device=device, dtype=compute_dtype)
        grid_dcb = (batch * nchunks, G, triton.cdiv(Q, block_m) * triton.cdiv(Q, block_s))
        _bwd_dCB_and_ddA_kernel[grid_dcb](
            hidden_states,
            dt_out,
            dA_cs,
            CB,
            dout,
            seq_dummy,
            dCB,
            ddA_cs,
            batch,
            seqlen,
            nchunks,
            H,
            G,
            P,
            Q,
            hidden_states.stride(0),
            hidden_states.stride(1),
            hidden_states.stride(2),
            hidden_states.stride(3),
            dt_out.stride(0),
            dt_out.stride(1),
            dt_out.stride(2),
            dt_out.stride(3),
            CB.stride(0),
            CB.stride(1),
            CB.stride(2),
            dout.stride(0),
            dout.stride(1),
            dout.stride(2),
            dout.stride(3),
            seq_idx.stride(0) if has_seq else 0,
            seq_idx.stride(1) if has_seq else 0,
            dCB.stride(0),
            dCB.stride(1),
            dCB.stride(2),
            has_seq,
            is_fp32,
            block_m,
            block_s,
            block_p_full,
            num_warps=4,
            num_stages=3,
        )
        del CB

        dC_diag = torch.bmm(dCB, B_g)
        dB_diag = torch.bmm(dCB.transpose(1, 2), C_g)
        del dCB, B_g, C_g

        dC = torch.empty((batch, seqlen, G, N), device=device, dtype=ctx.C_dtype)
        dB = torch.empty((batch, seqlen, G, N), device=device, dtype=ctx.B_dtype)
        grid_bc_g = (batch * nchunks, G, triton.cdiv(Q, block_m_state) * triton.cdiv(N, block_n))
        _bwd_dC_state_add_kernel[grid_bc_g](
            dA_cs_state,
            prev_states,
            dout,
            seq_dummy,
            dC_diag,
            dC,
            batch,
            seqlen,
            nchunks,
            H,
            G,
            P,
            N,
            Q,
            dt_out.stride(0),
            dt_out.stride(1),
            dt_out.stride(2),
            dt_out.stride(3),
            prev_states.stride(0),
            prev_states.stride(1),
            prev_states.stride(2),
            prev_states.stride(3),
            prev_states.stride(4),
            dout.stride(0),
            dout.stride(1),
            dout.stride(2),
            dout.stride(3),
            seq_idx.stride(0) if has_seq else 0,
            seq_idx.stride(1) if has_seq else 0,
            dC_diag.stride(0),
            dC_diag.stride(1),
            dC_diag.stride(2),
            dC.stride(0),
            dC.stride(1),
            dC.stride(2),
            dC.stride(3),
            has_seq,
            is_fp32,
            block_m_state,
            block_n,
            block_p_full,
            num_warps=8 if block_m_state >= 128 else 4,
            num_stages=3,
        )
        _bwd_dB_state_add_kernel[grid_bc_g](
            hidden_states,
            dt_out,
            dA_cs_state,
            dstates_local,
            seq_dummy,
            dB_diag,
            dB,
            batch,
            seqlen,
            nchunks,
            H,
            G,
            P,
            N,
            Q,
            hidden_states.stride(0),
            hidden_states.stride(1),
            hidden_states.stride(2),
            hidden_states.stride(3),
            dt_out.stride(0),
            dt_out.stride(1),
            dt_out.stride(2),
            dt_out.stride(3),
            dstates_local.stride(0),
            dstates_local.stride(1),
            dstates_local.stride(2),
            dstates_local.stride(3),
            dstates_local.stride(4),
            seq_idx.stride(0) if has_seq else 0,
            seq_idx.stride(1) if has_seq else 0,
            dB_diag.stride(0),
            dB_diag.stride(1),
            dB_diag.stride(2),
            dB.stride(0),
            dB.stride(1),
            dB.stride(2),
            dB.stride(3),
            has_seq,
            is_fp32,
            block_m_state,
            block_n,
            block_p_full,
            num_warps=8 if block_m_state >= 128 else 4,
            num_stages=3,
        )

        # 5. Reverse cumsum for d_dA, ddt_raw, dA, ddt_bias
        ddt_raw = torch.empty((batch, seqlen, H), device=device, dtype=ctx.dt_dtype)
        dA_partial = torch.empty((batch * nchunks, H), device=device, dtype=torch.float32)
        ddt_bias_partial = torch.empty((batch * nchunks, H), device=device, dtype=torch.float32)
        block_q = triton.next_power_of_2(Q)
        _chunk_cumsum_bwd_kernel[(batch * nchunks, H)](
            ddA_cs,
            ddt,
            dt_out,
            dt_pre,
            A,
            ddt_raw,
            dA_partial,
            ddt_bias_partial,
            batch,
            seqlen,
            nchunks,
            H,
            Q,
            block_q,
            ddA_cs.stride(0),
            ddA_cs.stride(1),
            ddA_cs.stride(2),
            ddA_cs.stride(3),
            ddt_raw.stride(0),
            ddt_raw.stride(1),
            ddt_raw.stride(2),
            dA_partial.stride(0),
            dA_partial.stride(1),
            ctx.dt_min,
            ctx.dt_max,
            ctx.dt_softplus,
        )

        dA = dA_partial.sum(dim=0).to(ctx.A_dtype) if ctx.needs_input_grad[2] else None
        dD = dD_partial.sum(dim=0).to(ctx.D_dtype) if (has_D and ctx.needs_input_grad[5]) else None
        ddt_bias = ddt_bias_partial.sum(dim=0).to(ctx.dt_bias_dtype) if (ctx.has_dt_bias and ctx.needs_input_grad[6]) else None
        dinit = dinit_states.to(ctx.init_dtype) if has_init else None
        return dx, ddt_raw, dA, dB, dC, dD, ddt_bias, dinit, None, None, None, None, None


def supports_mamba2_ssd(hidden_states: torch.Tensor, B: torch.Tensor, chunk_size: int) -> bool:
    """Whether the fused Triton SSD scan supports this call's device, dtype and head shapes."""
    if not hidden_states.is_cuda or hidden_states.dtype not in (torch.bfloat16, torch.float32):
        return False
    _, _, H, P = hidden_states.shape
    G, N = B.shape[2], B.shape[3]
    return not (H % G != 0 or P > 128 or N > 256 or chunk_size > 256 or (chunk_size & (chunk_size - 1)) != 0)


def mamba2_ssd_chunk_scan(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    D: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    initial_states: torch.Tensor | None = None,
    dt_softplus: bool = True,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    seq_idx: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the fused Triton Mamba-2 SSD chunk scan and return ``(output, final_states)``."""
    return _Mamba2SSDChunkScan.apply(
        hidden_states,
        dt,
        A,
        B,
        C,
        D,
        dt_bias,
        initial_states,
        seq_idx,
        chunk_size,
        dt_softplus,
        float(dt_limit[0]),
        float(dt_limit[1]),
    )


def warm_mamba2_ssd_kernels(
    device: torch.device,
    dtype: torch.dtype,
    num_heads: int,
    n_groups: int,
    head_dim: int,
    state_size: int,
    chunk_size: int,
) -> None:
    """Compile the forward and backward Mamba-2 SSD kernels for both packed and unpacked rows."""
    if device.type != "cuda" or dtype not in (torch.bfloat16, torch.float32):
        return
    seqlen = chunk_size
    x = torch.zeros((1, seqlen, num_heads, head_dim), device=device, dtype=dtype, requires_grad=True)
    dt = torch.zeros((1, seqlen, num_heads), device=device, dtype=dtype, requires_grad=True)
    A = -torch.ones((num_heads,), device=device, dtype=torch.float32, requires_grad=True)
    B = torch.zeros((1, seqlen, n_groups, state_size), device=device, dtype=dtype, requires_grad=True)
    C = torch.zeros((1, seqlen, n_groups, state_size), device=device, dtype=dtype, requires_grad=True)
    D = torch.ones((num_heads,), device=device, dtype=dtype, requires_grad=True)
    dt_bias = torch.zeros((num_heads,), device=device, dtype=dtype, requires_grad=True)
    for seq_idx in (None, torch.zeros((1, seqlen), device=device, dtype=torch.int32)):
        out, _ = mamba2_ssd_chunk_scan(
            x, dt, A, B, C, chunk_size=chunk_size, D=D, dt_bias=dt_bias, seq_idx=seq_idx
        )
        torch.autograd.grad(out.sum(), (x, dt, A, B, C, D, dt_bias))
