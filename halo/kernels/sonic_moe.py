"""Hopper SM90 Hybrid SonicMoE & QuACK ReLU2-MLP kernels built on ``quack`` CuTeDSL WGMMA epilogues.

Fuses grouped-expert Full SFT, frozen-base LoRA with zero-byte Philox dropout, and dense shared-expert ReLU2 MLPs
with zero saved ``sorted_tokens``/``postact``/``expert_out`` buffers, exact router-weight grads, and recompute elision."""

from __future__ import annotations

import functools
import logging

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import env_flag
from halo.kernels.fused_lora import _can_grouped_lora_addmm_fwd, _grouped_lora_addmm_
from halo.kernels.moe_permute import _BLOCK_H, _gather_permute_kernel, gather_reduce_rows

logger = logging.getLogger(__name__)
_WARMED_SHAPES: set[tuple] = set()
_MIN_SONIC_MOE_TOKENS = 16384
_LARGE_SONIC_MOE_TOKENS = 65536


def sonic_moe_enabled() -> bool:
    """Whether the Hopper SM90 QuACK SonicMoE & shared-expert fast paths are enabled."""
    return env_flag("HALO_SONIC_MOE", True)


@functools.lru_cache(maxsize=1)
def _quack_ops():
    """Lazily import QuACK SM90 GEMM epilogue entrypoints; returns ``None`` if unavailable."""
    try:
        from quack.gemm_interface import gemm, gemm_act, gemm_dact  # noqa: PLC0415 — optional Hopper kernel dep
    except Exception:
        return None
    return gemm, gemm_act, gemm_dact


@functools.lru_cache(maxsize=16)
def _sm90_gemm_cfg(kind: str):
    """Static Hopper SM90 ``GemmConfig`` entries winning on Nemotron-3.5-Lightning H=2688/I=1856/3712 shapes."""
    from quack.gemm_config import GemmConfig  # noqa: PLC0415 — optional Hopper kernel dep

    if kind == "gemm_dact_lg":
        return GemmConfig(
            tile_m=128,
            tile_n=160,
            pingpong=True,
            is_dynamic_persistent=False,
            cluster_m=2,
            cluster_n=1,
            cluster_k=1,
            split_k=1,
            swap_ab=False,
            max_swizzle_size=8,
            device_capacity=9,
            use_tma_gather=False,
        )
    if kind in ("gemm_dn_lg", "gemm_dx_lg"):
        return GemmConfig(
            tile_m=256,
            tile_n=192,
            pingpong=False,
            is_dynamic_persistent=False,
            cluster_m=1,
            cluster_n=2,
            cluster_k=1,
            split_k=1,
            swap_ab=False,
            max_swizzle_size=8,
            device_capacity=9,
            use_tma_gather=False,
        )
    if kind == "gemm_dw_lg":
        return GemmConfig(
            tile_m=256,
            tile_n=192,
            pingpong=False,
            is_dynamic_persistent=False,
            cluster_m=2,
            cluster_n=1,
            cluster_k=1,
            split_k=1,
            swap_ab=False,
            max_swizzle_size=8,
            device_capacity=9,
            use_tma_gather=False,
        )
    if kind == "dense_act":
        return GemmConfig(
            tile_m=128,
            tile_n=208,
            pingpong=True,
            is_dynamic_persistent=False,
            cluster_m=2,
            cluster_n=1,
            cluster_k=1,
            split_k=1,
            swap_ab=False,
            max_swizzle_size=8,
            device_capacity=9,
            use_tma_gather=False,
        )
    if kind == "gemm_up_lg_1024":
        return GemmConfig(
            tile_m=128,
            tile_n=192,
            pingpong=True,
            is_dynamic_persistent=False,
            cluster_m=2,
            cluster_n=1,
            cluster_k=1,
            split_k=1,
            swap_ab=False,
            max_swizzle_size=8,
            device_capacity=9,
            use_tma_gather=False,
        )
    if kind == "gemm_dn_lg_1024":
        return GemmConfig(
            tile_m=192,
            tile_n=128,
            pingpong=True,
            is_dynamic_persistent=False,
            cluster_m=1,
            cluster_n=2,
            cluster_k=1,
            split_k=1,
            swap_ab=False,
            max_swizzle_size=8,
            device_capacity=9,
            use_tma_gather=False,
        )
    if kind == "gemm_dx_lg_1024":
        return GemmConfig(
            tile_m=128,
            tile_n=256,
            pingpong=False,
            is_dynamic_persistent=False,
            cluster_m=1,
            cluster_n=2,
            cluster_k=1,
            split_k=1,
            swap_ab=False,
            max_swizzle_size=8,
            device_capacity=9,
            use_tma_gather=False,
        )
    if kind == "gemm_dw_lg_1024":
        return GemmConfig(
            tile_m=256,
            tile_n=160,
            pingpong=False,
            is_dynamic_persistent=False,
            cluster_m=2,
            cluster_n=1,
            cluster_k=1,
            split_k=1,
            swap_ab=False,
            max_swizzle_size=8,
            device_capacity=9,
            use_tma_gather=False,
        )
    if kind == "dense_dact":
        return GemmConfig(
            tile_m=128,
            tile_n=160,
            pingpong=True,
            is_dynamic_persistent=False,
            cluster_m=1,
            cluster_n=2,
            cluster_k=1,
            split_k=1,
            swap_ab=True,
            max_swizzle_size=8,
            device_capacity=9,
            use_tma_gather=False,
        )
    return None


def _hopper_cfg(device: torch.device, kind: str):
    return _sm90_gemm_cfg(kind) if torch.cuda.get_device_capability(device)[0] == 9 else None


def _quack_gemm_cfg(
    A: torch.Tensor,
    B: torch.Tensor,
    *,
    cu_seqlens_m: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    A_idx: torch.Tensor | None = None,
    cfg=None,
) -> torch.Tensor:
    quack_gemm, _, _ = _quack_ops()
    if cfg is not None:
        from quack.gemm_interface import gemm_tuned  # noqa: PLC0415 — optional Hopper kernel dep

        if cu_seqlens_m is not None:
            out_shape = (A_idx.shape[0] if A_idx is not None else A.shape[0], B.shape[2])
        elif cu_seqlens_k is not None:
            out_shape = (cu_seqlens_k.shape[0] - 1, A.shape[0], B.shape[1])
        else:
            out_shape = (A.shape[0], B.shape[1])
        out = torch.empty(out_shape, device=A.device, dtype=A.dtype)
        gemm_tuned.fn(
            A,
            B,
            out,
            C=None,
            cu_seqlens_m=cu_seqlens_m,
            cu_seqlens_k=cu_seqlens_k,
            A_idx=A_idx,
            config=cfg,
        )
        return out
    return quack_gemm(A, B, cu_seqlens_m=cu_seqlens_m, cu_seqlens_k=cu_seqlens_k, A_idx=A_idx, tuned=False)


def supports_sonic_moe_relu2(
    recv_x: torch.Tensor,
    up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    *,
    total_m: int | None = None,
    min_tokens: int = _MIN_SONIC_MOE_TOKENS,
) -> bool:
    """Whether this device, dtype, shape, and layout support the QuACK SM90 SonicMoE ReLU2 fast path."""
    if not (sonic_moe_enabled() and recv_x.is_cuda and up_proj.is_cuda and down_proj.is_cuda):
        return False
    if total_m is not None and total_m < min_tokens:
        return False
    if recv_x.dtype not in (torch.bfloat16, torch.float16):
        return False
    if up_proj.dtype != recv_x.dtype or down_proj.dtype != recv_x.dtype:
        return False
    if torch.cuda.get_device_capability(recv_x.device)[0] < 9:
        return False
    return _quack_ops() is not None


def supports_quack_relu2_mlp(x: torch.Tensor, up_w: torch.Tensor, down_w: torch.Tensor) -> bool:
    """Whether a dense ``down_proj(relu2(up_proj(x)))`` MLP supports the QuACK SM90 fused fast path."""
    if not (sonic_moe_enabled() and x.is_cuda and up_w.is_cuda and down_w.is_cuda):
        return False
    if x.dtype not in (torch.bfloat16, torch.float16) or up_w.dtype != x.dtype or down_w.dtype != x.dtype:
        return False
    if x.numel() // max(1, x.shape[-1]) < 4096:
        return False
    if torch.cuda.get_device_capability(x.device)[0] < 9:
        return False
    return _quack_ops() is not None


def _draw_philox_seed() -> int:
    """Sync-free deterministic CPU seed (preserved across checkpoint recompute by ``preserve_rng_state``)."""
    return int(torch.randint(0, (1 << 62) - 1, (1,), dtype=torch.int64).item())


@triton.jit
def _philox_keep_mask_4x(seed, base_offset, thresh_u32, BLOCK: tl.constexpr):
    """Generate ``BLOCK`` uniform keep-mask booleans using 1x 7-round ``tl.randint4x`` per 4 contiguous elements."""
    g = (base_offset // 4) + tl.arange(0, BLOCK // 4)
    r0, r1, r2, r3 = tl.randint4x(seed, g, n_rounds=7)
    # Interleave (r0, r1, r2, r3) into [BLOCK] so flat index (4*g + k) always gets r_k[g].
    packed = tl.reshape(tl.join(tl.join(r0, r2), tl.join(r1, r3)), (BLOCK,))
    return packed.to(tl.uint32, bitcast=True) >= thresh_u32.to(tl.uint32)


# Keep ``hidden`` and ``src_stride`` specialized (divisible by 16) for 128-bit coalesced vector loads!
@triton.jit(do_not_specialize=["n_sorted", "seed", "thresh_u32", "inv_keep"])
def _gather_permute_dropout_kernel(
    src_ptr,
    idx_ptr,
    out_ptr,
    n_sorted,
    hidden,
    src_stride,
    seed,
    thresh_u32,
    inv_keep,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_base = tl.program_id(1).to(tl.int64) * BLOCK_H
    cols = col_base + tl.arange(0, BLOCK_H)
    col_mask = cols < hidden
    src_row = tl.load(idx_ptr + row).to(tl.int64)
    vals = tl.load(src_ptr + src_row * src_stride + cols, mask=col_mask, other=0.0).to(tl.float32)
    keep = _philox_keep_mask_4x(seed, row * hidden + col_base, thresh_u32, BLOCK_H)
    out = tl.where(keep, vals * inv_keep, 0.0)
    tl.store(out_ptr + row * hidden + cols, out.to(out_ptr.dtype.element_ty), mask=col_mask)


@triton.jit(do_not_specialize=["n_elements", "seed", "thresh_u32", "inv_keep"])
def _philox_dropout_inplace_kernel(x_ptr, n_elements, seed, thresh_u32, inv_keep, BLOCK: tl.constexpr):
    base = tl.program_id(0).to(tl.int64) * BLOCK
    offs = base + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    keep = _philox_keep_mask_4x(seed, base, thresh_u32, BLOCK)
    out = tl.where(keep, x * inv_keep, 0.0)
    tl.store(x_ptr + offs, out.to(x_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_elements", "seed", "thresh_u32", "inv_keep"])
def _add_philox_dropout_kernel(dst_ptr, src_ptr, n_elements, seed, thresh_u32, inv_keep, BLOCK: tl.constexpr):
    base = tl.program_id(0).to(tl.int64) * BLOCK
    offs = base + tl.arange(0, BLOCK)
    mask = offs < n_elements
    dst = tl.load(dst_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    src = tl.load(src_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    keep = _philox_keep_mask_4x(seed, base, thresh_u32, BLOCK)
    out = dst + tl.where(keep, src * inv_keep, 0.0)
    tl.store(dst_ptr + offs, out.to(dst_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _relu2_fwd_only_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    r = tl.maximum(x, 0.0)
    tl.store(out_ptr + offs, (r * r).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_elements", "seed", "thresh_u32", "inv_keep"])
def _relu2_fwd_dropout_kernel(x_ptr, out_ptr, n_elements, seed, thresh_u32, inv_keep, BLOCK: tl.constexpr):
    base = tl.program_id(0).to(tl.int64) * BLOCK
    offs = base + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    r = tl.maximum(x, 0.0)
    keep = _philox_keep_mask_4x(seed, base, thresh_u32, BLOCK)
    out = tl.where(keep, (r * r) * inv_keep, 0.0)
    tl.store(out_ptr + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _add_drelu2_lora_kernel(dpre_ptr, pre_ptr, dpost_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    pre = tl.load(pre_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dp = tl.load(dpost_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    cur = tl.load(dpre_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    out = cur + dp * (2.0 * tl.maximum(pre, 0.0))
    tl.store(dpre_ptr + offs, out.to(dpre_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_elements", "seed", "thresh_u32", "inv_keep"])
def _add_drelu2_lora_dropout_kernel(
    dpre_ptr, pre_ptr, dpost_ptr, n_elements, seed, thresh_u32, inv_keep, BLOCK: tl.constexpr
):
    base = tl.program_id(0).to(tl.int64) * BLOCK
    offs = base + tl.arange(0, BLOCK)
    mask = offs < n_elements
    pre = tl.load(pre_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dp = tl.load(dpost_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    cur = tl.load(dpre_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    keep = _philox_keep_mask_4x(seed, base, thresh_u32, BLOCK)
    dp_masked = tl.where(keep, dp * inv_keep, 0.0)
    out = cur + dp_masked * (2.0 * tl.maximum(pre, 0.0))
    tl.store(dpre_ptr + offs, out.to(dpre_ptr.dtype.element_ty), mask=mask)


def _dropout_thresh_u32(p: float) -> int:
    return int(round(p * 4294967296.0))


def _fast_gather_rows(src: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    n_sorted = idx.shape[0]
    hidden = src.shape[-1]
    out = torch.empty((n_sorted, hidden), device=src.device, dtype=src.dtype)
    if n_sorted == 0:
        return out
    _gather_permute_kernel[(n_sorted, triton.cdiv(hidden, _BLOCK_H))](
        src,
        idx,
        out,
        n_sorted,
        hidden,
        src.stride(0),
        _BLOCK_H,
        num_warps=4,
    )
    return out


def _fast_gather_rows_dropout(src: torch.Tensor, idx: torch.Tensor, p: float, seed: int) -> torch.Tensor:
    if p <= 0.0:
        return _fast_gather_rows(src, idx)
    n_sorted = idx.shape[0]
    hidden = src.shape[-1]
    out = torch.empty((n_sorted, hidden), device=src.device, dtype=src.dtype)
    if n_sorted == 0:
        return out
    inv_keep = 1.0 / (1.0 - p)
    _gather_permute_dropout_kernel[(n_sorted, triton.cdiv(hidden, _BLOCK_H))](
        src,
        idx,
        out,
        n_sorted,
        hidden,
        src.stride(0),
        seed,
        _dropout_thresh_u32(p),
        float(inv_keep),
        _BLOCK_H,
        num_warps=4,
    )
    return out


def apply_philox_dropout_inplace_(x: torch.Tensor, p: float, seed: int) -> torch.Tensor:
    """Apply zero-byte Philox dropout in-place to a contiguous CUDA tensor."""
    n = x.numel()
    if p > 0.0 and n > 0:
        _philox_dropout_inplace_kernel[(triton.cdiv(n, 1024),)](
            x, n, seed, _dropout_thresh_u32(p), float(1.0 / (1.0 - p)), BLOCK=1024, num_warps=8
        )
    return x


def add_philox_dropout_inplace_(dst: torch.Tensor, src: torch.Tensor, p: float, seed: int) -> torch.Tensor:
    """In-place ``dst += philox_dropout(src, p, seed)`` for exact backward LoRA input gradient accumulation."""
    n = dst.numel()
    if n == 0:
        return dst
    if p <= 0.0:
        return dst.add_(src)
    _add_philox_dropout_kernel[(triton.cdiv(n, 1024),)](
        dst, src, n, seed, _dropout_thresh_u32(p), float(1.0 / (1.0 - p)), BLOCK=1024, num_warps=8
    )
    return dst


def _relu2_fwd_only(preact: torch.Tensor, *, p: float = 0.0, seed: int = 0) -> torch.Tensor:
    out = torch.empty_like(preact)
    n = preact.numel()
    if n > 0:
        if p > 0.0:
            _relu2_fwd_dropout_kernel[(triton.cdiv(n, 1024),)](
                preact, out, n, seed, _dropout_thresh_u32(p), float(1.0 / (1.0 - p)), BLOCK=1024, num_warps=8
            )
        else:
            _relu2_fwd_only_kernel[(triton.cdiv(n, 1024),)](preact, out, n, BLOCK=1024, num_warps=8)
    return out


def _add_drelu2_lora_(
    dpre: torch.Tensor, preact: torch.Tensor, d_post_lora: torch.Tensor, *, p: float = 0.0, seed: int = 0
) -> None:
    n = dpre.numel()
    if n > 0:
        if p > 0.0:
            _add_drelu2_lora_dropout_kernel[(triton.cdiv(n, 1024),)](
                dpre, preact, d_post_lora, n, seed, _dropout_thresh_u32(p), float(1.0 / (1.0 - p)), BLOCK=1024, num_warps=8
            )
        else:
            _add_drelu2_lora_kernel[(triton.cdiv(n, 1024),)](dpre, preact, d_post_lora, n, BLOCK=1024, num_warps=8)


class _QuackSonicRelu2MoE(torch.autograd.Function):
    """Fused Full-SFT ``gather -> up_proj -> relu2 -> down_proj -> weighted_unpermute`` with zero saved
    ``sorted_tokens``/``postact``/``expert_out`` and exact ``colvec_reduce`` router-weight gradients."""

    @staticmethod
    def forward(
        ctx,
        recv_x: torch.Tensor,
        sorted_weights: torch.Tensor,
        up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        offs: torch.Tensor,
        sorted_token_idx: torch.Tensor,
        inv_map: torch.Tensor,
        elide_output: bool,
    ) -> torch.Tensor:
        _, quack_gemm_act, _ = _quack_ops()
        recv_x_c = recv_x if recv_x.is_contiguous() else recv_x.contiguous()
        offs_i32 = offs.to(torch.int32).contiguous()
        idx_i32 = sorted_token_idx.to(torch.int32).contiguous()
        cu_seqlens_m = F.pad(offs_i32, (1, 0))
        weights_f32 = sorted_weights.to(torch.float32).contiguous()
        total_m = idx_i32.shape[0]
        n_out = inv_map.shape[0]
        hidden = down_proj.shape[2]

        ctx.elide_output = elide_output
        ctx.weights_dtype = sorted_weights.dtype
        ctx.total_m = total_m

        if total_m == 0:
            ctx.save_for_backward(recv_x_c, weights_f32, up_proj, down_proj, offs_i32, cu_seqlens_m, idx_i32, inv_map)
            return torch.zeros((n_out, hidden), device=recv_x.device, dtype=recv_x.dtype)

        if elide_output:
            cfg = (
                _hopper_cfg(recv_x_c.device, "gemm_up_lg_1024")
                if hidden == 1024 and total_m >= _LARGE_SONIC_MOE_TOKENS
                else None
            )
            preact = _quack_gemm_cfg(
                recv_x_c,
                up_proj,
                cu_seqlens_m=cu_seqlens_m,
                A_idx=idx_i32,
                cfg=cfg,
            )
            ctx.save_for_backward(
                recv_x_c, preact, weights_f32, up_proj, down_proj, offs_i32, cu_seqlens_m, idx_i32, inv_map
            )
            return torch.zeros((1,), device=recv_x.device, dtype=recv_x.dtype).expand(n_out, hidden)

        preact, postact = quack_gemm_act(
            recv_x_c,
            up_proj,
            activation="relu_sq",
            cu_seqlens_m=cu_seqlens_m,
            A_idx=idx_i32,
            store_preact=True,
            tuned=False,
        )
        if total_m >= _LARGE_SONIC_MOE_TOKENS:
            dn_kind = "gemm_dn_lg_1024" if down_proj.shape[2] <= 1024 else "gemm_dn_lg"
            dn_cfg = _hopper_cfg(postact.device, dn_kind)
            expert_out = _quack_gemm_cfg(postact, down_proj, cu_seqlens_m=cu_seqlens_m, cfg=dn_cfg)
        else:
            expert_out = F.grouped_mm(postact, down_proj, offs=offs_i32)
        del postact
        out = gather_reduce_rows(expert_out, inv_map, weights_f32)
        del expert_out

        ctx.save_for_backward(
            recv_x_c, preact, weights_f32, up_proj, down_proj, offs_i32, cu_seqlens_m, idx_i32, inv_map
        )
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.total_m == 0:
            recv_x_c, weights_f32, up_proj, down_proj, _offs, _cu, _idx, _inv = ctx.saved_tensors
            dx = torch.zeros_like(recv_x_c) if ctx.needs_input_grad[0] else None
            dw = torch.zeros((0,), device=recv_x_c.device, dtype=ctx.weights_dtype) if ctx.needs_input_grad[1] else None
            dup = torch.zeros_like(up_proj) if ctx.needs_input_grad[2] else None
            ddn = torch.zeros_like(down_proj) if ctx.needs_input_grad[3] else None
            return dx, dw, dup, ddn, None, None, None, None

        recv_x_c, preact, weights_f32, up_proj, down_proj, offs_i32, cu_seqlens_m, idx_i32, inv_map = ctx.saved_tensors
        _, _, quack_gemm_dact = _quack_ops()
        grad_c = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        need_dx, need_dw, need_dup, need_ddn = ctx.needs_input_grad[:4]

        is_lg = ctx.total_m >= _LARGE_SONIC_MOE_TOKENS
        dact_res = quack_gemm_dact(
            grad_c,
            down_proj.transpose(-2, -1),
            preact,
            colvec_scale=weights_f32,
            activation="relu_sq",
            colvec_reduce=bool(need_dw),
            cu_seqlens_m=cu_seqlens_m,
            A_idx=idx_i32,
            config=_hopper_cfg(grad_c.device, "gemm_dact_lg") if is_lg else None,
            tuned=False,
        )
        if need_dw:
            dpre, postact_scaled, d_weights_f32 = dact_res
            d_weights = d_weights_f32.to(ctx.weights_dtype)
        else:
            dpre, postact_scaled = dact_res
            d_weights = None

        dw_kind = "gemm_dw_lg_1024" if min(up_proj.shape[1], up_proj.shape[2]) <= 1024 else "gemm_dw_lg"
        dw_cfg = _hopper_cfg(grad_c.device, dw_kind) if is_lg else None
        d_down = None
        if need_ddn:
            if is_lg:
                d_down = (
                    _quack_gemm_cfg(grad_c.t(), postact_scaled, cu_seqlens_k=cu_seqlens_m, A_idx=idx_i32, cfg=dw_cfg)
                    .transpose(-2, -1)
                    .contiguous()
                )
            else:
                grad_sorted = _fast_gather_rows(grad_c, idx_i32)
                d_down = F.grouped_mm(postact_scaled.t(), grad_sorted, offs=offs_i32)
                del grad_sorted
        del postact_scaled

        d_up = None
        if need_dup:
            if is_lg:
                d_up = _quack_gemm_cfg(recv_x_c.t(), dpre, cu_seqlens_k=cu_seqlens_m, A_idx=idx_i32, cfg=dw_cfg)
            else:
                recv_sorted = _fast_gather_rows(recv_x_c, idx_i32)
                d_up = F.grouped_mm(recv_sorted.t(), dpre, offs=offs_i32)
                del recv_sorted

        d_recv_x = None
        if need_dx:
            if is_lg:
                dx_kind = "gemm_dx_lg_1024" if up_proj.shape[1] <= 1024 else "gemm_dx_lg"
                dx_cfg = _hopper_cfg(dpre.device, dx_kind)
                d_sorted_x = _quack_gemm_cfg(dpre, up_proj.transpose(-2, -1), cu_seqlens_m=cu_seqlens_m, cfg=dx_cfg)
            else:
                d_sorted_x = F.grouped_mm(dpre, up_proj.transpose(-2, -1), offs=offs_i32)
            d_recv_x = gather_reduce_rows(d_sorted_x, inv_map)
        del dpre

        return d_recv_x, d_weights, d_up, d_down, None, None, None, None


@triton.jit(do_not_specialize=["total_m", "seed", "thresh_u32", "inv_keep"])
def _gather_philox_lora_up_fwd_kernel(
    src_ptr,
    idx_ptr,
    wa_ptr,
    offs_ptr,
    out_ptr,
    total_m,
    H: tl.constexpr,
    R: tl.constexpr,
    E: tl.constexpr,
    src_stride,
    wa_stride_e,
    wa_stride_h,
    out_stride_m,
    seed,
    thresh_u32,
    inv_keep,
    HAS_DROP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Fused ``out[m, r] = sum_h drop(src[idx[m], h]) * wa[e(m), h, r]`` eliminating the ``recv_sorted`` HBM temp."""
    pid_e = tl.program_id(0)
    pid_m = tl.program_id(1)
    num_m = tl.num_programs(1)
    start_m = tl.load(offs_ptr + pid_e - 1) if pid_e > 0 else 0
    end_m = tl.load(offs_ptr + pid_e)
    rr = tl.arange(0, BLOCK_R)
    mr = rr < R
    wa_e_ptr = wa_ptr + pid_e.to(tl.int64) * wa_stride_e
    m_base = start_m + pid_m * BLOCK_M
    while m_base < end_m:
        rm = m_base + tl.arange(0, BLOCK_M)
        mm = rm < end_m
        src_rows = tl.load(idx_ptr + rm, mask=mm, other=0).to(tl.int64)
        acc = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
        for k0 in range(0, H, BLOCK_K):
            rk = k0 + tl.arange(0, BLOCK_K)
            x = tl.load(src_ptr + src_rows[:, None] * src_stride + rk[None, :], mask=mm[:, None], other=0.0)
            if HAS_DROP:
                g = (rm[:, None].to(tl.int64) * (H // 4)) + (k0 // 4) + tl.arange(0, BLOCK_K // 4)[None, :]
                r0, r1, r2, r3 = tl.randint4x(seed, g, n_rounds=7)
                packed = tl.reshape(tl.join(tl.join(r0, r2), tl.join(r1, r3)), (BLOCK_M, BLOCK_K))
                keep = packed.to(tl.uint32, bitcast=True) >= thresh_u32.to(tl.uint32)
                x = tl.where(keep, x.to(tl.float32) * inv_keep, 0.0).to(x.dtype)
            w = tl.load(wa_e_ptr + rk[:, None].to(tl.int64) * wa_stride_h + rr[None, :], mask=mr[None, :], other=0.0)
            acc = tl.dot(x, w, acc, out_dtype=tl.float32)
        tl.store(
            out_ptr + rm[:, None].to(tl.int64) * out_stride_m + rr[None, :],
            acc.to(out_ptr.dtype.element_ty),
            mask=mm[:, None] & mr[None, :],
        )
        m_base += num_m * BLOCK_M


@triton.jit(do_not_specialize=["total_m", "seed", "thresh_u32", "inv_keep"])
def _gather_philox_lora_up_bwd_kernel(
    src_ptr,
    idx_ptr,
    dh_ptr,
    offs_ptr,
    dwa_ptr,
    total_m,
    H: tl.constexpr,
    R: tl.constexpr,
    E: tl.constexpr,
    src_stride,
    dh_stride_m,
    dwa_stride_e,
    dwa_stride_h,
    seed,
    thresh_u32,
    inv_keep,
    HAS_DROP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_R: tl.constexpr,
    SPLIT_M: tl.constexpr,
):
    """Fused ``dwa[e, h, r] = sum_{m in e} drop(src[idx[m], h]) * dh[m, r]`` with split-M fp32 atomic reduction."""
    pid_e = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_s = tl.program_id(2)
    start_m = tl.load(offs_ptr + pid_e - 1) if pid_e > 0 else 0
    end_m = tl.load(offs_ptr + pid_e)
    n_e = end_m - start_m
    if n_e <= 0:
        return
    chunk = (n_e + SPLIT_M - 1) // SPLIT_M
    s_start = start_m + pid_s * chunk
    s_end = tl.minimum(end_m, s_start + chunk)
    if s_start >= s_end:
        return
    h0 = pid_h * BLOCK_H
    rh = h0 + tl.arange(0, BLOCK_H)
    rr = tl.arange(0, BLOCK_R)
    mr = rr < R
    acc = tl.zeros((BLOCK_H, BLOCK_R), dtype=tl.float32)
    for m0 in range(s_start, s_end, BLOCK_M):
        rm = m0 + tl.arange(0, BLOCK_M)
        mm = rm < s_end
        src_rows = tl.load(idx_ptr + rm, mask=mm, other=0).to(tl.int64)
        x = tl.load(src_ptr + src_rows[:, None] * src_stride + rh[None, :], mask=mm[:, None], other=0.0)
        if HAS_DROP:
            g = (rm[:, None].to(tl.int64) * (H // 4)) + (h0 // 4) + tl.arange(0, BLOCK_H // 4)[None, :]
            r0, r1, r2, r3 = tl.randint4x(seed, g, n_rounds=7)
            packed = tl.reshape(tl.join(tl.join(r0, r2), tl.join(r1, r3)), (BLOCK_M, BLOCK_H))
            keep = packed.to(tl.uint32, bitcast=True) >= thresh_u32.to(tl.uint32)
            x = tl.where(keep, x.to(tl.float32) * inv_keep, 0.0).to(x.dtype)
        dh = tl.load(
            dh_ptr + rm[:, None].to(tl.int64) * dh_stride_m + rr[None, :],
            mask=mm[:, None] & mr[None, :],
            other=0.0,
        )
        acc = tl.dot(tl.trans(x), dh, acc, out_dtype=tl.float32)
    ptrs = dwa_ptr + pid_e.to(tl.int64) * dwa_stride_e + rh[:, None].to(tl.int64) * dwa_stride_h + rr[None, :]
    tl.atomic_add(ptrs, acc, mask=mr[None, :])


def _fused_gather_philox_lora_up_fwd(
    src: torch.Tensor,
    idx_i32: torch.Tensor,
    wa: torch.Tensor,
    offs_i32: torch.Tensor,
    drop_p: float,
    seed: int,
    max_m_hint: int,
) -> torch.Tensor:
    total_m = idx_i32.shape[0]
    e_cnt, hidden, rank = wa.shape
    out = torch.empty((total_m, rank), device=src.device, dtype=src.dtype)
    if total_m == 0:
        return out
    has_drop = drop_p > 0.0 and seed != 0
    thresh = _dropout_thresh_u32(drop_p) if has_drop else 0
    inv_keep = 1.0 / (1.0 - drop_p) if has_drop else 1.0
    block_r = max(16, triton.next_power_of_2(rank))
    grid = (e_cnt, max(1, triton.cdiv(max_m_hint, 64)))
    _gather_philox_lora_up_fwd_kernel[grid](
        src,
        idx_i32,
        wa,
        offs_i32,
        out,
        total_m,
        hidden,
        rank,
        e_cnt,
        src.stride(0),
        wa.stride(0),
        wa.stride(1),
        out.stride(0),
        seed,
        thresh,
        inv_keep,
        has_drop,
        BLOCK_M=64,
        BLOCK_K=64,
        BLOCK_R=block_r,
        num_warps=4,
        num_stages=3,
    )
    return out


def _fused_gather_philox_lora_up_bwd(
    src: torch.Tensor,
    idx_i32: torch.Tensor,
    dh: torch.Tensor,
    offs_i32: torch.Tensor,
    e_cnt: int,
    drop_p: float,
    seed: int,
    split_m: int = 32,
) -> torch.Tensor:
    total_m = idx_i32.shape[0]
    hidden = src.shape[1]
    rank = dh.shape[1]
    dwa_f32 = torch.zeros((e_cnt, hidden, rank), device=src.device, dtype=torch.float32)
    if total_m == 0:
        return dwa_f32.to(src.dtype)
    has_drop = drop_p > 0.0 and seed != 0
    thresh = _dropout_thresh_u32(drop_p) if has_drop else 0
    inv_keep = 1.0 / (1.0 - drop_p) if has_drop else 1.0
    block_r = max(16, triton.next_power_of_2(rank))
    grid = (e_cnt, triton.cdiv(hidden, 64), split_m)
    _gather_philox_lora_up_bwd_kernel[grid](
        src,
        idx_i32,
        dh,
        offs_i32,
        dwa_f32,
        total_m,
        hidden,
        rank,
        e_cnt,
        src.stride(0),
        dh.stride(0),
        dwa_f32.stride(0),
        dwa_f32.stride(1),
        seed,
        thresh,
        inv_keep,
        has_drop,
        BLOCK_M=64,
        BLOCK_H=64,
        BLOCK_R=block_r,
        SPLIT_M=split_m,
        num_warps=4,
        num_stages=3,
    )
    return dwa_f32.to(src.dtype)


@triton.jit(do_not_specialize=["total_m", "seed", "thresh_u32", "inv_keep"])
def _philox_grouped_lora_a_fwd_kernel(
    x_ptr,
    wa_ptr,
    offs_ptr,
    out_ptr,
    total_m,
    K: tl.constexpr,
    R: tl.constexpr,
    E: tl.constexpr,
    sx_m,
    sw_e,
    sw_k,
    so_m,
    seed,
    thresh_u32,
    inv_keep,
    HAS_DROP: tl.constexpr,
    DO_RELU2: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BR: tl.constexpr,
):
    """Fused ``out[m, r] = sum_k drop(act(x[m, k])) * wa[e(m), k, r]`` eliminating separate dropout/recompute buffers."""
    pid_e = tl.program_id(0)
    pid_m = tl.program_id(1)
    num_m = tl.num_programs(1)
    start_m = tl.load(offs_ptr + pid_e - 1) if pid_e > 0 else 0
    end_m = tl.load(offs_ptr + pid_e)
    rr = tl.arange(0, BR)
    mr = rr < R
    wa_e = wa_ptr + pid_e.to(tl.int64) * sw_e
    m_base = start_m + pid_m * BM
    while m_base < end_m:
        rm = m_base + tl.arange(0, BM)
        mm = rm < end_m
        acc = tl.zeros((BM, BR), dtype=tl.float32)
        for k0 in range(0, K, BK):
            rk = k0 + tl.arange(0, BK)
            x = tl.load(x_ptr + rm[:, None].to(tl.int64) * sx_m + rk[None, :], mask=mm[:, None], other=0.0)
            if DO_RELU2:
                r = tl.maximum(x.to(tl.float32), 0.0)
                x = (r * r).to(x.dtype)
            if HAS_DROP:
                g = (rm[:, None].to(tl.int64) * (K // 4)) + (k0 // 4) + tl.arange(0, BK // 4)[None, :]
                r0, r1, r2, r3 = tl.randint4x(seed, g, n_rounds=7)
                packed = tl.reshape(tl.join(tl.join(r0, r2), tl.join(r1, r3)), (BM, BK))
                keep = packed.to(tl.uint32, bitcast=True) >= thresh_u32.to(tl.uint32)
                x = tl.where(keep, x.to(tl.float32) * inv_keep, 0.0).to(x.dtype)
            w = tl.load(wa_e + rk[:, None].to(tl.int64) * sw_k + rr[None, :], mask=mr[None, :], other=0.0)
            acc = tl.dot(x, w, acc, out_dtype=tl.float32)
        tl.store(
            out_ptr + rm[:, None].to(tl.int64) * so_m + rr[None, :],
            acc.to(out_ptr.dtype.element_ty),
            mask=mm[:, None] & mr[None, :],
        )
        m_base += num_m * BM


@triton.jit(do_not_specialize=["total_m", "seed", "thresh_u32", "inv_keep"])
def _philox_grouped_lora_a_bwd_kernel(
    x_ptr,
    dh_ptr,
    offs_ptr,
    dwa_ptr,
    total_m,
    K: tl.constexpr,
    R: tl.constexpr,
    E: tl.constexpr,
    sx_m,
    sdh_m,
    sw_e,
    sw_k,
    seed,
    thresh_u32,
    inv_keep,
    HAS_DROP: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BR: tl.constexpr,
    SPLIT_M: tl.constexpr,
):
    """Fused ``dwa[e, k, r] = sum_{m in e} drop(x[m, k]) * dh[m, r]`` with split-M fp32 atomic accumulation."""
    pid_e = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_s = tl.program_id(2)
    start_m = tl.load(offs_ptr + pid_e - 1) if pid_e > 0 else 0
    end_m = tl.load(offs_ptr + pid_e)
    n_e = end_m - start_m
    if n_e <= 0:
        return
    chunk = (n_e + SPLIT_M - 1) // SPLIT_M
    s_start = start_m + pid_s * chunk
    s_end = tl.minimum(end_m, s_start + chunk)
    if s_start >= s_end:
        return
    k0 = pid_k * BK
    rk = k0 + tl.arange(0, BK)
    rr = tl.arange(0, BR)
    mr = rr < R
    acc = tl.zeros((BK, BR), dtype=tl.float32)
    for m0 in range(s_start, s_end, BM):
        rm = m0 + tl.arange(0, BM)
        mm = rm < s_end
        x = tl.load(x_ptr + rm[:, None].to(tl.int64) * sx_m + rk[None, :], mask=mm[:, None], other=0.0)
        if HAS_DROP:
            g = (rm[:, None].to(tl.int64) * (K // 4)) + (k0 // 4) + tl.arange(0, BK // 4)[None, :]
            r0, r1, r2, r3 = tl.randint4x(seed, g, n_rounds=7)
            packed = tl.reshape(tl.join(tl.join(r0, r2), tl.join(r1, r3)), (BM, BK))
            keep = packed.to(tl.uint32, bitcast=True) >= thresh_u32.to(tl.uint32)
            x = tl.where(keep, x.to(tl.float32) * inv_keep, 0.0).to(x.dtype)
        dh = tl.load(
            dh_ptr + rm[:, None].to(tl.int64) * sdh_m + rr[None, :],
            mask=mm[:, None] & mr[None, :],
            other=0.0,
        )
        acc = tl.dot(tl.trans(x), dh, acc, out_dtype=tl.float32)
    ptrs = dwa_ptr + pid_e.to(tl.int64) * sw_e + rk[:, None].to(tl.int64) * sw_k + rr[None, :]
    tl.atomic_add(ptrs, acc, mask=mr[None, :])


@triton.jit(do_not_specialize=["total_m", "seed", "thresh_u32", "inv_keep"])
def _fused_dx_lora_philox_bwd_kernel(
    dx_ptr,
    dh_ptr,
    upa_ptr,
    offs_ptr,
    total_m,
    N: tl.constexpr,
    R: tl.constexpr,
    E: tl.constexpr,
    sdx_m,
    sdh_m,
    sw_e,
    sw_n,
    seed,
    thresh_u32,
    inv_keep,
    HAS_DROP: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BR: tl.constexpr,
):
    """In-place ``dx[m, n] += drop(dh[m, :] @ upa[e(m), n, :])`` eliminating the ``[M, H]`` ``d_sorted_lora`` temp."""
    pid_e = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)
    num_m = tl.num_programs(1)
    start_m = tl.load(offs_ptr + pid_e - 1) if pid_e > 0 else 0
    end_m = tl.load(offs_ptr + pid_e)
    n0 = pid_n * BN
    rn = n0 + tl.arange(0, BN)
    mn = rn < N
    rr = tl.arange(0, BR)
    mr = rr < R
    w_t = tl.load(
        upa_ptr + pid_e.to(tl.int64) * sw_e + rn[None, :].to(tl.int64) * sw_n + rr[:, None],
        mask=mr[:, None] & mn[None, :],
        other=0.0,
    )
    m_base = start_m + pid_m * BM
    while m_base < end_m:
        rm = m_base + tl.arange(0, BM)
        mm = rm < end_m
        mask2 = mm[:, None] & mn[None, :]
        dh = tl.load(
            dh_ptr + rm[:, None].to(tl.int64) * sdh_m + rr[None, :],
            mask=mm[:, None] & mr[None, :],
            other=0.0,
        )
        dp = tl.dot(dh, w_t, out_dtype=tl.float32)
        if HAS_DROP:
            g = (rm[:, None].to(tl.int64) * (N // 4)) + (n0 // 4) + tl.arange(0, BN // 4)[None, :]
            r0, r1, r2, r3 = tl.randint4x(seed, g, n_rounds=7)
            packed = tl.reshape(tl.join(tl.join(r0, r2), tl.join(r1, r3)), (BM, BN))
            keep = packed.to(tl.uint32, bitcast=True) >= thresh_u32.to(tl.uint32)
            dp = tl.where(keep, dp * inv_keep, 0.0)
        dx_ptrs = dx_ptr + rm[:, None].to(tl.int64) * sdx_m + rn[None, :]
        cur = tl.load(dx_ptrs, mask=mask2, other=0.0).to(tl.float32)
        tl.store(dx_ptrs, (cur + dp).to(dx_ptr.dtype.element_ty), mask=mask2)
        m_base += num_m * BM


def _fused_philox_grouped_lora_a_fwd(
    x: torch.Tensor,
    wa: torch.Tensor,
    offs_i32: torch.Tensor,
    drop_p: float,
    seed: int,
    max_m_hint: int,
    *,
    do_relu2: bool = False,
) -> torch.Tensor:
    total_m, k_dim = x.shape
    e_cnt, _, rank = wa.shape
    out = torch.empty((total_m, rank), device=x.device, dtype=x.dtype)
    if total_m == 0:
        return out
    has_drop = drop_p > 0.0 and seed != 0
    thresh = _dropout_thresh_u32(drop_p) if has_drop else 0
    inv_keep = 1.0 / (1.0 - drop_p) if has_drop else 1.0
    block_r = max(16, triton.next_power_of_2(rank))
    grid = (e_cnt, max(1, triton.cdiv(max_m_hint, 64)))
    _philox_grouped_lora_a_fwd_kernel[grid](
        x,
        wa,
        offs_i32,
        out,
        total_m,
        k_dim,
        rank,
        e_cnt,
        x.stride(0),
        wa.stride(0),
        wa.stride(1),
        out.stride(0),
        seed,
        thresh,
        inv_keep,
        has_drop,
        do_relu2,
        BM=64,
        BK=64,
        BR=block_r,
        num_warps=4,
        num_stages=3,
    )
    return out


def _fused_philox_grouped_lora_a_bwd(
    x: torch.Tensor,
    dh: torch.Tensor,
    offs_i32: torch.Tensor,
    e_cnt: int,
    drop_p: float,
    seed: int,
    split_m: int = 32,
) -> torch.Tensor:
    total_m, k_dim = x.shape
    rank = dh.shape[1]
    dwa_f32 = torch.zeros((e_cnt, k_dim, rank), device=x.device, dtype=torch.float32)
    if total_m == 0:
        return dwa_f32.to(x.dtype)
    has_drop = drop_p > 0.0 and seed != 0
    thresh = _dropout_thresh_u32(drop_p) if has_drop else 0
    inv_keep = 1.0 / (1.0 - drop_p) if has_drop else 1.0
    block_r = max(16, triton.next_power_of_2(rank))
    grid = (e_cnt, triton.cdiv(k_dim, 64), split_m)
    _philox_grouped_lora_a_bwd_kernel[grid](
        x,
        dh,
        offs_i32,
        dwa_f32,
        total_m,
        k_dim,
        rank,
        e_cnt,
        x.stride(0),
        dh.stride(0),
        dwa_f32.stride(0),
        dwa_f32.stride(1),
        seed,
        thresh,
        inv_keep,
        has_drop,
        BM=64,
        BK=64,
        BR=block_r,
        SPLIT_M=split_m,
        num_warps=4,
        num_stages=3,
    )
    return dwa_f32.to(x.dtype)


def _fused_dx_lora_philox_bwd_(
    dx: torch.Tensor,
    dh: torch.Tensor,
    upa: torch.Tensor,
    offs_i32: torch.Tensor,
    drop_p: float,
    seed: int,
    max_m_hint: int,
) -> torch.Tensor:
    total_m, n_dim = dx.shape
    e_cnt, _, rank = upa.shape
    if total_m == 0:
        return dx
    has_drop = drop_p > 0.0 and seed != 0
    thresh = _dropout_thresh_u32(drop_p) if has_drop else 0
    inv_keep = 1.0 / (1.0 - drop_p) if has_drop else 1.0
    block_r = max(16, triton.next_power_of_2(rank))
    grid = (e_cnt, max(1, triton.cdiv(max_m_hint, 32)), triton.cdiv(n_dim, 128))
    _fused_dx_lora_philox_bwd_kernel[grid](
        dx,
        dh,
        upa,
        offs_i32,
        total_m,
        n_dim,
        rank,
        e_cnt,
        dx.stride(0),
        dh.stride(0),
        upa.stride(0),
        upa.stride(1),
        seed,
        thresh,
        inv_keep,
        has_drop,
        BM=32,
        BN=128,
        BR=block_r,
        num_warps=4,
        num_stages=2,
    )
    return dx


class _QuackSonicRelu2LoRAMoE(torch.autograd.Function):
    """Fused frozen-base LoRA SonicMoE eliminating saved ``sorted_tokens``/``postact``/``expert_out`` (-4.5 GiB/layer)
    with QuACK SM90 WGMMA, optional zero-byte Philox dropout, exact router-weight grads, and recompute elision."""

    @staticmethod
    def forward(
        ctx,
        recv_x: torch.Tensor,
        sorted_weights: torch.Tensor,
        up_w: torch.Tensor,
        up_a: torch.Tensor,
        up_b: torch.Tensor,
        dn_w: torch.Tensor,
        dn_a: torch.Tensor,
        dn_b: torch.Tensor,
        scale: float,
        offs: torch.Tensor,
        sorted_token_idx: torch.Tensor,
        inv_map: torch.Tensor,
        elide_output: bool,
        dropout_p: float,
    ) -> torch.Tensor:
        quack_gemm, _, _ = _quack_ops()
        recv_x_c = recv_x if recv_x.is_contiguous() else recv_x.contiguous()
        offs_i32 = offs.to(torch.int32).contiguous()
        idx_i32 = sorted_token_idx.to(torch.int32).contiguous()
        cu_seqlens_m = F.pad(offs_i32, (1, 0))
        weights_f32 = sorted_weights.to(torch.float32).contiguous()
        total_m = idx_i32.shape[0]
        n_out = inv_map.shape[0]
        hidden = dn_w.shape[2]
        seed_up = _draw_philox_seed() if dropout_p > 0.0 else 0
        seed_dn = _draw_philox_seed() if dropout_p > 0.0 else 0

        ctx.scale = scale
        ctx.elide_output = elide_output
        ctx.weights_dtype = sorted_weights.dtype
        ctx.total_m = total_m
        ctx.dropout_p = dropout_p
        ctx.seed_up = seed_up
        ctx.seed_dn = seed_dn

        if total_m == 0:
            ctx.save_for_backward(
                recv_x_c, weights_f32, up_w, up_a, up_b, dn_w, dn_a, dn_b, offs_i32, cu_seqlens_m, idx_i32, inv_map
            )
            return torch.zeros((n_out, hidden), device=recv_x.device, dtype=recv_x.dtype)

        if total_m >= 16384 and up_w.shape[1] <= 1024:
            up_cfg = _hopper_cfg(recv_x_c.device, "gemm_up_lg_1024")
            preact = _quack_gemm_cfg(recv_x_c, up_w, cu_seqlens_m=cu_seqlens_m, A_idx=idx_i32, cfg=up_cfg)
        else:
            preact = quack_gemm(
                recv_x_c,
                up_w,
                cu_seqlens_m=cu_seqlens_m,
                A_idx=idx_i32,
                tuned=False,
            )
        if up_a.shape[1] % 64 == 0 and up_a.shape[2] <= 64 and up_a.stride(-1) == 1:
            max_hint = min(total_m, max(4096, (total_m * 6) // max(1, up_a.shape[0])))
            h_up = _fused_gather_philox_lora_up_fwd(recv_x_c, idx_i32, up_a, offs_i32, dropout_p, seed_up, max_hint)
        else:
            recv_sorted = _fast_gather_rows_dropout(recv_x_c, idx_i32, dropout_p, seed_up)
            h_up = F.grouped_mm(recv_sorted, up_a, offs=offs_i32)
            del recv_sorted
        if scale != 1.0:
            h_up.mul_(scale)
        if _can_grouped_lora_addmm_fwd(preact, h_up, up_b, offs_i32):
            _grouped_lora_addmm_(preact, h_up, up_b, offs_i32)
        else:
            preact.add_(F.grouped_mm(h_up, up_b, offs=offs_i32))

        if elide_output:
            ctx.save_for_backward(
                recv_x_c,
                preact,
                h_up,
                None,
                weights_f32,
                up_w,
                up_a,
                up_b,
                dn_w,
                dn_a,
                dn_b,
                offs_i32,
                cu_seqlens_m,
                idx_i32,
                inv_map,
            )
            return torch.zeros((1,), device=recv_x.device, dtype=recv_x.dtype).expand(n_out, hidden)

        postact = _relu2_fwd_only(preact)
        dn_kind = "gemm_dn_lg_1024" if dn_w.shape[2] <= 1024 else "gemm_dn_lg"
        dn_cfg = _hopper_cfg(postact.device, dn_kind) if total_m >= 16384 else None
        expert_out = _quack_gemm_cfg(postact, dn_w, cu_seqlens_m=cu_seqlens_m, cfg=dn_cfg)
        if dn_a.shape[1] % 64 == 0 and dn_a.shape[2] <= 64 and dn_a.stride(-1) == 1:
            max_hint = min(total_m, max(4096, (total_m * 6) // max(1, dn_a.shape[0])))
            h_dn = _fused_philox_grouped_lora_a_fwd(postact, dn_a, offs_i32, dropout_p, seed_dn, max_hint, do_relu2=False)
        else:
            if dropout_p > 0.0:
                apply_philox_dropout_inplace_(postact, dropout_p, seed_dn)
            h_dn = F.grouped_mm(postact, dn_a, offs=offs_i32)
        del postact
        if scale != 1.0:
            h_dn.mul_(scale)
        if _can_grouped_lora_addmm_fwd(expert_out, h_dn, dn_b, offs_i32):
            _grouped_lora_addmm_(expert_out, h_dn, dn_b, offs_i32)
        else:
            expert_out.add_(F.grouped_mm(h_dn, dn_b, offs=offs_i32))
        out = gather_reduce_rows(expert_out, inv_map, weights_f32)
        del expert_out

        ctx.save_for_backward(
            recv_x_c,
            preact,
            h_up,
            h_dn,
            weights_f32,
            up_w,
            up_a,
            up_b,
            dn_w,
            dn_a,
            dn_b,
            offs_i32,
            cu_seqlens_m,
            idx_i32,
            inv_map,
        )
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.total_m == 0:
            recv_x_c, _w, _uw, up_a, up_b, _dw, dn_a, dn_b, _o, _c, _i, _inv = ctx.saved_tensors
            return (
                torch.zeros_like(recv_x_c) if ctx.needs_input_grad[0] else None,
                torch.zeros((0,), device=recv_x_c.device, dtype=ctx.weights_dtype) if ctx.needs_input_grad[1] else None,
                None,
                torch.zeros_like(up_a) if ctx.needs_input_grad[3] else None,
                torch.zeros_like(up_b) if ctx.needs_input_grad[4] else None,
                None,
                torch.zeros_like(dn_a) if ctx.needs_input_grad[6] else None,
                torch.zeros_like(dn_b) if ctx.needs_input_grad[7] else None,
                None,
                None,
                None,
                None,
                None,
                None,
            )

        (
            recv_x_c,
            preact,
            h_up,
            h_dn,
            weights_f32,
            up_w,
            up_a,
            up_b,
            dn_w,
            dn_a,
            dn_b,
            offs_i32,
            cu_seqlens_m,
            idx_i32,
            inv_map,
        ) = ctx.saved_tensors
        _, _, quack_gemm_dact = _quack_ops()
        grad_c = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        scale = ctx.scale
        drop_p = ctx.dropout_p
        seed_up = ctx.seed_up
        seed_dn = ctx.seed_dn
        need_dx = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        need_upa = ctx.needs_input_grad[3]
        need_upb = ctx.needs_input_grad[4]
        need_dna = ctx.needs_input_grad[6]
        need_dnb = ctx.needs_input_grad[7]

        is_lg = ctx.total_m >= 16384
        dact_res = quack_gemm_dact(
            grad_c,
            dn_w.transpose(-2, -1),
            preact,
            colvec_scale=weights_f32,
            activation="relu_sq",
            colvec_reduce=bool(need_dw),
            cu_seqlens_m=cu_seqlens_m,
            A_idx=idx_i32,
            config=_hopper_cfg(grad_c.device, "gemm_dact_lg") if is_lg else None,
            tuned=False,
        )
        if need_dw:
            dpre, postact_scaled, dw_base = dact_res
        else:
            dpre, postact_scaled = dact_res
            dw_base = None

        if h_dn is None:
            if dn_a.shape[1] % 64 == 0 and dn_a.shape[2] <= 64 and dn_a.stride(-1) == 1:
                max_hint = min(ctx.total_m, max(4096, (ctx.total_m * 6) // max(1, dn_a.shape[0])))
                h_dn = _fused_philox_grouped_lora_a_fwd(preact, dn_a, offs_i32, drop_p, seed_dn, max_hint, do_relu2=True)
            else:
                postact_tmp = _relu2_fwd_only(preact, p=drop_p, seed=seed_dn)
                h_dn = F.grouped_mm(postact_tmp, dn_a, offs=offs_i32)
                del postact_tmp
            if scale != 1.0:
                h_dn.mul_(scale)

        dh_dn_unw = _quack_gemm_cfg(grad_c, dn_b.transpose(-2, -1), cu_seqlens_m=cu_seqlens_m, A_idx=idx_i32)

        d_weights = None
        if need_dw:
            dw_lora = (dh_dn_unw.float() * h_dn.float()).sum(dim=-1)
            d_weights = (dw_base + dw_lora).to(ctx.weights_dtype)

        w_col = weights_f32.unsqueeze(-1)
        d_dn_b = None
        if need_dnb:
            h_dn_w = (h_dn.float() * w_col).to(h_dn.dtype)
            d_dn_b = (
                _quack_gemm_cfg(grad_c.t(), h_dn_w, cu_seqlens_k=cu_seqlens_m, A_idx=idx_i32)
                .transpose(-2, -1)
                .contiguous()
            )
            del h_dn_w

        if scale != 1.0:
            dh_dn_unw.mul_(scale)
        d_dn_a = None
        if need_dna:
            if postact_scaled.shape[1] % 64 == 0 and dh_dn_unw.shape[1] <= 64:
                d_dn_a = _fused_philox_grouped_lora_a_bwd(
                    postact_scaled, dh_dn_unw, offs_i32, dn_a.shape[0], drop_p, seed_dn
                )
            else:
                if drop_p > 0.0:
                    apply_philox_dropout_inplace_(postact_scaled, drop_p, seed_dn)
                d_dn_a = F.grouped_mm(postact_scaled.t(), dh_dn_unw, offs=offs_i32)
        del postact_scaled

        dh_dn = (dh_dn_unw.float() * w_col).to(grad_c.dtype)
        del dh_dn_unw
        d_post_lora = F.grouped_mm(dh_dn, dn_a.transpose(-2, -1), offs=offs_i32)
        del dh_dn
        _add_drelu2_lora_(dpre, preact, d_post_lora, p=drop_p, seed=seed_dn)
        del d_post_lora

        d_up_b = F.grouped_mm(h_up.t(), dpre, offs=offs_i32) if need_upb else None
        dh_up = F.grouped_mm(dpre, up_b.transpose(-2, -1), offs=offs_i32) if (need_upa or need_dx) else None
        if dh_up is not None and scale != 1.0:
            dh_up.mul_(scale)

        d_up_a = None
        if need_upa:
            if recv_x_c.shape[-1] % 64 == 0 and dh_up.shape[-1] <= 64:
                d_up_a = _fused_gather_philox_lora_up_bwd(
                    recv_x_c, idx_i32, dh_up, offs_i32, up_a.shape[0], drop_p, seed_up
                )
            else:
                recv_sorted = _fast_gather_rows_dropout(recv_x_c, idx_i32, drop_p, seed_up)
                d_up_a = F.grouped_mm(recv_sorted.t(), dh_up, offs=offs_i32)
                del recv_sorted

        d_recv_x = None
        if need_dx:
            dx_kind = "gemm_dx_lg_1024" if up_w.shape[1] <= 1024 else "gemm_dx_lg"
            dx_cfg = _hopper_cfg(dpre.device, dx_kind) if is_lg else None
            d_sorted_x = _quack_gemm_cfg(dpre, up_w.transpose(-2, -1), cu_seqlens_m=cu_seqlens_m, cfg=dx_cfg)
            if up_a.shape[1] % 128 == 0 and up_a.shape[2] <= 64 and up_a.stride(-1) == 1:
                max_hint = min(ctx.total_m, max(4096, (ctx.total_m * 6) // max(1, up_a.shape[0])))
                _fused_dx_lora_philox_bwd_(d_sorted_x, dh_up, up_a, offs_i32, drop_p, seed_up, max_hint)
            else:
                d_sorted_lora = F.grouped_mm(dh_up, up_a.transpose(-2, -1), offs=offs_i32)
                add_philox_dropout_inplace_(d_sorted_x, d_sorted_lora, drop_p, seed_up)
                del d_sorted_lora
            d_recv_x = gather_reduce_rows(d_sorted_x, inv_map)
        del dpre

        return d_recv_x, d_weights, None, d_up_a, d_up_b, None, d_dn_a, d_dn_b, None, None, None, None, None, None


class _QuackRelu2MLP(torch.autograd.Function):
    """Fused dense ``down_proj(relu2(up_proj(x)))`` using QuACK SM90 ``gemm_act``/``gemm_dact`` with zero saved
    ``postact`` (-203 MiB/layer) and dead-output recompute elision."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, up_w: torch.Tensor, down_w: torch.Tensor, elide_output: bool) -> torch.Tensor:
        _, quack_gemm_act, _ = _quack_ops()
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        ctx.orig_shape = orig_shape
        if elide_output:
            preact = torch.mm(x_2d, up_w.t())
            ctx.save_for_backward(x_2d, preact, up_w, down_w)
            return torch.zeros((1,), device=x.device, dtype=x.dtype).expand(*orig_shape[:-1], down_w.shape[0])
        preact, postact = quack_gemm_act(
            x_2d,
            up_w.t(),
            activation="relu_sq",
            store_preact=True,
            config=_hopper_cfg(x_2d.device, "dense_act"),
            tuned=False,
        )
        out = F.linear(postact, down_w)
        del postact
        ctx.save_for_backward(x_2d, preact, up_w, down_w)
        return out.view(*orig_shape[:-1], down_w.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, preact, up_w, down_w = ctx.saved_tensors
        _, _, quack_gemm_dact = _quack_ops()
        dy_2d = grad_out.reshape(-1, grad_out.shape[-1])
        if not dy_2d.is_contiguous():
            dy_2d = dy_2d.contiguous()
        dpre, postact = quack_gemm_dact(
            dy_2d,
            down_w,
            preact,
            activation="relu_sq",
            config=_hopper_cfg(dy_2d.device, "dense_dact"),
            tuned=False,
        )
        d_down = torch.mm(dy_2d.t(), postact) if ctx.needs_input_grad[2] else None
        del postact
        d_up = torch.mm(dpre.t(), x_2d) if ctx.needs_input_grad[1] else None
        d_x = torch.mm(dpre, up_w).view(ctx.orig_shape) if ctx.needs_input_grad[0] else None
        del dpre
        return d_x, d_up, d_down, None


def sonic_moe_relu2_ffn(
    recv_x: torch.Tensor,
    sorted_weights: torch.Tensor,
    up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    offs: torch.Tensor,
    sorted_token_idx: torch.Tensor,
    inv_map: torch.Tensor,
    *,
    elide_output: bool = False,
) -> torch.Tensor:
    """Run fused Hopper SM90 SonicMoE Full-SFT ``gather -> up_proj -> relu2 -> down_proj -> weighted_unpermute``."""
    return _QuackSonicRelu2MoE.apply(
        recv_x, sorted_weights, up_proj, down_proj, offs, sorted_token_idx, inv_map, bool(elide_output)
    )


def sonic_moe_relu2_lora_ffn(
    recv_x: torch.Tensor,
    sorted_weights: torch.Tensor,
    up_w: torch.Tensor,
    up_a: torch.Tensor,
    up_b: torch.Tensor,
    dn_w: torch.Tensor,
    dn_a: torch.Tensor,
    dn_b: torch.Tensor,
    scale: float,
    offs: torch.Tensor,
    sorted_token_idx: torch.Tensor,
    inv_map: torch.Tensor,
    *,
    elide_output: bool = False,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    """Run fused Hopper SM90 SonicMoE frozen-base LoRA FFN with zero saved ``sorted_tokens``/``postact``/``out``."""
    return _QuackSonicRelu2LoRAMoE.apply(
        recv_x,
        sorted_weights,
        up_w,
        up_a,
        up_b,
        dn_w,
        dn_a,
        dn_b,
        float(scale),
        offs,
        sorted_token_idx,
        inv_map,
        bool(elide_output),
        float(dropout_p),
    )


def quack_relu2_mlp(
    x: torch.Tensor,
    up_w: torch.Tensor,
    down_w: torch.Tensor,
    *,
    elide_output: bool = False,
) -> torch.Tensor:
    """Run fused Hopper SM90 dense ``down_proj(relu2(up_proj(x)))`` without saving ``postact``."""
    return _QuackRelu2MLP.apply(x, up_w, down_w, bool(elide_output))


def warm_sonic_moe_relu2(
    experts: int,
    hidden: int,
    intermediate: int,
    top_k: int,
    device: torch.device,
    dtype: torch.dtype,
    *,
    lora_rank: int = 0,
    lora_dropout: float = 0.0,
    shared_hidden: int = 0,
    shared_intermediate: int = 0,
) -> None:
    """Pre-compile QuACK SM90 SonicMoE and optional dense ReLU2 MLP kernels before first dispatch."""
    if device.type != "cuda" or dtype not in (torch.bfloat16, torch.float16) or _quack_ops() is None:
        return
    if torch.cuda.get_device_capability(device)[0] < 9:
        return
    key = (
        experts,
        hidden,
        intermediate,
        top_k,
        lora_rank,
        lora_dropout > 0.0,
        shared_hidden,
        shared_intermediate,
        device,
        dtype,
    )
    if key in _WARMED_SHAPES:
        return
    _WARMED_SHAPES.add(key)
    rows_per_e = 16
    total_m = experts * rows_per_e
    n_tok = max(rows_per_e, (total_m + top_k - 1) // top_k)
    recv_x = torch.zeros((n_tok, hidden), device=device, dtype=dtype, requires_grad=True)
    up_w = torch.zeros((experts, hidden, intermediate), device=device, dtype=dtype, requires_grad=(lora_rank == 0))
    dn_w = torch.zeros((experts, intermediate, hidden), device=device, dtype=dtype, requires_grad=(lora_rank == 0))
    w = torch.zeros((total_m,), device=device, dtype=torch.float32, requires_grad=True)
    offs = torch.arange(1, experts + 1, device=device, dtype=torch.int32) * rows_per_e
    idx = (torch.arange(total_m, device=device, dtype=torch.int32) % n_tok).contiguous()
    inv = torch.full((n_tok, top_k), total_m, device=device, dtype=torch.long)
    inv[0, 0] = 0
    with torch.random.fork_rng(devices=[device]):
        if lora_rank > 0:
            ua = torch.zeros((experts, hidden, lora_rank), device=device, dtype=dtype, requires_grad=True)
            ub = torch.zeros((experts, lora_rank, intermediate), device=device, dtype=dtype, requires_grad=True)
            da = torch.zeros((experts, intermediate, lora_rank), device=device, dtype=dtype, requires_grad=True)
            db = torch.zeros((experts, lora_rank, hidden), device=device, dtype=dtype, requires_grad=True)
            for elide in (False, True):
                out = sonic_moe_relu2_lora_ffn(
                    recv_x,
                    w,
                    up_w,
                    ua,
                    ub,
                    dn_w,
                    da,
                    db,
                    1.0,
                    offs,
                    idx,
                    inv,
                    elide_output=elide,
                    dropout_p=lora_dropout,
                )
                torch.autograd.grad(out.sum(), (recv_x, w, ua, ub, da, db))
        else:
            for elide in (False, True):
                out = sonic_moe_relu2_ffn(recv_x, w, up_w, dn_w, offs, idx, inv, elide_output=elide)
                torch.autograd.grad(out.sum(), (recv_x, w, up_w, dn_w))
        if shared_hidden > 0 and shared_intermediate > 0:
            sx = torch.zeros((128, shared_hidden), device=device, dtype=dtype, requires_grad=True)
            su = torch.zeros((shared_intermediate, shared_hidden), device=device, dtype=dtype, requires_grad=True)
            sd = torch.zeros((shared_hidden, shared_intermediate), device=device, dtype=dtype, requires_grad=True)
            out_s = quack_relu2_mlp(sx, su, sd, elide_output=False)
            torch.autograd.grad(out_s.sum(), (sx, su, sd))
