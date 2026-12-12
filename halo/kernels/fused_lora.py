"""Fused frozen-base LoRA linear, multi-projection, zero-save activation, recompute-elision, and grouped-expert
LoRA operators.

Eliminates intermediate ``[T, N]`` LoRA deltas, redundant shared-input reads, saved SwiGLU/SigmoidMul activations,
and dead forward GEMMs during checkpoint recomputation while preserving exact backward gradients."""

from __future__ import annotations

import functools
from contextvars import ContextVar

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import env_flag


@functools.lru_cache(maxsize=1)
def _nem_quack_dense_table():
    """Proven Hopper SM90 QuACK dense GEMM configs for H=2688 (14x192) M<=4096 frozen-base LoRA projections."""
    try:
        from quack.gemm_config import GemmConfig  # noqa: PLC0415
        from quack.gemm_interface import gemm_tuned  # noqa: PLC0415
    except Exception:
        return None, {}

    def _c(tm: int, tn: int, pp: bool, cm: int, cn: int, sw: bool):
        return GemmConfig(
            tile_m=tm,
            tile_n=tn,
            pingpong=pp,
            is_dynamic_persistent=False,
            cluster_m=cm,
            cluster_n=cn,
            cluster_k=1,
            split_k=1,
            swap_ab=sw,
            max_swizzle_size=8,
            device_capacity=9,
            use_tma_gather=False,
        )

    tbl = {
        (2048, 10304, 2688, False): _c(256, 192, False, 2, 1, False),
        (2048, 1024, 2688, False): _c(128, 192, True, 2, 1, False),
        (2048, 3712, 2688, False): _c(256, 192, False, 2, 1, False),
        (4096, 1024, 2688, False): _c(128, 192, True, 2, 1, False),
    }
    return gemm_tuned.fn, tbl


def _nem_base_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if (
        env_flag("HALO_DENSE_QUACK_GEMM", True)
        and a.is_cuda
        and a.dtype == torch.bfloat16
        and b.dtype == torch.bfloat16
        and torch.cuda.get_device_capability(a.device)[0] == 9
    ):
        fn, tbl = _nem_quack_dense_table()
        if fn is not None:
            cfg = tbl.get((a.shape[0], a.shape[1], b.shape[1], b.stride(0) == 1))
            if cfg is not None:
                out = torch.empty((a.shape[0], b.shape[1]), device=a.device, dtype=a.dtype)
                fn(a, b, out, C=None, config=cfg)
                return out
    return torch.mm(a, b)


def fused_lora_enabled() -> bool:
    """Whether the fused frozen-base LoRA fast paths are enabled."""
    return env_flag("HALO_FUSED_LORA", True)


def recompute_elision_enabled() -> bool:
    """Whether dead-output forward GEMM elision during checkpoint recomputation is enabled."""
    return env_flag("HALO_RECOMPUTE_ELISION", True)


class _FusedFrozenLoRALinear(torch.autograd.Function):
    """Exact ``F.linear(x, w_base, b_base) + scaling * ((x_drop @ w_A.T) @ w_B.T)`` with frozen ``w_base``."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        x_drop: torch.Tensor,
        w_base: torch.Tensor,
        b_base: torch.Tensor | None,
        w_a: torch.Tensor,
        w_b: torch.Tensor,
        scaling: float,
    ) -> torch.Tensor:
        orig_shape = x.shape
        same_input = x_drop is x
        x_2d = x.reshape(-1, orig_shape[-1])
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        if same_input:
            xd_2d = x_2d
        else:
            xd_2d = x_drop.reshape(-1, orig_shape[-1])
            if not xd_2d.is_contiguous():
                xd_2d = xd_2d.contiguous()

        out = _nem_base_mm(x_2d, w_base.t()) if b_base is None else F.linear(x_2d, w_base, b_base)
        h = torch.mm(xd_2d, w_a.t())
        if scaling != 1.0:
            h.mul_(scaling)
        torch.addmm(out, h, w_b.t(), beta=1.0, alpha=1.0, out=out)

        ctx.save_for_backward(xd_2d, h, w_base, w_a, w_b)
        ctx.same_input = same_input
        ctx.scaling = scaling
        ctx.orig_shape = orig_shape
        ctx.b_needs_grad = b_base is not None and b_base.requires_grad
        return out.view(*orig_shape[:-1], w_base.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        xd_2d, h, w_base, w_a, w_b = ctx.saved_tensors
        scaling = ctx.scaling
        needs_x, needs_xd, _needs_wb, _needs_bb, needs_wa, needs_wb_lora, _ = ctx.needs_input_grad
        need_lora_x = needs_x if ctx.same_input else needs_xd

        dy_2d = grad_out.reshape(-1, grad_out.shape[-1])
        if not dy_2d.is_contiguous():
            dy_2d = dy_2d.contiguous()

        dh = torch.mm(dy_2d, w_b) if (need_lora_x or needs_wa) else None
        if dh is not None and scaling != 1.0:
            dh.mul_(scaling)

        grad_w_b = torch.mm(dy_2d.t(), h) if needs_wb_lora else None
        grad_w_a = torch.mm(dh.t(), xd_2d) if needs_wa else None

        grad_x = None
        grad_xd = None
        if ctx.same_input:
            if needs_x:
                grad_x = _nem_base_mm(dy_2d, w_base)
                torch.addmm(grad_x, dh, w_a, beta=1.0, alpha=1.0, out=grad_x)
                grad_x = grad_x.view(ctx.orig_shape)
        else:
            if needs_x:
                grad_x = _nem_base_mm(dy_2d, w_base).view(ctx.orig_shape)
            if needs_xd:
                grad_xd = torch.mm(dh, w_a).view(ctx.orig_shape)

        grad_b = dy_2d.sum(dim=0) if ctx.b_needs_grad else None
        return grad_x, grad_xd, None, grad_b, grad_w_a, grad_w_b, None


def fused_frozen_lora_linear(
    x: torch.Tensor,
    w_base: torch.Tensor,
    b_base: torch.Tensor | None,
    w_a: torch.Tensor,
    w_b: torch.Tensor,
    scaling: float,
    *,
    x_drop: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute frozen-base LoRA linear with fused cuBLAS epilogues (optional pre-dropped ``x_drop``)."""
    return _FusedFrozenLoRALinear.apply(x, x if x_drop is None else x_drop, w_base, b_base, w_a, w_b, float(scaling))


# ---------------------------------------------------------------------------
# Weight-stationary grouped low-rank addmm for EP grouped-expert LoRA forward
# ---------------------------------------------------------------------------


# Static model dims and strides stay specialized so Triton proves 16-byte alignment for 128-bit vector loads.
@triton.jit
def _grouped_lora_addmm_ws_kernel(
    out_ptr,
    h_ptr,
    w_ptr,
    offs_ptr,
    N,
    K,
    stride_o_m,
    stride_o_n,
    stride_h_m,
    stride_h_k,
    stride_w_e,
    stride_w_k,
    stride_w_n,
    SPLIT_M: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    e = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_s = tl.program_id(2)
    start = 0 if e == 0 else tl.load(offs_ptr + e - 1)
    end = tl.load(offs_ptr + e)
    n_rows = end - start
    if n_rows <= 0:
        return
    num_m_tiles = tl.cdiv(n_rows, BLOCK_M)
    if pid_s >= num_m_tiles:
        return
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = rn < N
    rk = tl.arange(0, BLOCK_K)
    mask_k = rk < K
    b = tl.load(
        w_ptr
        + e.to(tl.int64) * stride_w_e
        + rk[:, None].to(tl.int64) * stride_w_k
        + rn[None, :].to(tl.int64) * stride_w_n,
        mask=mask_k[:, None] & mask_n[None, :],
        other=0.0,
    )
    out_ty: tl.constexpr = out_ptr.dtype.element_ty
    tm = pid_s
    while tm < num_m_tiles:
        rm = start + tm * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = rm < end
        a = tl.load(
            h_ptr + rm[:, None].to(tl.int64) * stride_h_m + rk[None, :].to(tl.int64) * stride_h_k,
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        acc = tl.dot(a, b, out_dtype=tl.float32)
        o_ptrs = out_ptr + rm[:, None].to(tl.int64) * stride_o_m + rn[None, :].to(tl.int64) * stride_o_n
        o_mask = mask_m[:, None] & mask_n[None, :]
        cur = tl.load(o_ptrs, mask=o_mask, other=0.0).to(tl.float32)
        tl.store(o_ptrs, (cur + acc).to(out_ty), mask=o_mask)
        tm += SPLIT_M


def _can_grouped_lora_addmm_fwd(
    out: torch.Tensor, h: torch.Tensor, w: torch.Tensor, offs: torch.Tensor | None
) -> bool:
    return (
        offs is not None
        and out.is_cuda
        and out.ndim == 2
        and h.ndim == 2
        and w.ndim == 3
        and w.stride(2) == 1
        and out.dtype in (torch.bfloat16, torch.float16)
        and h.dtype == out.dtype
        and w.dtype == out.dtype
        and 1 <= h.shape[1] <= 64
    )


def _grouped_lora_addmm_(out: torch.Tensor, h: torch.Tensor, w: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    M, N = out.shape
    K = h.shape[1]
    E = w.shape[0]
    if M == 0 or N == 0 or K == 0:
        return out
    block_k = max(16, triton.next_power_of_2(K))
    if M < 16384:
        split_m, block_m, block_n, num_warps = 2, 64, 128, 4
    elif M >= 65536:
        split_m, block_m, block_n, num_warps = 32, 64, 128, 4
    else:
        split_m, block_m, block_n, num_warps = 4, 128, 128, 8
    grid = (E, triton.cdiv(N, block_n), split_m)
    _grouped_lora_addmm_ws_kernel[grid](
        out,
        h,
        w,
        offs,
        N,
        K,
        out.stride(0),
        out.stride(1),
        h.stride(0),
        h.stride(1),
        w.stride(0),
        w.stride(1),
        w.stride(2),
        SPLIT_M=split_m,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=num_warps,
        num_stages=2,
    )
    return out


class _FusedGroupedExpertLoRA(torch.autograd.Function):
    """Exact ``grouped_mm(x, w_base) + scaling * grouped_mm(grouped_mm(x_drop, lora_a), lora_b)`` with frozen base."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        x_drop: torch.Tensor,
        w_base: torch.Tensor,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        offs: torch.Tensor | None,
        scaling: float,
    ) -> torch.Tensor:
        offs_i32 = offs.to(torch.int32) if offs is not None else None
        out = F.grouped_mm(x, w_base, offs=offs_i32)
        h = F.grouped_mm(x_drop, lora_a, offs=offs_i32)
        if scaling != 1.0:
            h.mul_(scaling)
        if _can_grouped_lora_addmm_fwd(out, h, lora_b, offs_i32):
            _grouped_lora_addmm_(out, h, lora_b, offs_i32)
        else:
            delta = F.grouped_mm(h, lora_b, offs=offs_i32)
            out.add_(delta)

        ctx.save_for_backward(x_drop, h, w_base, lora_a, lora_b, offs_i32)
        ctx.same_input = x_drop is x
        ctx.scaling = scaling
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x_drop, h, w_base, lora_a, lora_b, offs_i32 = ctx.saved_tensors
        scaling = ctx.scaling
        needs_x, needs_xd, _needs_wb, needs_a, needs_b, _, _ = ctx.needs_input_grad
        need_lora_x = needs_x if ctx.same_input else needs_xd

        if any(s == 0 for s in grad_output.stride()):
            if grad_output.numel() == 0:
                grad_output = torch.empty(grad_output.shape, dtype=grad_output.dtype, device=grad_output.device)
            else:
                grad_output = grad_output.contiguous()

        dh = F.grouped_mm(grad_output, lora_b.transpose(-2, -1), offs=offs_i32) if (need_lora_x or needs_a) else None
        if dh is not None and scaling != 1.0:
            dh.mul_(scaling)

        grad_b = F.grouped_mm(h.transpose(-2, -1), grad_output, offs=offs_i32) if needs_b else None
        grad_a = F.grouped_mm(x_drop.transpose(-2, -1), dh, offs=offs_i32) if needs_a else None

        grad_x = F.grouped_mm(grad_output, w_base.transpose(-2, -1), offs=offs_i32) if needs_x else None
        grad_xd = None
        if need_lora_x:
            lora_dx = F.grouped_mm(dh, lora_a.transpose(-2, -1), offs=offs_i32)
            if ctx.same_input:
                if grad_x is not None:
                    grad_x.add_(lora_dx)
                else:
                    grad_x = lora_dx
            else:
                grad_xd = lora_dx

        return grad_x, grad_xd, None, grad_a, grad_b, None, None


def fused_grouped_expert_lora(
    x: torch.Tensor,
    w_base: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    offs: torch.Tensor | None,
    scaling: float,
    *,
    x_drop: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute frozen-base grouped-GEMM expert LoRA with rank-``r`` scaling and in-place accumulation."""
    return _FusedGroupedExpertLoRA.apply(
        x, x if x_drop is None else x_drop, w_base, lora_a, lora_b, offs, float(scaling)
    )


# ---------------------------------------------------------------------------
# Dead-output recompute elision (exact backward dx/dw with zero forward GEMM)
# ---------------------------------------------------------------------------


class _SkipForwardLinear(torch.autograd.Function):
    """Elides a dead forward GEMM during checkpoint recomputation while preserving exact backward gradients."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, out_shape: tuple[int, ...]):
        orig_shape = x.shape
        if weight.requires_grad:
            x_2d = x.reshape(-1, orig_shape[-1])
            if not x_2d.is_contiguous():
                x_2d = x_2d.contiguous()
            ctx.save_for_backward(x_2d, weight)
        else:
            ctx.save_for_backward(weight)
        ctx.weight_requires_grad = weight.requires_grad
        ctx.orig_shape = orig_shape
        ctx.has_bias = bias is not None and bias.requires_grad
        return torch.zeros((1,), device=x.device, dtype=x.dtype).expand(*out_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.weight_requires_grad:
            x_2d, weight = ctx.saved_tensors
        else:
            (weight,) = ctx.saved_tensors
            x_2d = None
        dy_2d = grad_out.reshape(-1, grad_out.shape[-1])
        if not dy_2d.is_contiguous():
            dy_2d = dy_2d.contiguous()
        grad_x = torch.mm(dy_2d, weight).view(ctx.orig_shape) if ctx.needs_input_grad[0] else None
        grad_w = torch.mm(dy_2d.t(), x_2d) if (ctx.needs_input_grad[1] and x_2d is not None) else None
        grad_b = dy_2d.sum(dim=0) if ctx.has_bias else None
        return grad_x, grad_w, grad_b, None


class _SkipForwardFrozenLoRALinear(torch.autograd.Function):
    """Elides dead frozen-base and LoRA-B forward GEMMs during checkpoint recomputation."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        x_drop: torch.Tensor,
        w_base: torch.Tensor,
        b_base: torch.Tensor | None,
        w_a: torch.Tensor,
        w_b: torch.Tensor,
        scaling: float,
        out_shape: tuple[int, ...],
    ):
        orig_shape = x.shape
        same_input = x_drop is x
        x_2d = x.reshape(-1, orig_shape[-1])
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        xd_2d = x_2d if same_input else x_drop.reshape(-1, orig_shape[-1]).contiguous()
        h = torch.mm(xd_2d, w_a.t())
        if scaling != 1.0:
            h.mul_(scaling)
        ctx.save_for_backward(xd_2d, h, w_base, w_a, w_b)
        ctx.same_input = same_input
        ctx.scaling = scaling
        ctx.orig_shape = orig_shape
        ctx.b_needs_grad = b_base is not None and b_base.requires_grad
        return torch.zeros((1,), device=x.device, dtype=x.dtype).expand(*out_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        xd_2d, h, w_base, w_a, w_b = ctx.saved_tensors
        scaling = ctx.scaling
        needs_x, needs_xd, _needs_wb, _needs_bb, needs_wa, needs_wb_lora, _, _ = ctx.needs_input_grad
        need_lora_x = needs_x if ctx.same_input else needs_xd
        dy_2d = grad_out.reshape(-1, grad_out.shape[-1])
        if not dy_2d.is_contiguous():
            dy_2d = dy_2d.contiguous()
        dh = torch.mm(dy_2d, w_b) if (need_lora_x or needs_wa) else None
        if dh is not None and scaling != 1.0:
            dh.mul_(scaling)
        grad_w_b = torch.mm(dy_2d.t(), h) if needs_wb_lora else None
        grad_w_a = torch.mm(dh.t(), xd_2d) if needs_wa else None
        grad_x = None
        grad_xd = None
        if ctx.same_input:
            if needs_x:
                grad_x = _nem_base_mm(dy_2d, w_base)
                torch.addmm(grad_x, dh, w_a, beta=1.0, alpha=1.0, out=grad_x)
                grad_x = grad_x.view(ctx.orig_shape)
        else:
            if needs_x:
                grad_x = _nem_base_mm(dy_2d, w_base).view(ctx.orig_shape)
            if needs_xd:
                grad_xd = torch.mm(dh, w_a).view(ctx.orig_shape)
        grad_b = dy_2d.sum(dim=0) if ctx.b_needs_grad else None
        return grad_x, grad_xd, None, grad_b, grad_w_a, grad_w_b, None, None


class _DeadAdd(torch.autograd.Function):
    """Elides a dead residual/branch add during checkpoint recomputation; exact identity gradient to both inputs."""

    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor):
        return torch.zeros((1,), device=a.device, dtype=a.dtype).expand_as(a)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        return grad_out, grad_out


def dead_add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Return a zero-cost stand-in for ``a + b`` when only backward gradients are needed (checkpoint recompute)."""
    return _DeadAdd.apply(a, b)


def skip_forward_linear_module(
    mod: torch.nn.Module, x: torch.Tensor, *, out_shape: tuple[int, ...] | None = None
) -> torch.Tensor | None:
    """If ``mod`` is a plain ``nn.Linear`` or single-adapter frozen-base PEFT LoRA linear, skip its dead forward GEMM."""
    if not recompute_elision_enabled() or not x.is_cuda:
        return None
    if type(mod) is torch.nn.Linear and not mod._forward_hooks and not mod._forward_pre_hooks:
        w = mod.weight
        b = mod.bias
        if (
            type(w.data) is torch.Tensor
            and w.dtype == x.dtype
            and (b is None or (type(b.data) is torch.Tensor and b.dtype == x.dtype))
            and not (torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") != x.dtype)
        ):
            shape = (*x.shape[:-1], w.shape[0]) if out_shape is None else out_shape
            return _SkipForwardLinear.apply(x, w, b, shape)
    if hasattr(mod, "base_layer") and hasattr(mod, "lora_A") and hasattr(mod, "active_adapters"):
        if mod.merged or mod.disable_adapters or len(mod.active_adapters) != 1:
            return None
        base = mod.base_layer
        if type(base) is not torch.nn.Linear or base._forward_hooks or base._forward_pre_hooks or base.weight.requires_grad:
            return None
        adapter = mod.active_adapters[0]
        if adapter not in mod.lora_A or getattr(mod, "use_dora", {}).get(adapter, False):
            return None
        drop = mod.lora_dropout[adapter]
        if not isinstance(drop, (torch.nn.Identity, torch.nn.Dropout)):
            return None
        ma, mb = mod.lora_A[adapter], mod.lora_B[adapter]
        if type(ma) is not torch.nn.Linear or type(mb) is not torch.nn.Linear or ma.bias is not None or mb.bias is not None:
            return None
        w_base, b_base, w_a, w_b = base.weight, base.bias, ma.weight, mb.weight
        dtype = x.dtype
        if not (
            type(w_base.data) is torch.Tensor
            and type(w_a.data) is torch.Tensor
            and type(w_b.data) is torch.Tensor
            and w_base.dtype == w_a.dtype == w_b.dtype == dtype
        ):
            return None
        if b_base is not None and (type(b_base.data) is not torch.Tensor or b_base.dtype != dtype):
            return None
        if torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") != dtype:
            return None
        sc = mod.scaling[adapter]
        if isinstance(sc, torch.Tensor):
            return None
        has_drop = isinstance(drop, torch.nn.Dropout) and drop.p > 0.0 and drop.training
        x_drop = drop(x) if has_drop else x
        shape = (*x.shape[:-1], w_base.shape[0]) if out_shape is None else out_shape
        return _SkipForwardFrozenLoRALinear.apply(x, x_drop, w_base, b_base, w_a, w_b, float(sc), shape)
    return None


# ---------------------------------------------------------------------------
# Zero-save activation+LoRA projections and shared-input multi-LoRA fusions
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_elements"])
def _swiglu_fwd_kernel(gate_ptr, up_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    s = g * tl.sigmoid(g) * u
    tl.store(out_ptr + offs, s.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _swiglu_bwd_recomp_kernel(gate_ptr, up_ptr, ds_ptr, dg_ptr, du_ptr, s_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    ds = tl.load(ds_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(g)
    silu_g = g * sig
    s = silu_g * u
    du = ds * silu_g
    dg = ds * u * (sig + silu_g * (1.0 - sig))
    out_ty: tl.constexpr = dg_ptr.dtype.element_ty
    tl.store(dg_ptr + offs, dg.to(out_ty), mask=mask)
    tl.store(du_ptr + offs, du.to(out_ty), mask=mask)
    tl.store(s_ptr + offs, s.to(out_ty), mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _sigmoid_mul_fwd_kernel(x_ptr, g_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    s = x * tl.sigmoid(g)
    tl.store(out_ptr + offs, s.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _sigmoid_mul_bwd_recomp_kernel(x_ptr, g_ptr, ds_ptr, dx_ptr, dg_ptr, s_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    ds = tl.load(ds_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(g)
    s = x * sig
    dx = ds * sig
    dg = ds * s * (1.0 - sig)
    out_ty: tl.constexpr = dx_ptr.dtype.element_ty
    tl.store(dx_ptr + offs, dx.to(out_ty), mask=mask)
    tl.store(dg_ptr + offs, dg.to(out_ty), mask=mask)
    tl.store(s_ptr + offs, s.to(out_ty), mask=mask)


class _FusedSwiGLUFrozenLoRADown(torch.autograd.Function):
    """Fuses ``down_proj(silu(gate) * up)`` for frozen-base LoRA without saving ``[T, intermediate]`` ``s``."""

    @staticmethod
    def forward(
        ctx,
        gate: torch.Tensor,
        up: torch.Tensor,
        w_base: torch.Tensor,
        w_a: torch.Tensor,
        w_b: torch.Tensor,
        scaling: float,
    ):
        orig_shape = gate.shape
        g_2d = gate.reshape(-1, orig_shape[-1]).contiguous()
        u_2d = up.reshape(-1, orig_shape[-1]).contiguous()
        s_2d = torch.empty_like(g_2d)
        n = g_2d.numel()
        if n > 0:
            _swiglu_fwd_kernel[(triton.cdiv(n, 1024),)](g_2d, u_2d, s_2d, n, BLOCK=1024, num_warps=8)
        out = torch.mm(s_2d, w_base.t())
        h = torch.mm(s_2d, w_a.t())
        if scaling != 1.0:
            h.mul_(scaling)
        torch.addmm(out, h, w_b.t(), beta=1.0, alpha=1.0, out=out)
        del s_2d
        ctx.save_for_backward(g_2d, u_2d, h, w_base, w_a, w_b)
        ctx.scaling = scaling
        ctx.orig_shape = orig_shape
        return out.view(*orig_shape[:-1], w_base.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        g_2d, u_2d, h, w_base, w_a, w_b = ctx.saved_tensors
        scaling = ctx.scaling
        dy_2d = grad_out.reshape(-1, grad_out.shape[-1])
        if not dy_2d.is_contiguous():
            dy_2d = dy_2d.contiguous()
        dh = torch.mm(dy_2d, w_b)
        if scaling != 1.0:
            dh.mul_(scaling)
        grad_w_b = torch.mm(dy_2d.t(), h) if ctx.needs_input_grad[4] else None
        ds_2d = torch.mm(dy_2d, w_base)
        torch.addmm(ds_2d, dh, w_a, beta=1.0, alpha=1.0, out=ds_2d)
        dg_2d = torch.empty_like(g_2d)
        du_2d = torch.empty_like(u_2d)
        n = g_2d.numel()
        if n > 0:
            _swiglu_bwd_recomp_kernel[(triton.cdiv(n, 1024),)](
                g_2d, u_2d, ds_2d, dg_2d, du_2d, ds_2d, n, BLOCK=1024, num_warps=8
            )
        grad_w_a = torch.mm(dh.t(), ds_2d) if ctx.needs_input_grad[3] else None
        del ds_2d
        return dg_2d.view(ctx.orig_shape), du_2d.view(ctx.orig_shape), None, grad_w_a, grad_w_b, None


class _FusedSigmoidMulFrozenLoRAOut(torch.autograd.Function):
    """Fuses ``o_proj(attn_out * sigmoid(gate))`` for frozen-base LoRA without saving ``[T, attn_dim]`` ``s``."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        gate: torch.Tensor,
        w_base: torch.Tensor,
        w_a: torch.Tensor,
        w_b: torch.Tensor,
        scaling: float,
    ):
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
        g_2d = gate.reshape(-1, orig_shape[-1]).contiguous()
        s_2d = torch.empty_like(x_2d)
        n = x_2d.numel()
        if n > 0:
            _sigmoid_mul_fwd_kernel[(triton.cdiv(n, 1024),)](x_2d, g_2d, s_2d, n, BLOCK=1024, num_warps=8)
        out = torch.mm(s_2d, w_base.t())
        h = torch.mm(s_2d, w_a.t())
        if scaling != 1.0:
            h.mul_(scaling)
        torch.addmm(out, h, w_b.t(), beta=1.0, alpha=1.0, out=out)
        del s_2d
        ctx.save_for_backward(x_2d, g_2d, h, w_base, w_a, w_b)
        ctx.scaling = scaling
        ctx.orig_shape = orig_shape
        return out.view(*orig_shape[:-1], w_base.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, g_2d, h, w_base, w_a, w_b = ctx.saved_tensors
        scaling = ctx.scaling
        dy_2d = grad_out.reshape(-1, grad_out.shape[-1])
        if not dy_2d.is_contiguous():
            dy_2d = dy_2d.contiguous()
        dh = torch.mm(dy_2d, w_b)
        if scaling != 1.0:
            dh.mul_(scaling)
        grad_w_b = torch.mm(dy_2d.t(), h) if ctx.needs_input_grad[4] else None
        ds_2d = torch.mm(dy_2d, w_base)
        torch.addmm(ds_2d, dh, w_a, beta=1.0, alpha=1.0, out=ds_2d)
        dx_2d = torch.empty_like(x_2d)
        dg_2d = torch.empty_like(g_2d)
        n = x_2d.numel()
        if n > 0:
            _sigmoid_mul_bwd_recomp_kernel[(triton.cdiv(n, 1024),)](
                x_2d, g_2d, ds_2d, dx_2d, dg_2d, ds_2d, n, BLOCK=1024, num_warps=8
            )
        grad_w_a = torch.mm(dh.t(), ds_2d) if ctx.needs_input_grad[3] else None
        del ds_2d
        return dx_2d.view(ctx.orig_shape), dg_2d.view(ctx.orig_shape), None, grad_w_a, grad_w_b, None


class _FusedDualFrozenLoRA(torch.autograd.Function):
    """Shared-input 2-projection frozen-base LoRA fusing LoRA-A GEMMs and in-place ``grad_x`` accumulation."""

    @staticmethod
    def forward(ctx, x, wb0, wa0, wbl0, s0, wb1, wa1, wbl1, s1):
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        r0 = wa0.shape[0]
        h_cat = torch.mm(x_2d, torch.cat((wa0, wa1), dim=0).t())
        if s0 == s1:
            if s0 != 1.0:
                h_cat.mul_(s0)
            h0, h1 = h_cat[:, :r0], h_cat[:, r0:]
        else:
            h0 = h_cat[:, :r0].contiguous()
            h1 = h_cat[:, r0:].contiguous()
            if s0 != 1.0:
                h0.mul_(s0)
            if s1 != 1.0:
                h1.mul_(s1)
        out0 = torch.mm(x_2d, wb0.t())
        torch.addmm(out0, h0, wbl0.t(), beta=1.0, alpha=1.0, out=out0)
        out1 = torch.mm(x_2d, wb1.t())
        torch.addmm(out1, h1, wbl1.t(), beta=1.0, alpha=1.0, out=out1)
        ctx.save_for_backward(x_2d, h0, h1, wb0, wa0, wbl0, wb1, wa1, wbl1)
        ctx.s0, ctx.s1, ctx.orig_shape = s0, s1, orig_shape
        return out0.view(*orig_shape[:-1], wb0.shape[0]), out1.view(*orig_shape[:-1], wb1.shape[0])

    @staticmethod
    def backward(ctx, grad0, grad1):
        x_2d, h0, h1, wb0, wa0, wbl0, wb1, wa1, wbl1 = ctx.saved_tensors
        dy0 = grad0.reshape(-1, grad0.shape[-1])
        dy0 = dy0 if dy0.is_contiguous() else dy0.contiguous()
        dy1 = grad1.reshape(-1, grad1.shape[-1])
        dy1 = dy1 if dy1.is_contiguous() else dy1.contiguous()
        dh0 = torch.mm(dy0, wbl0)
        dh1 = torch.mm(dy1, wbl1)
        g_wbl0 = torch.mm(dy0.t(), h0) if ctx.needs_input_grad[3] else None
        g_wbl1 = torch.mm(dy1.t(), h1) if ctx.needs_input_grad[7] else None
        dh_cat = torch.cat((dh0, dh1), dim=1)
        if ctx.s0 == ctx.s1:
            if ctx.s0 != 1.0:
                dh_cat.mul_(ctx.s0)
        else:
            r0 = wa0.shape[0]
            if ctx.s0 != 1.0:
                dh_cat[:, :r0].mul_(ctx.s0)
            if ctx.s1 != 1.0:
                dh_cat[:, r0:].mul_(ctx.s1)
        if ctx.needs_input_grad[2] or ctx.needs_input_grad[6]:
            g_wa_cat = torch.mm(dh_cat.t(), x_2d)
            r0 = wa0.shape[0]
            g_wa0 = g_wa_cat[:r0] if ctx.needs_input_grad[2] else None
            g_wa1 = g_wa_cat[r0:] if ctx.needs_input_grad[6] else None
        else:
            g_wa0 = g_wa1 = None
        grad_x = None
        if ctx.needs_input_grad[0]:
            grad_x = torch.mm(dy0, wb0)
            torch.addmm(grad_x, dy1, wb1, beta=1.0, alpha=1.0, out=grad_x)
            torch.addmm(grad_x, dh_cat, torch.cat((wa0, wa1), dim=0), beta=1.0, alpha=1.0, out=grad_x)
            grad_x = grad_x.view(ctx.orig_shape)
        return grad_x, None, g_wa0, g_wbl0, None, None, g_wa1, g_wbl1, None


class _FusedQuadFrozenLoRA(torch.autograd.Function):
    """Shared-input 4-projection frozen-base LoRA fusing LoRA-A GEMMs and in-place ``grad_x`` accumulation."""

    @staticmethod
    def forward(ctx, x, wb0, wa0, wbl0, s0, wb1, wa1, wbl1, s1, wb2, wa2, wbl2, s2, wb3, wa3, wbl3, s3):
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        r0, r1, r2 = wa0.shape[0], wa1.shape[0], wa2.shape[0]
        h_cat = torch.mm(x_2d, torch.cat((wa0, wa1, wa2, wa3), dim=0).t())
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
        out0 = torch.mm(x_2d, wb0.t())
        torch.addmm(out0, h0, wbl0.t(), beta=1.0, alpha=1.0, out=out0)
        out1 = torch.mm(x_2d, wb1.t())
        torch.addmm(out1, h1, wbl1.t(), beta=1.0, alpha=1.0, out=out1)
        out2 = torch.mm(x_2d, wb2.t())
        torch.addmm(out2, h2, wbl2.t(), beta=1.0, alpha=1.0, out=out2)
        out3 = torch.mm(x_2d, wb3.t())
        torch.addmm(out3, h3, wbl3.t(), beta=1.0, alpha=1.0, out=out3)
        ctx.save_for_backward(x_2d, h0, h1, h2, h3, wb0, wa0, wbl0, wb1, wa1, wbl1, wb2, wa2, wbl2, wb3, wa3, wbl3)
        ctx.scales = (s0, s1, s2, s3)
        ctx.orig_shape = orig_shape
        return (
            out0.view(*orig_shape[:-1], wb0.shape[0]),
            out1.view(*orig_shape[:-1], wb1.shape[0]),
            out2.view(*orig_shape[:-1], wb2.shape[0]),
            out3.view(*orig_shape[:-1], wb3.shape[0]),
        )

    @staticmethod
    def backward(ctx, grad0, grad1, grad2, grad3):
        x_2d, h0, h1, h2, h3, wb0, wa0, wbl0, wb1, wa1, wbl1, wb2, wa2, wbl2, wb3, wa3, wbl3 = ctx.saved_tensors
        s0, s1, s2, s3 = ctx.scales
        dy0, dy1, dy2, dy3 = [g.reshape(-1, g.shape[-1]).contiguous() for g in (grad0, grad1, grad2, grad3)]
        dh0 = torch.mm(dy0, wbl0)
        dh1 = torch.mm(dy1, wbl1)
        dh2 = torch.mm(dy2, wbl2)
        dh3 = torch.mm(dy3, wbl3)
        g_wbl0 = torch.mm(dy0.t(), h0) if ctx.needs_input_grad[3] else None
        g_wbl1 = torch.mm(dy1.t(), h1) if ctx.needs_input_grad[7] else None
        g_wbl2 = torch.mm(dy2.t(), h2) if ctx.needs_input_grad[11] else None
        g_wbl3 = torch.mm(dy3.t(), h3) if ctx.needs_input_grad[15] else None
        dh_cat = torch.cat((dh0, dh1, dh2, dh3), dim=1)
        if s0 == s1 == s2 == s3:
            if s0 != 1.0:
                dh_cat.mul_(s0)
        else:
            r0, r1, r2 = wa0.shape[0], wa1.shape[0], wa2.shape[0]
            if s0 != 1.0:
                dh_cat[:, :r0].mul_(s0)
            if s1 != 1.0:
                dh_cat[:, r0 : r0 + r1].mul_(s1)
            if s2 != 1.0:
                dh_cat[:, r0 + r1 : r0 + r1 + r2].mul_(s2)
            if s3 != 1.0:
                dh_cat[:, r0 + r1 + r2 :].mul_(s3)
        if any(ctx.needs_input_grad[i] for i in (2, 6, 10, 14)):
            g_wa_cat = torch.mm(dh_cat.t(), x_2d)
            r0, r1, r2 = wa0.shape[0], wa1.shape[0], wa2.shape[0]
            g_wa0 = g_wa_cat[:r0] if ctx.needs_input_grad[2] else None
            g_wa1 = g_wa_cat[r0 : r0 + r1] if ctx.needs_input_grad[6] else None
            g_wa2 = g_wa_cat[r0 + r1 : r0 + r1 + r2] if ctx.needs_input_grad[10] else None
            g_wa3 = g_wa_cat[r0 + r1 + r2 :] if ctx.needs_input_grad[14] else None
        else:
            g_wa0 = g_wa1 = g_wa2 = g_wa3 = None
        grad_x = None
        if ctx.needs_input_grad[0]:
            grad_x = torch.mm(dy0, wb0)
            torch.addmm(grad_x, dy1, wb1, beta=1.0, alpha=1.0, out=grad_x)
            torch.addmm(grad_x, dy2, wb2, beta=1.0, alpha=1.0, out=grad_x)
            torch.addmm(grad_x, dy3, wb3, beta=1.0, alpha=1.0, out=grad_x)
            torch.addmm(grad_x, dh_cat, torch.cat((wa0, wa1, wa2, wa3), dim=0), beta=1.0, alpha=1.0, out=grad_x)
            grad_x = grad_x.view(ctx.orig_shape)
        return (
            grad_x,
            None,
            g_wa0,
            g_wbl0,
            None,
            None,
            g_wa1,
            g_wbl1,
            None,
            None,
            g_wa2,
            g_wbl2,
            None,
            None,
            g_wa3,
            g_wbl3,
            None,
        )


def _extract_frozen_lora_with_drop(
    mod: torch.nn.Module, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float] | None:
    """Return ``(w_base, w_a, w_b, scaling, dropout_p)`` for a single-adapter biasless frozen-base PEFT LoRA."""
    if not (hasattr(mod, "base_layer") and hasattr(mod, "lora_A") and hasattr(mod, "active_adapters")):
        return None
    if mod.merged or mod.disable_adapters or len(mod.active_adapters) != 1:
        return None
    if mod._forward_hooks or mod._forward_pre_hooks:
        return None
    base = mod.base_layer
    if (
        type(base) is not torch.nn.Linear
        or base.bias is not None
        or base._forward_hooks
        or base._forward_pre_hooks
        or base.weight.requires_grad
    ):
        return None
    adapter = mod.active_adapters[0]
    if adapter not in mod.lora_A or getattr(mod, "use_dora", {}).get(adapter, False):
        return None
    drop = mod.lora_dropout[adapter]
    if isinstance(drop, torch.nn.Identity):
        drop_p = 0.0
    elif isinstance(drop, torch.nn.Dropout):
        drop_p = float(drop.p) if (drop.training and drop.p > 0.0) else 0.0
        if drop_p >= 1.0:
            return None
    else:
        return None
    ma, mb = mod.lora_A[adapter], mod.lora_B[adapter]
    if type(ma) is not torch.nn.Linear or type(mb) is not torch.nn.Linear or ma.bias is not None or mb.bias is not None:
        return None
    w_base, w_a, w_b = base.weight, ma.weight, mb.weight
    if not (
        type(w_base.data) is torch.Tensor
        and type(w_a.data) is torch.Tensor
        and type(w_b.data) is torch.Tensor
        and w_base.dtype == w_a.dtype == w_b.dtype == dtype
    ):
        return None
    if torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") != dtype:
        return None
    sc = mod.scaling[adapter]
    if isinstance(sc, torch.Tensor):
        return None
    return w_base, w_a, w_b, float(sc), drop_p


def _extract_no_drop_lora(mod: torch.nn.Module, dtype: torch.dtype):
    if not (hasattr(mod, "base_layer") and hasattr(mod, "lora_A") and hasattr(mod, "active_adapters")):
        return None
    if mod.merged or mod.disable_adapters or len(mod.active_adapters) != 1:
        return None
    base = mod.base_layer
    if (
        type(base) is not torch.nn.Linear
        or base.bias is not None
        or base.weight.requires_grad
        or base._forward_hooks
        or base._forward_pre_hooks
    ):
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
    wb, wa, wbl = base.weight, ma.weight, mb.weight
    if not (
        wb.is_cuda
        and wa.is_cuda
        and wbl.is_cuda
        and type(wb.data) is torch.Tensor
        and type(wa.data) is torch.Tensor
        and type(wbl.data) is torch.Tensor
    ):
        return None
    if not (wb.dtype == wa.dtype == wbl.dtype == dtype):
        return None
    sc = mod.scaling[adapter]
    if isinstance(sc, torch.Tensor):
        return None
    return (wb, wa, wbl, float(sc))


def try_fused_dual_lora(x: torch.Tensor, mod0: torch.nn.Module, mod1: torch.nn.Module):
    """Run two shared-input frozen-base LoRA linear modules in one fused op, or return ``None``."""
    if not (fused_lora_enabled() and x.is_cuda and type(x.data) is torch.Tensor):
        return None
    if torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") != x.dtype:
        return None
    p0 = _extract_no_drop_lora(mod0, x.dtype)
    p1 = _extract_no_drop_lora(mod1, x.dtype)
    if p0 is None or p1 is None:
        return None
    return _FusedDualFrozenLoRA.apply(x, *p0, *p1)


def try_fused_quad_lora(
    x: torch.Tensor, mod0: torch.nn.Module, mod1: torch.nn.Module, mod2: torch.nn.Module, mod3: torch.nn.Module
):
    """Run four shared-input frozen-base LoRA linear modules in one fused op, or return ``None``."""
    if not (fused_lora_enabled() and x.is_cuda and type(x.data) is torch.Tensor):
        return None
    if torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") != x.dtype:
        return None
    ps = []
    for mod in (mod0, mod1, mod2, mod3):
        p = _extract_no_drop_lora(mod, x.dtype)
        if p is None:
            return None
        ps.extend(p)
    return _FusedQuadFrozenLoRA.apply(x, *ps)


def try_fused_swiglu_lora_down(gate: torch.Tensor, up: torch.Tensor, down_mod: torch.nn.Module):
    """Run ``down_mod(silu(gate) * up)`` for frozen-base LoRA without saving the intermediate SwiGLU activation."""
    if not (fused_lora_enabled() and gate.is_cuda and type(gate.data) is torch.Tensor):
        return None
    if torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") != gate.dtype:
        return None
    p = _extract_no_drop_lora(down_mod, gate.dtype)
    if p is None:
        return None
    return _FusedSwiGLUFrozenLoRADown.apply(gate, up, *p)


def try_fused_sigmoid_mul_lora_out(x: torch.Tensor, gate: torch.Tensor, o_mod: torch.nn.Module):
    """Run ``o_mod(x * sigmoid(gate))`` for frozen-base LoRA without saving the gated attention output."""
    if not (fused_lora_enabled() and x.is_cuda and type(x.data) is torch.Tensor):
        return None
    if torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") != x.dtype:
        return None
    p = _extract_no_drop_lora(o_mod, x.dtype)
    if p is None:
        return None
    return _FusedSigmoidMulFrozenLoRAOut.apply(x, gate, *p)


# ---------------------------------------------------------------------------
# Zero-byte 4-wide Philox LoRA dropout and zero-save ReLU2 FrozenLoRA MLP
# ---------------------------------------------------------------------------


_graph_seeds: ContextVar = ContextVar("graph_seeds", default=None)


def _draw_philox_seed() -> int | torch.Tensor:
    """Sync-free deterministic CPU seed (preserved across checkpoint recompute by ``preserve_rng_state``)."""
    seeds = _graph_seeds.get()
    if seeds is not None:
        return next(seeds)
    return int(torch.randint(0, (1 << 62) - 1, (1,), dtype=torch.int64).item())


def _dropout_thresh_u32(p: float) -> int:
    return int(round(p * 4294967296.0))


@triton.jit
def _philox_keep_mask_4x(seed, base_offset, thresh_u32, BLOCK: tl.constexpr):
    """Generate ``BLOCK`` uniform keep-mask booleans via 1x 7-round ``tl.randint4x`` per 4 elements."""
    g = (base_offset // 4) + tl.arange(0, BLOCK // 4)
    if seed.dtype.is_ptr():
        seed = tl.load(seed)
    r0, r1, r2, r3 = tl.randint4x(seed, g, n_rounds=7)
    packed = tl.reshape(tl.join(tl.join(r0, r2), tl.join(r1, r3)), (BLOCK,))
    return packed.to(tl.uint32, bitcast=True) >= thresh_u32.to(tl.uint32)


@triton.jit(do_not_specialize=["n_elements", "seed", "thresh_u32", "inv_keep"])
def _philox_dropout_out_kernel(src_ptr, dst_ptr, n_elements, seed, thresh_u32, inv_keep, BLOCK: tl.constexpr):
    base = tl.program_id(0).to(tl.int64) * BLOCK
    offs = base + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(src_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    keep = _philox_keep_mask_4x(seed, base, thresh_u32, BLOCK)
    out = tl.where(keep, x * inv_keep, 0.0)
    tl.store(dst_ptr + offs, out.to(dst_ptr.dtype.element_ty), mask=mask)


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


@triton.jit(do_not_specialize=["n_elements", "seed", "thresh_u32", "inv_keep"])
def _relu2_fwd_philox_kernel(
    pre_ptr,
    post_ptr,
    post_drop_ptr,
    n_elements,
    seed,
    thresh_u32,
    inv_keep,
    HAS_DROP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Fused ``post = relu(pre)^2`` and optional Philox dropout in one bf16 pass (zero fp32 temporary)."""
    base = tl.program_id(0).to(tl.int64) * BLOCK
    offs = base + tl.arange(0, BLOCK)
    mask = offs < n_elements
    pre = tl.load(pre_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    r = tl.maximum(pre, 0.0)
    post = r * r
    out_ty: tl.constexpr = post_ptr.dtype.element_ty
    tl.store(post_ptr + offs, post.to(out_ty), mask=mask)
    if HAS_DROP:
        keep = _philox_keep_mask_4x(seed, base, thresh_u32, BLOCK)
        pd = tl.where(keep, post * inv_keep, 0.0)
        tl.store(post_drop_ptr + offs, pd.to(out_ty), mask=mask)


@triton.jit(do_not_specialize=["n_elements", "seed", "thresh_u32", "inv_keep"])
def _relu2_bwd_recomp_lora_kernel(
    pre_ptr,
    dpost_ptr,
    dpre_ptr,
    post_out_ptr,
    n_elements,
    seed,
    thresh_u32,
    inv_keep,
    HAS_DROP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    base = tl.program_id(0).to(tl.int64) * BLOCK
    offs = base + tl.arange(0, BLOCK)
    mask = offs < n_elements
    pre = tl.load(pre_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dp = tl.load(dpost_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    r = tl.maximum(pre, 0.0)
    dpre = dp * (2.0 * r)
    post = r * r
    if HAS_DROP:
        keep = _philox_keep_mask_4x(seed, base, thresh_u32, BLOCK)
        post = tl.where(keep, post * inv_keep, 0.0)
    out_ty: tl.constexpr = dpre_ptr.dtype.element_ty
    tl.store(dpre_ptr + offs, dpre.to(out_ty), mask=mask)
    tl.store(post_out_ptr + offs, post.to(out_ty), mask=mask)


def philox_dropout(x: torch.Tensor, p: float, seed: int) -> torch.Tensor:
    """Apply stateless 4-wide Philox dropout without allocating a saved boolean mask."""
    if p <= 0.0 or x.numel() == 0:
        return x
    xc = x if x.is_contiguous() else x.contiguous()
    out = torch.empty_like(xc)
    n = xc.numel()
    _philox_dropout_out_kernel[(triton.cdiv(n, 1024),)](
        xc, out, n, seed, _dropout_thresh_u32(p), float(1.0 / (1.0 - p)), BLOCK=1024, num_warps=8
    )
    return out


def add_philox_dropout_inplace_(dst: torch.Tensor, src: torch.Tensor, p: float, seed: int) -> torch.Tensor:
    """Compute ``dst += philox_dropout(src, p, seed)`` in place without materializing a dropped copy."""
    n = dst.numel()
    if n == 0:
        return dst
    if p <= 0.0:
        return dst.add_(src)
    _add_philox_dropout_kernel[(triton.cdiv(n, 1024),)](
        dst, src, n, seed, _dropout_thresh_u32(p), float(1.0 / (1.0 - p)), BLOCK=1024, num_warps=8
    )
    return dst


@triton.jit(do_not_specialize=["M", "seed", "thresh_u32", "inv_keep", "scaling"])
def _dense_philox_lora_a_fwd_kernel(
    x_ptr, wa_ptr, h_ptr, M, K: tl.constexpr, R: tl.constexpr,
    sx_m, swa_r, sh_m, seed, thresh_u32, inv_keep, scaling,
    HAS_DROP: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr, BR: tl.constexpr,
):
    pm = tl.program_id(0)
    rm = pm * BM + tl.arange(0, BM)
    mm = rm < M
    rr = tl.arange(0, BR)
    mr = rr < R
    acc = tl.zeros((BM, BR), dtype=tl.float32)
    x_ty: tl.constexpr = x_ptr.dtype.element_ty
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        mk = rk < K
        x = tl.load(x_ptr + rm[:, None].to(tl.int64) * sx_m + rk[None, :], mask=mm[:, None] & mk[None, :], other=0.0)
        if HAS_DROP:
            g = (rm[:, None].to(tl.int64) * (K // 4)) + (k0 // 4) + tl.arange(0, BK // 4)[None, :]
            r0, r1, r2, r3 = tl.randint4x(seed, g, n_rounds=7)
            packed = tl.reshape(tl.join(tl.join(r0, r2), tl.join(r1, r3)), (BM, BK))
            keep = packed.to(tl.uint32, bitcast=True) >= thresh_u32.to(tl.uint32)
            x = tl.where(keep, x.to(tl.float32) * inv_keep, 0.0).to(x_ty)
        wa = tl.load(wa_ptr + rr[:, None].to(tl.int64) * swa_r + rk[None, :], mask=mr[:, None] & mk[None, :], other=0.0)
        acc += tl.dot(x, tl.trans(wa), out_dtype=tl.float32)
    out = (acc.to(x_ty).to(tl.float32) * scaling).to(h_ptr.dtype.element_ty)
    tl.store(h_ptr + rm[:, None].to(tl.int64) * sh_m + rr[None, :], out, mask=mm[:, None] & mr[None, :])


@triton.jit(do_not_specialize=["M", "seed", "thresh_u32", "inv_keep"])
def _dense_philox_lora_dwa_kernel(
    dh_ptr, x_ptr, part_ptr, M, K: tl.constexpr, R: tl.constexpr,
    sdh_m, sx_m, sp_s, sp_r, seed, thresh_u32, inv_keep,
    HAS_DROP: tl.constexpr, SPLIT_M: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr, BR: tl.constexpr,
):
    pk = tl.program_id(0)
    ps = tl.program_id(1)
    k0 = pk * BK
    rk = k0 + tl.arange(0, BK)
    mk = rk < K
    rr = tl.arange(0, BR)
    mr = rr < R
    rows_per_split = tl.cdiv(M, SPLIT_M)
    m_start = ps * rows_per_split
    m_end = tl.minimum(m_start + rows_per_split, M)
    acc = tl.zeros((BR, BK), dtype=tl.float32)
    x_ty: tl.constexpr = x_ptr.dtype.element_ty
    for m0 in range(m_start, m_end, BM):
        rm = m0 + tl.arange(0, BM)
        mm = rm < m_end
        dh = tl.load(dh_ptr + rm[:, None].to(tl.int64) * sdh_m + rr[None, :], mask=mm[:, None] & mr[None, :], other=0.0)
        x = tl.load(x_ptr + rm[:, None].to(tl.int64) * sx_m + rk[None, :], mask=mm[:, None] & mk[None, :], other=0.0)
        if HAS_DROP:
            g = (rm[:, None].to(tl.int64) * (K // 4)) + (k0 // 4) + tl.arange(0, BK // 4)[None, :]
            r0, r1, r2, r3 = tl.randint4x(seed, g, n_rounds=7)
            packed = tl.reshape(tl.join(tl.join(r0, r2), tl.join(r1, r3)), (BM, BK))
            keep = packed.to(tl.uint32, bitcast=True) >= thresh_u32.to(tl.uint32)
            x = tl.where(keep, x.to(tl.float32) * inv_keep, 0.0).to(x_ty)
        acc += tl.dot(tl.trans(dh), x, out_dtype=tl.float32)
    tl.store(
        part_ptr + ps.to(tl.int64) * sp_s + rr[:, None].to(tl.int64) * sp_r + rk[None, :],
        acc,
        mask=mr[:, None] & mk[None, :],
    )


@triton.jit(do_not_specialize=["M", "seed", "thresh_u32", "inv_keep"])
def _dense_dx_lora_philox_kernel(
    dx_ptr, dh_ptr, wa_ptr, M, N: tl.constexpr, R: tl.constexpr,
    sdx_m, sdh_m, sw_r, seed, thresh_u32, inv_keep,
    HAS_DROP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BR: tl.constexpr,
):
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    n0 = pn * BN
    rn = n0 + tl.arange(0, BN)
    mm = rm < M
    mn = rn < N
    rr = tl.arange(0, BR)
    mr = rr < R
    dh = tl.load(dh_ptr + rm[:, None].to(tl.int64) * sdh_m + rr[None, :], mask=mm[:, None] & mr[None, :], other=0.0)
    wa = tl.load(wa_ptr + rr[:, None].to(tl.int64) * sw_r + rn[None, :], mask=mr[:, None] & mn[None, :], other=0.0)
    dp = tl.dot(dh, wa, out_dtype=tl.float32).to(dx_ptr.dtype.element_ty).to(tl.float32)
    if HAS_DROP:
        g = (rm[:, None].to(tl.int64) * (N // 4)) + (n0 // 4) + tl.arange(0, BN // 4)[None, :]
        r0, r1, r2, r3 = tl.randint4x(seed, g, n_rounds=7)
        packed = tl.reshape(tl.join(tl.join(r0, r2), tl.join(r1, r3)), (BM, BN))
        keep = packed.to(tl.uint32, bitcast=True) >= thresh_u32.to(tl.uint32)
        dp = tl.where(keep, dp * inv_keep, 0.0)
    mask2 = mm[:, None] & mn[None, :]
    ptrs = dx_ptr + rm[:, None].to(tl.int64) * sdx_m + rn[None, :]
    cur = tl.load(ptrs, mask=mask2, other=0.0).to(tl.float32)
    tl.store(ptrs, (cur + dp).to(dx_ptr.dtype.element_ty), mask=mask2)


def fused_philox_lora_a_fwd(x_2d: torch.Tensor, w_a: torch.Tensor, p: float, seed: int, scaling: float) -> torch.Tensor:
    M, K = x_2d.shape
    R = w_a.shape[0]
    if M < 8192 or R > 64 or (K % 4) != 0 or not x_2d.is_cuda or x_2d.dtype != torch.bfloat16:
        x_tmp = philox_dropout(x_2d, p, seed)
        h = torch.mm(x_tmp, w_a.t())
        if scaling != 1.0:
            h.mul_(scaling)
        return h
    xc = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
    wac = w_a if w_a.is_contiguous() else w_a.contiguous()
    h = torch.empty((M, R), device=xc.device, dtype=xc.dtype)
    br = max(16, triton.next_power_of_2(R))
    bm = 64
    _dense_philox_lora_a_fwd_kernel[(triton.cdiv(M, bm),)](
        xc, wac, h, M, K, R, xc.stride(0), wac.stride(0), h.stride(0),
        seed, _dropout_thresh_u32(p) if p > 0.0 else 0, float(1.0 / (1.0 - p)) if p > 0.0 else 1.0, float(scaling),
        HAS_DROP=p > 0.0, BM=bm, BK=128, BR=br, num_warps=4, num_stages=2,
    )
    return h


def fused_philox_lora_dwa(dh: torch.Tensor, x_2d: torch.Tensor, p: float, seed: int) -> torch.Tensor:
    M, K = x_2d.shape
    R = dh.shape[1]
    if M < 8192 or R > 64 or (K % 4) != 0 or not x_2d.is_cuda or x_2d.dtype != torch.bfloat16:
        x_tmp = philox_dropout(x_2d, p, seed)
        return torch.mm(dh.t(), x_tmp)
    dhc = dh if dh.is_contiguous() else dh.contiguous()
    xc = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
    br = max(16, triton.next_power_of_2(R))
    split_m = 32
    part = torch.empty((split_m, R, K), device=xc.device, dtype=torch.float32)
    _dense_philox_lora_dwa_kernel[(triton.cdiv(K, 128), split_m)](
        dhc, xc, part, M, K, R, dhc.stride(0), xc.stride(0), part.stride(0), part.stride(1),
        seed, _dropout_thresh_u32(p) if p > 0.0 else 0, float(1.0 / (1.0 - p)) if p > 0.0 else 1.0,
        HAS_DROP=p > 0.0, SPLIT_M=split_m, BM=64, BK=128, BR=br, num_warps=4, num_stages=2,
    )
    return part.sum(dim=0, dtype=xc.dtype)


def fused_addmm_philox_dropout_inplace_(dst: torch.Tensor, dh: torch.Tensor, w_a: torch.Tensor, p: float, seed: int) -> torch.Tensor:
    M, N = dst.shape
    R = dh.shape[1]
    if M < 8192 or R > 64 or (N % 4) != 0 or dst.stride(1) != 1 or not dst.is_cuda or dst.dtype != torch.bfloat16:
        if p > 0.0:
            dx_l = torch.mm(dh, w_a)
            add_philox_dropout_inplace_(dst, dx_l, p, seed)
            return dst
        torch.addmm(dst, dh, w_a, beta=1.0, alpha=1.0, out=dst)
        return dst
    dhc = dh if dh.is_contiguous() else dh.contiguous()
    wac = w_a if w_a.is_contiguous() else w_a.contiguous()
    br = max(16, triton.next_power_of_2(R))
    _dense_dx_lora_philox_kernel[(triton.cdiv(M, 32), triton.cdiv(N, 128))](
        dst, dhc, wac, M, N, R, dst.stride(0), dhc.stride(0), wac.stride(0),
        seed, _dropout_thresh_u32(p) if p > 0.0 else 0, float(1.0 / (1.0 - p)) if p > 0.0 else 1.0,
        HAS_DROP=p > 0.0, BM=32, BN=128, BR=br, num_warps=4, num_stages=2,
    )
    return dst


class _FusedFrozenLoRALinearPhilox(torch.autograd.Function):
    """Frozen-base LoRA linear with zero-byte 4-wide Philox dropout (saves zero ``x_drop``/mask bytes)."""

    @staticmethod
    def forward(ctx, x, w_base, b_base, w_a, w_b, scaling: float, dropout_p: float):
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        seed = _draw_philox_seed() if dropout_p > 0.0 else 0
        out = _nem_base_mm(x_2d, w_base.t()) if b_base is None else torch.addmm(b_base, x_2d, w_base.t())
        if dropout_p > 0.0 and x_2d.shape[0] >= 8192:
            h = fused_philox_lora_a_fwd(x_2d, w_a, dropout_p, seed, scaling)
        else:
            h = torch.mm(philox_dropout(x_2d, dropout_p, seed), w_a.t())
            if scaling != 1.0:
                h.mul_(scaling)
        torch.addmm(out, h, w_b.t(), beta=1.0, alpha=1.0, out=out)
        ctx.save_for_backward(x_2d, h, w_base, w_a, w_b)
        ctx.scaling = scaling
        ctx.dropout_p = dropout_p
        ctx.seed = seed
        ctx.orig_shape = orig_shape
        ctx.b_needs_grad = b_base is not None and b_base.requires_grad
        return out.view(*orig_shape[:-1], w_base.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, h, w_base, w_a, w_b = ctx.saved_tensors
        dy_2d = grad_out.reshape(-1, grad_out.shape[-1])
        if not dy_2d.is_contiguous():
            dy_2d = dy_2d.contiguous()
        scaling = ctx.scaling
        drop_p = ctx.dropout_p
        seed = ctx.seed

        dh = torch.mm(dy_2d, w_b)
        if scaling != 1.0:
            dh.mul_(scaling)
        grad_w_b = torch.mm(dy_2d.t(), h) if ctx.needs_input_grad[4] else None

        grad_w_a = None
        if ctx.needs_input_grad[3]:
            if drop_p > 0.0 and x_2d.shape[0] >= 8192:
                grad_w_a = fused_philox_lora_dwa(dh, x_2d, drop_p, seed)
            else:
                grad_w_a = torch.mm(dh.t(), philox_dropout(x_2d, drop_p, seed))

        grad_x = None
        if ctx.needs_input_grad[0]:
            grad_x = _nem_base_mm(dy_2d, w_base)
            if drop_p > 0.0 and x_2d.shape[0] >= 8192:
                fused_addmm_philox_dropout_inplace_(grad_x, dh, w_a, drop_p, seed)
            elif drop_p > 0.0:
                dx_lora = torch.mm(dh, w_a)
                add_philox_dropout_inplace_(grad_x, dx_lora, drop_p, seed)
                del dx_lora
            else:
                torch.addmm(grad_x, dh, w_a, beta=1.0, alpha=1.0, out=grad_x)
            grad_x = grad_x.view(ctx.orig_shape)
        grad_b = dy_2d.sum(dim=0) if ctx.b_needs_grad else None
        return grad_x, None, grad_b, grad_w_a, grad_w_b, None, None


class _FusedRelu2FrozenLoRAMLP(torch.autograd.Function):
    """Zero-save ``down_proj(relu2(up_proj(x)))`` for frozen-base LoRA with 4-wide Philox dropout and elision."""

    @staticmethod
    def forward(ctx, x, wbu, wau, wblu, su: float, du: float, wbd, wad, wbld, sd: float, dd: float, elide_output: bool):
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        seed_u = _draw_philox_seed() if du > 0.0 else 0
        seed_d = _draw_philox_seed() if dd > 0.0 else 0

        pre = _nem_base_mm(x_2d, wbu.t())
        if du > 0.0 and x_2d.shape[0] >= 8192:
            hu = fused_philox_lora_a_fwd(x_2d, wau, du, seed_u, su)
        else:
            hu = torch.mm(philox_dropout(x_2d, du, seed_u), wau.t())
            if su != 1.0:
                hu.mul_(su)
        torch.addmm(pre, hu, wblu.t(), beta=1.0, alpha=1.0, out=pre)

        if elide_output:
            ctx.save_for_backward(x_2d, pre, hu, None, wbu, wau, wblu, wbd, wad, wbld)
            ctx.params = (su, du, seed_u, sd, dd, seed_d)
            ctx.orig_shape = orig_shape
            return torch.zeros((1,), device=x.device, dtype=wbd.dtype).expand(*orig_shape[:-1], wbd.shape[0])

        n = pre.numel()
        post = torch.empty_like(pre)
        post_d = torch.empty_like(pre) if dd > 0.0 else post
        if n > 0:
            _relu2_fwd_philox_kernel[(triton.cdiv(n, 1024),)](
                pre,
                post,
                post_d,
                n,
                seed_d,
                _dropout_thresh_u32(dd),
                float(1.0 / (1.0 - dd)) if dd > 0.0 else 1.0,
                dd > 0.0,
                BLOCK=1024,
                num_warps=8,
            )
        out = _nem_base_mm(post, wbd.t())
        del post
        hd = torch.mm(post_d, wad.t())
        if dd > 0.0:
            del post_d
        if sd != 1.0:
            hd.mul_(sd)
        torch.addmm(out, hd, wbld.t(), beta=1.0, alpha=1.0, out=out)
        ctx.save_for_backward(x_2d, pre, hu, hd, wbu, wau, wblu, wbd, wad, wbld)
        ctx.params = (su, du, seed_u, sd, dd, seed_d)
        ctx.orig_shape = orig_shape
        return out.view(*orig_shape[:-1], wbd.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, pre, hu, hd, wbu, wau, wblu, wbd, wad, wbld = ctx.saved_tensors
        su, du, seed_u, sd, dd, seed_d = ctx.params
        dy_2d = grad_out.reshape(-1, grad_out.shape[-1])
        if not dy_2d.is_contiguous():
            dy_2d = dy_2d.contiguous()

        dhd = torch.mm(dy_2d, wbld)
        if sd != 1.0:
            dhd.mul_(sd)
        if hd is None and ctx.needs_input_grad[8]:
            n = pre.numel()
            post_d = torch.empty_like(pre)
            if n > 0:
                _relu2_fwd_philox_kernel[(triton.cdiv(n, 1024),)](
                    pre,
                    post_d,
                    post_d,
                    n,
                    seed_d,
                    _dropout_thresh_u32(dd),
                    float(1.0 / (1.0 - dd)) if dd > 0.0 else 1.0,
                    dd > 0.0,
                    BLOCK=1024,
                    num_warps=8,
                )
            hd = torch.mm(post_d, wad.t())
            del post_d
            if sd != 1.0:
                hd.mul_(sd)
        g_wbld = torch.mm(dy_2d.t(), hd) if ctx.needs_input_grad[8] else None

        dpost = _nem_base_mm(dy_2d, wbd)
        if dd > 0.0 and x_2d.shape[0] >= 8192:
            fused_addmm_philox_dropout_inplace_(dpost, dhd, wad, dd, seed_d)
        elif dd > 0.0:
            dpost_l = torch.mm(dhd, wad)
            add_philox_dropout_inplace_(dpost, dpost_l, dd, seed_d)
            del dpost_l
        else:
            torch.addmm(dpost, dhd, wad, beta=1.0, alpha=1.0, out=dpost)

        dpre = torch.empty_like(pre)
        n = pre.numel()
        if n > 0:
            _relu2_bwd_recomp_lora_kernel[(triton.cdiv(n, 1024),)](
                pre,
                dpost,
                dpre,
                dpost,
                n,
                seed_d,
                _dropout_thresh_u32(dd),
                float(1.0 / (1.0 - dd)) if dd > 0.0 else 1.0,
                dd > 0.0,
                BLOCK=1024,
                num_warps=8,
            )
        g_wad = torch.mm(dhd.t(), dpost) if ctx.needs_input_grad[7] else None
        del dpost, dhd

        dhu = torch.mm(dpre, wblu)
        if su != 1.0:
            dhu.mul_(su)
        g_wblu = torch.mm(dpre.t(), hu) if ctx.needs_input_grad[3] else None
        g_wau = None
        if ctx.needs_input_grad[2]:
            if du > 0.0 and x_2d.shape[0] >= 8192:
                g_wau = fused_philox_lora_dwa(dhu, x_2d, du, seed_u)
            else:
                g_wau = torch.mm(dhu.t(), philox_dropout(x_2d, du, seed_u))

        grad_x = None
        if ctx.needs_input_grad[0]:
            grad_x = _nem_base_mm(dpre, wbu)
            if du > 0.0 and x_2d.shape[0] >= 8192:
                fused_addmm_philox_dropout_inplace_(grad_x, dhu, wau, du, seed_u)
            elif du > 0.0:
                dx_l = torch.mm(dhu, wau)
                add_philox_dropout_inplace_(grad_x, dx_l, du, seed_u)
                del dx_l
            else:
                torch.addmm(grad_x, dhu, wau, beta=1.0, alpha=1.0, out=grad_x)
            grad_x = grad_x.view(ctx.orig_shape)
        return grad_x, None, g_wau, g_wblu, None, None, None, g_wad, g_wbld, None, None, None


def try_fused_relu2_lora_mlp(
    x: torch.Tensor, up_mod: torch.nn.Module, down_mod: torch.nn.Module, *, elide_output: bool = False
) -> torch.Tensor | None:
    """Run ``down_mod(relu2(up_mod(x)))`` for frozen-base LoRA without saving ``postact`` or dropout masks."""
    if not (fused_lora_enabled() and x.is_cuda and x.dtype in (torch.bfloat16, torch.float16)):
        return None
    pu = _extract_frozen_lora_with_drop(up_mod, x.dtype)
    pd = _extract_frozen_lora_with_drop(down_mod, x.dtype)
    if pu is None or pd is None:
        return None
    if (pu[4] > 0.0 or pd[4] > 0.0) and (x.numel() // max(1, x.shape[-1])) < 4096:
        return None
    return _FusedRelu2FrozenLoRAMLP.apply(
        x, pu[0], pu[1], pu[2], pu[3], pu[4], pd[0], pd[1], pd[2], pd[3], pd[4], bool(elide_output)
    )
