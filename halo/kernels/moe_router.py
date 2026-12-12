"""Fused Triton sigmoid top-k router for group-limited MoE layers with ``n_group == 1`` (e.g. Nemotron-H)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_flag


def fused_moe_router_enabled() -> bool:
    """Whether the fused Triton sigmoid top-k MoE router kernel is enabled."""
    return env_flag("HALO_FUSED_MOE_ROUTER", True)


def supports_fp32_out_linear(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether ``x @ weight.T`` can run on bf16 tensor cores with fp32 accumulation (2-term split for fp32)."""
    return (
        x.is_cuda
        and weight.is_cuda
        and x.ndim == 2
        and weight.ndim == 2
        and x.dtype == torch.bfloat16
        and weight.dtype in (torch.bfloat16, torch.float32)
        and x.shape[0] > 0
        and x.shape[1] % 8 == 0
        and weight.shape[0] % 8 == 0
    )


class _FP32OutLinear(torch.autograd.Function):
    """``F.linear(x.float(), weight.float())`` on bf16 tensor cores with fp32 accumulation, avoiding SIMT fp32 GEMMs
    and the ``x.float()`` activation copy while matching fp32 router logits and gradients via 2-term bf16 splitting."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        x_c = x.contiguous()
        w_c = weight.contiguous()
        if w_c.dtype == torch.bfloat16:
            out = torch.mm(x_c, w_c.t(), out_dtype=torch.float32)
        else:
            w_hi = w_c.to(torch.bfloat16)
            w_lo = (w_c - w_hi.float()).to(torch.bfloat16)
            out = torch.mm(x_c, w_hi.t(), out_dtype=torch.float32)
            torch.addmm(out, x_c, w_lo.t(), out_dtype=torch.float32, out=out)
        ctx.save_for_backward(x_c, w_c)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, w_c = ctx.saved_tensors
        g_fp32 = grad_out.float() if grad_out.dtype != torch.float32 else grad_out
        g_hi = g_fp32.to(torch.bfloat16).contiguous()
        g_lo = (g_fp32 - g_hi.float()).to(torch.bfloat16).contiguous()
        grad_x = None
        if ctx.needs_input_grad[0]:
            if w_c.dtype == torch.bfloat16:
                gx = torch.mm(g_hi, w_c, out_dtype=torch.float32)
                torch.addmm(gx, g_lo, w_c, out_dtype=torch.float32, out=gx)
            else:
                w_hi = w_c.to(torch.bfloat16)
                w_lo = (w_c - w_hi.float()).to(torch.bfloat16)
                gx = torch.mm(g_hi, w_hi, out_dtype=torch.float32)
                torch.addmm(gx, g_hi, w_lo, out_dtype=torch.float32, out=gx)
                torch.addmm(gx, g_lo, w_hi, out_dtype=torch.float32, out=gx)
            grad_x = gx.to(x_c.dtype)
        grad_w = None
        if ctx.needs_input_grad[1]:
            gw = torch.mm(g_hi.t(), x_c, out_dtype=torch.float32)
            torch.addmm(gw, g_lo.t(), x_c, out_dtype=torch.float32, out=gw)
            grad_w = gw.to(w_c.dtype)
        return grad_x, grad_w


def fp32_out_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Compute ``F.linear(x.float(), weight.float())`` on bf16 tensor cores with fp32 accumulation."""
    return _FP32OutLinear.apply(x, weight)


def supports_fused_sigmoid_topk(logits: torch.Tensor, top_k: int, bias: torch.Tensor | None = None) -> bool:
    """Whether ``logits``, ``top_k`` and optional 1-D ``bias`` fit the register-resident fused router kernel."""
    if not (
        logits.is_cuda
        and logits.ndim == 2
        and logits.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and 1 <= top_k <= 16
        and top_k <= logits.shape[1] <= 256
    ):
        return False
    return bias is None or (bias.is_cuda and bias.ndim == 1 and bias.shape[0] == logits.shape[1])


@triton.jit(do_not_specialize=["n_tokens"])
def _sigmoid_topk_fwd_kernel(
    logits_ptr,
    bias_ptr,
    out_idx_ptr,
    out_weights_ptr,
    out_raw_ptr,
    n_tokens,
    stride_l_t,
    stride_l_e,
    scale,
    norm_eps,
    E: tl.constexpr,
    BLOCK_E: tl.constexpr,
    TOP_K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    NORM_TOPK: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs_t = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    mask_t = offs_t < n_tokens
    offs_e = tl.arange(0, BLOCK_E)
    mask_e = offs_e < E

    logits = tl.load(
        logits_ptr + offs_t[:, None] * stride_l_t + offs_e[None, :] * stride_l_e,
        mask=mask_t[:, None] & mask_e[None, :],
        other=-float("inf"),
    ).to(tl.float32)
    scores = tl.where(mask_e[None, :], tl.sigmoid(logits), 0.0)

    if HAS_BIAS:
        bias = tl.load(bias_ptr + offs_e, mask=mask_e, other=0.0).to(tl.float32)
        sel = tl.where(mask_e[None, :], scores + bias[None, :], -float("inf"))
    else:
        sel = tl.where(mask_e[None, :], scores, -float("inf"))

    # Iterative argmax over register-resident [BLOCK_T, BLOCK_E] tile (TOP_K <= 16).
    w_sum = tl.zeros((BLOCK_T,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        idx = tl.argmax(sel, axis=1)
        is_pick = offs_e[None, :] == idx[:, None]
        raw_w = tl.sum(tl.where(is_pick, scores, 0.0), axis=1)
        sel = tl.where(is_pick, -float("inf"), sel)
        tl.store(out_idx_ptr + offs_t * TOP_K + k, idx.to(tl.int64), mask=mask_t)
        tl.store(out_raw_ptr + offs_t * TOP_K + k, raw_w, mask=mask_t)
        w_sum += raw_w

    inv_denom = scale / (w_sum + norm_eps) if NORM_TOPK else tl.full((BLOCK_T,), scale, dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        raw_w = tl.load(out_raw_ptr + offs_t * TOP_K + k, mask=mask_t, other=0.0)
        tl.store(out_weights_ptr + offs_t * TOP_K + k, raw_w * inv_denom, mask=mask_t)


@triton.jit(do_not_specialize=["n_tokens"])
def _sigmoid_topk_bwd_kernel(
    grad_w_ptr,
    idx_ptr,
    raw_ptr,
    grad_logits_ptr,
    n_tokens,
    stride_gw_t,
    stride_gl_t,
    scale,
    norm_eps,
    E: tl.constexpr,
    BLOCK_E: tl.constexpr,
    TOP_K: tl.constexpr,
    NORM_TOPK: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs_t = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    mask_t = offs_t < n_tokens
    offs_e = tl.arange(0, BLOCK_E)
    mask_e = offs_e < E

    w_sum = tl.zeros((BLOCK_T,), dtype=tl.float32)
    dot_gs = tl.zeros((BLOCK_T,), dtype=tl.float32)
    if NORM_TOPK:
        for k in tl.static_range(TOP_K):
            s = tl.load(raw_ptr + offs_t * TOP_K + k, mask=mask_t, other=0.0)
            g = tl.load(grad_w_ptr + offs_t * stride_gw_t + k, mask=mask_t, other=0.0).to(tl.float32)
            w_sum += s
            dot_gs += g * s
        inv_denom = 1.0 / (w_sum + norm_eps)
        dot_gy = (scale * inv_denom) * dot_gs
    else:
        inv_denom = tl.zeros((BLOCK_T,), dtype=tl.float32)
        dot_gy = tl.zeros((BLOCK_T,), dtype=tl.float32)

    grad_tile = tl.zeros((BLOCK_T, BLOCK_E), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        idx = tl.load(idx_ptr + offs_t * TOP_K + k, mask=mask_t, other=-1)
        s = tl.load(raw_ptr + offs_t * TOP_K + k, mask=mask_t, other=0.0)
        g = tl.load(grad_w_ptr + offs_t * stride_gw_t + k, mask=mask_t, other=0.0).to(tl.float32)
        ds = (scale * g - dot_gy) * inv_denom if NORM_TOPK else scale * g
        dz = ds * s * (1.0 - s)
        grad_tile += tl.where(offs_e[None, :] == idx[:, None], dz[:, None], 0.0)

    out_ty: tl.constexpr = grad_logits_ptr.dtype.element_ty
    tl.store(
        grad_logits_ptr + offs_t[:, None] * stride_gl_t + offs_e[None, :],
        grad_tile.to(out_ty),
        mask=mask_t[:, None] & mask_e[None, :],
    )


class _FusedSigmoidTopKRouter(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        logits: torch.Tensor,
        bias: torch.Tensor | None,
        top_k: int,
        norm_topk_prob: bool,
        routed_scaling_factor: float,
        norm_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_tokens, num_experts = logits.shape
        device = logits.device
        out_idx = torch.empty((n_tokens, top_k), device=device, dtype=torch.int64)
        out_weights = torch.empty((n_tokens, top_k), device=device, dtype=torch.float32)
        out_raw = torch.empty((n_tokens, top_k), device=device, dtype=torch.float32)
        if n_tokens > 0:
            block_e = max(16, triton.next_power_of_2(num_experts))
            block_t = 32 if block_e <= 128 else 16
            has_bias = bias is not None
            bias_arg = bias.contiguous() if has_bias else logits
            _sigmoid_topk_fwd_kernel[(triton.cdiv(n_tokens, block_t),)](
                logits,
                bias_arg,
                out_idx,
                out_weights,
                out_raw,
                n_tokens,
                logits.stride(0),
                logits.stride(1),
                float(routed_scaling_factor),
                float(norm_eps),
                num_experts,
                block_e,
                top_k,
                has_bias,
                norm_topk_prob,
                block_t,
                num_warps=4,
            )
        ctx.save_for_backward(out_idx, out_raw)
        ctx.logits_shape = logits.shape
        ctx.logits_dtype = logits.dtype
        ctx.top_k = top_k
        ctx.norm_topk_prob = norm_topk_prob
        ctx.scale = float(routed_scaling_factor)
        ctx.norm_eps = float(norm_eps)
        ctx.mark_non_differentiable(out_idx)
        return out_idx, out_weights

    @staticmethod
    def backward(ctx, _grad_idx, grad_weights: torch.Tensor):
        out_idx, out_raw = ctx.saved_tensors
        n_tokens, num_experts = ctx.logits_shape
        grad_logits = torch.empty((n_tokens, num_experts), device=grad_weights.device, dtype=ctx.logits_dtype)
        if n_tokens > 0:
            gw = grad_weights.contiguous()
            block_e = max(16, triton.next_power_of_2(num_experts))
            block_t = 32 if block_e <= 128 else 16
            _sigmoid_topk_bwd_kernel[(triton.cdiv(n_tokens, block_t),)](
                gw,
                out_idx,
                out_raw,
                grad_logits,
                n_tokens,
                gw.stride(0),
                grad_logits.stride(0),
                ctx.scale,
                ctx.norm_eps,
                num_experts,
                block_e,
                ctx.top_k,
                ctx.norm_topk_prob,
                block_t,
                num_warps=4,
            )
        return grad_logits, None, None, None, None, None


class _FusedSigmoidTopKRouterWithRaw(torch.autograd.Function):
    """Same as ``_FusedSigmoidTopKRouter`` while also returning detached ``out_raw`` for checkpoint-recompute replay."""

    @staticmethod
    def forward(
        ctx,
        logits: torch.Tensor,
        bias: torch.Tensor | None,
        top_k: int,
        norm_topk_prob: bool,
        routed_scaling_factor: float,
        norm_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_tokens, num_experts = logits.shape
        device = logits.device
        out_idx = torch.empty((n_tokens, top_k), device=device, dtype=torch.int64)
        out_weights = torch.empty((n_tokens, top_k), device=device, dtype=torch.float32)
        out_raw = torch.empty((n_tokens, top_k), device=device, dtype=torch.float32)
        if n_tokens > 0:
            block_e = max(16, triton.next_power_of_2(num_experts))
            block_t = 32 if block_e <= 128 else 16
            has_bias = bias is not None
            bias_arg = bias.contiguous() if has_bias else logits
            _sigmoid_topk_fwd_kernel[(triton.cdiv(n_tokens, block_t),)](
                logits,
                bias_arg,
                out_idx,
                out_weights,
                out_raw,
                n_tokens,
                logits.stride(0),
                logits.stride(1),
                float(routed_scaling_factor),
                float(norm_eps),
                num_experts,
                block_e,
                top_k,
                has_bias,
                norm_topk_prob,
                block_t,
                num_warps=4,
            )
        ctx.save_for_backward(out_idx, out_raw)
        ctx.logits_shape = logits.shape
        ctx.logits_dtype = logits.dtype
        ctx.top_k = top_k
        ctx.norm_topk_prob = norm_topk_prob
        ctx.scale = float(routed_scaling_factor)
        ctx.norm_eps = float(norm_eps)
        ctx.mark_non_differentiable(out_idx, out_raw)
        return out_idx, out_weights, out_raw

    @staticmethod
    def backward(ctx, _grad_idx, grad_weights: torch.Tensor, _grad_raw):
        return _FusedSigmoidTopKRouter.backward(ctx, _grad_idx, grad_weights)


class _ReplaySigmoidTopKRouter(torch.autograd.Function):
    """Replays cached ``(idx, raw, weights)`` during checkpoint recomputation, skipping both fp32 GEMM and top-k."""

    @staticmethod
    def forward(
        ctx,
        flat: torch.Tensor,
        gate_w: torch.Tensor,
        idx: torch.Tensor,
        raw: torch.Tensor,
        weights: torch.Tensor,
        num_experts: int,
        top_k: int,
        norm_topk_prob: bool,
        routed_scaling_factor: float,
        norm_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.save_for_backward(flat.contiguous(), gate_w.contiguous(), idx, raw)
        ctx.num_experts = num_experts
        ctx.top_k = top_k
        ctx.norm_topk_prob = norm_topk_prob
        ctx.scale = float(routed_scaling_factor)
        ctx.norm_eps = float(norm_eps)
        ctx.mark_non_differentiable(idx)
        return idx, weights.clone()

    @staticmethod
    def backward(ctx, _grad_idx, grad_weights: torch.Tensor):
        flat, gate_w, idx, raw = ctx.saved_tensors
        n_tokens = flat.shape[0]
        num_experts = ctx.num_experts
        grad_logits = torch.empty((n_tokens, num_experts), device=flat.device, dtype=torch.float32)
        if n_tokens > 0:
            gw_c = grad_weights.contiguous()
            block_e = max(16, triton.next_power_of_2(num_experts))
            block_t = 32 if block_e <= 128 else 16
            _sigmoid_topk_bwd_kernel[(triton.cdiv(n_tokens, block_t),)](
                gw_c,
                idx,
                raw,
                grad_logits,
                n_tokens,
                gw_c.stride(0),
                grad_logits.stride(0),
                ctx.scale,
                ctx.norm_eps,
                num_experts,
                block_e,
                ctx.top_k,
                ctx.norm_topk_prob,
                block_t,
                num_warps=4,
            )
        g_hi = grad_logits.to(torch.bfloat16).contiguous()
        g_lo = (grad_logits - g_hi.float()).to(torch.bfloat16).contiguous()
        grad_x = None
        if ctx.needs_input_grad[0]:
            if gate_w.dtype == torch.bfloat16:
                gx = torch.mm(g_hi, gate_w, out_dtype=torch.float32)
                torch.addmm(gx, g_lo, gate_w, out_dtype=torch.float32, out=gx)
            else:
                w_hi = gate_w.to(torch.bfloat16)
                w_lo = (gate_w - w_hi.float()).to(torch.bfloat16)
                gx = torch.mm(g_hi, w_hi, out_dtype=torch.float32)
                torch.addmm(gx, g_hi, w_lo, out_dtype=torch.float32, out=gx)
                torch.addmm(gx, g_lo, w_hi, out_dtype=torch.float32, out=gx)
            grad_x = gx.to(flat.dtype)
        grad_w = None
        if ctx.needs_input_grad[1]:
            gw = torch.mm(g_hi.t(), flat, out_dtype=torch.float32)
            torch.addmm(gw, g_lo.t(), flat, out_dtype=torch.float32, out=gw)
            grad_w = gw.to(gate_w.dtype)
        return grad_x, grad_w, None, None, None, None, None, None, None, None


def fused_sigmoid_topk_route(
    router_logits: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    top_k: int,
    norm_topk_prob: bool,
    routed_scaling_factor: float,
    norm_eps: float = 1e-20,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run fused sigmoid + selection-bias + top-k + optional renorm + scaling in a single Triton pass."""
    return _FusedSigmoidTopKRouter.apply(
        router_logits, bias, top_k, norm_topk_prob, routed_scaling_factor, norm_eps
    )


def fused_sigmoid_topk_route_with_raw(
    router_logits: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    top_k: int,
    norm_topk_prob: bool,
    routed_scaling_factor: float,
    norm_eps: float = 1e-20,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Like :func:`fused_sigmoid_topk_route`, also returning detached raw sigmoid scores for recompute replay."""
    return _FusedSigmoidTopKRouterWithRaw.apply(
        router_logits, bias, top_k, norm_topk_prob, routed_scaling_factor, norm_eps
    )


def replay_sigmoid_topk_route(
    flat: torch.Tensor,
    gate_w: torch.Tensor,
    idx: torch.Tensor,
    raw: torch.Tensor,
    weights: torch.Tensor,
    *,
    num_experts: int,
    top_k: int,
    norm_topk_prob: bool,
    routed_scaling_factor: float,
    norm_eps: float = 1e-20,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Replay cached router outputs during checkpoint recomputation with exact backward gradients."""
    return _ReplaySigmoidTopKRouter.apply(
        flat, gate_w, idx, raw, weights, num_experts, top_k, norm_topk_prob, routed_scaling_factor, norm_eps
    )


def warm_sigmoid_topk_router(
    num_experts: int, top_k: int, device: torch.device, *, norm_topk_prob: bool = True
) -> None:
    """Compile forward and backward fused sigmoid top-k router kernels for ``(num_experts, top_k)``."""
    if device.type != "cuda" or num_experts > 256 or top_k > 16 or top_k > num_experts:
        return
    logits = torch.zeros((16, num_experts), device=device, dtype=torch.float32, requires_grad=True)
    for bias in (torch.zeros((num_experts,), device=device, dtype=torch.float32), None):
        _, weights = fused_sigmoid_topk_route(
            logits, bias, top_k=top_k, norm_topk_prob=norm_topk_prob, routed_scaling_factor=1.0
        )
        torch.autograd.grad(weights.sum(), logits)
