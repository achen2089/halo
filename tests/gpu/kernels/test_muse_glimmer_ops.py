#!/usr/bin/env python
"""GPU parity, memory and throughput checks for Meta Muse-Glimmer's fused Triton kernels and family patches."""

import os
import statistics
import time

import torch
import torch.nn.functional as F
from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration
from transformers.models.muse_glimmer import modeling_muse_glimmer as muse_modeling

from halo.kernels.muse_glimmer_ops import (
    fused_centered_rmsnorm,
    fused_chunked_softcapped_ce_loss,
    fused_postnorm_residual_add,
    fused_postnorm_residual_prenorm,
    fused_qk_norm_rope,
    fused_sigmoid_mul,
)
from halo.models.families.muse_glimmer import apply_muse_glimmer_patches
from halo.models.head_transform import verify_head_transform
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err, max_abs_rel_err
from tests.common.rank_log import log


def _eager_centered_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + w.float())).type_as(x)


def test_centered_and_sandwich_norms(device: torch.device) -> None:
    """Centered RMSNorm, sandwich post-norm+res+pre-norm, and post-norm+res-add match eager for LoRA & full FT."""
    for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 1.5e-2)):
        for trainable in (False, True):
            x = torch.randn(2, 128, 6656, device=device, dtype=dtype)
            res = torch.randn(2, 128, 6656, device=device, dtype=dtype)
            w1 = torch.randn(6656, device=device, dtype=dtype) * 0.1
            w2 = torch.randn(6656, device=device, dtype=dtype) * 0.1

            # 1. Centered RMSNorm
            xr, wr = x.clone().requires_grad_(True), w1.clone().requires_grad_(trainable)
            xt, wt = x.clone().requires_grad_(True), w1.clone().requires_grad_(trainable)
            yr = _eager_centered_norm(xr, wr, 1e-6)
            yt = fused_centered_rmsnorm(xt, wt, 1e-6)
            assert max_abs_rel_err(yt.float(), yr.float()) <= tol
            dy = torch.randn_like(yr)
            (yr * dy).sum().backward()
            (yt * dy).sum().backward()
            assert fro_rel_err(xt.grad.float(), xr.grad.float()) <= tol
            if trainable:
                assert fro_rel_err(wt.grad.float(), wr.grad.float()) <= tol

            # 2. Sandwich post-norm -> +res -> pre-norm
            xr, rr = x.clone().requires_grad_(True), res.clone().requires_grad_(True)
            w1r, w2r = w1.clone().requires_grad_(trainable), w2.clone().requires_grad_(trainable)
            xt, rt = x.clone().requires_grad_(True), res.clone().requires_grad_(True)
            w1t, w2t = w1.clone().requires_grad_(trainable), w2.clone().requires_grad_(trainable)
            nr_r = rr + _eager_centered_norm(xr, w1r, 1e-5)
            op_r = _eager_centered_norm(nr_r, w2r, 1e-6)
            nr_t, op_t = fused_postnorm_residual_prenorm(xt, rt, w1t, w2t, 1e-5, 1e-6)
            assert max_abs_rel_err(nr_t.float(), nr_r.float()) <= tol
            assert max_abs_rel_err(op_t.float(), op_r.float()) <= tol
            g1, g2 = torch.randn_like(nr_r), torch.randn_like(op_r)
            ((nr_r * g1).sum() + (op_r * g2).sum()).backward()
            ((nr_t * g1).sum() + (op_t * g2).sum()).backward()
            assert fro_rel_err(xt.grad.float(), xr.grad.float()) <= tol
            assert fro_rel_err(rt.grad.float(), rr.grad.float()) <= tol
            if trainable:
                assert fro_rel_err(w1t.grad.float(), w1r.grad.float()) <= tol
                assert fro_rel_err(w2t.grad.float(), w2r.grad.float()) <= tol

            # 3. Post-norm + res add
            xr, rr, w1r = x.clone().requires_grad_(True), res.clone().requires_grad_(True), w1.clone().requires_grad_(trainable)
            xt, rt, w1t = x.clone().requires_grad_(True), res.clone().requires_grad_(True), w1.clone().requires_grad_(trainable)
            or_r = rr + _eager_centered_norm(xr, w1r, 1e-5)
            or_t = fused_postnorm_residual_add(xt, rt, w1t, 1e-5)
            assert max_abs_rel_err(or_t.float(), or_r.float()) <= tol
            (or_r * g1).sum().backward()
            (or_t * g1).sum().backward()
            assert fro_rel_err(xt.grad.float(), xr.grad.float()) <= tol
            assert fro_rel_err(rt.grad.float(), rr.grad.float()) <= tol
            if trainable:
                assert fro_rel_err(w1t.grad.float(), w1r.grad.float()) <= tol
    log("  centered & sandwich norms fwd/bwd parity: PASS")


def test_qk_norm_rope_and_sigmoid_mul(device: torch.device) -> None:
    """Fused QK-norm+scale+RoPE (sliding & NoPE) and sigmoid_mul match eager."""
    for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 1.5e-2)):
        B, S, Hq, Hk, D = 2, 128, 32, 2, 128
        q = torch.randn(B, S, Hq, D, device=device, dtype=dtype)
        k = torch.randn(B, S, Hk, D, device=device, dtype=dtype)
        angles = torch.randn(B, S, D, device=device, dtype=torch.float32)
        cos = torch.cos(angles).to(dtype)
        sin = torch.sin(angles).to(dtype)
        qk_norm = muse_modeling.MuseGlimmerRMSNorm(eps=1e-6, with_scale=False)

        for use_rope in (True, False):
            qr, kr = q.clone().requires_grad_(True), k.clone().requires_grad_(True)
            qt, kt = q.clone().requires_grad_(True), k.clone().requires_grad_(True)
            q_ref = qk_norm(qr.transpose(1, 2)) * 3.87
            k_ref = qk_norm(kr.transpose(1, 2))
            if use_rope:
                q_ref, k_ref = muse_modeling.apply_rotary_pos_emb(q_ref, k_ref, cos, sin)
            q_tri, k_tri = fused_qk_norm_rope(qt, kt, cos if use_rope else None, sin if use_rope else None, 3.87, 1e-6)
            assert max_abs_rel_err(q_tri.float(), q_ref.float()) <= tol
            assert max_abs_rel_err(k_tri.float(), k_ref.float()) <= tol
            gq, gk = torch.randn_like(q_ref), torch.randn_like(k_ref)
            ((q_ref * gq).sum() + (k_ref * gk).sum()).backward()
            ((q_tri * gq).sum() + (k_tri * gk).sum()).backward()
            assert fro_rel_err(qt.grad.float(), qr.grad.float()) <= tol
            assert fro_rel_err(kt.grad.float(), kr.grad.float()) <= tol

        x = torch.randn(B, S, Hq * D, device=device, dtype=dtype)
        g = torch.randn(B, S, Hq * D, device=device, dtype=dtype)
        xr, gr = x.clone().requires_grad_(True), g.clone().requires_grad_(True)
        xt, gt = x.clone().requires_grad_(True), g.clone().requires_grad_(True)
        yr = xr * torch.sigmoid(gr)
        yt = fused_sigmoid_mul(xt, gt)
        assert max_abs_rel_err(yt.float(), yr.float()) <= tol
        dy = torch.randn_like(yr)
        (yr * dy).sum().backward()
        (yt * dy).sum().backward()
        assert fro_rel_err(xt.grad.float(), xr.grad.float()) <= tol
        assert fro_rel_err(gt.grad.float(), gr.grad.float()) <= tol
    log("  QK-norm+RoPE & sigmoid_mul fwd/bwd parity: PASS")


def test_chunked_softcapped_ce_parity(device: torch.device) -> None:
    """Chunked softcapped CE matches eager ``softcap * tanh(mult * (h @ W^T) / softcap)`` + CE for frozen & trainable head."""
    mult = 0.19611613513818404
    softcap = 20.0
    for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 1.5e-2)):
        for head_trainable in (False, True):
            B, S, H, V = 2, 128, 256, 8192
            h = torch.randn(B, S, H, device=device, dtype=dtype) * 0.5
            w = torch.randn(V, H, device=device, dtype=dtype) * 0.05
            labels = torch.randint(0, V, (B, S), device=device, dtype=torch.long)
            labels[:, :17] = -100

            hr, wr = h.clone().requires_grad_(True), w.clone().requires_grad_(head_trainable)
            ht, wt = h.clone().requires_grad_(True), w.clone().requires_grad_(head_trainable)

            logits = F.linear(hr, wr)
            logits = torch.tanh((logits * mult) / softcap) * softcap
            shift_logits = logits[:, :-1, :].float().contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss_r = F.cross_entropy(shift_logits.view(-1, V), shift_labels.view(-1), ignore_index=-100)
            valid = shift_labels != -100
            acc_r = ((shift_logits.argmax(dim=-1) == shift_labels) & valid).sum().float() / valid.sum().float()

            loss_t, acc_t = fused_chunked_softcapped_ce_loss(ht, wt, None, labels, mult, softcap, chunk_size=64)
            assert max_abs_rel_err(loss_t.float(), loss_r.float()) <= tol, (loss_t.item(), loss_r.item())
            assert abs(acc_t.item() - acc_r.item()) <= 1e-4, (acc_t.item(), acc_r.item())

            loss_r.backward()
            loss_t.backward()
            assert fro_rel_err(ht.grad.float(), hr.grad.float()) <= tol
            if head_trainable:
                assert fro_rel_err(wt.grad.float(), wr.grad.float()) <= tol
    log("  chunked softcapped CE fwd/bwd + accuracy parity: PASS")


def test_tiny_model_and_head_transform(device: torch.device) -> None:
    """Tiny ``MuseGlimmerForConditionalGeneration`` matches unpatched fwd/bwd and passes ``verify_head_transform``."""
    cfg = MuseGlimmerConfig(
        text_config={
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "vocab_size": 512,
            "sliding_window": 16,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
            "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0.0],
            "output_multiplier": 0.19611613513818404,
            "final_logit_softcapping": 20.0,
            "qk_scale_factor": 3.87,
        },
        vision_config={"hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 1, "num_attention_heads": 2},
    )
    cfg.text_config._attn_implementation = "sdpa"
    cfg._attn_implementation = "sdpa"
    verify_head_transform(MuseGlimmerForConditionalGeneration, cfg)

    torch.manual_seed(0)
    ids = torch.randint(4, 512, (2, 32), device=device)
    labels = ids.clone()
    labels[:, :5] = -100

    # 1. Exact fp32 forward & backward parity across every parameter
    model_f32 = MuseGlimmerForConditionalGeneration(cfg).to(device=device, dtype=torch.float32).train()
    os.environ["HALO_MUSE_GLIMMER_KERNELS"] = "0"
    model_f32.zero_grad(set_to_none=True)
    loss_f32_ref = model_f32(input_ids=ids, labels=labels, use_cache=False).loss
    loss_f32_ref.backward()
    grads_f32_ref = {n: p.grad.clone() for n, p in model_f32.named_parameters() if p.grad is not None}

    os.environ["HALO_MUSE_GLIMMER_KERNELS"] = "1"
    model_f32.zero_grad(set_to_none=True)
    out_f32_tri = model_f32(input_ids=ids, labels=labels, use_cache=False)
    assert out_f32_tri.logits is None and out_f32_tri.token_accuracy is not None
    out_f32_tri.loss.backward()
    assert max_abs_rel_err(out_f32_tri.loss, loss_f32_ref) <= 1e-5
    for n, g_ref in grads_f32_ref.items():
        g_tri = dict(model_f32.named_parameters())[n].grad
        assert fro_rel_err(g_tri, g_ref) <= 1e-5, f"fp32 {n}: {fro_rel_err(g_tri, g_ref)}"

    # 2. bf16 loss & gradient fidelity against fp32 ground truth (fused fp32 internal ops avoid bf16 rounding drift)
    model_bf16 = MuseGlimmerForConditionalGeneration(cfg).to(device=device, dtype=torch.bfloat16).train()
    model_bf16.load_state_dict({k: v.to(torch.bfloat16) for k, v in model_f32.state_dict().items()})
    os.environ["HALO_MUSE_GLIMMER_KERNELS"] = "0"
    model_bf16.zero_grad(set_to_none=True)
    loss_bf16_ref = model_bf16(input_ids=ids, labels=labels, use_cache=False).loss
    loss_bf16_ref.backward()
    eager_vs_f32 = max(
        fro_rel_err(p.grad.float(), grads_f32_ref[n])
        for n, p in model_bf16.named_parameters()
        if p.grad is not None
    )

    os.environ["HALO_MUSE_GLIMMER_KERNELS"] = "1"
    model_bf16.zero_grad(set_to_none=True)
    out_bf16_tri = model_bf16(input_ids=ids, labels=labels, use_cache=False)
    out_bf16_tri.loss.backward()
    fused_vs_f32 = max(
        fro_rel_err(p.grad.float(), grads_f32_ref[n])
        for n, p in model_bf16.named_parameters()
        if p.grad is not None
    )
    assert max_abs_rel_err(out_bf16_tri.loss.float(), loss_bf16_ref.float()) <= 1e-3
    assert fused_vs_f32 <= max(eager_vs_f32 * 1.1, 2e-2), f"fused={fused_vs_f32:.3e} vs eager={eager_vs_f32:.3e}"
    log(
        f"  tiny MuseGlimmerForConditionalGeneration: fp32<=1e-5 PASS; "
        f"bf16 max grad err vs fp32: fused={fused_vs_f32:.3e} vs eager={eager_vs_f32:.3e}"
    )


def benchmark_muse_head_and_layer(device: torch.device) -> dict[str, float]:
    """Measure real Muse-Glimmer-30B head (V=202048) & decoder layer (D=6656) speedup and peak memory savings."""
    metrics: dict[str, float] = {}
    H, V = 6656, 202048
    mult, cap = 0.19611613513818404, 20.0
    w_lm = torch.randn(V, H, device=device, dtype=torch.bfloat16) * 0.02  # Frozen (LoRA)

    for seqlen in (4096, 8192):
        h = torch.randn(1, seqlen, H, device=device, dtype=torch.bfloat16, requires_grad=True)
        labels = torch.randint(0, V, (1, seqlen), device=device, dtype=torch.long)

        # Eager head
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()
        for _ in range(2):
            h.grad = None
            logits = torch.tanh((F.linear(h, w_lm) * mult) / cap) * cap
            F.cross_entropy(logits[:, :-1].float().reshape(-1, V), labels[:, 1:].reshape(-1)).backward()
        torch.cuda.synchronize()
        eager_peak_gb = torch.cuda.max_memory_allocated(device) / 1e9
        t_eager = []
        for _ in range(5):
            h.grad = None
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            logits = torch.tanh((F.linear(h, w_lm) * mult) / cap) * cap
            F.cross_entropy(logits[:, :-1].float().reshape(-1, V), labels[:, 1:].reshape(-1)).backward()
            torch.cuda.synchronize()
            t_eager.append((time.perf_counter() - t0) * 1e3)

        # Fused chunked head
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()
        for _ in range(2):
            h.grad = None
            fused_chunked_softcapped_ce_loss(h, w_lm, None, labels, mult, cap, chunk_size=2048)[0].backward()
        torch.cuda.synchronize()
        fused_peak_gb = torch.cuda.max_memory_allocated(device) / 1e9
        t_fused = []
        for _ in range(5):
            h.grad = None
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            fused_chunked_softcapped_ce_loss(h, w_lm, None, labels, mult, cap, chunk_size=2048)[0].backward()
            torch.cuda.synchronize()
            t_fused.append((time.perf_counter() - t0) * 1e3)

        em, fm = statistics.median(t_eager), statistics.median(t_fused)
        metrics[f"head_s{seqlen}_eager_ms"] = round(em, 2)
        metrics[f"head_s{seqlen}_fused_ms"] = round(fm, 2)
        metrics[f"head_s{seqlen}_speedup"] = round(em / fm, 2)
        metrics[f"head_s{seqlen}_eager_gb"] = round(eager_peak_gb, 2)
        metrics[f"head_s{seqlen}_fused_gb"] = round(fused_peak_gb, 2)
        log(
            f"  Muse head S={seqlen} (V=202048): eager={em:.1f}ms ({eager_peak_gb:.1f}GB) -> "
            f"fused={fm:.1f}ms ({fused_peak_gb:.1f}GB), speedup={em / fm:.2f}x"
        )

    # Also benchmark a real Muse-Glimmer-30B decoder layer (D=6656, I=19968, 32Q/2KV, head_dim=128)
    del w_lm
    torch.cuda.empty_cache()
    layer_cfg = MuseGlimmerConfig(
        text_config={
            "hidden_size": 6656,
            "intermediate_size": 19968,
            "num_hidden_layers": 2,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "vocab_size": 202048,
            "sliding_window": 2048,
            "layer_types": ["sliding_attention", "full_attention"],
            "layer_rope_theta": [500000.0, 0.0],
            "output_multiplier": mult,
            "final_logit_softcapping": cap,
            "qk_scale_factor": 3.87,
        },
    ).text_config
    layer_cfg._attn_implementation = "flash_attention_3"
    layer = muse_modeling.MuseGlimmerTextDecoderLayer(layer_cfg, layer_idx=0).to(device=device, dtype=torch.bfloat16).train()
    # Freeze base weights like LoRA (or test full grads on inputs)
    for p in layer.parameters():
        p.requires_grad_(False)
    for seqlen in (4096, 8192):
        x = torch.randn(1, seqlen, 6656, device=device, dtype=torch.bfloat16, requires_grad=True)
        cos = torch.ones(1, seqlen, 128, device=device, dtype=torch.bfloat16)
        sin = torch.zeros(1, seqlen, 128, device=device, dtype=torch.bfloat16)
        for label, enabled in (("eager", "0"), ("fused", "1")):
            os.environ["HALO_MUSE_GLIMMER_KERNELS"] = enabled
            for _ in range(2):
                x.grad = None
                layer(x, position_embeddings=(cos, sin)).sum().backward()
            torch.cuda.synchronize()
            ts = []
            for _ in range(5):
                x.grad = None
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                layer(x, position_embeddings=(cos, sin)).sum().backward()
                torch.cuda.synchronize()
                ts.append((time.perf_counter() - t0) * 1e3)
            metrics[f"layer_s{seqlen}_{label}_ms"] = round(statistics.median(ts), 2)
        os.environ["HALO_MUSE_GLIMMER_KERNELS"] = "1"
        em, fm = metrics[f"layer_s{seqlen}_eager_ms"], metrics[f"layer_s{seqlen}_fused_ms"]
        metrics[f"layer_s{seqlen}_speedup"] = round(em / fm, 2)
        log(f"  Muse 30B layer S={seqlen} (FA3): eager={em:.2f}ms -> fused={fm:.2f}ms ({em / fm:.2f}x)")
    return metrics


@gpu_test_main(exact_world_size=1, prefix="muse_glimmer_ops")
def run(ctx):
    apply_muse_glimmer_patches()
    device = ctx.device
    checks: dict[str, bool] = {}
    record_check(checks, "centered_and_sandwich_norms", lambda: test_centered_and_sandwich_norms(device))
    record_check(checks, "qk_norm_rope_and_sigmoid_mul", lambda: test_qk_norm_rope_and_sigmoid_mul(device))
    record_check(checks, "chunked_softcapped_ce_parity", lambda: test_chunked_softcapped_ce_parity(device))
    record_check(checks, "tiny_model_and_head_transform", lambda: test_tiny_model_and_head_transform(device))
    metrics = benchmark_muse_head_and_layer(device)
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
