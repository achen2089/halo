#!/usr/bin/env python
"""GPU parity and throughput checks for fused frozen-base PEFT LoRA linear and grouped expert LoRA."""

from __future__ import annotations

import statistics
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

from halo.env import env_pinned
from halo.kernels.fused_lora import (
    _FusedDualFrozenLoRA,
    _FusedFrozenLoRALinearPhilox,
    _FusedQuadFrozenLoRA,
    _FusedRelu2FrozenLoRAMLP,
    _FusedSigmoidMulFrozenLoRAOut,
    _FusedSwiGLUFrozenLoRADown,
    _SkipForwardFrozenLoRALinear,
    _SkipForwardLinear,
    fused_frozen_lora_linear,
    fused_grouped_expert_lora,
    philox_dropout,
)
from halo.models.fused_lora import apply_fused_lora_patch
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log


def _check_fused_frozen_lora_linear_parity(device: torch.device) -> None:
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        atol = 2e-2 if dtype == torch.bfloat16 else (5e-3 if dtype == torch.float16 else 1e-4)
        for with_bias in (False, True):
            for scaling in (1.0, 2.0, 0.5):
                torch.manual_seed(42)
                B, S, K, N, r = 2, 64, 512, 768, 16
                x = torch.randn(B, S, K, device=device, dtype=dtype)
                w_base = torch.randn(N, K, device=device, dtype=dtype) * 0.02
                b_base = torch.randn(N, device=device, dtype=dtype) * 0.02 if with_bias else None
                w_a = torch.randn(r, K, device=device, dtype=dtype) * 0.02
                w_b = torch.randn(N, r, device=device, dtype=dtype) * 0.02
                dy = torch.randn(B, S, N, device=device, dtype=dtype)

                x_ref = x.clone().requires_grad_(True)
                wa_ref = w_a.clone().requires_grad_(True)
                wb_ref = w_b.clone().requires_grad_(True)
                y_ref = F.linear(x_ref, w_base, b_base) + F.linear(F.linear(x_ref, wa_ref), wb_ref) * scaling
                y_ref.backward(dy)

                x_f = x.clone().requires_grad_(True)
                wa_f = w_a.clone().requires_grad_(True)
                wb_f = w_b.clone().requires_grad_(True)
                y_f = fused_frozen_lora_linear(x_f, w_base, b_base, wa_f, wb_f, scaling)
                y_f.backward(dy)

                torch.testing.assert_close(y_f, y_ref, atol=atol, rtol=atol)
                torch.testing.assert_close(x_f.grad, x_ref.grad, atol=atol, rtol=atol)
                torch.testing.assert_close(wa_f.grad, wa_ref.grad, atol=atol, rtol=atol)
                torch.testing.assert_close(wb_f.grad, wb_ref.grad, atol=atol, rtol=atol)


def _check_peft_linear_patch(device: torch.device) -> None:
    apply_fused_lora_patch()

    class _Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(256, 512, bias=False)

        def forward(self, x):
            return self.proj(x)

    for lora_dropout in (0.0, 0.05):
        for use_autocast in (False, True):
            torch.manual_seed(7)
            base = _Tiny().to(device=device, dtype=torch.bfloat16)
            cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=lora_dropout, target_modules=["proj"])
            model = get_peft_model(base, cfg)
            for p in model.parameters():
                if p.requires_grad:
                    p.data = p.data.to(torch.bfloat16)
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if "lora_B" in name:
                        p.normal_(0.0, 0.02)

            x = torch.randn(4, 32, 256, device=device, dtype=torch.bfloat16)
            dy = torch.randn(4, 32, 512, device=device, dtype=torch.bfloat16)

            with (
                torch.random.fork_rng(devices=[device]),
                env_pinned("HALO_FUSED_LORA", "0"),
                torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_autocast),
            ):
                torch.cuda.manual_seed(123)
                x0 = x.clone().requires_grad_(True)
                model.zero_grad(set_to_none=True)
                y0 = model(x0)
                y0.backward(dy)
                g0 = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

            with (
                torch.random.fork_rng(devices=[device]),
                env_pinned("HALO_FUSED_LORA", "1"),
                torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_autocast),
            ):
                torch.cuda.manual_seed(123)
                x1 = x.clone().requires_grad_(True)
                model.zero_grad(set_to_none=True)
                y1 = model(x1)
                y1.backward(dy)
                g1 = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

            torch.testing.assert_close(y1, y0, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(x1.grad, x0.grad, atol=2e-2, rtol=2e-2)
            assert set(g1) == set(g0) and g1
            for name in g0:
                torch.testing.assert_close(g1[name], g0[name], atol=2e-2, rtol=2e-2)

            with env_pinned("HALO_FUSED_LORA", "1"), model.disable_adapter(), torch.no_grad():
                y_dis = model(x)
                y_base = F.linear(x, model.base_model.model.proj.base_layer.weight)
                torch.testing.assert_close(y_dis, y_base, atol=0.0, rtol=0.0)


def _check_grouped_expert_lora_parity(device: torch.device) -> None:
    torch.manual_seed(19)
    E, K, N, r = 8, 512, 768, 32
    counts = [64, 32, 96, 48, 80, 16, 64, 48]
    T = sum(counts)
    offs = torch.tensor(counts, device=device, dtype=torch.int32).cumsum(0).to(torch.int32)
    x = torch.randn(T, K, device=device, dtype=torch.bfloat16)
    w_base = torch.randn(E, K, N, device=device, dtype=torch.bfloat16) * 0.02
    w_a = torch.randn(E, K, r, device=device, dtype=torch.bfloat16) * 0.02
    w_b = torch.randn(E, r, N, device=device, dtype=torch.bfloat16) * 0.02
    dy = torch.randn(T, N, device=device, dtype=torch.bfloat16)

    for dropout_p in (0.0, 0.05):
        drop = nn.Dropout(dropout_p) if dropout_p > 0 else nn.Identity()
        for scaling in (1.0, 2.0):
            with torch.random.fork_rng(devices=[device]):
                torch.cuda.manual_seed(77)
                x_ref = x.clone().requires_grad_(True)
                wa_ref = w_a.clone().requires_grad_(True)
                wb_ref = w_b.clone().requires_grad_(True)
                h_ref = F.grouped_mm(drop(x_ref), wa_ref, offs=offs)
                y_ref = F.grouped_mm(x_ref, w_base, offs=offs) + scaling * F.grouped_mm(h_ref, wb_ref, offs=offs)
                y_ref.backward(dy)

            with torch.random.fork_rng(devices=[device]):
                torch.cuda.manual_seed(77)
                x_f = x.clone().requires_grad_(True)
                wa_f = w_a.clone().requires_grad_(True)
                wb_f = w_b.clone().requires_grad_(True)
                x_drop = drop(x_f) if dropout_p > 0 else None
                y_f = fused_grouped_expert_lora(x_f, w_base, wa_f, wb_f, offs, scaling, x_drop=x_drop)
                y_f.backward(dy)

            torch.testing.assert_close(y_f, y_ref, atol=3e-2, rtol=3e-2)
            torch.testing.assert_close(x_f.grad, x_ref.grad, atol=3e-2, rtol=3e-2)
            torch.testing.assert_close(wa_f.grad, wa_ref.grad, atol=3e-2, rtol=3e-2)
            torch.testing.assert_close(wb_f.grad, wb_ref.grad, atol=3e-2, rtol=3e-2)


def _check_multi_and_zero_save_lora_parity(device: torch.device) -> None:
    torch.manual_seed(31)
    for dtype, tol in ((torch.float32, 1e-4), (torch.bfloat16, 2e-2)):
        g = torch.randn((2, 128, 512), device=device, dtype=dtype, requires_grad=True)
        u = torch.randn((2, 128, 512), device=device, dtype=dtype, requires_grad=True)
        wb = torch.randn((256, 512), device=device, dtype=dtype) * 0.02
        wa = torch.randn((16, 512), device=device, dtype=dtype, requires_grad=True)
        wbl = torch.randn((256, 16), device=device, dtype=dtype, requires_grad=True)
        dy = torch.randn((2, 128, 256), device=device, dtype=dtype)

        # 1. Zero-save SwiGLU + Down LoRA
        y_ref = fused_frozen_lora_linear((F.silu(g.float()) * u.float()).to(dtype), wb, None, wa, wbl, 2.0)
        gr_r = torch.autograd.grad((y_ref * dy).sum(), (g, u, wa, wbl))
        y_f = _FusedSwiGLUFrozenLoRADown.apply(g, u, wb, wa, wbl, 2.0)
        gr_f = torch.autograd.grad((y_f * dy).sum(), (g, u, wa, wbl))
        assert ((y_ref - y_f).abs().max() / y_ref.abs().max().clamp_min(1e-6)).item() < tol
        for a, b in zip(gr_r, gr_f, strict=True):
            assert ((a - b).abs().max() / a.abs().max().clamp_min(1e-6)).item() < tol

        # 2. Zero-save SigmoidMul + O LoRA
        y2_ref = fused_frozen_lora_linear((g.float() * torch.sigmoid(u.float())).to(dtype), wb, None, wa, wbl, 2.0)
        gr2_r = torch.autograd.grad((y2_ref * dy).sum(), (g, u, wa, wbl))
        y2_f = _FusedSigmoidMulFrozenLoRAOut.apply(g, u, wb, wa, wbl, 2.0)
        gr2_f = torch.autograd.grad((y2_f * dy).sum(), (g, u, wa, wbl))
        assert ((y2_ref - y2_f).abs().max() / y2_ref.abs().max().clamp_min(1e-6)).item() < tol
        for a, b in zip(gr2_r, gr2_f, strict=True):
            assert ((a - b).abs().max() / a.abs().max().clamp_min(1e-6)).item() < tol

    # 3. Dual & Quad shared-input LoRA parity
    torch.manual_seed(37)
    x = torch.randn((2, 64, 256), device=device, dtype=torch.float32, requires_grad=True)
    projs = [
        (
            torch.randn((out_d, 256), device=device, dtype=torch.float32) * 0.02,
            (torch.randn((16, 256), device=device, dtype=torch.float32) * 0.02).requires_grad_(True),
            (torch.randn((out_d, 16), device=device, dtype=torch.float32) * 0.02).requires_grad_(True),
            2.0,
        )
        for out_d in (256, 128, 128, 256)
    ]
    dys = [torch.randn((2, 64, p[0].shape[0]), device=device, dtype=torch.float32) for p in projs]

    y0_r = fused_frozen_lora_linear(x, projs[0][0], None, projs[0][1], projs[0][2], projs[0][3])
    y1_r = fused_frozen_lora_linear(x, projs[1][0], None, projs[1][1], projs[1][2], projs[1][3])
    g_du_r = torch.autograd.grad(
        (y0_r * dys[0]).sum() + (y1_r * dys[1]).sum(), (x, projs[0][1], projs[0][2], projs[1][1], projs[1][2])
    )
    y0_f, y1_f = _FusedDualFrozenLoRA.apply(x, *projs[0], *projs[1])
    g_du_f = torch.autograd.grad(
        (y0_f * dys[0]).sum() + (y1_f * dys[1]).sum(), (x, projs[0][1], projs[0][2], projs[1][1], projs[1][2])
    )
    torch.testing.assert_close(y0_f, y0_r, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(y1_f, y1_r, atol=1e-4, rtol=1e-4)
    for a, b in zip(g_du_r, g_du_f, strict=True):
        assert ((a - b).abs().max() / a.abs().max().clamp_min(1e-6)).item() < 1e-4

    ys_r = [fused_frozen_lora_linear(x, p[0], None, p[1], p[2], p[3]) for p in projs]
    params_q = (x, *[t for p in projs for t in (p[1], p[2])])
    g_q_r = torch.autograd.grad(sum((y * d).sum() for y, d in zip(ys_r, dys, strict=True)), params_q)
    ys_f = _FusedQuadFrozenLoRA.apply(x, *[v for p in projs for v in p])
    g_q_f = torch.autograd.grad(sum((y * d).sum() for y, d in zip(ys_f, dys, strict=True)), params_q)
    for yr, yf in zip(ys_r, ys_f, strict=True):
        torch.testing.assert_close(yf, yr, atol=1e-4, rtol=1e-4)
    for a, b in zip(g_q_r, g_q_f, strict=True):
        assert ((a - b).abs().max() / a.abs().max().clamp_min(1e-6)).item() < 1e-4

    # 4. Dead-output recompute elision backward parity
    w_t = projs[0][0].clone().requires_grad_(True)
    y_lin = F.linear(x, w_t)
    gx_r, gw_r = torch.autograd.grad((y_lin * dys[0]).sum(), (x, w_t))
    y_sk = _SkipForwardLinear.apply(x, w_t, None, tuple(dys[0].shape))
    gx_s, gw_s = torch.autograd.grad(y_sk, (x, w_t), grad_outputs=dys[0])
    torch.testing.assert_close(gx_s, gx_r, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(gw_s, gw_r, atol=1e-5, rtol=1e-5)

    y_lr = fused_frozen_lora_linear(x, projs[0][0], None, projs[0][1], projs[0][2], projs[0][3])
    y_ls = _SkipForwardFrozenLoRALinear.apply(
        x, x, projs[0][0], None, projs[0][1], projs[0][2], projs[0][3], tuple(dys[0].shape)
    )
    g_ls = torch.autograd.grad(y_ls, (x, projs[0][1], projs[0][2]), grad_outputs=dys[0])
    g_lr = torch.autograd.grad((y_lr * dys[0]).sum(), (x, projs[0][1], projs[0][2]))
    for a, b in zip(g_lr, g_ls, strict=True):
        torch.testing.assert_close(b, a, atol=1e-5, rtol=1e-5)

    # 5. Zero-byte 4-wide Philox LoRA linear & zero-save ReLU2 FrozenLoRA MLP parity
    for dp in (0.0, 0.05):
        xp = torch.randn(4, 32, 256, device=device, dtype=torch.bfloat16)
        wbu = torch.randn(384, 256, device=device, dtype=torch.bfloat16) * 0.02
        wau = torch.randn(16, 256, device=device, dtype=torch.bfloat16) * 0.02
        wblu = torch.randn(384, 16, device=device, dtype=torch.bfloat16) * 0.02
        wbd = torch.randn(256, 384, device=device, dtype=torch.bfloat16) * 0.02
        wad = torch.randn(16, 384, device=device, dtype=torch.bfloat16) * 0.02
        wbld = torch.randn(256, 16, device=device, dtype=torch.bfloat16) * 0.02
        dy_u = torch.randn(4, 32, 384, device=device, dtype=torch.bfloat16)
        dy_m = torch.randn(4, 32, 256, device=device, dtype=torch.bfloat16)

        torch.manual_seed(999)
        x1, wa1, wb1 = [t.clone().requires_grad_(True) for t in (xp, wau, wblu)]
        y1 = _FusedFrozenLoRALinearPhilox.apply(x1, wbu, None, wa1, wb1, 2.0, dp)
        y1.backward(dy_u)

        torch.manual_seed(999)
        seed = int(torch.randint(0, (1 << 62) - 1, (1,), dtype=torch.int64).item()) if dp > 0.0 else 0
        x0, wa0, wb0 = [t.clone().requires_grad_(True) for t in (xp, wau, wblu)]
        xd0 = x0 * philox_dropout(torch.ones_like(x0), dp, seed) if dp > 0.0 else x0
        y0 = F.linear(x0, wbu) + 2.0 * F.linear(F.linear(xd0, wa0), wb0)
        y0.backward(dy_u)
        for a, b in ((y1, y0), (x1.grad, x0.grad), (wa1.grad, wa0.grad), (wb1.grad, wb0.grad)):
            assert F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item() > 0.9995

        for elide in (False, True):
            torch.manual_seed(777)
            t1 = [t.clone().requires_grad_(True) for t in (xp, wau, wblu, wad, wbld)]
            ym1 = _FusedRelu2FrozenLoRAMLP.apply(t1[0], wbu, t1[1], t1[2], 2.0, dp, wbd, t1[3], t1[4], 2.0, dp, elide)
            ym1.backward(dy_m)

            torch.manual_seed(777)
            su = int(torch.randint(0, (1 << 62) - 1, (1,), dtype=torch.int64).item()) if dp > 0.0 else 0
            sd = int(torch.randint(0, (1 << 62) - 1, (1,), dtype=torch.int64).item()) if dp > 0.0 else 0
            t0 = [t.clone().requires_grad_(True) for t in (xp, wau, wblu, wad, wbld)]
            xu = t0[0] * philox_dropout(torch.ones_like(t0[0]), dp, su) if dp > 0.0 else t0[0]
            pre = F.linear(t0[0], wbu) + 2.0 * F.linear(F.linear(xu, t0[1]), t0[2])
            post = torch.relu(pre.float()).square().to(pre.dtype)
            pd = post * philox_dropout(torch.ones_like(post), dp, sd) if dp > 0.0 else post
            ym0 = F.linear(post, wbd) + 2.0 * F.linear(F.linear(pd, t0[3]), t0[4])
            ym0.backward(dy_m)
            if not elide:
                assert F.cosine_similarity(ym1.float().flatten(), ym0.float().flatten(), dim=0).item() > 0.9995
            for a, b in zip(t1, t0, strict=True):
                assert F.cosine_similarity(a.grad.float().flatten(), b.grad.float().flatten(), dim=0).item() > 0.9995


def _benchmark_fused_lora(device: torch.device) -> dict[str, float]:
    T, K, N, r = 4096, 4096, 16384, 16
    x = torch.randn(T, K, device=device, dtype=torch.bfloat16, requires_grad=True)
    w_base = torch.randn(N, K, device=device, dtype=torch.bfloat16) * 0.02
    w_a = torch.randn(r, K, device=device, dtype=torch.bfloat16, requires_grad=True)
    w_b = torch.randn(N, r, device=device, dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn(T, N, device=device, dtype=torch.bfloat16)

    def _bench(fn) -> float:
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(10):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1e3)
        return statistics.median(ts)

    def _eager():
        x.grad = w_a.grad = w_b.grad = None
        y = F.linear(x, w_base) + F.linear(F.linear(x, w_a), w_b) * 2.0
        y.backward(dy)

    def _fused():
        x.grad = w_a.grad = w_b.grad = None
        y = fused_frozen_lora_linear(x, w_base, None, w_a, w_b, 2.0)
        y.backward(dy)

    t_eager = _bench(_eager)
    t_fused = _bench(_fused)
    speedup = t_eager / t_fused
    log(f"  LoRA [4096x4096->16384, r=16]: eager={t_eager:.3f} ms, fused={t_fused:.3f} ms ({speedup:.2f}x)")

    # Grouped expert LoRA benchmark (Nemotron-3.5-Lightning EP8 4k*8 up_proj shape)
    E, gK, gN, gr = 16, 1024, 1856, 32
    gT = 16 * 12288
    offs = torch.arange(1, E + 1, device=device, dtype=torch.int32) * 12288
    gx = torch.randn(gT, gK, device=device, dtype=torch.bfloat16, requires_grad=True)
    gw_base = torch.randn(E, gK, gN, device=device, dtype=torch.bfloat16) * 0.02
    gw_a = torch.randn(E, gK, gr, device=device, dtype=torch.bfloat16, requires_grad=True)
    gw_b = torch.randn(E, gr, gN, device=device, dtype=torch.bfloat16, requires_grad=True)
    gdy = torch.randn(gT, gN, device=device, dtype=torch.bfloat16)

    def _g_eager():
        gx.grad = gw_a.grad = gw_b.grad = None
        y = F.grouped_mm(gx, gw_base, offs=offs) + 2.0 * F.grouped_mm(F.grouped_mm(gx, gw_a, offs=offs), gw_b, offs=offs)
        y.backward(gdy)

    def _g_fused():
        gx.grad = gw_a.grad = gw_b.grad = None
        y = fused_grouped_expert_lora(gx, gw_base, gw_a, gw_b, offs, 2.0)
        y.backward(gdy)

    tg_eager = _bench(_g_eager)
    tg_fused = _bench(_g_fused)
    g_speedup = tg_eager / tg_fused
    log(f"  Grouped Expert LoRA [196608x1024->1856, E=16, r=32]: eager={tg_eager:.3f} ms, fused={tg_fused:.3f} ms ({g_speedup:.2f}x)")
    return {
        "eager_ms": round(t_eager, 3),
        "fused_ms": round(t_fused, 3),
        "speedup": round(speedup, 2),
        "grouped_eager_ms": round(tg_eager, 3),
        "grouped_fused_ms": round(tg_fused, 3),
        "grouped_speedup": round(g_speedup, 2),
    }


@gpu_test_main(exact_world_size=1, prefix="fused_lora")
def run(ctx):
    device = ctx.device
    checks: dict[str, bool] = {}
    record_check(checks, "fused_frozen_lora_linear_parity", lambda: _check_fused_frozen_lora_linear_parity(device))
    record_check(checks, "peft_linear_patch_parity", lambda: _check_peft_linear_patch(device))
    record_check(checks, "grouped_expert_lora_parity", lambda: _check_grouped_expert_lora_parity(device))
    record_check(checks, "multi_and_zero_save_lora_parity", lambda: _check_multi_and_zero_save_lora_parity(device))
    metrics = _benchmark_fused_lora(device)
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
