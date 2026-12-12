#!/usr/bin/env python
"""GPU parity and throughput checks for Nemotron-H's fused Triton Mamba-2 SSD scan, grouped gated RMSNorm and relu2."""

import os
import statistics
import time

import torch
from transformers import NemotronHConfig
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

from halo.env import env_pinned
from halo.kernels.grouped_gated_rmsnorm import grouped_gated_rmsnorm
from halo.kernels.mamba2_ssd import mamba2_ssd_chunk_scan
from halo.kernels.moe_permute import MoEGatherPermute
from halo.kernels.moe_router import fp32_out_linear, fused_sigmoid_topk_route
from halo.kernels.relu2 import fused_relu2
from halo.models.families import nemotron_h
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import NEMOTRON_H_RELEASE_TEXT_CONFIG
from tests.common.numerics import fro_rel_err, max_abs_rel_err
from tests.common.rank_log import log

_SEED = 1234


def _make_scan_inputs(batch: int, seqlen: int, device: torch.device, dtype: torch.dtype):
    gen = torch.Generator(device=device).manual_seed(_SEED + seqlen)
    H, P, G, N = 64, 64, 8, 128
    x = torch.randn(batch, seqlen, H, P, generator=gen, device=device, dtype=dtype)
    dt = torch.randn(batch, seqlen, H, generator=gen, device=device, dtype=dtype) - 2.5
    A = -torch.exp(torch.randn(H, generator=gen, device=device, dtype=torch.float32) * 0.5 - 2.0)
    B = torch.randn(batch, seqlen, G, N, generator=gen, device=device, dtype=dtype) * 0.2
    C = torch.randn(batch, seqlen, G, N, generator=gen, device=device, dtype=dtype) * 0.2
    D = torch.randn(H, generator=gen, device=device, dtype=dtype)
    dt_bias = torch.randn(H, generator=gen, device=device, dtype=dtype)
    return x, dt, A, B, C, D, dt_bias


def test_ssd_fp32_parity(device: torch.device) -> None:
    """Exact fp32 forward and backward parity against ``_grouped_chunk_scan`` across aligned and unaligned lengths."""
    for batch, seqlen in ((1, 128), (1, 300), (2, 256)):
        x, dt, A, B, C, D, dt_bias = _make_scan_inputs(batch, seqlen, device, torch.float32)
        init = torch.randn(batch, 64, 64, 128, device=device, dtype=torch.float32) * 0.1
        ref_t = [t.detach().clone().requires_grad_(True) for t in (x, dt, A, B, C, D, dt_bias, init)]
        tri_t = [t.detach().clone().requires_grad_(True) for t in (x, dt, A, B, C, D, dt_bias, init)]
        ref_out, ref_fin = nemotron_h._grouped_chunk_scan(
            ref_t[0], ref_t[1], ref_t[2], ref_t[3], ref_t[4], 128, ref_t[5], ref_t[6], ref_t[7], True, (0.0, float("inf"))
        )
        tri_out, tri_fin = mamba2_ssd_chunk_scan(
            tri_t[0], tri_t[1], tri_t[2], tri_t[3], tri_t[4], 128, tri_t[5], tri_t[6], tri_t[7], True, (0.0, float("inf"))
        )
        assert max_abs_rel_err(tri_out, ref_out) <= 1e-5, f"out ({batch},{seqlen}): {max_abs_rel_err(tri_out, ref_out)}"
        assert max_abs_rel_err(tri_fin, ref_fin) <= 1e-5, f"fin ({batch},{seqlen}): {max_abs_rel_err(tri_fin, ref_fin)}"
        g_out = torch.randn_like(ref_out)
        g_fin = torch.randn_like(ref_fin)
        (ref_out * g_out).sum().add((ref_fin * g_fin).sum()).backward()
        (tri_out * g_out).sum().add((tri_fin * g_fin).sum()).backward()
        names = ("x", "dt", "A", "B", "C", "D", "dt_bias", "init")
        for name, rt, tt in zip(names, ref_t, tri_t, strict=True):
            err = fro_rel_err(tt.grad, rt.grad)
            assert err <= 1e-5, f"grad {name} ({batch},{seqlen}): {err:.3e}"
    log("  fp32 SSD fwd/bwd parity: PASS (all <= 1e-5)")


def test_ssd_packed_seq_idx_fp32(device: torch.device) -> None:
    """Device-side ``seq_idx`` resets match split-document reference to fp32 precision."""
    lengths = (73, 128, 55, 199, 57)
    seqlen = sum(lengths)
    seq_idx = torch.cat([torch.full((n,), i, device=device, dtype=torch.int32) for i, n in enumerate(lengths)]).unsqueeze(0)
    x, dt, A, B, C, D, dt_bias = _make_scan_inputs(1, seqlen, device, torch.float32)
    ref_t = [t.detach().clone().requires_grad_(True) for t in (x, dt, A, B, C, D, dt_bias)]
    tri_t = [t.detach().clone().requires_grad_(True) for t in (x, dt, A, B, C, D, dt_bias)]
    layout = nemotron_h._resolve_row_layout(seq_idx)
    ref_out = nemotron_h._scan_documents(
        layout, ref_t[0], ref_t[1], ref_t[2], ref_t[3], ref_t[4],
        chunk_size=128, D=ref_t[5], dt_bias=ref_t[6], initial_states=None, dt_softplus=True, dt_limit=(0.0, float("inf")),
    )
    tri_out, _ = mamba2_ssd_chunk_scan(
        tri_t[0], tri_t[1], tri_t[2], tri_t[3], tri_t[4],
        chunk_size=128, D=tri_t[5], dt_bias=tri_t[6], seq_idx=seq_idx,
    )
    assert max_abs_rel_err(tri_out, ref_out) <= 1e-5, max_abs_rel_err(tri_out, ref_out)
    g_out = torch.randn_like(ref_out)
    (ref_out * g_out).sum().backward()
    (tri_out * g_out).sum().backward()
    for name, rt, tt in zip(("x", "dt", "A", "B", "C", "D", "dt_bias"), ref_t, tri_t, strict=True):
        err = fro_rel_err(tt.grad, rt.grad)
        assert err <= 1e-5, f"packed grad {name}: {err:.3e}"
    log("  fp32 packed seq_idx SSD fwd/bwd parity: PASS (all <= 1e-5)")


def test_grouped_gated_rmsnorm_parity(device: torch.device) -> None:
    """Fused grouped gated RMSNorm matches stock ``NemotronHRMSNormGated`` in fp32 and mixed fp32/bf16."""
    for x_dtype, w_dtype in ((torch.float32, torch.float32), (torch.float32, torch.bfloat16), (torch.bfloat16, torch.bfloat16)):
        norm = nemotron_modeling.NemotronHRMSNormGated(4096, group_size=512, eps=1e-5).to(device=device, dtype=w_dtype)
        with torch.no_grad():
            norm.weight.uniform_(0.5, 1.5)
        x = torch.randn(2, 256, 4096, device=device, dtype=x_dtype)
        gate = torch.randn(2, 256, 4096, device=device, dtype=w_dtype)
        x_ref, g_ref, w_ref = x.clone().requires_grad_(True), gate.clone().requires_grad_(True), norm.weight.detach().clone().requires_grad_(True)
        x_tri, g_tri, w_tri = x.clone().requires_grad_(True), gate.clone().requires_grad_(True), norm.weight.detach().clone().requires_grad_(True)

        # Stock eager formula
        h_ref = (x_ref.float() * torch.nn.functional.silu(g_ref.float())).view(2, 256, 8, 512)
        h_ref = h_ref * torch.rsqrt(h_ref.pow(2).mean(-1, keepdim=True) + 1e-5)
        y_ref = w_ref * h_ref.view(2, 256, 4096).to(x_dtype)

        y_tri = grouped_gated_rmsnorm(x_tri, g_tri, w_tri, 512, 1e-5)
        assert y_tri.dtype == y_ref.dtype, (y_tri.dtype, y_ref.dtype)
        tol = 1e-5 if x_dtype == torch.float32 and w_dtype == torch.float32 else 1.5e-2
        assert max_abs_rel_err(y_tri.float(), y_ref.float()) <= tol, max_abs_rel_err(y_tri.float(), y_ref.float())

        dy = torch.randn_like(y_ref)
        (y_ref * dy).sum().backward()
        (y_tri * dy).sum().backward()
        for name, rg, tg in (("dx", x_ref.grad, x_tri.grad), ("dgate", g_ref.grad, g_tri.grad), ("dw", w_ref.grad, w_tri.grad)):
            assert fro_rel_err(tg.float(), rg.float()) <= tol, f"{x_dtype}/{w_dtype} {name}: {fro_rel_err(tg.float(), rg.float())}"
    log("  grouped gated RMSNorm fwd/bwd parity: PASS")


def test_relu2_parity(device: torch.device) -> None:
    x = torch.randn(4096, 1856, device=device, dtype=torch.bfloat16)
    x_ref, x_tri = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
    y_ref = torch.nn.functional.relu(x_ref.float()).square().to(torch.bfloat16)
    y_tri = fused_relu2(x_tri)
    assert max_abs_rel_err(y_tri.float(), y_ref.float()) <= 1e-2
    dy = torch.randn_like(y_ref)
    (y_ref * dy).sum().backward()
    (y_tri * dy).sum().backward()
    assert fro_rel_err(x_tri.grad.float(), x_ref.grad.float()) <= 1e-2
    log("  fused relu2 fwd/bwd parity: PASS")


def test_ssd_bf16_parity(device: torch.device) -> None:
    """bf16 SSD scan with bf16 chunk states matches fp32 reference within bf16 tolerance."""
    x, dt, A, B, C, D, dt_bias = _make_scan_inputs(2, 512, device, torch.bfloat16)
    ref_t = [t.detach().float().clone().requires_grad_(True) for t in (x, dt, A, B, C, D, dt_bias)]
    tri_t = [t.detach().clone().requires_grad_(True) for t in (x, dt, A, B, C, D, dt_bias)]
    ref_out, ref_fin = nemotron_h._grouped_chunk_scan(
        ref_t[0], ref_t[1], ref_t[2], ref_t[3], ref_t[4], 128, ref_t[5], ref_t[6], None, True, (0.0, float("inf"))
    )
    tri_out, tri_fin = mamba2_ssd_chunk_scan(
        tri_t[0], tri_t[1], tri_t[2], tri_t[3], tri_t[4], 128, tri_t[5], tri_t[6], None, True, (0.0, float("inf"))
    )
    assert fro_rel_err(tri_out.float(), ref_out) <= 2e-2, fro_rel_err(tri_out.float(), ref_out)
    assert fro_rel_err(tri_fin.float(), ref_fin) <= 2e-2, fro_rel_err(tri_fin.float(), ref_fin)
    g_out = torch.randn_like(ref_out)
    (ref_out * g_out).sum().backward()
    (tri_out * g_out.to(tri_out.dtype)).sum().backward()
    for name, rt, tt in zip(("x", "dt", "A", "B", "C", "D", "dt_bias"), ref_t, tri_t, strict=True):
        err = fro_rel_err(tt.grad.float(), rt.grad)
        assert err <= 3e-2, f"bf16 grad {name}: {err:.3e}"
    log("  bf16 SSD fwd/bwd parity (bf16 states): PASS")


def test_moe_router_parity(device: torch.device) -> None:
    """Fused sigmoid top-k router matches eager routing indices, weights, and logit gradients."""
    gen = torch.Generator(device=device).manual_seed(_SEED + 99)
    for dtype in (torch.float32, torch.bfloat16):
        for has_bias in (True, False):
            for norm_topk in (True, False):
                logits = torch.randn(1024, 128, generator=gen, device=device, dtype=dtype)
                bias = torch.randn(128, generator=gen, device=device, dtype=torch.float32) * 0.2 if has_bias else None
                z_ref = logits.detach().clone().requires_grad_(True)
                z_tri = logits.detach().clone().requires_grad_(True)

                scores = z_ref.float().sigmoid()
                sel = scores + bias if bias is not None else scores
                ref_idx = torch.topk(sel, k=6, dim=-1, sorted=False)[1]
                ref_w = scores.gather(1, ref_idx)
                if norm_topk:
                    ref_w = ref_w / (ref_w.sum(dim=-1, keepdim=True) + 1e-20)
                ref_w = ref_w * 2.5

                tri_idx, tri_w = fused_sigmoid_topk_route(
                    z_tri, bias, top_k=6, norm_topk_prob=norm_topk, routed_scaling_factor=2.5, norm_eps=1e-20
                )
                ref_ord = ref_idx.argsort(dim=-1)
                tri_ord = tri_idx.argsort(dim=-1)
                assert torch.equal(ref_idx.gather(1, ref_ord), tri_idx.gather(1, tri_ord))
                assert max_abs_rel_err(tri_w.gather(1, tri_ord), ref_w.gather(1, ref_ord)) <= 1e-5

                gw_sorted = torch.randn_like(ref_w)
                gw_ref = torch.empty_like(gw_sorted).scatter(1, ref_ord, gw_sorted)
                gw_tri = torch.empty_like(gw_sorted).scatter(1, tri_ord, gw_sorted)
                (ref_w * gw_ref).sum().backward()
                (tri_w * gw_tri).sum().backward()
                tol = 1e-5 if dtype == torch.float32 else 1.5e-2
                assert fro_rel_err(z_tri.grad.float(), z_ref.grad.float()) <= tol
    log("  fused MoE sigmoid top-k router fwd/bwd parity: PASS")


def test_fp32_out_linear_and_gather_parity(device: torch.device) -> None:
    """Tensor-core fp32-output router linear and Triton gather-permute match eager references."""
    gen = torch.Generator(device=device).manual_seed(_SEED + 123)
    for w_dtype in (torch.bfloat16, torch.float32):
        x = torch.randn(2048, 2688, generator=gen, device=device, dtype=torch.bfloat16)
        w = torch.randn(128, 2688, generator=gen, device=device, dtype=w_dtype) * 0.05
        x_ref, w_ref = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
        x_tc, w_tc = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
        with torch.amp.autocast("cuda", enabled=False):
            y_ref = torch.nn.functional.linear(x_ref.float(), w_ref.float())
        y_tc = fp32_out_linear(x_tc, w_tc)
        assert y_tc.dtype == torch.float32
        assert fro_rel_err(y_tc, y_ref) <= 2e-4, f"w_dtype={w_dtype} fwd: {fro_rel_err(y_tc, y_ref)}"
        dy = torch.randn_like(y_ref)
        (y_ref * dy).sum().backward()
        (y_tc * dy).sum().backward()
        assert x_tc.grad.dtype == x.dtype and w_tc.grad.dtype == w.dtype
        assert fro_rel_err(x_tc.grad.float(), x_ref.grad.float()) <= 2e-3
        assert fro_rel_err(w_tc.grad.float(), w_ref.grad.float()) <= 2e-3

    # Verify Triton gather-permute on contiguous and row-strided inputs
    padded = torch.randn(512, 2816, generator=gen, device=device, dtype=torch.bfloat16)
    tokens = padded[:, :2688]
    idx = torch.randint(0, 512, (3072,), generator=gen, device=device, dtype=torch.long)
    inv_map = torch.full((512, 6), 3072, device=device, dtype=torch.long)
    out = MoEGatherPermute.apply(tokens, idx, inv_map)
    ref = tokens.index_select(0, idx)
    assert torch.equal(out, ref)
    log("  fp32_out_linear + Triton gather_permute parity: PASS")


def test_mamba2_cudagraph_parity(device: torch.device) -> None:
    """Per-mixer Mamba-2 SSD CUDA Graph capture+replay matches eager SSD fwd/bwd on non-contiguous mixer views."""
    config = NemotronHConfig(**NEMOTRON_H_RELEASE_TEXT_CONFIG)
    config._attn_implementation = "sdpa"
    torch.manual_seed(_SEED + 77)
    blk_ref = nemotron_modeling.NemotronHBlock(config, layer_idx=0).to(device=device, dtype=torch.bfloat16).train()
    blk_cg = nemotron_modeling.NemotronHBlock(config, layer_idx=0).to(device=device, dtype=torch.bfloat16).train()
    blk_cg.load_state_dict(blk_ref.state_dict())
    xs = [torch.randn(1, 512, config.hidden_size, device=device, dtype=torch.bfloat16) for _ in range(3)]
    dys = [torch.randn_like(x) for x in xs]
    for step_idx, (x0, dy) in enumerate(zip(xs, dys, strict=True)):
        blk_ref.zero_grad(set_to_none=True)
        blk_cg.zero_grad(set_to_none=True)
        xr = x0.clone().requires_grad_(True)
        xc = x0.clone().requires_grad_(True)
        with env_pinned("HALO_MAMBA2_CUDAGRAPH", "0"):
            yr = blk_ref(xr)
            yr.backward(dy)
        with env_pinned("HALO_MAMBA2_CUDAGRAPH", "1"):
            yc = blk_cg(xc)
            yc.backward(dy)
        assert fro_rel_err(yc.float(), yr.float()) <= 5e-3, f"step {step_idx} fwd: {fro_rel_err(yc.float(), yr.float())}"
        assert fro_rel_err(xc.grad.float(), xr.grad.float()) <= 5e-3
    assert len(nemotron_h._SSD_GRAPHS.get(blk_cg.mixer, {})) >= 1
    log("  Mamba-2 SSD CUDA Graph capture+replay parity: PASS")


def benchmark_mamba_block(device: torch.device) -> dict[str, float]:
    """Compare eager vs Triton Mamba-2 block fwd+bwd latency at Nemotron-3.5-Lightning's exact shape."""
    config = NemotronHConfig(**NEMOTRON_H_RELEASE_TEXT_CONFIG)
    config._attn_implementation = "sdpa"
    block = nemotron_modeling.NemotronHBlock(config, layer_idx=0).to(device=device, dtype=torch.bfloat16).train()
    metrics: dict[str, float] = {}
    for seqlen in (4096, 8192):
        hidden = torch.randn(1, seqlen, config.hidden_size, device=device, dtype=torch.bfloat16, requires_grad=True)
        for label, enabled in (("eager", "0"), ("triton", "1")):
            os.environ["HALO_MAMBA2_KERNEL"] = enabled
            os.environ["HALO_GROUPED_GATED_RMSNORM"] = enabled
            # Warmup
            for _ in range(2):
                block.zero_grad(set_to_none=True)
                hidden.grad = None
                block(hidden).float().sum().backward()
            torch.cuda.synchronize()
            times = []
            for _ in range(5):
                block.zero_grad(set_to_none=True)
                hidden.grad = None
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                block(hidden).float().sum().backward()
                torch.cuda.synchronize()
                times.append((time.perf_counter() - t0) * 1e3)
            metrics[f"mamba_block_s{seqlen}_{label}_ms"] = round(statistics.median(times), 3)
        os.environ["HALO_MAMBA2_KERNEL"] = "1"
        os.environ["HALO_GROUPED_GATED_RMSNORM"] = "1"
        speedup = metrics[f"mamba_block_s{seqlen}_eager_ms"] / metrics[f"mamba_block_s{seqlen}_triton_ms"]
        metrics[f"mamba_block_s{seqlen}_speedup"] = round(speedup, 2)
        log(
            f"  S={seqlen}: eager={metrics[f'mamba_block_s{seqlen}_eager_ms']:.2f} ms, "
            f"triton={metrics[f'mamba_block_s{seqlen}_triton_ms']:.2f} ms ({speedup:.2f}x)"
        )
    return metrics


@gpu_test_main(exact_world_size=1, prefix="mamba2_ssd")
def run(ctx):
    apply_nemotron_h_patches()
    device = ctx.device
    checks: dict[str, bool] = {}
    record_check(checks, "ssd_fp32_parity", lambda: test_ssd_fp32_parity(device))
    record_check(checks, "ssd_packed_seq_idx_fp32", lambda: test_ssd_packed_seq_idx_fp32(device))
    record_check(checks, "ssd_bf16_parity", lambda: test_ssd_bf16_parity(device))
    record_check(checks, "grouped_gated_rmsnorm_parity", lambda: test_grouped_gated_rmsnorm_parity(device))
    record_check(checks, "relu2_parity", lambda: test_relu2_parity(device))
    record_check(checks, "moe_router_parity", lambda: test_moe_router_parity(device))
    record_check(checks, "fp32_out_linear_and_gather", lambda: test_fp32_out_linear_and_gather_parity(device))
    record_check(checks, "mamba2_cudagraph_parity", lambda: test_mamba2_cudagraph_parity(device))
    metrics = benchmark_mamba_block(device)
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
