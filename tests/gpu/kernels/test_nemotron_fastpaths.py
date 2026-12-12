#!/usr/bin/env python
"""Training-mode parity under dynamic packed inputs, changing parameters, dropout, and gradient storage reuse."""

import gc

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import NemotronHConfig
from transformers.models.nemotron_h import modeling_nemotron_h as modeling

from halo.env import env_pinned
from halo.kernels import fused_lora
from halo.models.families import nemotron_h
from halo.models.fused_lora import apply_fused_lora_patch
from halo.trainers.parallelism import grad_clipping
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import NEMOTRON_H_RELEASE_TEXT_CONFIG
from tests.common.rank_log import log


def _cos(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    if torch.equal(a, b):
        assert torch.isfinite(a).all()
        return 1.0
    cos = F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()
    assert cos > 0.9999, cos
    return cos


def test_norm(device):
    assert hasattr(grad_clipping, "multi_tensor_norm_sq"), "missing multi-tensor implementation"
    for dtype in (torch.bfloat16, torch.float32):
        for i in range(10):
            sizes = [0, 1, 5, 8191, 8192, 8193, 65537, 1048576] + [256 + i % 2] * 270
            grads = [torch.randn(n, dtype=dtype, device=device) for n in sizes]
            ref = sum(t.float().square().sum() for t in grads)
            got = grad_clipping.multi_tensor_norm_sq(grads)
            torch.testing.assert_close(got, ref, rtol=2e-5, atol=1e-6)
            _cos(got.reshape(1), ref.reshape(1))
        grads[2][0] = torch.nan
        assert grad_clipping.local_grad_norm_sq(grads, device=device).isnan()
    g = torch.randn((128, 7), device=device)[:, 1:]
    torch.testing.assert_close(grad_clipping.local_grad_norm_sq([g], device=device), g.square().sum())
    assert grad_clipping.local_grad_norm_sq([], device=device).item() == 0


def test_philox(device):
    assert hasattr(fused_lora, "fused_philox_lora_a_fwd"), "missing dense Philox implementation"
    for m, k in [(1024, 2688), (8192, 2688), (8193, 260), (40960, 4096)]:
        x = torch.randn((m, k), device=device, dtype=torch.bfloat16)
        w = torch.randn((32, k), device=device, dtype=torch.bfloat16) * 0.02
        dh = torch.randn((m, 32), device=device, dtype=torch.bfloat16)
        seed, p = 2**44 + 11, 0.05
        dropped = fused_lora.philox_dropout(x, p, seed)
        c2 = _cos(fused_lora.fused_philox_lora_a_fwd(x, w, p, seed, 2.0), (dropped @ w.t()) * 2)
        c3 = _cos(fused_lora.fused_philox_lora_dwa(dh, x, p, seed), dh.t() @ dropped)
        dx = x.clone()
        fused_lora.add_philox_dropout_inplace_(dx, dh @ w, p, seed)
        c4 = _cos(fused_lora.fused_addmm_philox_dropout_inplace_(x, dh, w, p, seed), dx)
        log(f"DENSE M={m} K={k} cos={c2:.8f},{c3:.8f},{c4:.8f}")
    h = torch.randn(65537, 32, device=device, dtype=torch.bfloat16)
    weights = torch.randn(3, 32, 128, device=device, dtype=h.dtype)
    offs = torch.tensor([17000, 17000, len(h)], device=device, dtype=torch.int32)
    ref = torch.cat([h[:17000] @ weights[0], h[17000:] @ weights[2]])
    _cos(fused_lora._grouped_lora_addmm_(torch.zeros_like(ref), h, weights, offs), ref)


def test_graph(device, lora):
    cfg = NemotronHConfig(**NEMOTRON_H_RELEASE_TEXT_CONFIG)
    cfg._attn_implementation = "sdpa"
    apply_fused_lora_patch()
    nemotron_h.apply_nemotron_h_patches()
    assert hasattr(nemotron_h, "_block_graph"), "missing whole-block graph"
    for t in (1024, 2048, 4096):
        # Force retirement of the previous layer's graph before capturing another on the same stream.
        gc.collect()
        block = modeling.NemotronHBlock(cfg, layer_idx=0)
        if lora:
            adapter = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, target_modules=["in_proj", "out_proj"])
            block = get_peft_model(block, adapter).get_base_model()
            for name in ("in_proj", "out_proj"):
                proj = getattr(block.mixer, name)
                torch.nn.init.normal_(proj.lora_B["default"].weight, std=0.01)
        block.to(device=device, dtype=torch.bfloat16).train()
        trainable = [p for p in block.parameters() if p.requires_grad]
        for i in range(3):
            x = torch.randn(1, t, cfg.hidden_size, device=device, dtype=torch.bfloat16, requires_grad=True)
            seq = torch.zeros(1, t, device=device, dtype=torch.int32)
            seq[:, t // 2 + i * 17 :] = 1
            dy = torch.randn_like(x)
            with torch.no_grad():
                trainable[-1].add_(0.0005)
            rng, gpu_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
            with env_pinned("HALO_MAMBA2_CUDAGRAPH", "0"), env_pinned("HALO_FUSED_GATED_NORM_LINEAR", "0"):
                y = block(x, seq_idx=seq)
                ref = torch.autograd.grad(y, (x, *trainable), dy)
            cpu_after, gpu_after = torch.get_rng_state(), torch.cuda.get_rng_state()
            torch.set_rng_state(rng)
            torch.cuda.set_rng_state(gpu_rng)
            with env_pinned("HALO_MAMBA2_CUDAGRAPH", "1"):
                z = block(x, seq_idx=seq)
                got = torch.autograd.grad(z, (x, *trainable), dy)
            assert torch.equal(torch.get_rng_state(), cpu_after)
            assert torch.equal(torch.cuda.get_rng_state(), gpu_after)
            low = min(_cos(a, b) for a, b in zip((y, *ref), (z, *got), strict=True))
            log(f"BLOCK T={t} lora={lora} step={i} min_cos={low:.8f}")
        assert getattr(block, "_halo_block_replays", 0) == (2 if t <= 2048 else 0)
        if t == 4096:
            assert getattr(block.mixer, "_halo_norm_out_wired", False)
            assert not any("_halo_fused_out_proj" in k for k in block.state_dict())
        del block, got, ref, z, y, trainable


def test_stacked(device):
    cfg = NemotronHConfig(**NEMOTRON_H_RELEASE_TEXT_CONFIG)
    cfg._attn_implementation = "sdpa"
    blocks = [modeling.NemotronHBlock(cfg, layer_idx=0).to(device, torch.bfloat16).train() for _ in range(4)]
    params = [p for block in blocks for p in block.parameters()]
    for step in range(3):
        x = torch.randn(1, 1024, cfg.hidden_size, device=device, dtype=torch.bfloat16, requires_grad=True)
        seq = torch.arange(1024, device=device, dtype=torch.int32).view(1, -1) // (256 + step)
        dy = torch.randn_like(x)
        outputs = []
        for mode in ("0", "1"):
            with env_pinned("HALO_MAMBA2_CUDAGRAPH", mode):
                y = x
                for block in blocks:
                    y = block(y, seq_idx=seq)
                outputs.append((y, *torch.autograd.grad(y, (x, *params), dy)))
        for a, b in zip(*outputs, strict=True):
            _cos(a, b)
    assert all(block._halo_block_replays == 2 for block in blocks)


@gpu_test_main(exact_world_size=1, prefix="nemotron_fastpaths")
def run(ctx):
    torch.manual_seed(717)
    checks = {}
    record_check(checks, "norm", lambda: test_norm(ctx.device))
    record_check(checks, "philox", lambda: test_philox(ctx.device))
    record_check(checks, "full_graph", lambda: test_graph(ctx.device, False))
    record_check(checks, "lora_graph", lambda: test_graph(ctx.device, True))
    record_check(checks, "stacked_graph", lambda: test_stacked(ctx.device))
    return {"checks": checks, "metrics": {}}


if __name__ == "__main__":
    run()
