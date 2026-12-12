#!/usr/bin/env python
"""GPU parity and throughput checks for active-row compacted, memory-budgeted fused linear cross-entropy."""

from __future__ import annotations

import statistics
import time

import torch
from liger_kernel.transformers.model.loss_utils import LigerForCausalLMLoss, unpack_cross_entropy_result

from halo.kernels.fused_lce import choose_lce_chunk_size, fast_fused_linear_ce_loss
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log


def _check_parity_vs_liger(device: torch.device) -> None:
    vocab_size, hidden_size = 32768, 1024
    torch.manual_seed(11)
    w_init = torch.randn(vocab_size, hidden_size, device=device, dtype=torch.bfloat16) * 0.02

    for batch, seq, ignore_frac in ((1, 1024, 0.5), (2, 1536, 0.35), (1, 512, 0.0), (1, 256, 1.0)):
        for trainable_w in (True, False):
            h = torch.randn(batch, seq, hidden_size, device=device, dtype=torch.bfloat16)
            labels = torch.randint(0, vocab_size, (batch, seq), device=device)
            if ignore_frac >= 1.0:
                labels.fill_(-100)
            elif ignore_frac > 0.0:
                labels[:, : int(seq * ignore_frac)] = -100
            n_items = int((labels[:, 1:] != -100).sum().item())

            h_ref = h.clone().requires_grad_(True)
            w_ref = w_init.clone().requires_grad_(trainable_w)
            res_ref = LigerForCausalLMLoss(
                hidden_states=h_ref,
                lm_head_weight=w_ref,
                labels=labels,
                hidden_size=hidden_size,
                num_items_in_batch=n_items if n_items > 0 else None,
            )
            loss_ref, _, acc_ref, _ = unpack_cross_entropy_result(res_ref)
            loss_ref.backward()

            h_f = h.clone().requires_grad_(True)
            w_f = w_init.clone().requires_grad_(trainable_w)
            loss_f, acc_f = fast_fused_linear_ce_loss(
                h_f,
                w_f,
                labels=labels,
                num_items_in_batch=n_items if n_items > 0 else None,
            )
            loss_f.backward()

            torch.testing.assert_close(loss_f, loss_ref, atol=2e-3, rtol=2e-3)
            torch.testing.assert_close(h_f.grad, h_ref.grad, atol=2e-2, rtol=2e-2)
            if trainable_w:
                torch.testing.assert_close(w_f.grad, w_ref.grad, atol=2e-2, rtol=2e-2)
            if acc_ref is not None and n_items > 0:
                torch.testing.assert_close(acc_f, acc_ref.to(acc_f.dtype), atol=1e-3, rtol=1e-3)


def _check_chunk_sizing() -> None:
    assert choose_lce_chunk_size(512, 131072, 2) == 512
    assert choose_lce_chunk_size(4096, 131072, 2) == 2048
    assert choose_lce_chunk_size(16384, 202048, 2) == 1280
    assert choose_lce_chunk_size(0, 131072, 2) == 1


def _benchmark_fast_lce(device: torch.device) -> dict[str, float]:
    vocab_size, hidden_size = 131072, 2688
    torch.manual_seed(0)
    w = torch.randn(vocab_size, hidden_size, device=device, dtype=torch.bfloat16) * 0.02
    metrics: dict[str, float] = {}

    for seq in (1024, 4096):
        h = torch.randn(1, seq, hidden_size, device=device, dtype=torch.bfloat16, requires_grad=True)
        w_t = w.clone().requires_grad_(True)
        labels = torch.randint(0, vocab_size, (1, seq), device=device)
        labels[:, : seq // 2] = -100
        n_items = int((labels[:, 1:] != -100).sum().item())

        def _bench(fn) -> float:
            for _ in range(2):
                fn()
            torch.cuda.synchronize()
            ts = []
            for _ in range(8):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                fn()
                torch.cuda.synchronize()
                ts.append((time.perf_counter() - t0) * 1e3)
            return statistics.median(ts)

        def _run_liger():
            h.grad = w_t.grad = None
            r = LigerForCausalLMLoss(
                hidden_states=h,
                lm_head_weight=w_t,
                labels=labels,
                hidden_size=hidden_size,
                num_items_in_batch=n_items,
            )
            unpack_cross_entropy_result(r)[0].backward()

        def _run_fast():
            h.grad = w_t.grad = None
            fast_fused_linear_ce_loss(h, w_t, labels=labels, num_items_in_batch=n_items)[0].backward()

        t_liger = _bench(_run_liger)
        t_fast = _bench(_run_fast)
        speedup = t_liger / t_fast
        log(f"  FastLCE T={seq} (50% active, V=131k): Liger={t_liger:.2f} ms, FastLCE={t_fast:.2f} ms ({speedup:.2f}x)")
        metrics[f"t{seq}_liger_ms"] = round(t_liger, 2)
        metrics[f"t{seq}_fast_ms"] = round(t_fast, 2)
        metrics[f"t{seq}_speedup"] = round(speedup, 2)
    return metrics


@gpu_test_main(exact_world_size=1, prefix="fused_lce")
def run(ctx):
    device = ctx.device
    checks: dict[str, bool] = {}
    record_check(checks, "chunk_sizing", _check_chunk_sizing)
    record_check(checks, "parity_vs_liger", lambda: _check_parity_vs_liger(device))
    metrics = _benchmark_fast_lce(device)
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
