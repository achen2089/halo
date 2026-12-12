#!/usr/bin/env python
"""GPU parity checks for Hopper SM90 SonicMoE, QuACK ReLU2-MLP, Philox dropout, and zero-save GatedRMSNorm linear."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from halo.kernels import sonic_moe as sonic_moe_mod
from halo.kernels.fused_gated_rmsnorm_linear import _FusedGatedRMSNormFrozenLoRA, _FusedGatedRMSNormLinear
from halo.kernels.grouped_gated_rmsnorm import grouped_gated_rmsnorm
from halo.kernels.moe_permute import MoEGatherPermute, MoEWeightedUnpermute, build_inv_map
from halo.kernels.relu2 import fused_relu2
from halo.kernels.sonic_moe import (
    _fast_gather_rows,
    _fast_gather_rows_dropout,
    _fused_dx_lora_philox_bwd_,
    _fused_gather_philox_lora_up_bwd,
    _fused_gather_philox_lora_up_fwd,
    _fused_philox_grouped_lora_a_bwd,
    _fused_philox_grouped_lora_a_fwd,
    _quack_ops,
    add_philox_dropout_inplace_,
    apply_philox_dropout_inplace_,
    quack_relu2_mlp,
    sonic_moe_relu2_ffn,
    sonic_moe_relu2_lora_ffn,
    warm_sonic_moe_relu2,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item())


def _is_sm90_with_quack(device: torch.device) -> bool:
    return torch.cuda.get_device_capability(device)[0] >= 9 and _quack_ops() is not None


def _check_philox_dropout_parity(device: torch.device) -> None:
    torch.manual_seed(7)
    src = torch.randn(512, 1024, device=device, dtype=torch.bfloat16)
    idx = torch.randint(0, 512, (2048,), device=device, dtype=torch.int32)
    seed = 987654321
    g_fused = _fast_gather_rows_dropout(src, idx, 0.05, seed)
    g_ref = apply_philox_dropout_inplace_(_fast_gather_rows(src, idx), 0.05, seed)
    max_diff = float((g_fused.float() - g_ref.float()).abs().max().item())
    zero_frac = float((g_fused == 0).float().mean().item())
    log(f"  Philox gather vs inplace: max_diff={max_diff:.2e}, zero_frac={zero_frac:.4f}")
    assert max_diff == 0.0, f"expected bit-exact Philox parity, got {max_diff}"
    assert 0.045 < zero_frac < 0.055, f"unexpected dropout fraction {zero_frac}"


def _check_sonic_moe_full_sft_parity(device: torch.device) -> None:
    if not _is_sm90_with_quack(device):
        log("  Skipping SonicMoE Full SFT check (requires SM90 + quack)")
        return
    E, H, I, K, N_tok = 8, 512, 1024, 4, 256
    counts = [160, 128, 192, 0, 144, 112, 160, 128]
    M = sum(counts)
    torch.manual_seed(11)
    offs = torch.cumsum(torch.tensor(counts, device=device, dtype=torch.int32), 0, dtype=torch.int32)
    idx = (torch.arange(M, device=device, dtype=torch.int32) % N_tok).contiguous()
    inv = build_inv_map(idx.long(), N_tok, K)

    warm_sonic_moe_relu2(E, H, I, K, device, torch.bfloat16)

    orig_lg_thresh = sonic_moe_mod._LARGE_SONIC_MOE_TOKENS
    try:
        for lg_thresh in (orig_lg_thresh, 0):
            sonic_moe_mod._LARGE_SONIC_MOE_TOKENS = lg_thresh
            for elide in (False, True):
                x0 = torch.randn(N_tok, H, device=device, dtype=torch.bfloat16)
                w0 = torch.rand(M, device=device, dtype=torch.float32) * 0.5 + 0.1
                up0 = torch.randn(E, H, I, device=device, dtype=torch.bfloat16) * 0.02
                dn0 = torch.randn(E, I, H, device=device, dtype=torch.bfloat16) * 0.02
                dy = torch.randn(N_tok, H, device=device, dtype=torch.bfloat16)

                xr, wr, upr, dnr = (t.clone().requires_grad_(True) for t in (x0, w0, up0, dn0))
                sr = MoEGatherPermute.apply(xr, idx.long(), inv)
                pr = F.grouped_mm(sr, upr, offs=offs)
                ar = fused_relu2(pr)
                er = F.grouped_mm(ar, dnr, offs=offs)
                yr = MoEWeightedUnpermute.apply(er, wr.to(torch.bfloat16), idx.long(), inv)
                yr.backward(dy)

                xs, ws, ups, dns = (t.clone().requires_grad_(True) for t in (x0, w0, up0, dn0))
                ys = sonic_moe_relu2_ffn(xs, ws, ups, dns, offs, idx, inv, elide_output=elide)
                ys.backward(dy)

                if not elide:
                    assert _cos(yr, ys) > 0.9999
                for name, got, ref in (
                    ("dx", xs.grad, xr.grad),
                    ("dw", ws.grad, wr.grad),
                    ("dup", ups.grad, upr.grad),
                    ("ddn", dns.grad, dnr.grad),
                ):
                    c = _cos(got, ref)
                    assert c > 0.9998, f"Full SFT lg_thresh={lg_thresh} elide={elide} {name} cos={c}"
                assert float(ups.grad[3].abs().max().item()) == 0.0
                assert float(dns.grad[3].abs().max().item()) == 0.0
    finally:
        sonic_moe_mod._LARGE_SONIC_MOE_TOKENS = orig_lg_thresh


def _check_sonic_moe_lora_parity(device: torch.device) -> None:
    if not _is_sm90_with_quack(device):
        log("  Skipping SonicMoE LoRA check (requires SM90 + quack)")
        return
    E, H, I, R, K, N_tok = 8, 512, 1024, 32, 4, 256
    counts = [160, 128, 192, 0, 144, 112, 160, 128]
    M = sum(counts)
    torch.manual_seed(17)
    offs = torch.cumsum(torch.tensor(counts, device=device, dtype=torch.int32), 0, dtype=torch.int32)
    idx = (torch.arange(M, device=device, dtype=torch.int32) % N_tok).contiguous()
    inv = build_inv_map(idx.long(), N_tok, K)

    warm_sonic_moe_relu2(E, H, I, K, device, torch.bfloat16, lora_rank=R, lora_dropout=0.05)

    for drop_p in (0.0, 0.05):
        for elide in (False, True):
            x0 = torch.randn(N_tok, H, device=device, dtype=torch.bfloat16)
            w0 = torch.rand(M, device=device, dtype=torch.float32) * 0.5 + 0.1
            up_w = torch.randn(E, H, I, device=device, dtype=torch.bfloat16) * 0.02
            dn_w = torch.randn(E, I, H, device=device, dtype=torch.bfloat16) * 0.02
            ua0 = torch.randn(E, H, R, device=device, dtype=torch.bfloat16) * 0.02
            ub0 = torch.randn(E, R, I, device=device, dtype=torch.bfloat16) * 0.02
            da0 = torch.randn(E, I, R, device=device, dtype=torch.bfloat16) * 0.02
            db0 = torch.randn(E, R, H, device=device, dtype=torch.bfloat16) * 0.02
            dy = torch.randn(N_tok, H, device=device, dtype=torch.bfloat16)

            with torch.random.fork_rng(devices=[device]):
                torch.manual_seed(1234)
                seed_up = int(torch.randint(0, (1 << 62) - 1, (1,), dtype=torch.int64).item()) if drop_p > 0.0 else 0
                seed_dn = int(torch.randint(0, (1 << 62) - 1, (1,), dtype=torch.int64).item()) if drop_p > 0.0 else 0

                xr, wr, uar, ubr, dar, dbr = (t.clone().requires_grad_(True) for t in (x0, w0, ua0, ub0, da0, db0))
                mask_up = (
                    apply_philox_dropout_inplace_(torch.ones((M, H), device=device, dtype=torch.float32), drop_p, seed_up)
                    if drop_p > 0.0
                    else None
                )
                mask_dn = (
                    apply_philox_dropout_inplace_(torch.ones((M, I), device=device, dtype=torch.float32), drop_p, seed_dn)
                    if drop_p > 0.0
                    else None
                )
                sr = MoEGatherPermute.apply(xr, idx.long(), inv)
                sr_d = (sr.float() * mask_up).to(torch.bfloat16) if mask_up is not None else sr
                pr = F.grouped_mm(sr, up_w, offs=offs) + 2.0 * F.grouped_mm(
                    F.grouped_mm(sr_d, uar, offs=offs), ubr, offs=offs
                )
                ar = fused_relu2(pr)
                ar_d = (ar.float() * mask_dn).to(torch.bfloat16) if mask_dn is not None else ar
                er = F.grouped_mm(ar, dn_w, offs=offs) + 2.0 * F.grouped_mm(
                    F.grouped_mm(ar_d, dar, offs=offs), dbr, offs=offs
                )
                yr = MoEWeightedUnpermute.apply(er, wr.to(torch.bfloat16), idx.long(), inv)
                yr.backward(dy)

                torch.manual_seed(1234)
                xs, ws, uas, ubs, das, dbs = (t.clone().requires_grad_(True) for t in (x0, w0, ua0, ub0, da0, db0))
                ys = sonic_moe_relu2_lora_ffn(
                    xs,
                    ws,
                    up_w,
                    uas,
                    ubs,
                    dn_w,
                    das,
                    dbs,
                    2.0,
                    offs,
                    idx,
                    inv,
                    elide_output=elide,
                    dropout_p=drop_p,
                )
                ys.backward(dy)

            if not elide:
                assert _cos(yr, ys) > 0.9999
            for name, got, ref in (
                ("dx", xs.grad, xr.grad),
                ("dw", ws.grad, wr.grad),
                ("dua", uas.grad, uar.grad),
                ("dub", ubs.grad, ubr.grad),
                ("dda", das.grad, dar.grad),
                ("ddb", dbs.grad, dbr.grad),
            ):
                c = _cos(got, ref)
                assert c > 0.9998, f"LoRA drop={drop_p} elide={elide} {name} cos={c}"
            assert float(uas.grad[3].abs().max().item()) == 0.0
            assert float(dbs.grad[3].abs().max().item()) == 0.0


def _check_quack_relu2_mlp_parity(device: torch.device) -> None:
    if not _is_sm90_with_quack(device):
        log("  Skipping QuACK ReLU2-MLP check (requires SM90 + quack)")
        return
    torch.manual_seed(23)
    for elide in (False, True):
        x0 = torch.randn(2, 256, 512, device=device, dtype=torch.bfloat16)
        up0 = torch.randn(1024, 512, device=device, dtype=torch.bfloat16) * 0.02
        dn0 = torch.randn(512, 1024, device=device, dtype=torch.bfloat16) * 0.02
        dy = torch.randn(2, 256, 512, device=device, dtype=torch.bfloat16)

        xr, upr, dnr = (t.clone().requires_grad_(True) for t in (x0, up0, dn0))
        yr = F.linear(fused_relu2(F.linear(xr, upr)), dnr)
        yr.backward(dy)

        xq, upq, dnq = (t.clone().requires_grad_(True) for t in (x0, up0, dn0))
        yq = quack_relu2_mlp(xq, upq, dnq, elide_output=elide)
        yq.backward(dy)

        if not elide:
            assert _cos(yr, yq) > 0.9999
        for name, got, ref in (("dx", xq.grad, xr.grad), ("dup", upq.grad, upr.grad), ("ddn", dnq.grad, dnr.grad)):
            assert _cos(got, ref) > 0.9998, f"QuACK MLP elide={elide} {name}"


def _check_fused_gated_rmsnorm_linear_parity(device: torch.device) -> None:
    torch.manual_seed(31)
    B, S, D, N, R, G = 2, 128, 512, 256, 32, 64
    x0 = torch.randn(B, S, D, device=device, dtype=torch.bfloat16)
    g0 = torch.randn(B, S, D, device=device, dtype=torch.bfloat16)
    wn0 = torch.randn(D, device=device, dtype=torch.bfloat16) * 0.5 + 1.0
    wb0 = torch.randn(N, D, device=device, dtype=torch.bfloat16) * 0.02
    wa0 = torch.randn(R, D, device=device, dtype=torch.bfloat16) * 0.02
    wbl0 = torch.randn(N, R, device=device, dtype=torch.bfloat16) * 0.02
    dy = torch.randn(B, S, N, device=device, dtype=torch.bfloat16)

    for elide in (False, True):
        xr, gr, wnr, wbr = (t.clone().requires_grad_(True) for t in (x0, g0, wn0, wb0))
        yr = F.linear(grouped_gated_rmsnorm(xr, gr, wnr, G, 1e-5), wbr)
        yr.backward(dy)

        xf, gf, wnf, wbf = (t.clone().requires_grad_(True) for t in (x0, g0, wn0, wb0))
        yf = _FusedGatedRMSNormLinear.apply(xf, gf, wnf, wbf, None, G, 1e-5, elide)
        yf.backward(dy)
        if not elide:
            assert _cos(yr, yf) > 0.9999
        for got, ref in ((xf.grad, xr.grad), (gf.grad, gr.grad), (wnf.grad, wnr.grad), (wbf.grad, wbr.grad)):
            assert _cos(got, ref) > 0.9998

    for drop_p in (0.0, 0.05):
        for elide in (False, True):
            with torch.random.fork_rng(devices=[device]):
                torch.manual_seed(4321)
                seed = int(torch.randint(0, (1 << 62) - 1, (1,), dtype=torch.int64).item()) if drop_p > 0.0 else 0
                xr, gr, wnr, war, wblr = (t.clone().requires_grad_(True) for t in (x0, g0, wn0, wa0, wbl0))
                nr = grouped_gated_rmsnorm(xr, gr, wnr, G, 1e-5)
                if drop_p > 0.0:
                    m = apply_philox_dropout_inplace_(
                        torch.ones((B * S, D), device=device, dtype=torch.float32), drop_p, seed
                    ).view(B, S, D)
                    nr_d = (nr.float() * m).to(torch.bfloat16)
                else:
                    nr_d = nr
                yr = F.linear(nr, wb0) + 2.0 * F.linear(F.linear(nr_d, war), wblr)
                yr.backward(dy)

                torch.manual_seed(4321)
                xf, gf, wnf, waf, wblf = (t.clone().requires_grad_(True) for t in (x0, g0, wn0, wa0, wbl0))
                yf = _FusedGatedRMSNormFrozenLoRA.apply(xf, gf, wnf, wb0, waf, wblf, 2.0, G, 1e-5, elide, drop_p)
                yf.backward(dy)

            if not elide:
                assert _cos(yr, yf) > 0.9999
            for got, ref in (
                (xf.grad, xr.grad),
                (gf.grad, gr.grad),
                (wnf.grad, wnr.grad),
                (waf.grad, war.grad),
                (wblf.grad, wblr.grad),
            ):
                assert _cos(got, ref) > 0.9998


def _check_fused_gather_philox_lora_up_parity(device: torch.device) -> None:
    torch.manual_seed(17)
    n_src, hidden, rank, n_exp = 1024, 1024, 32, 16
    counts = torch.randint(16, 256, (n_exp,), device=device, dtype=torch.int32)
    offs = torch.cumsum(counts, dim=0).to(torch.int32)
    total_m = int(offs[-1].item())
    src = torch.randn(n_src, hidden, device=device, dtype=torch.bfloat16)
    idx = torch.randint(0, n_src, (total_m,), device=device, dtype=torch.int32)
    wa = torch.randn(n_exp, hidden, rank, device=device, dtype=torch.bfloat16) * 0.05
    dh = torch.randn(total_m, rank, device=device, dtype=torch.bfloat16)
    seed = 123456789
    for drop_p in (0.0, 0.05):
        recv_ref = _fast_gather_rows_dropout(src, idx, drop_p, seed)
        h_ref = F.grouped_mm(recv_ref, wa, offs=offs)
        dwa_ref = F.grouped_mm(recv_ref.t(), dh, offs=offs)
        h_got = _fused_gather_philox_lora_up_fwd(src, idx, wa, offs, drop_p, seed, max(256, total_m // 2))
        dwa_got = _fused_gather_philox_lora_up_bwd(src, idx, dh, offs, n_exp, drop_p, seed)
        cos_f = _cos(h_got, h_ref)
        cos_b = _cos(dwa_got, dwa_ref)
        log(f"  Fused gather+Philox+LoRA-up (p={drop_p}): cos_fwd={cos_f:.6f}, cos_bwd={cos_b:.6f}")
        assert cos_f > 0.9999 and cos_b > 0.9999


def _check_fused_philox_lora_k2_k2b_k4_parity(device: torch.device) -> None:
    torch.manual_seed(29)
    n_exp, k_dim, n_dim, rank = 16, 1856, 1024, 32
    counts = torch.randint(16, 256, (n_exp,), device=device, dtype=torch.int32)
    counts[3] = 0
    offs = torch.cumsum(counts, dim=0).to(torch.int32)
    total_m = int(offs[-1].item())
    pre = torch.randn(total_m, k_dim, device=device, dtype=torch.bfloat16)
    wa = torch.randn(n_exp, k_dim, rank, device=device, dtype=torch.bfloat16) * 0.05
    upa = torch.randn(n_exp, n_dim, rank, device=device, dtype=torch.bfloat16) * 0.05
    dh = torch.randn(total_m, rank, device=device, dtype=torch.bfloat16)
    dx_init = torch.randn(total_m, n_dim, device=device, dtype=torch.bfloat16)
    seed = 246813579
    hint = max(256, total_m // 2)
    for drop_p in (0.0, 0.05):
        post_ref = fused_relu2(pre)
        post_drop = apply_philox_dropout_inplace_(post_ref.clone(), drop_p, seed) if drop_p > 0.0 else post_ref
        h_ref = F.grouped_mm(post_drop, wa, offs=offs)
        dwa_ref = F.grouped_mm(post_drop.t(), dh, offs=offs)
        dx_ref = dx_init.clone()
        add_philox_dropout_inplace_(dx_ref, F.grouped_mm(dh, upa.transpose(-2, -1), offs=offs), drop_p, seed)

        h_k2_post = _fused_philox_grouped_lora_a_fwd(post_ref, wa, offs, drop_p, seed, hint, do_relu2=False)
        h_k2_pre = _fused_philox_grouped_lora_a_fwd(pre, wa, offs, drop_p, seed, hint, do_relu2=True)
        dwa_k2b = _fused_philox_grouped_lora_a_bwd(post_ref, dh, offs, n_exp, drop_p, seed)
        dx_k4 = _fused_dx_lora_philox_bwd_(dx_init.clone(), dh, upa, offs, drop_p, seed, hint)

        for label, got, ref in (
            ("k2_post", h_k2_post, h_ref),
            ("k2_pre_relu2", h_k2_pre, h_ref),
            ("k2b_dwa", dwa_k2b, dwa_ref),
            ("k4_dx", dx_k4, dx_ref),
        ):
            c = _cos(got, ref)
            assert c > 0.9998, f"{label} drop={drop_p} cos={c}"
        assert float(dwa_k2b[3].abs().max().item()) == 0.0
    log("  Fused Philox LoRA K2/K2b/K4 parity: PASS")


@gpu_test_main(exact_world_size=1, prefix="sonic_moe")
def run(ctx):
    device = ctx.device
    checks: dict[str, bool] = {}
    record_check(checks, "philox_dropout_parity", lambda: _check_philox_dropout_parity(device))
    record_check(checks, "fused_gather_philox_lora_up_parity", lambda: _check_fused_gather_philox_lora_up_parity(device))
    record_check(
        checks, "fused_philox_lora_k2_k2b_k4_parity", lambda: _check_fused_philox_lora_k2_k2b_k4_parity(device)
    )
    record_check(checks, "sonic_moe_full_sft_parity", lambda: _check_sonic_moe_full_sft_parity(device))
    record_check(checks, "sonic_moe_lora_parity", lambda: _check_sonic_moe_lora_parity(device))
    record_check(checks, "quack_relu2_mlp_parity", lambda: _check_quack_relu2_mlp_parity(device))
    record_check(checks, "fused_gated_rmsnorm_linear_parity", lambda: _check_fused_gated_rmsnorm_linear_parity(device))
    return {"checks": checks}


if __name__ == "__main__":
    run()
