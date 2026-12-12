#!/usr/bin/env python
"""GPU parity checks for packed LoRAFusion Quad Attn, SwiGLU, SigmoidMul, and zero-save norm kernels."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

from halo.distributed.fsdp import _PinnedLayerWeightHandle
from halo.env import env_pinned
from halo.kernels import lorafusion
from halo.kernels.lorafusion import (
    _frozen_base_mm,
    _PackedLoRAFusionNormQuadAttn,
    _PackedLoRAFusionNormSwiGLUMLP,
    _PackedLoRAFusionQuadAttn,
    _PackedLoRAFusionSigmoidMulOut,
    _PackedLoRAFusionSwiGLUMLP,
    try_packed_lorafusion_norm_quad_attn,
    try_packed_lorafusion_norm_swiglu_mlp,
    try_packed_lorafusion_quad_attn,
    try_packed_lorafusion_sigmoid_mul_out,
    try_packed_lorafusion_swiglu_mlp,
    warm_packed_lorafusion_kernels,
)
from tests.common.harness import gpu_test_main, record_check


def _ref_centered_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rstd * (1.0 + w.float())).to(x.dtype)


def _assert_close(got: torch.Tensor, ref: torch.Tensor, tol: float, label: str) -> None:
    cos = float(F.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0).item())
    rel = float(((got - ref).abs().max() / ref.abs().max().clamp_min(1e-6)).item())
    assert cos > 0.9998 and rel < tol, f"{label} cos={cos} rel={rel}"


def _check_packed_swiglu_parity(device: torch.device) -> None:
    for dtype in (torch.bfloat16, torch.float16):
        tol = 2.5e-2 if dtype == torch.bfloat16 else 5e-3
        for scales in ((2.0, 2.0, 2.0), (1.0, 0.5, 2.0)):
            torch.manual_seed(13)
            b_sz, seq_len, hidden, inter, rank = 2, 128, 256, 512, 32
            x = torch.randn(b_sz, seq_len, hidden, device=device, dtype=dtype)
            wbg = torch.randn(inter, hidden, device=device, dtype=dtype) * 0.02
            wbu = torch.randn(inter, hidden, device=device, dtype=dtype) * 0.02
            wbd = torch.randn(hidden, inter, device=device, dtype=dtype) * 0.02
            wag = torch.randn(rank, hidden, device=device, dtype=dtype) * 0.02
            wblg = torch.randn(inter, rank, device=device, dtype=dtype) * 0.02
            wau = torch.randn(rank, hidden, device=device, dtype=dtype) * 0.02
            wblu = torch.randn(inter, rank, device=device, dtype=dtype) * 0.02
            wad = torch.randn(rank, inter, device=device, dtype=dtype) * 0.02
            wbld = torch.randn(hidden, rank, device=device, dtype=dtype) * 0.02
            wn = torch.randn(hidden, device=device, dtype=dtype) * 0.1
            dy = torch.randn(b_sz, seq_len, hidden, device=device, dtype=dtype)
            sg, su, sd = scales
            wh = _PinnedLayerWeightHandle(
                torch.empty((1, 1), device=device, dtype=dtype),
                torch.empty((1, 1), device=device, dtype=dtype),
                torch.cat((wbg, wbu), dim=0).contiguous(),
                wbd.contiguous(),
                (1, 0, 0, 0),
            )

            # Plain packed SwiGLU
            xr, wagr, wblgr, waur, wblur, wadr, wbldr = (
                t.clone().requires_grad_(True) for t in (x, wag, wblg, wau, wblu, wad, wbld)
            )
            gr = F.linear(xr, wbg) + sg * F.linear(F.linear(xr, wagr), wblgr)
            ur = F.linear(xr, wbu) + su * F.linear(F.linear(xr, waur), wblur)
            sr = (F.silu(gr.float()) * ur.float()).to(dtype)
            yr = F.linear(sr, wbd) + sd * F.linear(F.linear(sr, wadr), wbldr)
            yr.backward(dy)

            xf, wagf, wblgf, wauf, wbluf, wadf, wbldf = (
                t.clone().requires_grad_(True) for t in (x, wag, wblg, wau, wblu, wad, wbld)
            )
            yf = _PackedLoRAFusionSwiGLUMLP.apply(
                xf, wh, wagf, wblgf, sg, wauf, wbluf, su, wadf, wbldf, sd
            )
            yf.backward(dy)
            _assert_close(yf, yr, tol, f"PackedSwiGLU {dtype} out")
            for got, ref in (
                (xf.grad, xr.grad),
                (wagf.grad, wagr.grad),
                (wblgf.grad, wblgr.grad),
                (wauf.grad, waur.grad),
                (wbluf.grad, wblur.grad),
                (wadf.grad, wadr.grad),
                (wbldf.grad, wbldr.grad),
            ):
                _assert_close(got, ref, tol, f"PackedSwiGLU {dtype} grad")

            # Zero-save Norm + packed SwiGLU
            xr, wagr, wblgr, waur, wblur, wadr, wbldr = (
                t.clone().requires_grad_(True) for t in (x, wag, wblg, wau, wblu, wad, wbld)
            )
            nr = _ref_centered_rmsnorm(xr, wn, 1e-6)
            gr = F.linear(nr, wbg) + sg * F.linear(F.linear(nr, wagr), wblgr)
            ur = F.linear(nr, wbu) + su * F.linear(F.linear(nr, waur), wblur)
            sr = (F.silu(gr.float()) * ur.float()).to(dtype)
            yr = F.linear(sr, wbd) + sd * F.linear(F.linear(sr, wadr), wbldr)
            yr.backward(dy)

            xf, wagf, wblgf, wauf, wbluf, wadf, wbldf = (
                t.clone().requires_grad_(True) for t in (x, wag, wblg, wau, wblu, wad, wbld)
            )
            yf = _PackedLoRAFusionNormSwiGLUMLP.apply(
                xf, wn, 1e-6, wh, wagf, wblgf, sg, wauf, wbluf, su, wadf, wbldf, sd
            )
            yf.backward(dy)
            _assert_close(yf, yr, tol, f"NormSwiGLU {dtype} out")
            for got, ref in (
                (xf.grad, xr.grad),
                (wagf.grad, wagr.grad),
                (wblgf.grad, wblgr.grad),
                (wauf.grad, waur.grad),
                (wbluf.grad, wblur.grad),
                (wadf.grad, wadr.grad),
                (wbldf.grad, wbldr.grad),
            ):
                _assert_close(got, ref, tol, f"NormSwiGLU {dtype} grad")


def _check_packed_quad_attn_parity(device: torch.device) -> None:
    for dtype in (torch.bfloat16, torch.float16):
        tol = 2.5e-2 if dtype == torch.bfloat16 else 5e-3
        dims = (256, 128, 128, 256)
        torch.manual_seed(23)
        b_sz, seq_len, hidden, rank = 2, 128, 256, 32
        x = torch.randn(b_sz, seq_len, hidden, device=device, dtype=dtype)
        wn = torch.randn(hidden, device=device, dtype=dtype) * 0.1
        ws = [torch.randn(d, hidden, device=device, dtype=dtype) * 0.02 for d in dims]
        was = [torch.randn(rank, hidden, device=device, dtype=dtype) * 0.02 for _ in dims]
        wbs = [torch.randn(d, rank, device=device, dtype=dtype) * 0.02 for d in dims]
        dys = [torch.randn(b_sz, seq_len, d, device=device, dtype=dtype) for d in dims]
        wh = _PinnedLayerWeightHandle(
            torch.cat(ws, dim=0).contiguous(),
            torch.empty((1, 1), device=device, dtype=dtype),
            torch.empty((1, 1), device=device, dtype=dtype),
            torch.empty((1, 1), device=device, dtype=dtype),
            dims,
        )

        # Plain packed QuadAttn
        xr = x.clone().requires_grad_(True)
        war = [w.clone().requires_grad_(True) for w in was]
        wbr = [w.clone().requires_grad_(True) for w in wbs]
        yr = [F.linear(xr, w) + 2.0 * F.linear(F.linear(xr, wa), wb) for w, wa, wb in zip(ws, war, wbr, strict=True)]
        sum((y * dy).sum() for y, dy in zip(yr, dys, strict=True)).backward()

        xf = x.clone().requires_grad_(True)
        waf = [w.clone().requires_grad_(True) for w in was]
        wbf = [w.clone().requires_grad_(True) for w in wbs]
        yf = _PackedLoRAFusionQuadAttn.apply(
            xf, wh, dims, waf[0], wbf[0], 2.0, waf[1], wbf[1], 2.0, waf[2], wbf[2], 2.0, waf[3], wbf[3], 2.0
        )
        sum((y * dy).sum() for y, dy in zip(yf, dys, strict=True)).backward()
        for got, ref in zip(yf, yr, strict=True):
            _assert_close(got, ref, tol, f"PackedQuad {dtype} out")
        _assert_close(xf.grad, xr.grad, tol, f"PackedQuad {dtype} dx")
        for got, ref in list(zip(waf, war, strict=True)) + list(zip(wbf, wbr, strict=True)):
            _assert_close(got.grad, ref.grad, tol, f"PackedQuad {dtype} grad")

        # Zero-save Norm + packed QuadAttn (both x_rg=True and x_rg=False, layer-0 case)
        for x_rg in (True, False):
            xr = x.clone().requires_grad_(x_rg)
            war = [w.clone().requires_grad_(True) for w in was]
            wbr = [w.clone().requires_grad_(True) for w in wbs]
            nr = _ref_centered_rmsnorm(xr, wn, 1e-6)
            yr = [
                F.linear(nr, w) + 2.0 * F.linear(F.linear(nr, wa), wb)
                for w, wa, wb in zip(ws, war, wbr, strict=True)
            ]
            sum((y * dy).sum() for y, dy in zip(yr, dys, strict=True)).backward()

            xf = x.clone().requires_grad_(x_rg)
            waf = [w.clone().requires_grad_(True) for w in was]
            wbf = [w.clone().requires_grad_(True) for w in wbs]
            yf = _PackedLoRAFusionNormQuadAttn.apply(
                xf, wn, 1e-6, wh, dims,
                waf[0], wbf[0], 2.0, waf[1], wbf[1], 2.0, waf[2], wbf[2], 2.0, waf[3], wbf[3], 2.0,
            )
            sum((y * dy).sum() for y, dy in zip(yf, dys, strict=True)).backward()
            for got, ref in zip(yf, yr, strict=True):
                _assert_close(got, ref, tol, f"NormQuad {dtype} rg={x_rg} out")
            if x_rg:
                _assert_close(xf.grad, xr.grad, tol, f"NormQuad {dtype} dx")
            else:
                assert xf.grad is None
            for got, ref in list(zip(waf, war, strict=True)) + list(zip(wbf, wbr, strict=True)):
                _assert_close(got.grad, ref.grad, tol, f"NormQuad {dtype} rg={x_rg} grad")


def _check_packed_sigmoid_mul_out_parity(device: torch.device) -> None:
    for dtype in (torch.bfloat16, torch.float16):
        tol = 2.5e-2 if dtype == torch.bfloat16 else 5e-3
        for scaling in (1.0, 2.0):
            torch.manual_seed(29)
            b_sz, seq_len, dim_in, hidden, rank = 2, 128, 512, 256, 32
            x = torch.randn(b_sz, seq_len, dim_in, device=device, dtype=dtype)
            g = torch.randn(b_sz, seq_len, dim_in, device=device, dtype=dtype)
            wb = torch.randn(hidden, dim_in, device=device, dtype=dtype) * 0.02
            wa = torch.randn(rank, dim_in, device=device, dtype=dtype) * 0.02
            wbl = torch.randn(hidden, rank, device=device, dtype=dtype) * 0.02
            dy = torch.randn(b_sz, seq_len, hidden, device=device, dtype=dtype)
            wh = _PinnedLayerWeightHandle(
                torch.empty((1, 1), device=device, dtype=dtype),
                wb.contiguous(),
                torch.empty((1, 1), device=device, dtype=dtype),
                torch.empty((1, 1), device=device, dtype=dtype),
                (1, 0, 0, 0),
            )

            xr, gr, war, wblr = (t.clone().requires_grad_(True) for t in (x, g, wa, wbl))
            sr = (xr.float() * torch.sigmoid(gr.float())).to(dtype)
            yr = F.linear(sr, wb) + scaling * F.linear(F.linear(sr, war), wblr)
            yr.backward(dy)

            xf, gf, waf, wblf = (t.clone().requires_grad_(True) for t in (x, g, wa, wbl))
            yf = _PackedLoRAFusionSigmoidMulOut.apply(xf, gf, wh, waf, wblf, scaling)
            yf.backward(dy)

            _assert_close(yf, yr, tol, f"PackedSigmoidMul {dtype} out")
            for got, ref in ((xf.grad, xr.grad), (gf.grad, gr.grad), (waf.grad, war.grad), (wblf.grad, wblr.grad)):
                _assert_close(got, ref, tol, f"PackedSigmoidMul {dtype} grad")


def _check_packed_peft_wrappers_and_warmup(device: torch.device) -> None:
    class _TinyBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(256, 256, bias=False)
            self.k_proj = nn.Linear(256, 128, bias=False)
            self.v_proj = nn.Linear(256, 128, bias=False)
            self.attn_gate = nn.Linear(256, 256, bias=False)
            self.o_proj = nn.Linear(256, 256, bias=False)
            self.gate_proj = nn.Linear(256, 512, bias=False)
            self.up_proj = nn.Linear(256, 512, bias=False)
            self.down_proj = nn.Linear(512, 256, bias=False)

    torch.manual_seed(41)
    base = _TinyBlock().to(device=device, dtype=torch.bfloat16)
    cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "attn_gate", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base, cfg)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.requires_grad:
                p.data = p.data.to(torch.bfloat16)
                if "lora_B" in name:
                    p.normal_(0.0, 0.02)

    qkvg_dims = (256, 128, 128, 256)
    warm_packed_lorafusion_kernels(device, torch.bfloat16, 512, qkvg_dims, 256, 32, hidden_size=256)

    m = model.base_model.model
    wh = _PinnedLayerWeightHandle(
        torch.cat(
            (
                m.q_proj.base_layer.weight.data,
                m.k_proj.base_layer.weight.data,
                m.v_proj.base_layer.weight.data,
                m.attn_gate.base_layer.weight.data,
            ),
            dim=0,
        ).contiguous(),
        m.o_proj.base_layer.weight.data.contiguous(),
        torch.cat((m.gate_proj.base_layer.weight.data, m.up_proj.base_layer.weight.data), dim=0).contiguous(),
        m.down_proj.base_layer.weight.data.contiguous(),
        qkvg_dims,
    )
    wn = torch.zeros(256, device=device, dtype=torch.bfloat16)
    x = torch.randn(2, 64, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
    q_out = try_packed_lorafusion_quad_attn(x, wh, m.q_proj, m.k_proj, m.v_proj, m.attn_gate)
    assert q_out is not None and len(q_out) == 4
    nq_out = try_packed_lorafusion_norm_quad_attn(x, wn, 1e-6, wh, m.q_proj, m.k_proj, m.v_proj, m.attn_gate)
    assert nq_out is not None and len(nq_out) == 4
    y_mlp = try_packed_lorafusion_swiglu_mlp(x, wh, m.gate_proj, m.up_proj, m.down_proj)
    assert y_mlp is not None and y_mlp.shape == x.shape
    ny_mlp = try_packed_lorafusion_norm_swiglu_mlp(x, wn, 1e-6, wh, m.gate_proj, m.up_proj, m.down_proj)
    assert ny_mlp is not None and ny_mlp.shape == x.shape
    y_o = try_packed_lorafusion_sigmoid_mul_out(x, x, wh, m.o_proj)
    assert y_o is not None and y_o.shape == x.shape

    with env_pinned("HALO_LORAFUSION_NORM", "0"):
        assert try_packed_lorafusion_norm_quad_attn(x, wn, 1e-6, wh, m.q_proj, m.k_proj, m.v_proj, m.attn_gate) is None
        assert try_packed_lorafusion_norm_swiglu_mlp(x, wn, 1e-6, wh, m.gate_proj, m.up_proj, m.down_proj) is None
    with env_pinned("HALO_LORAFUSION", "0"):
        assert try_packed_lorafusion_quad_attn(x, wh, m.q_proj, m.k_proj, m.v_proj, m.attn_gate) is None
        assert try_packed_lorafusion_swiglu_mlp(x, wh, m.gate_proj, m.up_proj, m.down_proj) is None
        assert try_packed_lorafusion_sigmoid_mul_out(x, x, wh, m.o_proj) is None


def _check_rank16_tiles(device):
    t, i, r = 1024, 19968, 16
    def rand(m, n):
        return torch.randn(m, n, device=device, dtype=torch.bfloat16) * 0.02

    gu = rand(t, 2 * i)
    h = rand(t, 2 * r)
    b0, b1, wa, dh, ds = rand(i, r), rand(i, r), rand(r, i), rand(t, r), rand(t, i)

    def compute(block, warps):
        x, s, d = gu.clone(), torch.empty_like(ds), torch.empty_like(gu)
        grid = (t // block, i // 128)
        lorafusion._lorafusion_swiglu_fwd_kernel[grid](
            x[:, :i], x[:, i:], s, h[:, :r], b0, h[:, r:], b1, t, i, r, r, 2*i, 2*i, i, 2*r, r, 2*r, r,
            BLOCK_T=block, BLOCK_I=128, BLOCK_R=r, num_warps=4, num_stages=2,
        )
        tmp = ds.clone()
        lorafusion._lorafusion_dswiglu_bwd_kernel[grid](
            x[:, :i], x[:, i:], tmp, d[:, :i], d[:, i:], tmp, dh, wa, t, i, r, 2*i, i, r, i,
            BLOCK_T=block, BLOCK_I=128, BLOCK_R=r, num_warps=warps, num_stages=2,
        )
        return x, s, d, tmp

    config = lorafusion._swiglu_tile(gu, i, r)
    for x, ref in zip(compute(*config), compute(32, 4), strict=True):
        _strict_cos(x, ref)
        assert torch.equal(x, ref)


def _check_rank16_grads(device):
    for widths in ((4096, 256, 256, 4096), (19968, 19968)):
        for m in (1024, 4096, 5120):
            dy = torch.randn(m, sum(widths), device=device, dtype=torch.bfloat16)
            hs = torch.randn(m, 16 * len(widths), device=device, dtype=dy.dtype).split(16, dim=1)
            ws = tuple(torch.randn(w, 16, device=device, dtype=dy.dtype) for w in widths)
            dh, *dw = lorafusion._packed_rank16_grads(dy, ws, hs)
            for x, h, w, a, b in zip(dy.split(widths, 1), hs, ws, dh.split(16, 1), dw, strict=True):
                _strict_cos(a, x @ w)
                _strict_cos(b, x.t() @ h)


def _check_rotating_shards(device: torch.device) -> None:
    from halo.kernels.grad_l2 import fused_grad_norm_sq  # noqa: PLC0415

    for dtype in (torch.bfloat16, torch.float32):
        # Change addresses every step and lengths mid-run; also exercise partial and empty tiles.
        for step in range(7):
            values = [torch.randn(n, device=device, dtype=dtype) for n in (1, 0, 4095, 16385, 39936, step // 4)]
            got = fused_grad_norm_sq(values)
            ref = torch.cat(values).float().square().sum()
            torch.testing.assert_close(got, ref, rtol=2e-6, atol=1e-6)
            assert got.ndim == 0 and got.dtype == torch.float32
        assert fused_grad_norm_sq([values[2][::2]]) is None
        values[0].fill_(float("nan"))
        assert fused_grad_norm_sq(values).isnan()


def _strict_cos(a, b):
    # Limit workspace for the 202k logits and 32k-token MLP.
    stats = torch.zeros(3, dtype=torch.float32, device=a.device)
    for u, v in zip(a.flatten().split(2**22), b.flatten().split(2**22), strict=True):
        x, y = u.float(), v.float()
        stats += torch.stack(((x * y).sum(), x.square().sum(), y.square().sum()))
    cosine = (stats[0] / (stats[1].sqrt() * stats[2].sqrt())).item()
    assert cosine > 0.9999, cosine


def _check_lm_gemm(device):
    from halo.kernels.muse_glimmer_ops import _lm_mm  # noqa: PLC0415

    if torch.cuda.get_device_capability(device)[0] != 9:
        return
    w = torch.randn(202048, 6656, device=device, dtype=torch.bfloat16)
    for m in (512, 1024, 2048, 4096):
        x = torch.randn(m, 6656, device=device, dtype=w.dtype)
        logits = _lm_mm(x, w.t())
        _strict_cos(logits, x @ w.t())
        dx = torch.empty_like(x)
        assert _lm_mm(logits, w, out=dx) is dx
        _strict_cos(dx, logits @ w)
        del logits


def _check_replay(device):
    dtype = torch.bfloat16
    wh = _PinnedLayerWeightHandle(
        *(torch.randn(n, k, device=device, dtype=dtype) * 0.02
          for n, k in ((768, 256), (256, 256), (1024, 256), (256, 512))),
        (256, 128, 128, 256),
    )
    norm = torch.zeros(256, device=device, dtype=dtype)
    for fn, sizes in (
        (_PackedLoRAFusionNormSwiGLUMLP, ((256, 512), (256, 512), (512, 256))),
        (_PackedLoRAFusionNormQuadAttn, tuple((256, d) for d in wh.qkvg_dims)),
        (_PackedLoRAFusionSigmoidMulOut, ((256, 256),)),
    ):
        graph = lorafusion._ProjectionGraph(torch.cuda.graph_pool_handle())
        for _ in range(3):
            x = torch.randn(1, 128, 256, device=device, dtype=dtype, requires_grad=True)
            args = [x, norm, 1e-6, wh]
            if fn is _PackedLoRAFusionNormQuadAttn:
                args.append(wh.qkvg_dims)
            if fn is _PackedLoRAFusionSigmoidMulOut:
                args = [x, torch.randn_like(x, requires_grad=True), wh]
            for k, n in sizes:
                args.extend([torch.randn(r, c, device=device, dtype=dtype).mul_(0.02).requires_grad_()
                             for r, c in ((16, k), (n, 16))])
                args.append(2.0)
            params = tuple(t for t in args if isinstance(t, torch.Tensor) and t.requires_grad)
            ref = fn.apply(*args)
            got = graph.run(fn, args)
            ref = ref if isinstance(ref, tuple) else (ref,)
            got = got if isinstance(got, tuple) else (got,)
            dy = tuple(torch.randn_like(t) for t in ref)
            a = got + torch.autograd.grad(got, params, dy)
            b = ref + torch.autograd.grad(ref, params, dy)
            for u, v in zip(a, b, strict=True):
                _strict_cos(u, v)
                assert torch.equal(u, v)
        assert graph.callables is not None


def _check_frozen_base_mm_quack_parity(device: torch.device) -> None:
    torch.manual_seed(53)
    shapes = {
        (1024, 4096, 6656, True),
        (1024, 8704, 6656, False),
        (2048, 4096, 6656, True),
        (4096, 4096, 6656, True),
        (5120, 6656, 4096, False),
    }
    if torch.cuda.get_device_capability(device)[0] == 9:
        table = lorafusion._muse_sm90_gemm_table()
        assert table and (4096, 8704, 6656, False) in table
        shapes.update(table)
    for m, k, n, b_col_major in sorted(shapes):
        a = torch.randn(m, k, device=device, dtype=torch.bfloat16) * 0.05
        b = (
            torch.randn(n, k, device=device, dtype=torch.bfloat16).t() * 0.05
            if b_col_major
            else torch.randn(k, n, device=device, dtype=torch.bfloat16) * 0.05
        )
        ref = torch.mm(a, b)
        got = _frozen_base_mm(a, b)
        _strict_cos(got, ref)
        with env_pinned("HALO_LORAFUSION_QUACK_GEMM", "0"):
            fallback = _frozen_base_mm(a, b)
            assert torch.equal(fallback, ref)
        del a, b, ref, got, fallback


@gpu_test_main(exact_world_size=1, prefix="lorafusion")
def run(ctx):
    device = ctx.device
    checks: dict[str, bool] = {}
    record_check(checks, "packed_swiglu_parity", lambda: _check_packed_swiglu_parity(device))
    record_check(checks, "packed_quad_attn_parity", lambda: _check_packed_quad_attn_parity(device))
    record_check(checks, "packed_sigmoid_mul_out_parity", lambda: _check_packed_sigmoid_mul_out_parity(device))
    record_check(checks, "packed_peft_wrappers_and_warmup", lambda: _check_packed_peft_wrappers_and_warmup(device))
    record_check(checks, "frozen_base_mm_quack_parity", lambda: _check_frozen_base_mm_quack_parity(device))
    record_check(checks, "rotating_shards", lambda: _check_rotating_shards(device))
    record_check(checks, "lm_gemm", lambda: _check_lm_gemm(device))
    record_check(checks, "projection_replay", lambda: _check_replay(device))
    record_check(checks, "rank16_grads", lambda: _check_rank16_grads(device))
    record_check(checks, "rank16_tiles", lambda: _check_rank16_tiles(device))
    return {"checks": checks}


if __name__ == "__main__":
    run()
