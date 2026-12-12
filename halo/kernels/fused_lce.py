"""Active-row compacted, memory-budgeted fused linear cross-entropy Triton kernel.

Compacts out ignored prompt tokens (``target == ignore_index``) before the LM-head projection and sizes chunks by an
explicit logit memory budget (~512 MiB) to cut redundant ``lm_head.weight`` reads and ``dW`` accumulations."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import env_flag

_IGNORE_INDEX = -100
_LOG2E = tl.constexpr(1.4426950408889634)
_LN2 = tl.constexpr(0.6931471805599453)


def fast_lce_enabled() -> bool:
    """Whether the active-row compacted, memory-budgeted fused linear cross-entropy kernel is enabled."""
    return env_flag("HALO_FAST_LCE", True)


def choose_lce_chunk_size(n_rows: int, vocab_size: int, elem_bytes: int, target_bytes: int = 512 * 1024 * 1024) -> int:
    """Pick the largest chunk size (multiple of 256 in [256, 4096]) whose logit buffer stays within ``target_bytes``."""
    if n_rows <= 0:
        return 1
    max_rows = max(256, target_bytes // max(vocab_size * elem_bytes, 1))
    # Round down to a multiple of 256 for optimal cuBLASLt Tensor Core tiling, capped at 4096.
    chunk = min(4096, max(256, (max_rows // 256) * 256))
    return min(n_rows, chunk)


@triton.jit(do_not_specialize=["n_rows", "vocab_size", "stride_z_row"])
def _lce_inplace_kernel(
    z_ptr,
    target_ptr,
    loss_ptr,
    correct_ptr,
    inv_norm_ptr,
    n_rows,
    vocab_size,
    stride_z_row,
    COMPUTE_GRAD: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Per active token row: online logsumexp + argmax over ``z``, then write ``dz = (p - 1_y) * inv_norm`` in place."""
    row = tl.program_id(0).to(tl.int64)
    row_ptr = z_ptr + row * stride_z_row
    target = tl.load(target_ptr + row).to(tl.int64)

    row_max = tl.full((), -float("inf"), dtype=tl.float32)
    lse_sum = tl.full((), 0.0, dtype=tl.float32)
    argmax_idx = tl.full((), -1, dtype=tl.int64)
    target_z = tl.full((), 0.0, dtype=tl.float32)

    for v0 in range(0, vocab_size, BLOCK_V):
        cols = v0 + tl.arange(0, BLOCK_V)
        mask = cols < vocab_size
        z = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)

        tile_max = tl.max(z, axis=0)
        tile_arg = tl.min(tl.where(mask & (z == tile_max), cols.to(tl.int64), vocab_size), axis=0)
        better = tile_max > row_max
        argmax_idx = tl.where(better, tile_arg, argmax_idx)
        new_max = tl.maximum(row_max, tile_max)
        lse_sum = lse_sum * tl.math.exp2((row_max - new_max) * _LOG2E) + tl.sum(
            tl.where(mask, tl.math.exp2((z - new_max) * _LOG2E), 0.0), axis=0
        )
        row_max = new_max

        is_t = mask & (cols.to(tl.int64) == target)
        target_z = target_z + tl.sum(tl.where(is_t, z, 0.0), axis=0)

    lse = row_max + tl.math.log2(lse_sum) * _LN2
    tl.store(loss_ptr + row, lse - target_z)
    tl.store(correct_ptr + row, tl.where(argmax_idx == target, 1, 0))

    if COMPUTE_GRAD:
        inv_norm = tl.load(inv_norm_ptr).to(tl.float32)
        lse_l2 = lse * _LOG2E
        for v0 in range(0, vocab_size, BLOCK_V):
            cols = v0 + tl.arange(0, BLOCK_V)
            mask = cols < vocab_size
            z = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            p = tl.math.exp2(z * _LOG2E - lse_l2)
            is_t = (cols.to(tl.int64) == target).to(tl.float32)
            dz = (p - is_t) * inv_norm
            tl.store(row_ptr + cols, dz.to(z_ptr.dtype.element_ty), mask=mask)


class _FastFusedLinearCE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        ignore_index: int,
        num_items_in_batch: torch.Tensor | int | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = hidden_states.shape
        hidden_size = orig_shape[-1]
        vocab_size = weight.shape[0]
        h_2d = hidden_states.reshape(-1, hidden_size)
        if h_2d.stride(-1) != 1:
            h_2d = h_2d.contiguous()
        t_1d = targets.reshape(-1).contiguous()
        n_rows = h_2d.shape[0]
        device = h_2d.device

        need_dh = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        compute_grad = need_dh or need_dw

        valid_idx = torch.nonzero(t_1d != ignore_index, as_tuple=False).squeeze(-1)
        n_valid = int(valid_idx.shape[0])

        if n_valid == 0:
            loss = torch.zeros((), device=device, dtype=torch.float32)
            acc = torch.zeros((), device=device, dtype=torch.float32)
            d_hidden = torch.zeros_like(h_2d) if need_dh else None
            d_weight = torch.zeros_like(weight) if need_dw else None
            ctx.save_for_backward(d_hidden, d_weight)
            ctx.orig_shape = orig_shape
            ctx.mark_non_differentiable(acc)
            return loss, acc

        if num_items_in_batch is not None:
            if isinstance(num_items_in_batch, torch.Tensor):
                denom = num_items_in_batch.to(device=device, dtype=torch.float32).clamp_min(1.0)
            else:
                denom = torch.tensor(max(float(num_items_in_batch), 1.0), device=device, dtype=torch.float32)
        else:
            denom = torch.tensor(float(n_valid), device=device, dtype=torch.float32)
        inv_norm = 1.0 / denom

        compacted = n_valid < n_rows
        if compacted:
            h_active = h_2d.index_select(0, valid_idx)
            t_active = t_1d.index_select(0, valid_idx)
        else:
            h_active = h_2d
            t_active = t_1d

        w_compute = weight if weight.dtype == h_active.dtype else weight.to(h_active.dtype)
        chunk_size = choose_lce_chunk_size(n_valid, vocab_size, h_active.element_size())

        d_h_active = torch.empty_like(h_active) if need_dh else None
        d_weight = None
        total_loss = torch.zeros((), device=device, dtype=torch.float32)
        total_correct = torch.zeros((), device=device, dtype=torch.int64)
        loss_buf = torch.empty((chunk_size,), device=device, dtype=torch.float32)
        correct_buf = torch.empty((chunk_size,), device=device, dtype=torch.int32)

        for start in range(0, n_valid, chunk_size):
            end = min(start + chunk_size, n_valid)
            m = end - start
            h_c = h_active[start:end]
            t_c = t_active[start:end]
            z_c = F.linear(h_c, w_compute)

            _lce_inplace_kernel[(m,)](
                z_c,
                t_c,
                loss_buf,
                correct_buf,
                inv_norm,
                m,
                vocab_size,
                z_c.stride(0),
                COMPUTE_GRAD=compute_grad,
                BLOCK_V=4096,
                num_warps=8,
            )

            total_loss = total_loss + loss_buf[:m].sum()
            total_correct = total_correct + correct_buf[:m].sum(dtype=torch.int64)

            if need_dh:
                torch.mm(z_c, w_compute, out=d_h_active[start:end])
            if need_dw:
                if d_weight is None:
                    d_weight = torch.mm(z_c.t(), h_c)
                else:
                    torch.addmm(d_weight, z_c.t(), h_c, out=d_weight)

        if need_dh:
            if compacted:
                d_hidden = torch.zeros_like(h_2d)
                d_hidden.index_copy_(0, valid_idx, d_h_active)
            else:
                d_hidden = d_h_active
        else:
            d_hidden = None

        if d_weight is not None and d_weight.dtype != weight.dtype:
            d_weight = d_weight.to(weight.dtype)

        loss = total_loss * inv_norm
        token_accuracy = total_correct.to(torch.float32) / float(n_valid)

        ctx.save_for_backward(d_hidden, d_weight)
        ctx.orig_shape = orig_shape
        ctx.mark_non_differentiable(token_accuracy)
        return loss, token_accuracy

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor, _grad_acc=None):
        d_hidden, d_weight = ctx.saved_tensors
        scale = grad_loss.to(torch.float32)
        dh = None if d_hidden is None else (d_hidden * scale.to(d_hidden.dtype)).view(ctx.orig_shape)
        dw = None if d_weight is None else d_weight * scale.to(d_weight.dtype)
        return dh, dw, None, None, None


def fast_fused_linear_ce_loss(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor | None = None,
    *,
    shift_labels: torch.Tensor | None = None,
    ignore_index: int = _IGNORE_INDEX,
    num_items_in_batch: torch.Tensor | int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute shifted causal-LM cross-entropy and token accuracy with active-row compaction and memory-budgeted chunks."""
    if shift_labels is None:
        if labels is None:
            raise ValueError("Either labels or shift_labels must be provided.")
        targets = torch.full_like(labels, ignore_index)
        targets[..., :-1] = labels[..., 1:]
    else:
        targets = shift_labels
    return _FastFusedLinearCE.apply(hidden_states, weight, targets, ignore_index, num_items_in_batch)


def warm_fast_lce_kernel(device: torch.device, dtype: torch.dtype, vocab_size: int = 4096) -> None:
    """Compile the active-row fused LCE Triton kernel once at load."""
    if device.type != "cuda" or dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return
    z = torch.zeros((4, min(vocab_size, 4096)), device=device, dtype=dtype)
    t = torch.zeros((4,), device=device, dtype=torch.long)
    lb = torch.empty((4,), device=device, dtype=torch.float32)
    cb = torch.empty((4,), device=device, dtype=torch.int32)
    inv = torch.ones((), device=device, dtype=torch.float32)
    for cg in (False, True):
        _lce_inplace_kernel[(4,)](z, t, lb, cb, inv, 4, z.shape[1], z.stride(0), COMPUTE_GRAD=cg, BLOCK_V=4096, num_warps=8)


def warm_fast_lce_for_model(model: torch.nn.Module) -> None:
    """Compile ``_lce_inplace_kernel`` at load for any CUDA model carrying an ``lm_head``."""
    if not fast_lce_enabled() or not torch.cuda.is_available():
        return
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None:
        base = getattr(model, "base_model", None)
        lm_head = getattr(getattr(base, "model", base), "lm_head", None)
    w = getattr(lm_head, "weight", None)
    if isinstance(w, torch.Tensor) and w.is_cuda and type(w.data) is torch.Tensor:
        warm_fast_lce_kernel(w.device, w.dtype, vocab_size=w.shape[0])
