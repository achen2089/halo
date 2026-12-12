"""Heterogeneous lifetime-aware cost-density adaptive gradient checkpointing math (sharding-agnostic).

Given per-layer recompute times, backward-phase peak profiles, and net activation deltas measured in one fully
checkpointed step, solves the 2D lifetime + head-phase knapsack to relax checkpointing within the HBM budget."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from halo.env import env_flag, env_float
from halo.models.gradient_checkpointing_plan import plan_layers

# Default fraction of total device memory (including allocator reserve and non-torch context/NCCL/DeepEP buffers)
# that adaptive checkpointing may plan up to; Step-3 verification enforces a hard ceiling and tightens if exceeded.
DEFAULT_DENSE_DEVICE_FRACTION = 0.945
DEFAULT_EP_DEVICE_FRACTION = 0.952
# Safety multiplier applied to each uncheckpointed layer's measured extra activation bytes.
DEFAULT_DENSE_EXTRA_SCALE = 1.02
DEFAULT_EP_EXTRA_SCALE = 1.08


def adaptive_checkpointing_enabled() -> bool:
    """Whether heterogeneous cost-density adaptive checkpointing is enabled."""
    return env_flag("HALO_ADAPTIVE_CHECKPOINTING", True)


def adaptive_gc_budget_override() -> float:
    """Optional override for the device memory budget fraction (0.0 uses the mode default)."""
    val = env_float("HALO_ADAPTIVE_GC_BUDGET", 0.0)
    if val is None or val <= 0.0 or val > 0.96:
        return 0.0
    return val


@dataclass(frozen=True)
class HeterogeneousStepMemory:
    """World-reduced per-step and per-layer activation/compute measurements from one fully checkpointed step."""

    peak: int
    head_phase_peak: int
    backward_peak: int
    reserved_peak: int
    non_torch_bytes: int
    layer_recompute_bytes: tuple[int, ...]
    layer_input_bytes: tuple[int, ...]
    layer_recompute_us: tuple[int, ...]
    layer_bwd_peak: tuple[int, ...] = ()
    layer_extra_bytes: tuple[int, ...] = ()


def adaptive_budget_bytes(
    step: HeterogeneousStepMemory, total_device_bytes: int, ep_group_size: int
) -> int:
    """Allocated-byte budget net of non-torch device memory and steady-state caching-allocator slack."""
    override = adaptive_gc_budget_override()
    if override > 0.0:
        fraction = override
    else:
        fraction = DEFAULT_EP_DEVICE_FRACTION if ep_group_size > 1 else DEFAULT_DENSE_DEVICE_FRACTION
    min_slack = int(total_device_bytes * (0.016 if ep_group_size > 1 else 0.012))
    max_slack = int(total_device_bytes * (0.026 if ep_group_size > 1 else 0.06))
    observed_slack = max(0, step.reserved_peak - step.peak)
    frag_slack = max(min_slack, min(observed_slack, max_slack))
    return max(0, int(total_device_bytes * fraction) - step.non_torch_bytes - frag_slack)


def _layer_extra(step: HeterogeneousStepMemory, idx: int, extra_scale: float) -> int:
    if idx < len(step.layer_extra_bytes):
        delta = max(0, step.layer_extra_bytes[idx])
    else:
        delta = max(0, step.layer_recompute_bytes[idx] - step.layer_input_bytes[idx])
    return int(delta * extra_scale)


def predict_selective_peak(
    step: HeterogeneousStepMemory,
    checkpointed_mask: tuple[bool, ...],
    *,
    extra_scale: float = 1.0,
) -> int:
    """Predict peak allocated bytes when ``checkpointed_mask[i]`` controls layer ``i``'s checkpointing."""
    num_layers = len(step.layer_recompute_bytes)
    if len(checkpointed_mask) != num_layers:
        raise ValueError(f"mask length {len(checkpointed_mask)} != num_layers {num_layers}")

    if len(step.layer_bwd_peak) == num_layers:
        extras = [_layer_extra(step, i, extra_scale) for i in range(num_layers)]
        total_extra = sum(extras[i] for i in range(num_layers) if not checkpointed_mask[i])
        pred = max(step.peak, step.head_phase_peak + total_extra)
        prefix = 0
        # Backward runs in reverse (n-1 .. 0): when layer k executes backward, uncheckpointed layers i < k are still
        # live (prefix), while layers i > k have already finished backward and released their saved activations.
        for k in range(num_layers):
            bwd_k = step.layer_bwd_peak[k] + prefix
            if bwd_k > pred:
                pred = bwd_k
            if not checkpointed_mask[k]:
                prefix += extras[k]
        return pred

    max_all = max(step.layer_recompute_bytes, default=0)
    added = 0
    max_remaining = 0
    any_ckpt = False
    for i, (is_ckpt, rec_b) in enumerate(zip(checkpointed_mask, step.layer_recompute_bytes, strict=True)):
        if is_ckpt:
            any_ckpt = True
            if rec_b > max_remaining:
                max_remaining = rec_b
        else:
            added += _layer_extra(step, i, extra_scale)
    head_phase = step.head_phase_peak + added
    bwd_relief = max_all if not any_ckpt else max(0, max_all - max_remaining)
    backward = step.backward_peak + added - bwd_relief
    return max(head_phase, backward, step.peak)


def solve_cost_density_knapsack(
    step: HeterogeneousStepMemory,
    budget_bytes: int,
    *,
    ep_group_size: int = 1,
) -> tuple[tuple[bool, ...], int]:
    """Select which layers stay checkpointed (True) vs uncheckpointed (False) by lifetime-aware marginal ROI."""
    num_layers = len(step.layer_recompute_bytes)
    if num_layers == 0:
        return (), step.peak
    extra_scale = DEFAULT_EP_EXTRA_SCALE if ep_group_size > 1 else DEFAULT_DENSE_EXTRA_SCALE

    all_off = (False,) * num_layers
    all_off_pred = predict_selective_peak(step, all_off, extra_scale=extra_scale)
    if all_off_pred <= budget_bytes:
        return all_off, all_off_pred

    if len(step.layer_bwd_peak) == num_layers:
        mask = [True] * num_layers
        extras = [max(1, _layer_extra(step, i, extra_scale)) for i in range(num_layers)]
        us_list = [max(1, step.layer_recompute_us[i]) for i in range(num_layers)]
        current_pred = step.peak
        while True:
            best_key = None
            best_idx = -1
            best_pred = current_pred
            for i in range(num_layers):
                if not mask[i]:
                    continue
                mask[i] = False
                cand_pred = predict_selective_peak(step, tuple(mask), extra_scale=extra_scale)
                mask[i] = True
                if cand_pred > budget_bytes:
                    continue
                marginal = max(0, cand_pred - current_pred)
                if marginal == 0:
                    key = (0, -(us_list[i] / extras[i]), -i)
                else:
                    key = (1, -(us_list[i] / marginal), -(us_list[i] / extras[i]), -i)
                if best_key is None or key < best_key:
                    best_key = key
                    best_idx = i
                    best_pred = cand_pred
            if best_idx < 0:
                break
            mask[best_idx] = False
            current_pred = best_pred
        return tuple(mask), current_pred

    def _sort_key(idx: int) -> tuple[int, float, int]:
        extra = _layer_extra(step, idx, 1.0)
        us = max(1, step.layer_recompute_us[idx])
        if extra == 0:
            return (0, -float(us), -idx)
        return (1, -(us / extra), -idx)

    order = sorted(range(num_layers), key=_sort_key)
    mask = [True] * num_layers
    current_pred = step.peak
    for idx in order:
        mask[idx] = False
        cand = tuple(mask)
        pred = predict_selective_peak(step, cand, extra_scale=extra_scale)
        if pred <= budget_bytes:
            current_pred = pred
        else:
            mask[idx] = True

    return tuple(mask), current_pred


def tighten_checkpoint_mask(
    step: HeterogeneousStepMemory,
    mask: tuple[bool, ...],
    excess_bytes: int,
) -> tuple[bool, ...]:
    """Re-checkpoint the lowest value-density uncheckpointed layers until at least ``excess_bytes`` are reclaimed."""
    unckpt = [i for i, is_ckpt in enumerate(mask) if not is_ckpt]
    if not unckpt or excess_bytes <= 0:
        return mask

    def _reclaim_key(idx: int) -> tuple[float, int]:
        extra = max(1, _layer_extra(step, idx, 1.0))
        us = max(1, step.layer_recompute_us[idx])
        return (us / extra, idx)

    mutable = list(mask)
    reclaimed = 0
    for idx in sorted(unckpt, key=_reclaim_key):
        mutable[idx] = True
        reclaimed += max(0, _layer_extra(step, idx, 1.0))
        if reclaimed >= excess_bytes:
            break
    return tuple(mutable)


def expand_checkpoint_mask(
    step: HeterogeneousStepMemory,
    mask: tuple[bool, ...],
    safe_extra_bytes: int,
    *,
    cal_scale: float = 1.0,
) -> tuple[bool, ...]:
    """Promote additional high-ROI checkpointed layers to GPU-resident mode using realized verification headroom."""
    if safe_extra_bytes <= 0:
        return mask
    mutable = list(mask)
    cands = [i for i, is_ckpt in enumerate(mutable) if is_ckpt]
    if not cands:
        return mask
    cands.sort(
        key=lambda i: (
            -(max(1, step.layer_recompute_us[i]) / max(1, int(_layer_extra(step, i, cal_scale)))),
            -i,
        )
    )
    used = 0
    for idx in cands:
        cost = max(0, int(_layer_extra(step, idx, cal_scale)))
        if used + cost <= safe_extra_bytes:
            mutable[idx] = False
            used += cost
    return tuple(mutable)


def apply_selective_checkpoint_mask(model: torch.nn.Module, mask: tuple[bool, ...]) -> int:
    """Toggle ``layer.gradient_checkpointing`` per layer without replacing scoped checkpoint functions."""
    layers = plan_layers(model)
    if len(layers) != len(mask):
        raise RuntimeError(
            f"Selective checkpoint mask length {len(mask)} != {len(layers)} plan layers on "
            f"{type(model).__name__}."
        )
    for layer, is_ckpt in zip(layers, mask, strict=True):
        layer.gradient_checkpointing = is_ckpt
    return sum(mask)
