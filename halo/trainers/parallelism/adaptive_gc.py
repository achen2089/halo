"""Distributed controller for heterogeneous lifetime-aware adaptive gradient checkpointing.

Measures one steady-state fully checkpointed step (step 2), agrees a per-layer mask across all ranks via world
reductions, verifies the realized peak on step 3 (tightening if needed), and adds zero overhead thereafter."""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable

import torch
import torch.distributed as dist
import torch.utils.checkpoint

from halo.models.adaptive_checkpointing import (
    DEFAULT_DENSE_DEVICE_FRACTION,
    DEFAULT_EP_DEVICE_FRACTION,
    HeterogeneousStepMemory,
    adaptive_budget_bytes,
    adaptive_checkpointing_enabled,
    adaptive_gc_budget_override,
    apply_selective_checkpoint_mask,
    expand_checkpoint_mask,
    solve_cost_density_knapsack,
    tighten_checkpoint_mask,
)
from halo.models.gradient_checkpointing import in_backward_pass
from halo.models.gradient_checkpointing_plan import plan_layers
from halo.models.introspection.loops import is_looped
from halo.runtime.consensus import rank_max, rank_min
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_MEASURE_STEP = 2
_VERIFY_STEP = 3
# Hard ceiling on realized total device memory (reserved + non-torch) at verification steps.
_VERIFY_HARD_CEILING_FRACTION = 0.970
# Closed-loop expansion: when realized reserved+non-torch sits below trigger with checkpointed layers remaining,
# promote additional high-ROI layers up to target fraction and re-verify on the next step.
_EXPAND_TRIGGER_FRACTION = 0.948
_EXPAND_TARGET_FRACTION = 0.960
_MAX_EXPAND_ROUNDS = 2


def _cuda_non_torch_bytes() -> int:
    free, total = torch.cuda.mem_get_info()
    return max(0, (total - free) - torch.cuda.memory_reserved())


def _extract_input_bytes(args: tuple, kwargs: dict) -> int:
    for arg in args:
        if isinstance(arg, torch.Tensor):
            return arg.untyped_storage().nbytes()
    for val in kwargs.values():
        if isinstance(val, torch.Tensor):
            return val.untyped_storage().nbytes()
    return 0


class _HeterogeneousStepProbe:
    """Instruments each plan layer's checkpoint function for one step to record exact per-layer GPU recompute time,
    per-layer backward peak memory, and net saved activation bytes."""

    def __init__(self, model: torch.nn.Module):
        self._layers = plan_layers(model)
        n = len(self._layers)
        self._head_phase_peak = 0
        self._backward_peak: int | None = None
        self._global_peak = 0
        self._global_reserved = 0
        self._prev_bwd_idx: int | None = None
        self._in_bwd = False
        self._recompute_bytes = [0] * n
        self._input_bytes = [0] * n
        self._bwd_peak = [0] * n
        self._ckpt_saved = [0] * n
        self._events: list[list[tuple[torch.cuda.Event, torch.cuda.Event]]] = [[] for _ in range(n)]
        self._seen_recompute = False
        self._orig_funcs = {layer: layer._gradient_checkpointing_func for layer in self._layers}
        for idx, layer in enumerate(self._layers):
            layer._gradient_checkpointing_func = self._wrap(idx, self._orig_funcs[layer])
        self._early_stop = torch.utils.checkpoint.set_checkpoint_early_stop(False)
        self._early_stop.__enter__()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    def _snap_peak(self) -> int:
        peak = torch.cuda.max_memory_allocated()
        res = torch.cuda.max_memory_reserved()
        if peak > self._global_peak:
            self._global_peak = peak
        if res > self._global_reserved:
            self._global_reserved = res
        return peak

    def mark_backward_end(self) -> None:
        peak = self._snap_peak()
        if self._prev_bwd_idx is not None and peak > self._bwd_peak[self._prev_bwd_idx]:
            self._bwd_peak[self._prev_bwd_idx] = peak
        self._prev_bwd_idx = None
        self._backward_peak = self._global_peak

    def close(self) -> HeterogeneousStepMemory | None:
        for layer, func in self._orig_funcs.items():
            layer._gradient_checkpointing_func = func
        self._early_stop.__exit__(None, None, None)
        if not self._seen_recompute:
            return None
        torch.cuda.synchronize()
        recompute_us = []
        for pairs in self._events:
            total_ms = sum(ev0.elapsed_time(ev1) for ev0, ev1 in pairs)
            recompute_us.append(max(1, int(round(total_ms * 1000.0))))
        self._snap_peak()
        peak = self._global_peak
        # Recompute measures NEW allocations (excluding RecomputeScope replayed tensors that cancel out).
        local_extra = tuple(
            max(0, rec - inp)
            for rec, inp in zip(self._recompute_bytes, self._input_bytes, strict=True)
        )
        return HeterogeneousStepMemory(
            peak=peak,
            head_phase_peak=self._head_phase_peak,
            backward_peak=peak if self._backward_peak is None else self._backward_peak,
            reserved_peak=self._global_reserved,
            non_torch_bytes=_cuda_non_torch_bytes(),
            layer_recompute_bytes=tuple(self._recompute_bytes),
            layer_input_bytes=tuple(self._input_bytes),
            layer_recompute_us=tuple(recompute_us),
            layer_bwd_peak=tuple(self._bwd_peak),
            layer_extra_bytes=local_extra,
        )

    def _wrap(self, idx: int, ckpt_fn: Callable) -> Callable:
        @functools.wraps(ckpt_fn)
        def measuring(function: Callable, *args, **kwargs):
            return ckpt_fn(functools.partial(self._measure, idx, function), *args, **kwargs)

        return measuring

    def _measure(self, idx: int, function: Callable, *args, **kwargs):
        if not in_backward_pass():
            self._in_bwd = False
            nbytes = _extract_input_bytes(args, kwargs)
            if nbytes > self._input_bytes[idx]:
                self._input_bytes[idx] = nbytes
            fwd_start = torch.cuda.memory_allocated()
            out = function(*args, **kwargs)
            fwd_end = torch.cuda.memory_allocated()
            if isinstance(out, torch.Tensor):
                out_b = out.untyped_storage().nbytes()
            elif isinstance(out, tuple) and out and isinstance(out[0], torch.Tensor):
                out_b = out[0].untyped_storage().nbytes()
            else:
                out_b = 0
            # Net bytes retained in RecomputeScope during forward (e.g. DeepEP replay tensors) plus saved input.
            scope_retained = max(0, fwd_end - fwd_start - out_b)
            tot_ckpt = nbytes + scope_retained
            if tot_ckpt > self._ckpt_saved[idx]:
                self._ckpt_saved[idx] = tot_ckpt
            return out
        peak = self._snap_peak()
        if not self._in_bwd:
            self._head_phase_peak = max(self._head_phase_peak, peak)
            self._in_bwd = True
        elif self._prev_bwd_idx is not None and peak > self._bwd_peak[self._prev_bwd_idx]:
            self._bwd_peak[self._prev_bwd_idx] = peak
        torch.cuda.reset_peak_memory_stats()
        self._prev_bwd_idx = idx
        self._seen_recompute = True
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        start = torch.cuda.memory_allocated()
        ev0.record()
        out = function(*args, **kwargs)
        ev1.record()
        delta = max(0, torch.cuda.memory_allocated() - start)
        if delta > self._recompute_bytes[idx]:
            self._recompute_bytes[idx] = delta
        self._events[idx].append((ev0, ev1))
        return out


def _reduce_step_memory(local: HeterogeneousStepMemory, *, ep_group_size: int) -> HeterogeneousStepMemory:
    """COLLECTIVE: reduce step peaks with worst-rank MAX and per-layer EP extra bytes with cross-rank MEAN so
    independent routing skew is not worst-case summed across layers."""
    slack = max(0, local.reserved_peak - local.peak)
    n = len(local.layer_recompute_bytes)
    payload = [
        local.peak,
        local.head_phase_peak,
        local.backward_peak,
        slack,
        local.non_torch_bytes,
        *local.layer_recompute_bytes,
        *(-b for b in local.layer_input_bytes),
        *local.layer_recompute_us,
        *local.layer_bwd_peak,
    ]
    reduced = rank_max(payload)
    peak, head, backward, world_slack, non_torch = reduced[:5]
    rec_b = tuple(reduced[5 : 5 + n])
    inp_b = tuple(-v for v in reduced[5 + n : 5 + 2 * n])
    rec_us = tuple(reduced[5 + 2 * n : 5 + 3 * n])
    bwd_p = tuple(reduced[5 + 3 * n : 5 + 4 * n])

    if ep_group_size > 1 and dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        extra_t = torch.tensor(local.layer_extra_bytes, dtype=torch.int64, device=torch.cuda.current_device())
        dist.all_reduce(extra_t, op=dist.ReduceOp.SUM)
        world_size = dist.get_world_size()
        layer_extra = tuple(int(v) // world_size for v in extra_t.tolist())
    elif local.layer_extra_bytes:
        layer_extra = tuple(rank_max(list(local.layer_extra_bytes)))
    else:
        layer_extra = ()

    return HeterogeneousStepMemory(
        peak=peak,
        head_phase_peak=head,
        backward_peak=backward,
        reserved_peak=peak + world_slack,
        non_torch_bytes=non_torch,
        layer_recompute_bytes=rec_b,
        layer_input_bytes=inp_b,
        layer_recompute_us=rec_us,
        layer_bwd_peak=bwd_p,
        layer_extra_bytes=layer_extra,
    )


def _extract_input_shape(inputs: dict | None) -> tuple[int, int] | None:
    if not isinstance(inputs, dict):
        return None
    ids = inputs.get("input_ids")
    if isinstance(ids, torch.Tensor) and ids.ndim >= 2:
        return (int(ids.shape[0]), int(ids.shape[1]))
    return None


class AdaptiveCheckpointingController:
    """Drives heterogeneous lifetime-aware adaptive checkpointing from ``DistributedTrainerMixin.training_step``."""

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        ep_group_size: int,
        max_length: int | None,
    ):
        self._model = model
        self._ep_group_size = ep_group_size
        self._max_length = max_length
        self._total_bytes: int | None = None
        self._step_count = 0
        self._probe: _HeterogeneousStepProbe | None = None
        self._world_mem: HeterogeneousStepMemory | None = None
        self._mask: tuple[bool, ...] | None = None
        self._predicted_gpu_bytes: int = 0
        self._verify_step: int = _VERIFY_STEP
        self._expand_rounds: int = 0
        self._planned_tokens: int | None = None
        self._disabled = False
        self._step1_shape: tuple[int, int] | None = None
        self._shape_ok = True

    @classmethod
    def maybe_create(cls, trainer) -> AdaptiveCheckpointingController | None:
        """Create a controller only when the run is eligible and no explicit checkpointing policy is configured."""
        if not adaptive_checkpointing_enabled() or not torch.cuda.is_available():
            return None
        args = getattr(trainer, "args", None)
        config = getattr(trainer, "parallelism_config", None)
        if args is None or config is None:
            return None
        if config.pp_size > 1:
            return None
        if getattr(args, "torch_compile", False) or getattr(args, "auto_find_batch_size", False):
            return None
        if getattr(type(trainer), "SYNCS_TO_EXTERNAL_GENERATOR", False):
            return None
        callbacks = getattr(getattr(trainer, "callback_handler", None), "callbacks", ())
        if any(type(cb).__name__ == "GradientCheckpointingPlanCallback" for cb in callbacks):
            return None
        gc_kwargs = getattr(args, "gradient_checkpointing_kwargs", None) or {}
        if "every_n_layers" in gc_kwargs or gc_kwargs.get("offload", False):
            return None
        model = trainer.model
        model_cfg = getattr(getattr(trainer, "_top_level_model", lambda: model)(), "config", None)
        if model_cfg is not None and is_looped(model_cfg):
            return None
        layers = plan_layers(model)
        if not layers or not all(layer.gradient_checkpointing for layer in layers):
            return None
        return cls(
            model,
            ep_group_size=config.ep_group_size,
            max_length=getattr(args, "max_length", None),
        )

    def before_microbatch(self, inputs: dict | None, *, is_window_end: bool) -> None:
        if self._disabled:
            return
        shape = _extract_input_shape(inputs)
        if (
            self._mask is not None
            and shape is not None
            and self._planned_tokens is not None
            and shape[0] * shape[1] > self._planned_tokens
        ):
            apply_selective_checkpoint_mask(self._model, (True,) * len(self._mask))
            self._mask = None
            self._disabled = True
            return

        if self._step_count == 0 and shape is not None:
            self._step1_shape = shape

        if self._step_count == _MEASURE_STEP - 1 and self._probe is None:
            if shape is not None and self._max_length is not None and shape[1] < self._max_length:
                self._shape_ok = False
            if self._step1_shape is not None and shape is not None and shape != self._step1_shape:
                self._shape_ok = False
            self._planned_tokens = shape[0] * shape[1] if shape is not None else None
            self._probe = _HeterogeneousStepProbe(self._model)
        elif self._step_count == self._verify_step - 1 and self._mask is not None and is_window_end:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

    def after_microbatch(self, *, is_window_end: bool) -> None:
        if self._disabled or not is_window_end:
            return
        self._step_count += 1
        if self._probe is not None:
            self._probe.mark_backward_end()
            local = self._probe.close()
            self._probe = None
            ineligible = 0 if (local is not None and self._shape_ok) else 1
            if rank_max([ineligible])[0] > 0:
                self._disabled = True
                return
            assert local is not None
            self._total_bytes = rank_min(
                [torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory]
            )[0]
            world = _reduce_step_memory(local, ep_group_size=self._ep_group_size)
            self._world_mem = world
            budget = adaptive_budget_bytes(world, self._total_bytes, self._ep_group_size)
            mask, predicted = solve_cost_density_knapsack(
                world, budget, ep_group_size=self._ep_group_size
            )
            kept = apply_selective_checkpoint_mask(self._model, mask)
            self._mask = mask
            self._predicted_gpu_bytes = predicted
            if is_global_main_process():
                gib = 2**30
                total_layers = len(mask)
                relaxed = total_layers - kept
                logger.info(
                    f"Adaptive checkpointing (step {self._step_count}): uncheckpointed {relaxed}/{total_layers} "
                    f"layers by cost density (predicted {predicted / gib:.2f} GiB <= budget {budget / gib:.2f} GiB; "
                    f"step-2 peak {world.peak / gib:.2f} GiB, reserved {world.reserved_peak / gib:.2f} GiB, "
                    f"non-torch {world.non_torch_bytes / gib:.2f} GiB)."
                )
            if kept == len(mask):
                self._disabled = True
            return

        if self._step_count == self._verify_step and self._mask is not None and self._world_mem is not None:
            assert self._total_bytes is not None
            alloc_peak, res_plus_nt = rank_max(
                [
                    torch.cuda.max_memory_allocated(),
                    torch.cuda.max_memory_reserved() + _cuda_non_torch_bytes(),
                ]
            )
            override = adaptive_gc_budget_override()
            target_frac = (
                override
                if override > 0.0
                else (DEFAULT_EP_DEVICE_FRACTION if self._ep_group_size > 1 else DEFAULT_DENSE_DEVICE_FRACTION)
            )
            hard_limit = int(self._total_bytes * max(target_frac + 0.02, _VERIFY_HARD_CEILING_FRACTION))
            if res_plus_nt > hard_limit:
                excess = res_plus_nt - int(self._total_bytes * target_frac)
                new_mask = tighten_checkpoint_mask(self._world_mem, self._mask, excess)
                kept = apply_selective_checkpoint_mask(self._model, new_mask)
                self._mask = new_mask
                if is_global_main_process():
                    gib = 2**30
                    logger.warning(
                        f"Adaptive checkpointing tightened at step {self._step_count}: realized "
                        f"{res_plus_nt / gib:.2f} GiB (alloc {alloc_peak / gib:.2f} GiB) > "
                        f"{hard_limit / gib:.2f} GiB; now checkpointing {kept}/{len(new_mask)} layers."
                    )
            elif (
                self._expand_rounds < _MAX_EXPAND_ROUNDS
                and any(self._mask)
                and res_plus_nt < int(self._total_bytes * _EXPAND_TRIGGER_FRACTION)
            ):
                self._expand_rounds += 1
                expand_cap = override if override > 0.0 else _EXPAND_TARGET_FRACTION
                target_bytes = int(self._total_bytes * expand_cap)
                safe_extra = int((target_bytes - res_plus_nt) * 0.85)
                pred_delta = max(0, self._predicted_gpu_bytes - self._world_mem.peak)
                real_delta = max(0, alloc_peak - self._world_mem.peak)
                if pred_delta >= 2 * (1024**3) and real_delta > 0:
                    cal_scale = max(0.45, min(1.0, real_delta / pred_delta))
                else:
                    cal_scale = 1.0
                new_mask = expand_checkpoint_mask(self._world_mem, self._mask, safe_extra, cal_scale=cal_scale)
                if new_mask != self._mask:
                    kept = apply_selective_checkpoint_mask(self._model, new_mask)
                    self._mask = new_mask
                    self._predicted_gpu_bytes = alloc_peak + safe_extra
                    self._verify_step = self._step_count + 1
                    if is_global_main_process():
                        gib = 2**30
                        relaxed = len(new_mask) - kept
                        logger.info(
                            f"Adaptive checkpointing expanded at step {self._step_count}: realized "
                            f"{res_plus_nt / gib:.2f} GiB (alloc {alloc_peak / gib:.2f} GiB, cal={cal_scale:.2f}); "
                            f"promoted to {relaxed}/{len(new_mask)} uncheckpointed layers."
                        )
