#!/usr/bin/env python
"""CPU unit tests for memory-aware FSDP2 frozen-weight pinning and small-layer unit sizing."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from halo.distributed.fsdp import (
    FrozenPinPlan,
    choose_frozen_pin_plan,
    resolve_auto_layers_per_unit,
)
from halo.env import env_pinned
from halo.optimizers.adamw_bf16 import _SR_KEY, _vec_sr_seeds_i64
from halo.optimizers.stochastic_rounding import sr_param_index, sr_seed_pair
from halo.trainers.parallelism.grad_clipping import _clip_source

GIB = 1024**3


def test_clip_source_only_recognizes_fresh_recursive_model_iterators():
    model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Linear(4, 1))
    full = model.parameters()
    assert _clip_source(full, model) is model
    assert not list(full)
    partial = model.parameters()
    next(partial)
    assert _clip_source(partial, model) is partial
    assert len(list(partial)) == 3
    for other in (model[0].parameters(), model.parameters(recurse=False), iter(list(model.parameters()))):
        assert _clip_source(other, model) is other


def test_small_model_does_not_engage_pinning_or_auto_reshard():
    plan = choose_frozen_pin_plan(
        total_device_bytes=80 * GIB,
        dp_size=8,
        layer_frozen_bytes=[int(0.2 * GIB)] * 32,
        nonlayer_frozen_bytes=2 * GIB,
        hidden_size=4096,
        tokens_per_rank=1024,
    )
    assert plan == FrozenPinPlan(pin_layers=0, pin_nonlayers=False, reshard_after_forward=False)


def test_large_frozen_backbone_pins_all_at_short_seq_and_scales_down_monotonically():
    # Muse-Glimmer-30B geometry on 8x80GiB H100: 52 layers * 0.90 GiB + 8.6 GiB nonlayers = 55.4 GiB, H = 6656
    layer_bytes = [int(0.90 * GIB)] * 52
    nl_bytes = int(8.6 * GIB)
    h100 = int(79.2 * GIB)
    hidden = 6656

    p1k = choose_frozen_pin_plan(
        total_device_bytes=h100,
        dp_size=8,
        layer_frozen_bytes=layer_bytes,
        nonlayer_frozen_bytes=nl_bytes,
        hidden_size=hidden,
        tokens_per_rank=1024,
    )
    assert p1k == FrozenPinPlan(pin_layers=52, pin_nonlayers=True, reshard_after_forward=False)

    p2k = choose_frozen_pin_plan(
        total_device_bytes=h100,
        dp_size=8,
        layer_frozen_bytes=layer_bytes,
        nonlayer_frozen_bytes=nl_bytes,
        hidden_size=hidden,
        tokens_per_rank=2048,
    )
    assert p2k.pin_nonlayers is True
    assert p2k.reshard_after_forward is True
    assert 38 <= p2k.pin_layers <= 48

    p4k = choose_frozen_pin_plan(
        total_device_bytes=h100,
        dp_size=8,
        layer_frozen_bytes=layer_bytes,
        nonlayer_frozen_bytes=nl_bytes,
        hidden_size=hidden,
        tokens_per_rank=4096,
    )
    assert p4k.pin_nonlayers is True
    assert p4k.reshard_after_forward is True
    assert 15 <= p4k.pin_layers <= 28
    assert p1k.pin_layers > p2k.pin_layers > p4k.pin_layers

    p8k = choose_frozen_pin_plan(
        total_device_bytes=h100,
        dp_size=8,
        layer_frozen_bytes=layer_bytes,
        nonlayer_frozen_bytes=nl_bytes,
        hidden_size=hidden,
        tokens_per_rank=8192,
    )
    assert p8k == FrozenPinPlan(pin_layers=0, pin_nonlayers=True, reshard_after_forward=True)

    p16k = choose_frozen_pin_plan(
        total_device_bytes=h100,
        dp_size=8,
        layer_frozen_bytes=layer_bytes,
        nonlayer_frozen_bytes=nl_bytes,
        hidden_size=hidden,
        tokens_per_rank=16384,
    )
    assert p16k == FrozenPinPlan(pin_layers=0, pin_nonlayers=True, reshard_after_forward=True)

    p32k = choose_frozen_pin_plan(
        total_device_bytes=h100,
        dp_size=8,
        layer_frozen_bytes=layer_bytes,
        nonlayer_frozen_bytes=nl_bytes,
        hidden_size=hidden,
        tokens_per_rank=32768,
    )
    assert p32k == FrozenPinPlan(pin_layers=0, pin_nonlayers=False, reshard_after_forward=True)

    # With 3.45 GiB frozen vision tower isolated (5.15 GiB text nonlayers), 2k pins all 52 layers.
    p2k_isolated = choose_frozen_pin_plan(
        total_device_bytes=int((79.2 - 3.45 / 8) * GIB),
        dp_size=8,
        layer_frozen_bytes=layer_bytes,
        nonlayer_frozen_bytes=int(5.15 * GIB),
        hidden_size=hidden,
        tokens_per_rank=2048,
    )
    assert p2k_isolated == FrozenPinPlan(pin_layers=52, pin_nonlayers=True, reshard_after_forward=False)


def test_env_disable_falls_back_to_pure_zero3():
    with env_pinned("HALO_FSDP_PIN_FROZEN", "0"):
        plan = choose_frozen_pin_plan(
            total_device_bytes=int(79.2 * GIB),
            dp_size=8,
            layer_frozen_bytes=[int(0.90 * GIB)] * 52,
            nonlayer_frozen_bytes=int(8.6 * GIB),
            hidden_size=4096,
            tokens_per_rank=1024,
        )
    assert plan == FrozenPinPlan(pin_layers=0, pin_nonlayers=False, reshard_after_forward=True)


def test_resolve_auto_layers_per_unit():
    # Small EP/pinned layers under ZeRO-2 get 16 layers/unit; large dense layers or ZeRO-3 stay default.
    assert resolve_auto_layers_per_unit(reshard_after_forward=False, avg_unignored_layer_bytes=50 * 1024**2, num_layers=52) == 16
    assert resolve_auto_layers_per_unit(reshard_after_forward=False, avg_unignored_layer_bytes=600 * 1024**2, num_layers=52) is None
    assert resolve_auto_layers_per_unit(reshard_after_forward=True, avg_unignored_layer_bytes=50 * 1024**2, num_layers=52) is None
    with env_pinned("HALO_FSDP_LAYERS_PER_UNIT", "12"):
        assert resolve_auto_layers_per_unit(reshard_after_forward=False, avg_unignored_layer_bytes=600 * 1024**2, num_layers=52) == 12
        assert resolve_auto_layers_per_unit(reshard_after_forward=True, avg_unignored_layer_bytes=50 * 1024**2, num_layers=52) == 1


def test_vec_sr_seeds_matches_scalar_sr_seed_pair():
    p_idxs = [sr_param_index(f"model.layers.{i}.proj.{j}.weight") for i in range(52) for j in range(16)]
    u64 = np.array(p_idxs, dtype=np.uint64)
    for step in (1, 2, 7, 100, 10000):
        expected = [sr_seed_pair(_SR_KEY, step, pi)[0] for pi in p_idxs]
        assert _vec_sr_seeds_i64(step, u64).tolist() == expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
