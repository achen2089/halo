#!/usr/bin/env python
"""Unit tests for heterogeneous cost-density adaptive gradient checkpointing."""

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.env import env_pinned
from halo.models.adaptive_checkpointing import (
    DEFAULT_DENSE_EXTRA_SCALE,
    HeterogeneousStepMemory,
    adaptive_budget_bytes,
    adaptive_checkpointing_enabled,
    apply_selective_checkpoint_mask,
    expand_checkpoint_mask,
    predict_selective_peak,
    solve_cost_density_knapsack,
    tighten_checkpoint_mask,
)
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing


def _heterogeneous_step() -> HeterogeneousStepMemory:
    # 6 hybrid layers:
    #   layers 0, 3: heavy memory (400), medium time (1000 us) -> density 2.5 us/unit
    #   layers 1, 4: compact memory (100), high time (1200 us) -> density 12.0 us/unit (highest ROI!)
    #   layers 2, 5: small memory (200), high time (1000 us)   -> density 5.0 us/unit
    return HeterogeneousStepMemory(
        peak=1000,
        head_phase_peak=900,
        backward_peak=1000,
        reserved_peak=1000,
        non_torch_bytes=0,
        layer_recompute_bytes=(410, 110, 210, 410, 110, 210),
        layer_input_bytes=(10, 10, 10, 10, 10, 10),
        layer_recompute_us=(1000, 1200, 1000, 1000, 1200, 1000),
    )


def test_knapsack_prefers_highest_cost_density_layers():
    step = _heterogeneous_step()
    # Budget allows ~250 extra bytes (after 1.12x safety -> layers 1 and 4 cost 112 each = 224 <= 250)
    mask, pred = solve_cost_density_knapsack(step, budget_bytes=1250, ep_group_size=1)
    assert mask == (True, False, True, True, False, True), mask
    assert pred <= 1250


def test_knapsack_relaxes_all_layers_when_roomy():
    step = _heterogeneous_step()
    mask, pred = solve_cost_density_knapsack(step, budget_bytes=10_000, ep_group_size=1)
    assert mask == (False,) * 6
    assert pred == predict_selective_peak(step, mask, extra_scale=DEFAULT_DENSE_EXTRA_SCALE)


def test_knapsack_keeps_all_checkpointed_when_budget_tight():
    step = _heterogeneous_step()
    mask, pred = solve_cost_density_knapsack(step, budget_bytes=1000, ep_group_size=8)
    assert mask == (True,) * 6
    assert pred == step.peak


def test_tighten_recheckpoints_lowest_density_first():
    step = _heterogeneous_step()
    # Suppose layers 0 (density 2.5), 1 (12.0), 2 (5.0) are uncheckpointed; need to reclaim 300 bytes.
    mask = (False, False, False, True, True, True)
    tightened = tighten_checkpoint_mask(step, mask, excess_bytes=300)
    # Layer 0 has lowest density (2.5) and reclaims 400 >= 300, leaving high-density 1 & 2 uncheckpointed!
    assert tightened == (True, False, False, True, True, True), tightened


def test_expand_checkpoint_mask_promotes_highest_density_layers():
    step = _heterogeneous_step()
    # All layers start checkpointed; 250 bytes of realized headroom promotes highest-density layers 4 and 1 (100 each).
    expanded = expand_checkpoint_mask(step, (True,) * 6, safe_extra_bytes=250, cal_scale=1.0)
    assert expanded == (True, False, True, True, False, True), expanded


def test_budget_respects_non_torch_and_reserved_slack():
    step = HeterogeneousStepMemory(
        peak=1000,
        head_phase_peak=900,
        backward_peak=1000,
        reserved_peak=1120,
        non_torch_bytes=100,
        layer_recompute_bytes=(100,),
        layer_input_bytes=(10,),
        layer_recompute_us=(500,),
    )
    with env_pinned("HALO_ADAPTIVE_GC_BUDGET", "0.80"):
        # 0.80 * 2000 = 1600; non_torch = 100; observed_slack = 120 in [80, 160] -> 1600 - 100 - 120 = 1380.
        assert adaptive_budget_bytes(step, total_device_bytes=2000, ep_group_size=1) == 1380


def test_env_opt_out():
    with env_pinned("HALO_ADAPTIVE_CHECKPOINTING", "0"):
        assert not adaptive_checkpointing_enabled()
    with env_pinned("HALO_ADAPTIVE_CHECKPOINTING", "1"):
        assert adaptive_checkpointing_enabled()


def test_2d_lifetime_solver_frees_top_layers_without_inflating_lower_backward_peaks():
    # Backward peaks drop from layer 3 (1000) to layer 0 (600); head_phase is 800.
    # Uncheckpointing layer 3 (last layer) adds 0 to layer_bwd_peak[3] and brings head_phase 800 -> 902 <= 1000!
    step = HeterogeneousStepMemory(
        peak=1000,
        head_phase_peak=800,
        backward_peak=1000,
        reserved_peak=1000,
        non_torch_bytes=0,
        layer_recompute_bytes=(110, 110, 110, 110),
        layer_input_bytes=(10, 10, 10, 10),
        layer_recompute_us=(500, 500, 500, 500),
        layer_bwd_peak=(600, 700, 850, 1000),
        layer_extra_bytes=(100, 100, 100, 100),
    )
    mask, pred = solve_cost_density_knapsack(step, budget_bytes=1050, ep_group_size=1)
    # Layer 3 fits with 0 marginal increase on bwd[3] (prefix for k=3 excludes k=3), so layer 3 is always uncheckpointed!
    assert mask[3] is False
    assert pred <= 1050


def test_selective_mask_matches_full_checkpointing_bitwise():
    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
        tie_word_embeddings=False,
        attn_implementation="sdpa",
    )
    ref = Qwen3ForCausalLM(cfg).train()
    cand = Qwen3ForCausalLM(cfg).train()
    cand.load_state_dict(ref.state_dict())
    enable_scoped_gradient_checkpointing(ref, gradient_checkpointing_kwargs={"use_reentrant": True})
    enable_scoped_gradient_checkpointing(cand, gradient_checkpointing_kwargs={"use_reentrant": True})
    ref.enable_input_require_grads()
    cand.enable_input_require_grads()

    assert apply_selective_checkpoint_mask(cand, (True, False, True, False)) == 2
    assert all(getattr(layer._gradient_checkpointing_func, "_ep_scoped", False) for layer in cand.model.layers)

    ids = torch.randint(0, 256, (1, 32), generator=torch.Generator().manual_seed(7))
    loss_ref = ref(input_ids=ids, labels=ids).loss
    loss_ref.backward()
    loss_cand = cand(input_ids=ids, labels=ids).loss
    loss_cand.backward()

    assert loss_ref.item() == loss_cand.item()
    for (n, pr), (_, pc) in zip(ref.named_parameters(), cand.named_parameters(), strict=True):
        assert torch.equal(pr.grad, pc.grad), f"grad mismatch on {n}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
