#!/usr/bin/env python
"""CPU contract tests for Meta Muse-Glimmer head transform, Liger family spec, and idempotent patches."""

from __future__ import annotations

import pytest
import transformers.models.muse_glimmer.modeling_muse_glimmer as mg_modeling
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig

from halo.kernels.muse_glimmer_ops import muse_glimmer_kernels_enabled
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.models.families.muse_glimmer import apply_muse_glimmer_patches
from halo.models.head_transform import HeadTransform, build_head_transform_spec_map, resolve_head_transform_spec


@pytest.mark.cpu
def test_muse_glimmer_head_transform_spec() -> None:
    spec_map = build_head_transform_spec_map()
    assert "MuseGlimmerForConditionalGeneration" in spec_map
    cfg = MuseGlimmerConfig(
        text_config={"output_multiplier": 0.19611613513818404, "final_logit_softcapping": 20.0}
    )
    transform = resolve_head_transform_spec(mg_modeling.MuseGlimmerForConditionalGeneration).transform(cfg)
    assert transform == HeadTransform(logit_scale=0.19611613513818404, softcap=20.0)


@pytest.mark.cpu
def test_muse_glimmer_liger_family_spec() -> None:
    by_type = {mt: spec for spec in LIGER_FAMILY_SPECS for mt in spec.model_types}
    for model_type in ("muse_glimmer", "muse_glimmer_text"):
        spec = by_type.get(model_type)
        assert spec is not None
        assert "MuseGlimmerRMSNorm" in spec.rms_norm
        assert spec.rms_norm_casting_mode == "gemma"
        assert spec.rms_norm_kernel == "native"
        assert "MuseGlimmerTextMLP" in spec.glu_mlp


@pytest.mark.cpu
def test_apply_muse_glimmer_patches_idempotent(monkeypatch) -> None:
    apply_muse_glimmer_patches()
    patched_layer = mg_modeling.MuseGlimmerTextDecoderLayer.forward
    patched_attn = mg_modeling.MuseGlimmerTextAttention.forward
    patched_head = mg_modeling.MuseGlimmerForConditionalGeneration.forward
    apply_muse_glimmer_patches()
    assert mg_modeling.MuseGlimmerTextDecoderLayer.forward is patched_layer
    assert mg_modeling.MuseGlimmerTextAttention.forward is patched_attn
    assert mg_modeling.MuseGlimmerForConditionalGeneration.forward is patched_head

    monkeypatch.setenv("HALO_MUSE_GLIMMER_KERNELS", "0")
    assert not muse_glimmer_kernels_enabled()
    monkeypatch.setenv("HALO_MUSE_GLIMMER_KERNELS", "1")
    assert muse_glimmer_kernels_enabled()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
