# Meta Muse-Glimmer

`MuseGlimmerForConditionalGeneration` is Meta's multimodal model (`model_type="muse_glimmer"`, text backbone `muse_glimmer_text`) with 52 text decoder layers (`hidden_size=6656`, `intermediate_size=19968`, 32 query heads, 2 KV heads, `head_dim=128`), a 3:1 sliding-window (`2048`) to full-attention (NoPE) schedule, gated attention (`attn_output * sigmoid(gate_proj(x))`), centered sandwich RMSNorms (`(1 + w) * rms_norm(x)`), and a 202,048-token vocabulary with `output_multiplier` logit scaling followed by `final_logit_softcapping`.

## Model patches and fused kernels

`apply_muse_glimmer_patches()` (`halo/models/families/muse_glimmer.py`) runs automatically at model preparation for `muse_glimmer` checkpoints and wires the custom Triton kernels in `halo/kernels/muse_glimmer_ops.py`:

- **Centered sandwich norms and residual fusion:** `MuseGlimmerTextCenteredRMSNorm` runs `fused_centered_rmsnorm`, and `MuseGlimmerTextDecoderLayer` fuses `post_attention_layernorm -> residual add -> pre_feedforward_layernorm` (`fused_postnorm_residual_prenorm`) and `post_feedforward_layernorm -> residual add` (`fused_postnorm_residual_add`). Under LoRA (`weight.requires_grad=False`), the backward skips weight-gradient reductions.
- **QK-norm, scaling, RoPE and transpose:** `MuseGlimmerTextAttention` fuses weightless QK RMSNorm, `qk_norm_scale`, optional RoPE (for sliding layers; identity for NoPE full layers), and `[B, S, H, D] -> [B, H, S, D]` transpose in `fused_qk_norm_rope`, followed by FlashAttention-3 and `fused_sigmoid_mul` for the attention gate.
- **Chunked softcapped linear cross-entropy:** `MuseGlimmerForConditionalGeneration` runs `fused_chunked_softcapped_ce_loss` over 2,048-token chunks, fusing `softcap * tanh((output_multiplier * (h @ W^T)) / softcap)` with online log-sum-exp, argmax accuracy, and in-place logit gradients without materializing `[B, S, 202048]` logits. When `lm_head.weight` is frozen (LoRA), the head weight-gradient GEMM is skipped.
- **Liger and head transform:** `LIGER_FAMILY_SPECS` (`halo/model_loading/liger/family_specs.py`) binds `MuseGlimmerRMSNorm` to native Gemma-mode RMSNorm and `MuseGlimmerTextMLP` to fused SwiGLU. `MuseGlimmerHeadTransform` (`halo/models/head_transform.py`) registers the logit scale and softcap for chunked log-prob scoring.

Set `HALO_MUSE_GLIMMER_KERNELS=0` to revert to upstream eager forwards.

## Recipes and benchmarks

- SFT LoRA recipe: `examples/sft/muse_glimmer/muse-glimmer-30b-fsdp2-lora.yaml`
- Reference-protocol benchmark driver: `scripts/benchmarks/meta/run_muse_compare.py`
- GPU parity and microbenchmark suite: `tests/gpu/kernels/test_muse_glimmer_ops.py`
