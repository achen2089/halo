# Submission

## Track

- Track: `opt-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `muse-glimmer-30b-sft-lora-fsdp2`
- Best-use tracks: none
- Team lead: `@achen2089`
- Branch of the public fork that holds the final code: `opt-meta`

## What changed and why

We optimized Halo's 8xH100 pure-BF16 LoRA FSDP2 training stack for Meta Muse-Glimmer-30B (`halo/kernels/{lorafusion,muse_glimmer_ops,fused_lora,fused_lce}.py`, `halo/distributed/fsdp.py`, `halo/models/adaptive_checkpointing.py`, `halo/trainers/parallelism/{adaptive_gc,grad_clipping}.py`, `halo/optimizers/`). Vectorized LoRAFusion graph-splitting Triton kernels fuse gate/up LoRA-B into SwiGLU forward and down/o_proj LoRA-A into dSwiGLU and dSigmoidMul backward alongside block-diagonal rank-16 Quad attention packing, `BLOCK_T=16` SwiGLU tile tuning, and L2-cold Hopper SM90 QuACK frozen-base and `LM_dx` dispatch. Mixed per-layer FSDP2 resharding (`reshard_after_forward=False` on pinned prefix layers) plus 2-round adaptive GC keeps 52/52 layers uncheckpointed across all 5 scored shapes while cutting peak HBM up to 8.3 GiB and unlocking 8k, 16k, and 32k context lengths, and FP32 rotating-shard multi-tensor grad clipping removes DTensor clipping stalls over 832 LoRA shards. Every change is strict pure BF16 exact and passes all 7 official judging checks.

## Result

Measured on 8x NVIDIA H100 80GB HBM3, `meta-models/Muse-Glimmer-30B`, 25 steps, seed 42, 3 interleaved repeats per side (1 discarded warm-up), base `e4048dd7cbbfbc71dacf58281fa0f9063675af9f` via `scripts/benchmarks/meta/run_muse_compare.py` (reusing Halo's unmodified reference harness):

- **Headline:** `958.0 -> 4,898.5 tokens/s/GPU` geometric mean (**`5.113x`**, `+411.3%`, 5/5 paired points outside noise, all 7 checks green, peak `5,129.8` tokens/s/GPU = ~62.5% BF16 MFU):
  - `seq 1k, batch 1`: 1,318.3 -> 4,544.8 tokens/s/GPU
  - `seq 1k, largest batch that fits (5)`: 736.2 -> 5,129.8 tokens/s/GPU
  - `seq 2k, batch 1`: 2,005.1 -> 4,908.7 tokens/s/GPU
  - `seq 2k, largest batch that fits (2)`: 643.6 -> 5,006.4 tokens/s/GPU (`7.779x`)
  - `seq 4k, batch 1` / `largest batch that fits (1)`: 644.2 -> 4,922.9 tokens/s/GPU
  - **Head-only long-context unlocks (base OOM):** `seq 8k, batch 1` -> `4,615.4` tokens/s/GPU (`66.9 GiB`); `seq 16k, batch 1` -> `3,855.6` tokens/s/GPU (`65.5 GiB`); `seq 32k, batch 1` -> `3,387.6` tokens/s/GPU (`57.2 GiB`).

## How to reproduce

```bash
python scripts/benchmarks/meta/run_muse_compare.py run --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f --repeats 3 --points 2048x2
```

Needs 8x NVIDIA H100 80GB HBM3 GPUs on one node (Halo 1.3.0 image); takes ~22 minutes cold (3 interleaved base + head repeats on `2048x2`) or ~14 minutes warm.

## What it builds on

- QuACK CuTeDSL Hopper SM90 GEMM kernels (`https://github.com/Dao-AILab/quack`)

## Limits

Uses a standalone 8xH100 LoRA FSDP2 benchmark driver (reusing Halo's unmodified reference harness) because upstream `rows.yaml` only ships 1-GPU LoRA and B300 full-FT rows for Muse-Glimmer. Strict pure BF16 only (~62.5% BF16 MFU approaches H100 BF16 cuBLAS roofline). SM90 QuACK schedules fall back cleanly to cuBLAS on non-Hopper GPUs.

## Acknowledgment

- Rules read and accepted by: @achen2089, 2026-12-12
