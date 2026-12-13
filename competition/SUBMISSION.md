# Submission

## Track

- Track: `opt-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `nemotron-3.5-lightning-sft-lora-ep8` (plus Full SFT `nemotron-3.5-lightning-sft-ep8`)
- Best-use tracks: none
- Team lead: `@achen2089`
- Branch of the public fork that holds the final code: `opt-nemotron`

## What changed and why

We optimized Halo's 8xH100 pure-BF16 training stack for Nemotron-3.5-Lightning-30B-A3B across all 52 hybrid layers (`halo/models/nemotron_h.py`, `halo/kernels/{mamba2_ssd,sonic_moe,fused_lora,grouped_gated_rmsnorm,fused_lce,multi_tensor_norm,moe_router,relu2}.py`, `halo/trainers/parallelism/{adaptive_gc,grad_clipping}.py`, and `halo/distributed/`). We eliminated small-batch launch bottlenecks via private-pool per-block Mamba-2 CUDA graphs (`1k-2k`) and fused norm/projection (`>=4k`), cut MoE compute and memory via Hopper SM90 QuACK WGMMA SonicMoE with M-gated dense Philox K2/K3/K4 (`>=8192`), grouped split-32 (`>=65536`), zero-byte 4-wide Philox LoRA dropout, and 64-SM DeepEP CUDA-IPC chunking (`>16384`), removed redundant SSM/activation saves with coalesced no-CB Triton Mamba-2 SSD and zero-save GatedRMSNorm+Linear, and eliminated tail stalls with 2-round adaptive GC, active-row Fast LCE, multi-tensor Triton L2 grad norm, and SM90 `AdamWBF16`. Every change is strict pure BF16 exact and passes all 7 official judging checks (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`).

## Result

Measured on 8x NVIDIA H100 80GB HBM3, `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, 25 steps, seed 42, 3 interleaved repeats per side (1 discarded warm-up), base `e4048dd7cbbfbc71dacf58281fa0f9063675af9f`:

- **Primary row (`nemotron-3.5-lightning-sft-lora-ep8`):** `6,021.5 -> 17,303.9 tokens/s/GPU` geometric mean (**`2.874x`**, `+187.4%`, 11/11 points outside noise, all 7 checks green):
  - `seq 1k, batch 1`: 2,905.8 -> 8,994.4 tokens/s/GPU (`3.095x`)
  - `seq 1k, largest batch that fits (32)`: 6,984.7 -> 20,499.1 tokens/s/GPU
  - `seq 2k, batch 1`: 5,141.5 -> 13,980.3 tokens/s/GPU
  - `seq 2k, largest batch that fits (20)`: 6,991.3 -> 19,664.1 tokens/s/GPU
  - `seq 4k, batch 1`: 6,076.2 -> 17,691.5 tokens/s/GPU
  - `seq 4k, largest batch that fits (10)`: 6,930.4 -> 19,357.9 tokens/s/GPU
  - `seq 8k, batch 1`: 6,503.0 -> 19,681.8 tokens/s/GPU
  - `seq 8k, largest batch that fits (5)`: 6,806.2 -> 18,781.6 tokens/s/GPU
  - `seq 16k, batch 1`: 6,568.6 -> 20,035.2 tokens/s/GPU (`3.050x`)
  - `seq 16k, largest batch that fits (2)`: 6,651.2 -> 18,816.1 tokens/s/GPU
  - `seq 32k, batch 1` / `largest batch that fits (1)`: 6,352.4 -> 17,216.0 tokens/s/GPU
- **Companion Full SFT row (`nemotron-3.5-lightning-sft-ep8`, committed in `competition/artifacts/nem_official_w13_result.json`):** `5,916.0 -> 14,505.0 tokens/s/GPU` geometric mean (**`2.452x`**, `+145.2%`, 9/9 paired points outside noise, peak `18,855.2` at `1k x 16`, plus `seq 32k, batch 1` unlocked at `15,474.7` tokens/s/GPU and `68.8 GiB` where base OOMs).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-sft-lora-ep8 --point 1024x32
```

Needs 8x NVIDIA H100 80GB HBM3 GPUs on one node (Halo 1.3.0 image); takes ~12 minutes cold (including model download and data build) or ~2-3 minutes warm.

## What it builds on

- QuACK CuTeDSL Hopper WGMMA kernels (`https://github.com/Dao-AILab/quack`)
- DeepEP intranode CUDA-IPC primitives (`https://github.com/deepseek-ai/DeepEP`)

## Limits

Strict pure BF16 only (no FP8/FP4 quantization). Adaptive GC uses ~68-71 GiB peak HBM on 80 GiB H100s to avoid recomputation. Offline GRPO was not separately swept. Hopper SM90 WGMMA paths fall back cleanly on non-SM90 GPUs.

## Acknowledgment

- Rules read and accepted by: @achen2089, 2026-12-12
