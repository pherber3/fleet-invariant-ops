# `fleet-invariant-ops`

**Bit-exact batch-, 5D-parallel- (`DP`, `PP`, `CP`, `TP`, `EP`), multi-node-, and cross-chip (`H100 == H200 == B200`) invariant GPU operators for PyTorch, `vLLM`, Triton, and Blackwell `tcgen05` — reaching 85–121% of `cuBLAS` on decode/prefill GEMMs, 100–431% of PyTorch reductions, up to 8.51× `SDPA` on speculative decode, 1.24–1.89× faster `vLLM` V1 continuous batching than fixed-tile `TML`, 1.39–1.92× faster serving than Stock HF on 2026 MoE/hybrid models, and 0-flip 300-step cross-fleet RLVR (0.90× Stock `CUDAGraph` decode speed).**

---

## Why Floating-Point Drift Happens (The `[a, b, c, d]` Problem)

IEEE-754 floating-point addition is commutative (`a + b == b + a`) but not associative: `((a + b) + c) + d` does not always equal `(a + b) + (c + d)`.
In modern LLM serving and disaggregated reinforcement learning (RL) post-training, changing batch size, changing parallelism topology (`TP`, `CP`, `EP`, or multi-node rail layout), switching between single-token autoregressive decode and batched prefill, or running rollout decode on `H100` (`sm_90`) and policy training on `B200` (`sm_100a`) re-associates reductions at both the inter-tile and intra-thread `ptxas` levels:

- Small 1-ULP rounding differences amplify across 28–48 layers into flipped greedy completions under continuous batching and off-policy **importance-sampling (`IS`) ratio** spikes ($\rho = \exp(\log p_{\text{learner}} - \log p_{\text{sampler}})$, which equals 1.0 under exact on-policy parity, yet drifts up to 31.1× over 300 cross-fleet RLVR steps under stock kernels).
- Existing batch-invariant libraries (such as `thinking-machines-lab/batch_invariant_ops`, abbreviated `TML`, and `vLLM`'s `VLLM_BATCH_INVARIANT=1`) freeze a single `128x128` tile (`Split-K = 1`) on one GPU — sacrificing 3×–18× latency at decode and large vocabulary sizes, still flipping across `TP > 1` (`NCCL`), flipping on grouped MoE (`Inkling-2-Mini`), flipping between recurrent decode and chunked prefill on hybrid linear-attention models (`Qwen3.5-9B`), and diverging between `H100` and `B200` due to unsealed `tl.sum` / `FlexAttention` reductions.

**`fleet-invariant-ops` closes the single-chip, `vLLM`, 5D, multi-node, and cross-chip stack:**

1. **Two-Layer Sealed Coset Autotuning (`slab_plan.py`, `_prim_rn.py`, `verify/`):** Models inter-tile/inter-rank reductions as $\mathbb{F}_2$-linear flags (`Stab(Butterfly)`, `Stab(Comb)`) so the autotuner freely varies tile sizes, `Split-K`, warp counts, 2-stage async `TMA`, and `LDG <-> Host-TMA <-> Blackwell tcgen05` inside the exact bit-equivalent coset of `canonical_slab_plan(K, N)`, while Layer-2 `.rn` primitives (`_prim_rn.py`) and static `.ttgir` verification (`audit_ttgir_sealing`) prevent `ptxas` intra-thread re-association between `sm_90` and `sm_100`.
2. **Silicon MMA Atom Partitioner (`gemm.py`):** Probes the active GPU's Tensor Core accumulation atom at init time (15–28 ms), verifying 25-bit accumulation width and $K_{\text{atom}} = 16$ (`AtomClass_0_32335c89f29c` shared identically across `H100`, `H200`, and `B200`).
3. **Zero-Spill `BI-FlashDecode` (`attention.py`) & `vLLM` Backend (`vllm_backend.py`):** Fixed-page (`P = 64`) online-softmax tree supporting unpadded KV caches, speculative decode (`S_query = 1 == S_query = 6`), and `vLLM` V1 continuous batching + `CUDA Graph`s (`enable_vllm_fleet_invariant_mode()`), matching `H100 == B200` bit-for-bit (`0` ULPs).
4. **Grouped MoE, Hybrid Linear Attention, & `CUDAGraph` TP/RL Engine (`moe.py`, `hybrid.py`, `collectives/`):**
   - `moe.py` & `hybrid.py`: Coset-autotuned grouped Top-$k$ MoE and unified single-token/chunked `GatedDeltaNet` + causal `conv1d` (`Inkling-2-Mini` and `Qwen3.5-9B`).
   - `CUDAGraphTPQwen3Engine` (`cudagraph_tp_decode.py`): Captures full 36-layer `TP = 2` decode + `NVLinkOneShotButterfly` + unmerged exact FP32 LoRA (`lora_mode="unmerged_exact"`, zero `BF16` quantization dead-zone, zero graph recaptures) into a single `CUDA Graph`.
   - `HierarchicalNodeRDMAButterfly`, `ContextParallelPageLSE`, `ExpertParallelCanonicalCombine`, and `run_pipeline_parallel_stages` (`rdma_5d_parallel.py`): Bit-exact `DP/FSDP`, `PP`, `CP`, `TP`, and `EP` across intra-node NVLink and multi-node networks.

---

## 5-Line Drop-In Quickstart (100% `TML` API Compatible)

```python
import torch
import torch.nn.functional as F
from fleet_invariant_ops import set_batch_invariant_mode

dev = "cuda" if torch.cuda.is_available() else "cpu"
x = torch.randn(32, 128, device=dev, dtype=torch.bfloat16)
weight = torch.randn(64, 128, device=dev, dtype=torch.bfloat16)
bias = torch.randn(64, device=dev, dtype=torch.bfloat16)

with set_batch_invariant_mode(True):
    # Exact bit-for-bit parity: row 0 of B=32 == B=1 solo (0 raw uint16 flips, H100 == B200!)
    y_batched = F.linear(x, weight, bias)
    y_solo = F.linear(x[:1], weight, bias)
    assert torch.equal(y_batched[:1].view(torch.uint16), y_solo.view(torch.uint16))
```

All `thinking-machines-lab/batch_invariant_ops` entry points (`set_batch_invariant_mode`, `enable_batch_invariant_mode`, `disable_batch_invariant_mode`, `is_batch_invariant_mode_enabled`, `get_batch_invariant_attention_block_size`) are exported one-for-one, intercepting `aten::mm` (`.out`), `aten::addmm` (`.out`), `aten::bmm` (`.out`), `aten::_log_softmax`, `aten::_softmax`, `aten::mean.dim`, and `aten::rms_norm` via `torch.library` while preserving native PyTorch autograd (`loss.backward()`).

---

## Verified Hardware, Serving, 300-Step RLVR, & 5D Multi-Node Results

All machine-verifiable JSON artifacts are archived in `benchmarks/results/`. Across all single-GPU GEMM and reduction suites below, `fleet-invariant-ops` achieves **0 batch flips across 20 batch sizes (1 to 4,096, including primes)** and **280 / 280 exact `H100 == B200` `SHA-256` tensor matches** (`cross_chip_h100_vs_b200_parity.json`), with 0 register spills across all Hopper TMA and Blackwell `tcgen05` kernels.

### 1. Cold-L2 GEMMs, Reductions, & `BI-FlashDecode` (`H100` `sm_90` & `B200` `sm_100a`)

Vocabulary size is denoted `V` below (`h100_sm90_results.json`, `b200_sm100a_results.json`, `attention_flashdecode_results.json`).

| Operator & Shape | Regime | `H100` (`sm_90`) — Ours (`%` Stock / vs. `TML`) | `B200` (`sm_100a`) — Ours (`%` Stock / vs. `TML`) |
| --- | --- | --- | --- |
| `mm` (4,096 × 14,336) | Decode (`B = 1`) | 43.8 µs (111.8% `cuBLAS` / 4.04× `TML`) | 29.7 µs (86.1% `cuBLAS` / 4.71× `TML`) |
| `mm` (4,096 × 14,336) | Prefill (`B = 4,096`) | 826.5 TFLOP/s (99.1% `cuBLAS` / 3.68× `TML`) | 1,501.0 TFLOP/s (92.3% `cuBLAS` / 6.32× `TML`) |
| `mm` narrow (14,336 × 1,024) | Decode (`B = 1`) / Prefill (`B = 4,096`) | 20.2 µs (96.4% / 13.15× `TML`) / 656.1 TFLOP/s (2.93× `TML`) | 21.5 µs (90.7% / 12.44× `TML`) / 1,262.8 TFLOP/s (5.39× `TML`) |
| `Qwen3.5` down-proj (12,288 × 4,096) | Decode (`B = 1`) / Prefill (`B = 4,096`) | 42.1 µs (101.8% `cuBLAS` / 6.89× `TML`) / 719.5 TFLOP/s (3.26× `TML`) | 29.7 µs (121.3% `cuBLAS` / 8.24× `TML`) / 1,302.0 TFLOP/s (4.97× `TML`) |
| `log_softmax` (`V` = 128,256 / 201,088 / 248,320) | Decode (`B = 1`) | 201.9% / 272.6% / 325.9% PyTorch (9.48× / 14.34× / 17.79× `TML`) | 223.1% / 274.2% / 320.8% PyTorch (9.77× / 13.40× / 16.50× `TML`) |
| `SwiGLU` (hidden dim 14,336) | Decode (`B = 1`) / Prefill (`B = 4,096`) | 5.76 µs (158.3% PyTorch) / 119.2 µs (278.8% PyTorch, 2.79× `TML`*) | 7.17 µs (128.6% PyTorch) / 74.8 µs (431.5% PyTorch, 4.32× `TML`*) |
| `BI-FlashDecode` (32,768 KV tokens, `B = 1`) | Decode (`S = 1`) / SpecVerify (`S = 6`) | 54.7 µs (2,453 GB/s, 11.28× `TML`) / 160.4 µs (4.14× `SDPA`, 5.07× `TML`) | 38.9 µs (3,452 GB/s, 14.59× `TML`) / 124.9 µs (8.51× `SDPA`, 5.46× `TML`) |
| `BI-FlashDecode` (32,768 KV tokens, `B = 8`) | Batched Decode (`S = 1`) | 198.8 µs (5,402 GB/s, 3.30× `TML`) | 174.2 µs (6,164 GB/s, 3.97× `TML`; `TML` fails `H100 == B200` on 2/10 cells) |

*\*`TML` does not provide a `SwiGLU` kernel and falls through to unfused stock PyTorch.*

### 2. End-to-End 2026 Models & 1,000-Sequence `vLLM` Continuous Batching

In the `vLLM` benchmark (`qwen3_8b_serving_and_rl_results.json`), 100 identical greedy probe prompts asking about physicist Richard Feynman are interleaved among 900 variable-length requests (`max_num_seqs = 256`, `CUDA Graph`s enabled, 123,462 output tokens) to measure both throughput and batch-induced trajectory divergence. `Inkling-2-Mini` and `Qwen3.5-9B` are benchmarked across batches 1, 4, 8, and 16 (`modern_2026_inkling_qwen35_results.json`).

| Workload & Model Architecture | GPU | Stock Throughput (Flips) | `TML` Throughput (Flips) | Ours Throughput (Flips) | Speedup vs. Stock / `TML` | Cross-Chip `H100 == B200` (`Stock` / `TML` / **Ours**) |
| --- | --- | --- | --- | --- | --- | --- |
| **`Qwen/Qwen3-8B` in `vLLM` V1** (36L dense GQA, `V` = 151,936; 1,000-seq continuous batching) | `H100` | 11,539 tok/s (5/100 seq, 100/100 logprob flips) | 7,697 tok/s (0 flips) | **9,557 tok/s (0 flips)** | **0.83× / 1.24×** | False / False / **True** |
| **`Qwen/Qwen3-8B` in `vLLM` V1** (same 1,000-seq workload, `FLASHINFER` Stock†) | `B200` | 14,538 tok/s† (1/100 seq, 100/100 logprob flips) | 8,554 tok/s (0 flips) | **16,132 tok/s (0 flips)** | **1.11×† / 1.89×** | False / False / **True** |
| **`thinkingmachines/Inkling-2-Mini`** (48-pass looped 128-expert Top-8 MoE, `V` = 200,058) | `H100` | 35.8 tok/s (1.52M flips) | 28.3 tok/s (1.54M flips) | **56.2 tok/s (0 flips)** | **1.57× / 1.99×** | False / False / **True** |
| **`thinkingmachines/Inkling-2-Mini`** (same multi-batch workload) | `B200` | 89.1 tok/s (1.53M flips) | 67.3 tok/s (785K flips) | **123.8 tok/s (0 flips)** | **1.39× / 1.84×** | False / False / **True** |
| **`Qwen/Qwen3.5-9B`** (24 Gated DeltaNet + 8 full GQA layers, `V` = 248,320) | `H100` | 94.8 tok/s (865K flips) | 138.3 tok/s (0 batch flips*) | **169.5 tok/s (0 flips)** | **1.79× / 1.23×** | False / False / **True** |
| **`Qwen/Qwen3.5-9B`** (same multi-batch workload) | `B200` | 191.5 tok/s (883K flips) | 296.5 tok/s (0 batch flips*) | **367.2 tok/s (0 flips)** | **1.92× / 1.24×** | False / False / **True** |

*\*While `TML` has 0 fixed-length batch flips on `Qwen3.5-9B`, it still flips on **233 / 256** chosen tokens (`KL = 1.23e-4`, max `|IS - 1|` = 10.5%) between `H100` recurrent `T = 1` decode and `B200` single-pass prefill across 63.6M logprobs, whereas **Ours** achieves **0 / 256 flips (`KL = 0.0`, `IS = 1.0`)**. On `Inkling-2-Mini` (`inkling_decode_prefill_audit.py`), the same `H100` `T = 1` decode → `B200` single-pass prefill audit over 256 tokens (51.2M logprobs) flips 252 / 256 chosen tokens under Stock and 253 / 256 under `TML`, whereas **Ours** flips **0 / 256** with identical `SHA-256` digests (and single-chip decode == prefill holds past the 1,024-token sliding window). Similarly, on `Qwen3-8B` `2x H100 TP=2` `CUDAGraph` decode (`5.33 ms/tok`) to `1x B200 TP=1` prefill (77.8M logprobs), Stock flips 286 / 512 tokens and `TML` flips 295 / 512 tokens, whereas **Ours** achieves **0 / 512 flips (`KL = 0.0`, `IS = 1.0`)**.*

*†On single-process `vLLM` V1 (`VLLM_ENABLE_V1_MULTIPROCESSING=0`) on `B200`, Stock `FLASHINFER` wall-clock spans 5.59–8.49 s (14,538–22,083 tok/s) across host-CPU nodes due to per-step `FlashInfer` `trtllm-gen` host metadata planning overhead, whereas **Ours** runs at a steady 7.55–7.65 s (16,132–16,357 tok/s; 0.73×–1.11× Stock wall-clock and 1.89× `TML`). In pure `torch.profiler` GPU kernel time across the 1,000-request workload, Stock is 5.16 s vs. **Ours** 7.34 s on `B200` (and 8.84 s vs. **Ours** 10.65 s on `H100`).*

### 3. 300-Step (76,800-Rollout) Disaggregated Cross-Fleet RLVR (`Qwen/Qwen3-8B`, `2x H100 TP=2` $\longleftrightarrow$ `1x B200 TP=1`)

Each arm runs 300 GRPO steps × 64 rollouts/step (19,200 rollouts = 2,457,600 generated tokens/arm, `max_new_tokens = 128`) on a deterministic 160-problem procedural integer math suite (128 train / 32 held-out eval across modular arithmetic, 2×2 linear systems, difference-of-squares minus arithmetic progressions, and 3-prime inclusion–exclusion with `\boxed{N}` verification), decoding on `2x H100` (`TP = 2`) and updating rank-16 LoRA adapters (layers 24–35) on `1x B200` (`TP = 1`) (`crossfleet_rlvr_300steps_qwen3_8b.json`).

| RLVR Arm | Peak Held-Out `pass@1` (from 25%–31% Base) | Chosen-Token Flips (of 2,457,600) | Mean / Max Sampler–Learner `KL` | Mean / Max Sequence `|IS - 1|` Error | 300-Step Wall Clock |
| --- | --- | --- | --- | --- | --- |
| **`ours_true_onpolicy`** (`CUDAGraph TP=2` + `unmerged_exact` FP32 LoRA) | **87.5%** (59.4% at step 300*; 81.2% / 78.1% w/ folded `BF16` LoRA*) | **0 (0.0%)** | **0.0 / 0.0** | **0.0% / 0.0%** | **1,206.0 s** (0.90× decode / 0.83× sampler vs. Stock `CUDAGraph`†) |
| `stock_no_is` (Stock `cuBLAS + NCCL`, naive on-policy) | 78.1% (68.8% at step 300) | 642,318 (26.1%) | 2.02e-4 / 2.63e-2 | 8.19% / 3,011% | 1,789.8 s (eager sampler†) |
| `stock_tis` (Stock + `C = 2.0` Truncated Importance Sampling) | 68.8% (50.0% at step 300) | 565,616 (23.0%) | 9.54e-4 / 6.56e-1 | 16.20% / 1,112% | 2,703.0 s (eager sampler†) |
| `tml_no_is` (Upstream `TML` + stock `TP = 2` `NCCL`) | 62.5% (53.1% at step 300) | 438,450 (17.8%) | 9.92e-5 / 1.49e-2 | 11.38% / 1,649% | 4,189.6 s (eager sampler†) |

*\*With exact unmerged FP32 LoRA (`lora_mode="unmerged_exact"`), policy updates never stall inside `BF16` weight-folding quantization dead-zones, reaching 87.5% held-out `pass@1` by step 100 (75.0% at step 225, before late unregularized over-optimization to 59.4% at step 300 on the 128-problem train set at constant `lr = 2.5e-4, beta_kl = 0.0`; the prior folded-`BF16` `ours` run reached 81.2% peak / 78.1% step-300 in 2,816.3 s).*

*†The 300-step `stock_no_is`, `stock_tis`, and `tml_no_is` arms used the eager `TP = 2` sampler (`1,789.8`–`4,189.6 s`), whereas `ours_true_onpolicy` used `CUDAGraphTPQwen3Engine`. On the apples-to-apples `stock_cudagraph_reference` inside `crossfleet_rlvr_300steps_qwen3_8b.json` (`CUDA Graph`s enabled on both `TP = 2` samplers), our sampler runs at **9.64 ms/tok vs. 8.66 ms/tok** (**0.90×** Stock `CUDAGraph` decode speed; **0.83×** total sampler speed including prefill, `1.47 s` vs. `1.22 s`) while reducing cross-fleet chosen-token flips from **49.4% (4,045 / 8,192)** to **0% (0 / 8,192)**.*

### 4. Complete 5D Parallelism (`DP/FSDP`, `PP`, `CP`, `TP`, `EP`) & 2-Node Inter-Node Parity

- **Exact Cross-Topology `SHA-256` Identity (`1 GPU == 1x4 Intra-Node == 2x2 Multi-Node`):** Verified `true` across all five parallelism axes (`parallelism_5d_and_multinode_rdma_results.json` and `h100_4gpu_tp_oneshot_results.json`):
  - **`DP / FSDP`:** 0 flips across `DP = 1, 2, 4` intra-node and `2x2` multi-node with `FSDP` `AllGather` (`6c313b59...`).
  - **`PP`:** 0 flips across `PP` in `{1, 2, 4}` × microbatch in `{8, 32, 128}` intra-node and `2x2` multi-node `PP = 4` (`17492483...`, 2.68× pipeline speedup at microbatch 8).
  - **`CP`:** `ContextParallelPageLSE` eliminates Ring-Attention flips (25 at `CP = 2`, 23 at `CP = 4` and `2x2` multi-node) with 0 flips (`864f0b3b...`) at 96.0% of Stock Ring Attention speed.
  - **`TP`:** `NVLinkOneShotButterfly` achieves 24/24 bit-exact `TP` in `{1, 2, 4}` × `B` in `[1..2048]` (`6e620890...`, `max_is_err = 0.0` vs. 8/24 for `TML` and 4/24 for Stock), and `HierarchicalNodeRDMAButterfly` eliminates 262,510 multi-node `NCCL` flips (`ce7bfb54...`) while sharding inter-node FP32 exchanges across the `gpus_per_node` rails (`1 / gpus_per_node` per GPU, matching hierarchical Reduce-Scatter rather than a flat inter-node butterfly).
  - **`EP`:** `ExpertParallelCanonicalCombine` eliminates rank-grouped `All-to-All` combine flips across 128-expert Top-8 MoE (`EP = 1, 2, 4` intra-node and `2x2` multi-node, `601d9339...`) with 3.94× `EP = 4` speedup.

---

## Supported Precisions, Low-Bit Checkpoints (`Inkling-2-Mini`), & `MXFP8` / `NVFP4` Algebraic Guarantees

- **Runtime GPU Kernels (`gemm.py`, `reductions.py`, `attention.py`, `moe.py`, `hybrid.py`, `vllm_backend.py`, `collectives/`):** Execute natively in `torch.bfloat16`, `torch.float16`, and strict IEEE-754 `.rn` `torch.float32` (with `torch.float64` CPU RoPE table construction in `vllm_backend.py` and FP32 accumulation across all slab folds, recurrent `GatedDeltaNet` states, MoE routers/combines, butterfly collectives, and `unmerged_exact` LoRA). Native low-bit `FP8` / `MXFP8` / `NVFP4` Tensor Core GEMM kernels are not implemented at runtime.
- **How `thinkingmachines/Inkling-2-Mini` Runs Across `H100` and `B200`:** Although the `Inkling-2-Mini` checkpoint stores routed expert weights in mixed `NVFP4` (layers 0–19) and `MXFP8` (layers 20–23), Hopper (`H100` `sm_90`) has no `MXFP8` or `NVFP4` Tensor Core instructions in silicon (`tcgen05.mma.kind::mxf8f6f4` and `mxf4nvf4` were introduced in Blackwell `sm_100`). Upstream `transformers` (`Inkling2LoopDequantizeExperts`) deterministically unpacks and dequantizes all 24 routed expert layers on load into contiguous 3D `torch.bfloat16` tensors across all three compared stacks (`Stock`, `TML`, and `Ours`), enabling exact `H100 == B200` parity.
- **What the $\mathbb{F}_2$ Flag & Scale-Scope Algebra (`verify/`) Still Guarantees for Native `MXFP8` and `NVFP4`:**
  1. **Homogeneous Blackwell (`B200 == B200` / `GB200 == GB300`) Invariance:** Verified in `f2_flag_algebra.py` (`ScaleScope`, `Atom_BlockScaled`) and `oracles.py` (`tcgen05_mma_oracle_u32` with sub-quantum `d_carry` groups). Native block-scaled `MXFP8` and `NVFP4` kernels remain 0-ULP batch-, verify-slot-, `TP`-, and `EP`-invariant across any Blackwell pool whenever:
     - **Scale-scope disjointness holds ($U \cap (C_{\text{batch}} \oplus C_{\text{seq}}) = \{0\}$):** Activation scales reduce strictly along feature dimension $K$ (`ScaleScope.mxfp8_1x32_row_strip` for `1x32` `UE8M0` scales and `ScaleScope.nvfp4_1x16_row_strip` for `1x16` `E4M3` + per-token `FP32` outer scales — never per-tensor `amax` or $16\times 16$ / $32\times 32$ square tiles across token rows, which couple co-batched sequences).
     - **Parabolic carry-group coset + canonical slab fold holds:** Tile reduction schedules stay in the parabolic stabilizer $P_{d_s, d_{\text{carry}}}(\mathbb{F}_2)$ (`CANONICAL_BK = 64` is already an exact multiple of both 32-element `MXFP8` and 16-element `NVFP4` scale blocks), and any training-time stochastic rounding or randomized Hadamard combine keys PRNG seeds by logical `(seq_id, tok_pos, layer)` rather than physical batch slot.
  2. **Cross-Generation (`H100` vs. `B200`) Silicon-Atom Boundary:** Just as Ada `L4` (24-bit accumulation) vs. Hopper/Blackwell (25-bit accumulation) forms a hardware atom boundary for `BF16`, Hopper `sm_90` (13-bit fractional `FP8` `wgmma` `imprecise_acc`, no `MXFP8`/`NVFP4` silicon) vs. Blackwell `sm_100` (`tcgen05` block-scaled fixed-point accumulation) is a physical atom boundary for 8-bit and 4-bit Tensor Core execution: exact `H100 == B200` requires `BF16` / `FP16` / `FP32` execution (or deterministic dequantization to `BF16`).

---

## Package Layout

```text
src/fleet_invariant_ops/
├── __init__.py                         # 100% drop-in TML API + direct ops + lazy subpackages
├── _prim_rn.py                         # Layer-2 IEEE-754 .rn inline PTX & libdevice primitives
├── slab_plan.py                        # Hardware-independent canonical_slab_plan(K, N) + lazy F2 coset filter
├── gemm.py                             # Silicon atom partitioner, TMA/SplitK/tcgen05 kernels, c_direct fast launch
├── reductions.py                       # Zero-loss .rn log_softmax, softmax, mean, RMSNorm, FusedAddRMSNorm, SwiGLU
├── ops.py                              # Public batch_invariant_* API + torch.library dispatch hooks (incl. .out)
├── attention.py                        # 0-bit S=1 == S>1 & unpadded BI-FlashDecode-GQA (H100 == B200 exact)
├── moe.py                              # Coset-autotuned grouped Top-k MoE + HF patch/unpatch helpers
├── hybrid.py                           # Unified single-token/chunked GatedDeltaNet, causal conv1d, HF hybrid patcher
├── vllm_backend.py                     # vLLM V1 continuous batching + CUDAGraph deterministic backend
├── csrc/
│   ├── tcgen05_continuous_slabfold.cu  # Zero-spill Blackwell sm_100a tcgen05.mma + TMA CUDA kernel
│   └── nvlink_oneshot_bfly.cu          # Fixed-grid CUDA-IPC One-Shot / Two-Shot NVLink Butterfly kernel
├── verify/
│   ├── f2_flag_algebra.py              # F2 linear-layout reduction-schedule verifier + shuffle synthesizer
│   ├── oracles.py                      # tcgen05 MMA hardware oracle & GL/AGL enumerators
│   ├── ir_extractor.py                 # .ttgir / .ptx / .sass schedule extractor & Layer-2 audit_ttgir_sealing
│   ├── witness.py                      # 1-shot floating-point divergence witness generator
│   └── guardrail.py                    # RL Floats-as-Reals kernel exploit filter
└── collectives/
    ├── canonical_allreduce.py          # TP=1..16 canonical RD / Rabenseifner / AllGather-Bfly + 16-slab fold
    ├── nvlink_oneshot_ipc.py           # Zero-copy CUDA-IPC P2P One-Shot / Two-Shot NVLink Butterfly launcher
    ├── tp_layers.py                    # ColumnParallelLinear, RowParallelLinear, TP Transformer block
    ├── cudagraph_tp_decode.py          # Full-model CUDAGraph TP decode + unmerged_exact FP32 LoRA RL engine
    └── rdma_5d_parallel.py             # HierarchicalNodeRDMAButterfly, ContextParallelPageLSE, EP, PP

benchmarks/
├── head_to_head_tml.py                 # Local single-GPU cold-L2 GEMM & reductions benchmark CLI
├── modal_gemm_flashdecode_suite.py     # H100 + B200 cold-L2 GEMMs, reductions, BI-FlashDecode & 280-cell parity
├── modal_nvlink_tp_oneshot.py          # 4x H100 TP=1,2,4 NVLinkOneShotButterfly + B200 cross-fleet check
├── vllm_qwen3_8b_serving.py            # 1,000-seq vLLM V1 Qwen3-8B continuous batching + Feynman probe parity
├── crossfleet_77m_rl_probe.py          # 77.8M-logprob 2x H100 TP=2 CUDAGraph -> 1x B200 TP=1 RL rollout audit
├── crossfleet_rlvr_300steps.py         # 300-step cross-fleet GRPO RLVR (CUDAGraph + unmerged_exact FP32 LoRA)
├── crossfleet_rlvr_eager_baselines.py  # 300-step cross-fleet GRPO RLVR 4-arm eager baselines
├── modern_2026_models.py               # Inkling-2-Mini & Qwen3.5-9B serving + 63.6M hybrid RL audit
├── parallelism_5d_multinode.py         # 5D (DP/FSDP, PP, CP, TP, EP) 1-GPU == 1x4 == 2x2 multi-node suite
├── tp_and_crossfleet_rl.py             # Summary / CPU-sim / torchrun TP verification CLI
├── tp_collective_sim.py                # TP=1..16 collective invariance & Borel rank-permutation suite
├── verify_suites.py                    # Exhaustive AGL_2/AGL_3 witness & 14-candidate RL guardrail suite
└── results/                            # Archived JSON hardware & verification artifacts
```

---

## Installation & Testing

```bash
pip install -e ".[dev]"
pytest
```
