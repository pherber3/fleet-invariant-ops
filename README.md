# `fleet-invariant-ops`

**Bit-exact batch-, 5D-parallel- (`DP`, `PP`, `CP`, `TP`, `EP`), multi-node-, and cross-chip (`H100 == H200 == B200`) invariant GPU operators for PyTorch, Triton, and Blackwell `tcgen05` — reaching 85–112% of `cuBLAS` on decode/prefill GEMMs, 100–358% of PyTorch reductions, and up to 6.09x `SDPA` on speculative decode.**

---

## Why Floating-Point Drift Happens (The `[a, b, c, d]` Problem)

IEEE-754 floating-point addition is not associative: `((a + b) + c) + d` does not always equal `(a + b) + (c + d)`.
In modern LLM serving and disaggregated RL post-training, changing outer batch size, changing parallelism topology (`TP`, `CP`, `EP`, or multi-node rail layout), switching between `T = 1` autoregressive decode and batched prefill (such as `SDPA` or hybrid `GatedDeltaNet`), or running rollout decode on `H100` (`sm_90`) and learner prefill on `B200` (`sm_100a`) re-associates floating-point reductions:

- Small 1-ULP rounding differences amplify across 28–48 layers into flipped greedy completions (3–5 distinct Feynman completions on `Qwen/Qwen3-8B` under dynamic batching) and off-policy importance-sampling spikes (up to 31.1x sequence IS ratio error over 300 cross-fleet RLVR steps).
- Previous batch-invariant libraries (such as `thinking-machines-lab/batch_invariant_ops`) lock a single `128x128` tile (`Split-K = 1`) — leaving 3x–13x latency on the table at decode/small batches, still breaking across `TP > 1` (`14,101` BF16 flips at `TP = 4`), breaking on looped 128-expert MoE (`Inkling-2-Mini`: 1.49M flips), and breaking between `T = 1` recurrent decode and chunked prefill on hybrid linear-attention models (`Qwen/Qwen3.5-9B`: 237/256 chosen-token flips).

**`fleet-invariant-ops` closes the entire single-chip, 5D, multi-node, and cross-chip stack:**

1. **Coset-Filtered Autotuning (`slab_plan.py`, `verify/f2_flag_algebra.py`):** Models hardware reduction schedules as $\mathbb{F}_2$-linear flags, allowing the autotuner to freely vary `BLOCK_M`, `BLOCK_N`, `SPLIT_K`, warp count, 2-stage async `TMA`, and `LDG <-> Host-TMA <-> Blackwell tcgen05` inside the exact bit-equivalent coset of a hardware-independent `canonical_slab_plan(K, N)`.
2. **Silicon MMA Atom Partitioner (`gemm.py`):** Probes the live GPU's Tensor Core accumulation atom at init time (15–28 ms), verifying `W = 25` bits and `K_atom = 16` (`AtomClass_0_32335c89f29c` identical across `H100`, `H200`, and `B200`) and admitting only bit-equivalent MMA instructions with IEEE `.rn` inter-tile folding.
3. **Zero-Spill `BI-FlashDecode` (`attention.py`):** Fixed-page split-KV online-softmax tree with exact `S_query = 1 == S_query = 6` speculative-decode parity and 10/10 `H100 == B200` `SHA-256` identity, running at 87.7–92.6% of `SDPA` at `S = 1` on `H100` (2,163 GB/s HBM at 32K; 2,427 GB/s on `B200`) and 1.89x–6.09x faster than `SDPA` at speculative verify `S = 6`.
4. **Complete 5D + Multi-Node Collective Algebra (`collectives/`):**
   - `NVLinkOneShotButterfly` (`nvlink_oneshot_ipc.py`): Zero-copy CUDA-IPC 1-shot/2-shot intra-node butterfly up to 64 MB, `torch.cuda.CUDAGraph`-capturable (`0.716 ms` at `TP = 4, B = 3`, beating both Stock `NCCL` and `TML`).
   - `HierarchicalNodeRDMAButterfly` (`rdma_5d_parallel.py`): 3-tier NVLink IPC + rail-aligned inter-node RDMA/`i6pn` butterfly cutting inter-node FP32 traffic by `G_local`x while preserving exact `1 GPU == 1x4 Node == 2x2 Multi-Node` `SHA-256` identity.
   - `ContextParallelPageLSE`, `ExpertParallelCanonicalCombine`, and `run_pipeline_parallel_stages` (`rdma_5d_parallel.py`): Bit-exact `CP`, `EP` (zero `atomicAdd` canonical router-slot tree), `PP`, and `DP/FSDP` across intra-node and multi-node topologies.

---

## 5-Line Drop-In Quickstart (100% TML API Compatible)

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

All `thinking-machines-lab/batch_invariant_ops` entry points (`set_batch_invariant_mode`, `enable_batch_invariant_mode`, `disable_batch_invariant_mode`, `is_batch_invariant_mode_enabled`, `get_batch_invariant_attention_block_size`) are exported one-for-one, intercepting `aten::mm`, `aten::addmm`, `aten::bmm`, `aten::_log_softmax`, `aten::_softmax`, `aten::mean.dim`, and `aten::rms_norm` via `torch.library` while preserving native PyTorch autograd (`loss.backward()`).

---

## Verified Hardware, 2026 Model, 300-Step RLVR, & 5D Multi-Node Results

All machine-verifiable JSON artifacts are archived in `benchmarks/results/`.

### 1. Single-GPU GEMM, Reductions, & `BI-FlashDecode` (`H100` `sm_90` & `B200` `sm_100a`)

- **Cross-Chip `H100 == B200` Parity:** 280 / 280 cells `SHA-256` identical across 14 operator suites x 20 batch sizes (`1..4096`, including primes), with 0 register spills across all Hopper TMA and Blackwell `tcgen05` (`UTCHMMA`, `UTMALDG`, `LDTM`, `STTM`) kernels (`cross_chip_h100_vs_b200_parity.json`).

| Operator / Workload | `NVIDIA H100` (`sm_90`, 132 SMs) | `NVIDIA B200` (`sm_100a`, 148 SMs) | Parity (`B = 1..4096` & `H100 == B200`) |
| --- | --- | --- | --- |
| `mm 4096x14336` (`B = 1` / `B = 4096`) | 43.8 µs (100.5% `cuBLAS`, 4.23x `TML`) / 777.3 TF (98.7%, 3.46x `TML`) | 28.7 µs (85.6%, 4.92x `TML`) / 1,477.2 TF (93.1%, 6.25x `TML`) | 0 flips, `SHA-256` identical |
| `mm 14336x1024` (`B = 1` / `B = 512` / `B = 4096`) | 20.5 µs (97.0%, 13.1x `TML`) / 90.9% / 693.9 TF (88.0%, 3.21x `TML`) | 22.5 µs (86.4%, 11.6x `TML`) / 96.8% / 1,276.5 TF (84.8%, 5.37x `TML`) | 0 flips, `SHA-256` identical |
| `Qwen3.5` `12288x4096` (`B = 1` / `B = 4096`) | 41.9 µs (102.7% `cuBLAS`, 6.92x `TML`) / 702.8 TF (87.1%, 3.26x `TML`) | 28.7 µs (128.6% `cuBLAS`, 9.07x `TML`) / 1,298.8 TF (79.4%, 5.08x `TML`) | 0 flips, `SHA-256` identical |
| `log_softmax` (`V = 128K` / `201K` / `248K` @ `B = 1`) | 212.3% / 283.2% / 325.7% of PyTorch | 216.2% / 311.5% / 358.2% of PyTorch | 0 flips, `SHA-256` identical |
| `BI-FlashDecode` (`T_kv = 32K`, `S = 1` / `S = 6` CG) | 62.1 µs (87.9% `SDPA`, 2,163 GB/s) / 184.1 µs (3.59x `SDPA`) | 55.3 µs (2,427 GB/s) / 174.1 µs (6.09x `SDPA`) | 0 `S=1 vs S=6` flips, 10/10 `H100 == B200` |

### 2. End-to-End 2026 Models (`Qwen3-8B`, `Inkling-2-Mini`, `Qwen3.5-9B`)

| Model (Architecture) | Stack | Batch / Co-Traffic Flips (`H100` / `B200`) | `H100 == B200` `SHA-256` | Warmed Serving Throughput (`H100` / `B200`) | Cross-Fleet Sampler $\rightarrow$ Trainer RL Audit |
| --- | --- | --- | --- | --- | --- |
| **`Qwen/Qwen3-8B`** (36L dense GQA, `V = 151,936`) | Stock / `TML` / **Ours** | 2.36M / 0 / **0** | False / True / **True** | 1,144 / 591 / **781 tok/s** (`H100`); 3,581 / 1,541 / **2,690 tok/s** (`B200`, 1.75x `TML`) | `2x H100 TP=2 -> 1x B200 TP=1` (77.8M logprobs): Stock 286/512 flips (`KL = 3.29e-4`), `TML` 295/512 (`KL = 6.67e-4`), **Ours 0/512 (`KL = 0.0`)** |
| **`thinkingmachines/Inkling-2-Mini`** (48L looped 128-expert Top-8 MoE, `V = 200,058`) | Stock / `TML` / **Ours** | 1.48M / 1.50M / **0** (`H100`); 1.41M / 1.39M / **0** (`B200`) | False / False / **True** | 50.5 / 38.5 / **11.0 tok/s** (`H100`); 89.8 / 68.5 / **18.5 tok/s** (`B200`, eager HF loop) | Exact `dd6eb75c...` across 48 looped MoE passes on `H100` & `B200` |
| **`Qwen/Qwen3.5-9B`** (32L 3:1 Hybrid Gated DeltaNet + Attention, `V = 248,320`) | Stock / `TML` / **Ours** | 861K / 0 / **0** (`H100`); 0 / 0 / **0** (`B200`) | False / True / **True** | 20.5 / 154.8 / **140.6 tok/s** (`H100`); 430.9 / 280.7 / **276.3 tok/s** (`B200`) | `H100 T=1 decode -> B200 prefill` (63.6M logprobs): Stock 234/256 flips (`KL = 2.93e-4`), `TML` 237/256 (`KL = 2.39e-4`), **Ours 0/256 (`KL = 0.0`)** |

### 3. 300-Step (76,800-Rollout) Disaggregated Cross-Fleet RLVR (`Qwen/Qwen3-8B`, `2x H100 TP=2` $\longleftrightarrow$ `1x B200 TP=1`)

| RLVR Arm (19,200 rollouts, 2,457,600 generated tokens/arm) | Held-Out `pass@1` (Step 0 $\rightarrow$ 300 / Peak) | Train Reward (First 25 $\rightarrow$ Last 25) | Chosen-Token Flips (of 2,457,600) | Mean / Max Sampler-Learner `KL` | Mean / Max Sequence IS Error | Wall Clock |
| --- | --- | --- | --- | --- | --- | --- |
| **`ours_true_onpolicy`** (`fleet-invariant-ops`, true on-policy) | **31.2% $\rightarrow$ 78.1% (peak 81.2%)** | **0.550 $\rightarrow$ 0.919** | **0 (0.0%)** | **0.0 / 0.0** | **0.0% / 0.0%** | **2,816.3 s** (1.49x faster than `TML`) |
| `stock_no_is` (Stock `cuBLAS + NCCL`, naive on-policy) | 25.0% $\rightarrow$ 68.8% (peak 78.1%) | 0.557 $\rightarrow$ 0.860 | 642,318 (26.1%) | 2.02e-4 / 2.63e-2 | 8.19% / 3,011% | 1,789.8 s |
| `tml_no_is` (Upstream `TML` + stock `TP=2` `NCCL`) | 31.2% $\rightarrow$ 53.1% (peak 62.5%) | 0.525 $\rightarrow$ 0.864 | 438,450 (17.8%) | 9.92e-5 / 1.49e-2 | 11.38% / 1,649% | 4,189.6 s |
| `stock_tis` (Stock + `C = 2.0` Truncated Importance Sampling) | 25.0% $\rightarrow$ 50.0% (peak 68.8%) | 0.521 $\rightarrow$ 0.723 | 565,616 (23.0%) | 9.54e-4 / 6.56e-1 | 16.20% / 1,112% | 2,703.0 s |

### 4. Complete 5D Parallelism (`DP/FSDP`, `PP`, `CP`, `TP`, `EP`) & 2-Node Inter-Node `i6pn` Parity

- **Exact Cross-Topology `SHA-256` Identity (`1 GPU == 1x4 Intra-Node == 2x2 Multi-Node`):** Verified `true` across all five parallelism axes (`parallelism_5d_and_multinode_rdma_results.json` and `h100_4gpu_tp_oneshot_results.json`):
  - **`DP / FSDP`:** 0 flips across `DP = 1, 2, 4` with `FSDP` `AllGather` (`6c313b59...`).
  - **`PP`:** 0 flips across `PP in {1, 2, 4}` x `microbatch in {8, 32, 128}` + `2x2` multi-node `PP = 4` (`17492483...`, 2.68x pipeline speedup at `mb = 8`).
  - **`CP`:** `ContextParallelPageLSE` eliminates Ring-Attention flips (25 at `CP = 2`, 23 at `CP = 4` and `2x2` multi-node) with 0 flips (`b55f8a5f...`) at 96.0% of Stock Ring Attention speed (`1,612 µs` vs `1,548 µs` at `CP = 4`).
  - **`TP`:** `NVLinkOneShotButterfly` achieves 24/24 bit-exact `TP in {1, 2, 4} x B in [1..2048]` (`0.716 ms` CG vs `0.742 ms` Stock and `1.942 ms` `TML` at `TP = 4, B = 3`), and `HierarchicalNodeRDMAButterfly` eliminates 262,510 multi-node `NCCL` flips (`ce7bfb54...`) while cutting inter-node FP32 traffic by `G_local`x.
  - **`EP`:** `ExpertParallelCanonicalCombine` eliminates rank-grouped `All-to-All` combine flips across 128-expert Top-8 MoE (`EP = 1, 2, 4` intra-node and `2x2` multi-node, `6674aa57...`) with 3.94x `EP = 4` speedup.

---

## Package Layout

```text
src/fleet_invariant_ops/
├── __init__.py                         # 100% drop-in TML API + direct ops + lazy subpackages
├── slab_plan.py                        # Hardware-independent canonical_slab_plan(K, N) + lazy F2 coset filter
├── gemm.py                             # Silicon atom partitioner, 2-stage TMA/SplitK/tcgen05 kernels, CUDAGraph autotuner
├── reductions.py                       # Zero-loss log_softmax, softmax, mean, and autograd-capable RMSNorm
├── ops.py                              # Public batch_invariant_* API + torch.library dispatch hooks
├── attention.py                        # 0-bit S=1 == S>1 BI-FlashDecode-GQA (H100 == B200 exact)
├── csrc/
│   ├── tcgen05_continuous_slabfold.cu  # Zero-spill Blackwell sm_100a tcgen05.mma + TMA CUDA kernel
│   └── nvlink_oneshot_bfly.cu          # Fixed-grid CUDA-IPC One-Shot / Two-Shot NVLink Butterfly kernel
├── verify/
│   ├── f2_flag_algebra.py              # F2 linear-layout reduction-schedule verifier + shuffle synthesizer
│   ├── oracles.py                      # tcgen05 MMA hardware oracle & GL/AGL enumerators
│   ├── ir_extractor.py                 # .ttgir / .ptx / .sass schedule extractor & auditor
│   ├── witness.py                      # 1-shot floating-point divergence witness generator
│   └── guardrail.py                    # RL Floats-as-Reals kernel exploit filter
└── collectives/
    ├── canonical_allreduce.py          # TP=1..16 canonical RD / Rabenseifner / AllGather-Bfly
    ├── nvlink_oneshot_ipc.py           # Zero-copy CUDA-IPC P2P One-Shot / Two-Shot NVLink Butterfly launcher
    ├── tp_layers.py                    # ColumnParallelLinear, RowParallelLinear, TP Transformer block
    └── rdma_5d_parallel.py             # HierarchicalNodeRDMAButterfly, ContextParallelPageLSE, ExpertParallelCanonicalCombine, PP
```

---

## Installation & Testing

```bash
pip install -e ".[dev]"
pytest
```
