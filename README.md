# `fleet-invariant-ops`

**Bit-exact batch-, tensor-parallel-, and cross-chip (`H100 == H200 == B200`) invariant GPU operators for PyTorch, Triton, and Blackwell `tcgen05` — at `90–100%` of `cuBLAS` and `100–289%` of PyTorch reductions.**

---

## Why Floating-Point Drift Happens (The `[a, b, c, d]` Problem)

IEEE-754 floating-point addition is not associative: `((a + b) + c) + d` does not always equal `(a + b) + (c + d)`.
In standard LLM serving and RL post-training, **changing batch size `B`**, **changing tensor-parallel degree `TP`**, or **running prefill on `B200` and decode on `H100`** changes how `cuBLAS` / `NCCL` tiles and reduces the inner dimension `K`:

- `((a + b) + c) + d` (e.g. `B = 1` Split-K or `TP = 1`) vs. `(a + b) + (c + d)` (e.g. `B = 64` or `TP = 4` ring AllReduce) introduces `1-ULP` rounding differences that amplify across 28–80 transformer layers into flipped greedy tokens (`87.8%` raw logit bit flips on `Qwen2.5-7B-Instruct` at `32K`) and `3.19%` off-policy importance-sampling drift in async RL.
- Previous batch-invariant libraries (such as `thinking-machines-lab/batch_invariant_ops`) lock a single `128x128` `Split-K = 1` tile to keep reduction order fixed — leaving `3x–14x` latency on the table at small batches (`B = 1..64`) and large vocabularies (`V = 128,256`), and still breaking across `TP = 1, 2, 4` and heterogeneous `H100 <-> B200` fleets.

**`fleet-invariant-ops` solves all three simultaneously:**
1. **Coset-Filtered Autotuning (`slab_plan.py`, `verify/f2_flag_algebra.py`):** Models hardware reduction trees as $\mathbb{F}_2$-linear flags (`2.03 us/check`), allowing the autotuner to freely vary `BLOCK_M`, `BLOCK_N`, `SPLIT_K`, `num_warps`, and `LDG <-> Host-TMA <-> Blackwell tcgen05` **inside the exact bit-equivalent coset** of a fixed hardware-independent `canonical_slab_plan(K, N)`.
2. **Silicon MMA Atom Partitioner (`gemm.py`):** At init time (`~18 ms` on H100), probes the live GPU's Tensor Core accumulation atom (`W = 25` bits, `K_atom = 16` on Hopper `sm_90` and Blackwell `sm_100a`/`sm_120`, `AtomClass_0_32335c89f29c` identical across `H100 == H200 == B200`!) and admits only bit-equivalent MMA instructions.
3. **Production-Hardened Autograd, Multi-Dtype, CUDAGraph & NVLink Collectives:** Preserves native PyTorch autograd (`loss.backward()`, bit-invariant `grad_x` across `F.linear`, `F.rms_norm`, and `torch.bmm`), runs `BF16`, `FP16`, and IEEE `FP32` natively on GPU with zero-copy `weight.t()` TMA/`tcgen05` dispatch, supports cold `torch.cuda.CUDAGraph` capture & multi-stream execution, and pairs a zero-spill Blackwell `sm_100a` `tcgen05.mma` + TMA CUDA kernel (`csrc/tcgen05_continuous_slabfold.cu`) with a zero-copy CUDA-IPC One-Shot NVLink Butterfly AllReduce (`collectives/nvlink_oneshot_ipc.py`).

---

## 5-Line Drop-In Quickstart (100% TML API Compatible)

```python
import torch
import torch.nn.functional as F
from fleet_invariant_ops import set_batch_invariant_mode

x = torch.randn(32, 128, dtype=torch.bfloat16)
weight = torch.randn(64, 128, dtype=torch.bfloat16)
bias = torch.randn(64, dtype=torch.bfloat16)

with set_batch_invariant_mode(True):
    # Exact bit-for-bit parity: row 0 of B=32 == B=1 solo (0 raw uint16 flips!)
    y_batched = F.linear(x, weight, bias)
    y_solo = F.linear(x[:1], weight, bias)
    assert torch.equal(y_batched[:1].view(torch.uint16), y_solo.view(torch.uint16))
```

All `thinking-machines-lab/batch_invariant_ops` entry points (`set_batch_invariant_mode`, `enable_batch_invariant_mode`, `disable_batch_invariant_mode`, `is_batch_invariant_mode_enabled`, `get_batch_invariant_attention_block_size`) are exported one-for-one, intercepting `aten::mm`, `aten::addmm`, `aten::bmm`, `aten::_log_softmax`, `aten::mean.dim`, and `aten::rms_norm` via `torch.library` while preserving native `F.linear` autograd (`loss.backward()`).

---

## Installation & Head-to-Head Benchmarking

```bash
# Core package (editable install)
pip install -e .

# Run CPU unit tests (drop-in API, autograd/practicality, F2 flag algebra, TP shard parity)
pip install -e ".[dev]"
pytest

# Head-to-head cold-L2 GPU benchmark against upstream thinking-machines-lab/batch_invariant_ops
pip install -e ".[bench]"
python benchmarks/head_to_head_tml.py --out bench_results.json
```

---

## Verified 6-GPU & Multi-Node Fleet Results (Cold-L2 `>= 3x L2` Flush)

All raw machine-verifiable JSONs are archived in `benchmarks/results/`.

### 1. Single-GPU GEMM, `F.linear`, & Reductions (`0` Raw Bit Mismatches Across 20 Batches `B = 1..4096`)

| Hardware SKU (Architecture) | Intra-Chip Parity (`B=1..4096`, incl. primes) | `mm 4096^2` @ `B=4096` (`% cuBLAS`, `× TML`) | `mm 4096x14336` @ `B=4096` | `mm 14336x1024` (`B=1` / `B=512` / `B=4096`) | `mm 4096x512` (`B=1` / `B=4096`) | `log_softmax V=128K` (`% PyTorch`) |
| --- | --- | --- | --- | --- | --- | --- |
| **NVIDIA H100 80GB HBM3** (`sm_90`, 132 SMs) | **`0 / 12,053,106`** (`cuBLAS`: `479` flips) | **`99.3%`** (`772.7 TF`, `3.35×` TML) | **`98.2%`** (`781.1 TF`, `3.60×` TML) | `76.3%` (`10.5×` TML) / **`115.6%`** / **`87.6%`** | **`99.4%`** (`6.6×` TML) / **`85.7%`** (`89.1%` `F.lin`) | **`103.3% – 204.6%`** |
| **NVIDIA B200** (`sm_100a`, 148 SMs, `0` spills) | **`0 / 12,053,106`** (`cuBLAS`: `137` flips) | **`95.8%`** (`1,412.8 TF`, `4.81×` TML) | **`93.6%`** (`1,501.0 TF`, `5.88×` TML) | `75.9%` (`10.4×` TML) / **`90.2%`** / **`86.5%`** (`1,320 TF`) | `84.4%` (`6.1×` TML) / **`70.4%`** (`621 TF`, `2.85×` TML) | **`114.6% – 223.3%`** |
| **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`, 188 SMs) | **`0 / 5,170,000+`** (`cuBLAS`: `179K` flips) | **`95.2%`** (`B=2048`, `1.42×` TML) | **`86.3%`** (`1.53×` TML) | **`100.0–107.7%`** (`12.8–14.4×` TML at `B=1..64`) | **`100.0–120.0%`** (`10.6–12.5×` TML at `B=1..64`) | **`115.8% – 240.0%`** (`15.1×` TML) |
| **NVIDIA L4** (`sm_89`, 58 SMs) | **`0 / 5,170,000+`** (`cuBLAS`: `27.5K` flips) | **`105.0%`** (`1.38×` TML) | **`106.6%`** (`1.26×` TML) | **`101.6–104.3%`** (`3.1–3.3×` TML at `B=1..32`) | **`100.0–109.1%`** (`4.6–5.2×` TML at `B=1..32`) | **`100.5% – 236.4%`** (`13.1×` TML) |
| **NVIDIA A100-SXM4** (`sm_80`) | **`0` flips** across all tested `B` | Archived in `benchmarks/results/a100_sm80_results.json` | — | — | — | — |

- **Cross-Chip `NVIDIA H100 (sm_90) == NVIDIA B200 (sm_100a)` SHA-256 Identity:** **`280 / 280` cells SHA-256 identical** across all 14 suites (`mm`, `F.linear + bias`, `log_softmax`, `mean`, `rms_norm`) × 20 batch sizes (`cross_chip_h100_vs_b200_parity_v5_2.json`).
- **SASS/PTX Register-Spill Audit:** `0` register spills across all 12 Blackwell `tcgen05_continuous_slabfold.cu` instantiations (`UTCHMMA`, `UTMALDG`, `LDTM`, `STTM`, `FADD`) and all audited Hopper/Blackwell Triton GEMM kernels.

### 2. Multi-GPU Tensor Parallelism (`4x H200 / H100 NVLink`) & Heterogeneous Async RL (`B200 <-> H100`)

| Fleet Verification Suite | `fleet-invariant-ops` (`OneShot NVLink IPC Butterfly`) | Stock `cuBLAS + NCCL` | Upstream `TML` |
| --- | --- | --- | --- |
| 4-Layer Llama-3-8B `(TP in {1, 2, 4} × B in [1..2048])` | **`24 / 24` exact FP32 SHA-256 (`6e620890...`, `0` flips)** | `3–4 / 24` (`3.18%` IS drift) | `8 / 24` (`3.08%` IS drift) |
| `TP = 4` Eager Latency @ `B = 1` (4-layer Llama-3-8B) | **`2.400 ms` (`1.23×` faster than stock, `2.11×` vs TML)** | `2.948 ms` | `5.056 ms` |
| Standalone `TP = 4` NVLink `AllReduce` (`16 KB – 1 MB`) | **`23.9–35.7 us` eager / `15.5–27.5 us` CG (`1.1–1.75×` vs NCCL)** | `41.8–47.2 us` eager / `19.8–30.2 us` CG | N/A |
| **Heterogeneous `B200 TP=1 Prefill == H100/H200 TP=2 Decode`** | **`0 / 8,192,000` full-vocab flips, `IS === 1.0000000`, `0/256` argmax flips** | `256/256` flips, `3.19%` IS drift, `9/256` argmax flips | Breaks across `TP` |

---

## Package Layout

```text
src/fleet_invariant_ops/
├── __init__.py                         # 100% drop-in TML API + direct ops + lazy subpackages
├── slab_plan.py                        # Hardware-independent canonical_slab_plan(K, N) + lazy F2 coset filter
├── gemm.py                             # Silicon atom partitioner, TMA/SplitK/tcgen05 kernels, CUDAGraph-safe autotuner
├── reductions.py                       # Zero-loss log_softmax, mean, and autograd-capable RMSNorm
├── ops.py                              # Public batch_invariant_* API + torch.library mode hooks
├── attention.py                        # 0-bit S=1 == S>1 FlashDecode-GQA (arbitrary D_h, N_SPLITS, G > 16)
├── csrc/
│   ├── tcgen05_continuous_slabfold.cu  # Zero-spill Blackwell sm_100a tcgen05.mma + TMA CUDA kernel
│   └── nvlink_oneshot_bfly.cu          # Fixed-grid CUDA-IPC One-Shot NVLink Butterfly AllReduce kernel
├── verify/
│   ├── f2_flag_algebra.py              # 2.03 us F2 linear-layout reduction-schedule verifier + shuffle synthesizer
│   ├── oracles.py                      # tcgen05 MMA hardware oracle & GL/AGL enumerators
│   ├── ir_extractor.py                 # Stage-2 .ttgir / .ptx / .sass schedule extractor
│   ├── witness.py                      # 2.70 us 1-shot floating-point divergence witness generator
│   └── guardrail.py                    # 3.30 us RL Floats-as-Reals kernel exploit filter
└── collectives/
    ├── canonical_allreduce.py          # TP=1..16 canonical RD / Rabenseifner / AllGather-Bfly
    ├── nvlink_oneshot_ipc.py           # Zero-copy CUDA-IPC P2P One-Shot NVLink Butterfly launcher
    └── tp_layers.py                    # ColumnParallelLinear, RowParallelLinear, TP Transformer block
```

---

## Honest Hardware Boundaries

1. **Cross-Architecture Silicon Accumulator Width (`W`):** Hopper (`sm_90`), Blackwell Datacenter (`sm_100a`), and Blackwell Workstation (`sm_120`) share the identical `W = 25`-bit, `K_atom = 16` BF16 MMA accumulation atom (`AtomClass_0_32335c89f29c`), enabling exact `0`-bit `H100 == H200 == B200` cross-fleet parity. Older Ada (`sm_89`, `W = 24`, `K_atom = 8`) forms a distinct silicon atom class: `fleet-invariant-ops` is `0`-bit batch-invariant *within* `sm_89` and automatically detects the atom mismatch via `discover_silicon_atom_cosets()` rather than silently claiming cross-generation parity with `sm_89`.
2. **B200 Narrow-`N` Physical Tile Quantization:** On `B200` (`148` SMs), `14336x1024` at `B = 4096` with `BM = 128, BN = 256` creates `128` output tiles (`128 / 148 = 86.49%` SM occupancy), where our zero-spill `tcgen05` kernel hits `86.5%` of `cuBLAS` (`1,319.5 TF`, `100%` of active-SM peak). On `4096x512` at `B = 4096`, `cuBLAS` takes only `19.5 us`, while our `8`-slab `tcgen05` kernel takes `27.7 us` (`70.4%`, `621 TF`, `+8.2 us` across 8 TMEM slab folds).
3. **CPU Fallback:** When running on CPU (`not tensor.is_cuda`), `gemm.py` and `reductions.py` execute exact row-independent FP32 references so `set_batch_invariant_mode(True)` passes strict `0`-bit forward and backward unit tests in CPU-only CI environments; production throughput requires a CUDA GPU with Triton (`>= 3.0`) and optionally `nvcc` (`>= 12.8`) for the Blackwell `sm_100a` extension.
