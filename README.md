# `fleet-invariant-ops`

Bit-exact batch-, 5D-parallel (DP, PP, CP, TP, EP), multi-node, and cross-chip (H100 = H200 = B200) invariant GPU operators for PyTorch, vLLM, Triton, and Blackwell `tcgen05`.

For the $\mathbb{F}_2$ layout theory, hardware-atom probes, and full experimental walkthrough, see the companion write-up: **[Deterministic LLMs, From a Register to a Fleet](https://pherber3.github.io/fleet-invariant-ops/writeup/)**.

---

## Installation

```bash
pip install -e ".[dev]"
```

## Quickstart (Drop-In `batch_invariant_ops` API)

All `thinking-machines-lab/batch_invariant_ops` entry points (`set_batch_invariant_mode`, `enable_batch_invariant_mode`, `disable_batch_invariant_mode`, `is_batch_invariant_mode_enabled`, `get_batch_invariant_attention_block_size`) are exported one-for-one via `torch.library`, preserving native PyTorch autograd on CUDA and CPU:

```python
import torch
import torch.nn.functional as F
from fleet_invariant_ops import set_batch_invariant_mode

device = "cuda" if torch.cuda.is_available() else "cpu"
x = torch.randn(32, 128, device=device, dtype=torch.bfloat16)
w = torch.randn(64, 128, device=device, dtype=torch.bfloat16)
b = torch.randn(64, device=device, dtype=torch.bfloat16)

with set_batch_invariant_mode(True):
    # Bit-identical across batch sizes and across H100 / H200 / B200
    y_batched = F.linear(x, w, b)
    y_solo = F.linear(x[:1], w, b)
    assert torch.equal(y_batched[:1].view(torch.uint16), y_solo.view(torch.uint16))
```

**vLLM serving:**

```python
from fleet_invariant_ops.vllm_backend import enable_vllm_fleet_invariant_mode

enable_vllm_fleet_invariant_mode()
```

---

## Highlights

- **Single-GPU & Cross-Chip (H100 = H200 = B200):** Coset-autotuned Split-K GEMMs, reductions, and paged FlashDecode return 280/280 identical SHA-256 hashes between H100 (`wgmma`) and B200 (`tcgen05`), reaching 86% to 112% of cuBLAS on decode/prefill and up to 13.3× (H100) / 12.5× (B200) over fixed tiles.

![BF16 GEMM throughput and bit flips on H100 and B200](assets/nondeterminism-fig-gemm.svg)

- **Full-Model Serving (Qwen3-8B in vLLM, Inkling-2-Mini, Qwen3.5-9B):** 12/12 bitwise parity across single-chip batching, H100 = B200, and decode vs. prefill, running vLLM at 9,557 tok/s on H100 (83% of stock, 1.24× fixed tiles) and 16,132 tok/s on B200 (1.89× fixed tiles).

![Three architectures bitwise parity](assets/nondeterminism-fig-models.svg)

- **Tensor Parallelism & 5D / Multi-Node (DP, PP, CP, TP, EP):** Fixed-tree CUDA-IPC butterfly AllReduce beats NCCL on decode payloads while keeping TP in {1, 2, 4} and 1×4 intra-node = 2×2 multi-node bitwise identical (24/24 TP cells, 15/15 5D cells).

![TP AllReduce latency and bitwise parity](assets/nondeterminism-fig-tp.svg)

![5D parallelism and 2x2 multi-node parity](assets/nondeterminism-fig-5d.svg)

- **Disaggregated Cross-Fleet RLVR (2× H100 TP=2 to 1× B200 TP=1):** 300 GRPO steps on Qwen3-8B with 0/2,457,600 chosen-token flips and exact KL = 0.0 at every step, running CUDA Graph steady-state decode at 9.05 ms/tok (92% of CUDA Graph stock, 1.53× CUDA Graph fixed tiles).

![300-step cross-fleet RLVR reward and KL](assets/nondeterminism-fig-rlvr.svg)

---

## Supported Ops & Hardware Scope

- **Intercepted PyTorch ops:** `aten::mm` (`.out`), `aten::addmm` (`.out`), `aten::bmm` (`.out`), `aten::_log_softmax`, `aten::_softmax`, `aten::mean.dim`, `aten::rms_norm`, plus paged FlashDecode (`attention.py`), grouped Top-$k$ MoE (`moe.py`), unified Gated DeltaNet (`hybrid.py`), vLLM integration (`vllm_backend.py`), and 5D collectives (`collectives/`).
- **Precisions:** Runtime kernels execute in BF16, FP16, and IEEE-754 `.rn` FP32. Native FP8, MXFP8, and NVFP4 runtime GEMMs are not implemented (Inkling-2-Mini's NVFP4/MXFP8 checkpoint unpacks to BF16 on load via `transformers`); `verify/` models and verifies MXFP8 and NVFP4 scale-scope and parabolic coset rules for homogeneous Blackwell fleets (`benchmarks/probe_b200_block_scaled_atom.py`).
- **Hardware atoms:** H100, H200, B200, and RTX Pro 6000 share the 16-element, 25-bit BF16 accumulation atom (H100 = H200 = B200 exact). Ada (L4) uses an 8-element, 24-bit atom (batch-invariant within L4, outside native Hopper/Blackwell parity).

---

## Benchmarks, Paper & Reproducibility

- **Test & verification suites:** Run `pytest` for the unit and end-to-end behavioral test suite, or `python benchmarks/verify_suites.py --quick` for the $\mathbb{F}_2$ witness and kernel-guardrail verification suite.
- **Archived silicon logs:** Verified JSON results from H100, H200, B200, L4, MI300X, and TPU v5e live in `benchmarks/results/`, alongside the Modal benchmark scripts in `benchmarks/` (including the 12-layout H100 coset/repair ablation in `benchmarks/probe_h100_algebra_ablation.py`, B200 block-scaled atom probes in `benchmarks/probe_b200_block_scaled_atom.py`, and head-to-head TBIK comparison in `benchmarks/probe_tbik_comparison.py`).
- **Figures & manuscript:** Run `python benchmarks/figures/generate_figures.py` to regenerate the SVG and interactive HTML plots, or `python paper/build.py` to build the arXiv and ICML PDFs in `paper/out/`.
