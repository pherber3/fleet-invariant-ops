# `fleet-invariant-ops`

Bit-exact batch-, 5D-parallel (DP, PP, CP, TP, EP), multi-node, and cross-chip (H100 = H200 = B200) invariant GPU operators for PyTorch, vLLM, Triton, and Blackwell `tcgen05`.

For the $\mathbb{F}_2$ layout theory, hardware-atom probes, and full experimental walkthrough, see the companion write-up: **[Deterministic LLMs, From a Register to a Fleet](https://pherber3.github.io/fleet-invariant-ops/writeup/)**.

> **Paper snapshot (`v1.0-arxiv`):** Git tag `v1.0-arxiv` (`d3062bb`) freezes the exact code, benchmarks, and manuscript submitted as v1 of *"Deterministic LLM Execution at Scale via $\mathbb{F}_2$ Reduction Algebra"*. Subsequent commits add the C++/PTX Horton-Strahler TP GEMMs, asymmetric MLA, zero-replay long-context SWA (with native vLLM V1 SWA and attention sinks), parallel WY state-space backward passes, checkpoint control-flow tapes, and GPU Tree-SHA256 inference auditing summarized below.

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

## New Since `v1.0-arxiv`

- **Streaming Horton-Strahler 16-Slab TP GEMMs (`strahler_gemm.py`, `csrc/strahler_butterfly_gemm.cu`):** Evaluates the 16-slab FP32 butterfly tree of `collectives/tp_layers.py` left-to-right via a bounded Horton-Strahler stack (`ctz(s + 1)`) on Hopper `wgmma` (`sm_90a`) and Blackwell `tcgen05` (`sm_100a`). Raises batch-2048 TP GEMM throughput from 130/158 TFLOP/s to 371/527 TFLOP/s on H100 (28% to 43% faster than TBIK's CuTe kernel while retaining cross-chip FP32 tree folding) and from 160/154 TFLOP/s to 710/1,063 TFLOP/s at batch 4096 on B200 (0 register spills, 18/18 H100 = B200 SHA-256 parity, 80/80 TP in {1, 2, 4, 8, 16} parity), alongside a physical H100 `SwapAB` 1-shuffle $\mathbb{F}_2$ repair probe (0/16,000 flips).
- **Asymmetric Multi-Head Latent Attention (`mla.py`, `_flash_mla_cuda.py`, `csrc/flash_mla_absorbed_rn.cu`):** Pairs a multi-warpgroup C++/PTX Hopper `wgmma` (333 TFLOP/s at 16K) and Blackwell `tcgen05` (445 TFLOP/s at 16K) absorbed MLA primal forward—with occupancy-aware L2 FP32 Split-KV decode—with an uncompressed cuDNN / FlashAttention SDPA backward seeded directly from cached `(O_abs, LSE_abs)` (zero second attention forward pass). Delivers 22/22 H100 = B200 SHA-256 parity, 0/30,720 logprob flips (KL = 0.0) in 30-step H100-to-B200 GRPO, and 5.64× (H100) to 7.18× (B200) faster 16K 4F training than symmetric absorbed MLA (1.61× to 2.13× the cost of non-deterministic uncompressed 5F on an isolated MLA layer), plus an 8 B/tok/layer `MoETopKReplayTape` that eliminates `CheckpointError` crashes on 256-expert Top-8 MoE blocks.
- **Zero-Replay Long-Context SWA & Native vLLM V1 Paged SWA + Sinks (`swa.py`, `vllm_backend.py`):** Block-MMA (`BLOCK_N = 64`) Tensor-Core SWA over `(W // 64) + 1` physical ring pages (`SWARingKVCache`) and `TwoSweepChunkedSWATrainer` (streaming 1F forward with Markov-blanket boundary snapshots + reverse 3F backward carrying `d_Boundary_KV` adjoints right-to-left). Eliminates the $L \times W$ causal-cone token-replay tax at 32K (0 replayed halo tokens, 0 extra wire bytes, 3.20× to 3.28× faster than frustum replay, +0.9% to +1.9% for pooled async PCIe5 CPU offload). `vllm_backend.py` natively routes SWA (`window_left = W - 1`, sub-page evicted-block NaN masking at `block_size=16`), attention `sinks`, and vLLM V1 `compute_token_logprobs` to matching `.rn` trees (0 bit flips and KL = 0.0 between live CUDA Graph vLLM V1 and `TwoSweepChunkedSWATrainer` across H100 and B200).
- **Hybrid State-Space WY Backward, Control Tapes & Optimistic Inference Auditing (`asymmetric_general.py`):** Combines recurrent primal forwards for Gated DeltaNet and Mamba-2 SSD with parallel Tensor-Core WY chunked backwards (2.58× to 4.14× faster than fused Triton sequential backward at 4K, 64× to 1,024× state memory reduction, 9/9 H100 = B200 SHA-256 parity); provides a general `DeterministicControlTape` for checkpointed conditional compute (MoE, 0.77 B/tok/layer adaptive-depth loops, sparse attention indexers, and unmerged-forward/unconstrained-backward LoRA); and adds a 2-level GPU Tree-SHA256 commitment kernel (105× to 255× faster than CPU) that localizes single-bit faults across 32 layers in 5 binary-search rounds (576 B).

---

## Supported Ops & Hardware Scope

- **Intercepted PyTorch & vLLM ops:** `aten::mm` (`.out`), `aten::addmm` (`.out`), `aten::bmm` (`.out`), `aten::_log_softmax`, `aten::_softmax`, `aten::mean.dim`, `aten::rms_norm`, paged FlashDecode (`attention.py`), absorbed MLA (`mla.py`), ring/chunked SWA + sinks (`swa.py`), Horton-Strahler 16-slab TP GEMMs (`strahler_gemm.py`), grouped Top-$k$ MoE (`moe.py`), Gated DeltaNet & Mamba-2 SSD (`hybrid.py`, `asymmetric_general.py`), checkpoint control-flow tapes & GPU Tree-SHA256 auditing (`asymmetric_general.py`), vLLM V1 integration including SWA, sinks, and sampler logprobs (`vllm_backend.py`), and 5D collectives (`collectives/`).
- **Precisions:** Runtime kernels execute in BF16, FP16, and IEEE-754 `.rn` FP32. Native FP8, MXFP8, and NVFP4 runtime GEMMs are not implemented (Inkling-2-Mini's NVFP4/MXFP8 checkpoint unpacks to BF16 on load via `transformers`); `verify/` models and verifies MXFP8 and NVFP4 scale-scope and parabolic coset rules for homogeneous Blackwell fleets (`benchmarks/probe_b200_block_scaled_atom.py`).
- **Hardware atoms:** H100, H200, B200, and RTX Pro 6000 share the 16-element, 25-bit BF16 accumulation atom (H100 = H200 = B200 exact). Ada (L4) uses an 8-element, 24-bit atom (batch-invariant within L4, outside native Hopper/Blackwell parity).

---

## Benchmarks, Paper & Reproducibility

- **Test & verification suites:** Run `pytest` for the unit and end-to-end behavioral test suite, or `python benchmarks/verify_suites.py --quick` for the $\mathbb{F}_2$ witness and kernel-guardrail verification suite.
- **Archived silicon logs:** Verified JSON results from H100, H200, B200, L4, MI300X, and TPU v5e live in `benchmarks/results/`, alongside the Modal benchmark scripts in `benchmarks/` (including `benchmarks/probe_h100_algebra_ablation.py`, `benchmarks/probe_b200_block_scaled_atom.py`, `benchmarks/probe_tbik_comparison.py`, `benchmarks/probe_strahler_tp_sol.py`, `benchmarks/probe_mla_asymmetric_kl0.py`, `benchmarks/probe_swa_twosweep_kl0.py`, and `benchmarks/probe_general_applications.py`) and engineering notes in `docs/zero_overhead_research_log.md`.
- **Figures & manuscript:** Run `python benchmarks/figures/generate_figures.py` to regenerate the SVG and interactive HTML plots, or `python paper/build.py` to build the arXiv and ICML PDFs in `paper/out/`.
