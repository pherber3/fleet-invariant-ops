---
name: fleet-invariant-ops
description: >-
  Adapt PyTorch, vLLM, veRL, Triton, or CUDA LLM layers and reinforcement-learning
  pipelines for bitwise batch-invariant, cross-TP, and cross-accelerator (KL = 0)
  forward execution paired with unconstrained backward throughput using
  fleet-invariant-ops. Use whenever asked to eliminate train-inference mismatch,
  make a model or custom attention/MoE/SSM/quantized kernel deterministic across
  batch sizes, tensor-parallel degrees, or GPU generations, fix checkpointing
  crashes under asymmetric forward/backward, or audit remote inference.
---

# Fleet-Invariant Execution & Adaptation (`KL = 0`)

Make forward passes bitwise identical across batch sizes, tensor-parallel shards, and target accelerators while leaving `loss.backward()` on unconstrained stock kernels. Read [adapting_new_architectures.md](./references/adapting_new_architectures.md) for runnable `torch.autograd.Function` templates, $\mathbb{F}_2$ verifier calls, and silicon caveats.

## Workflow

### 0. Classify the Deployment Scope First
Before writing wrappers or kernels, identify which axes vary between sampler (or verifier) and learner:
- **Homogeneous single-SKU vs. mixed-generation vs. cross-vendor fleet:** Consult Section 6 of [adapting_new_architectures.md](./references/adapting_new_architectures.md). Single-SKU fleets can run native SKU BF16 atoms, native low-bit Tensor Cores (e.g., FP8 `wgmma` on all-H100; NVFP4/MXFP8 `tcgen05` on all-B200) under per-token scales, and `.rn`-input-sealed `ex2.approx`. Mixed fleets sharing a 16-bit atom (e.g., Hopper + Blackwell) use 16-bit MMAs (unpacking 4-bit/8-bit caches via software RNE before the dot product) and IEEE `libdevice` `expf`/`logf`. Cross-vendor fleets (mixing NVIDIA, AMD, and TPUs) require 64-chunk E8M0-scaled `int8` into `int32`.
- **Matched TP vs. mismatched TP:** Use 4-slab single-GPU GEMMs (`asymmetric_linear` / `batch_invariant_linear`) whenever $\text{TP}_{\text{sampler}} == \text{TP}_{\text{learner}}$; only pay for the 16-slab Horton-Strahler butterfly GEMM (`strahler_butterfly_linear` / `RowParallelLinear(..., n_slabs_global=16)`) when $\text{TP}_{\text{sampler}} \neq \text{TP}_{\text{learner}}$.
- **Mandatory even on a single GPU:** Fixed $K$-slabs, `.rn` intra-thread fp32 reductions, token-0 paged-cache anchoring + pre-`tl.dot` `NaN` masking, Markov-blanket cuts, and discrete `topk`/cut control tapes can **never** be disabled on homogeneous fleets; all of them break `KL = 0` on a single chip.

### 1. Draw the Forward-Backward Boundary
Only tensors crossing between machines (rollout token log-probabilities in RL, or committed activations in remote spot-auditing) require a canonical forward schedule:
1. For standard PyTorch / vLLM models, enable `set_batch_invariant_mode(True)` or `enable_vllm_fleet_invariant_mode()` (`fleet_invariant_ops.vllm_backend`, which also unifies SWA, sinks, and vLLM `compute_token_logprobs`).
2. For training layers, wrap operators so `forward` executes the canonical schedule (`asymmetric_linear`, `asymmetric_mla_attention`, `csa2`, `TwoSweepChunkedSWATrainer`, `asymmetric_gated_deltanet`, `asymmetric_mamba2_ssd`) and `backward` calls stock cuBLAS, cuDNN SDPA, or parallel chunked WY matmuls.
3. **BOS-sink cancellation rule:** When serving forward and training backward use algebraically different parameterizations (such as absorbed 576-dim MLA forward vs. uncompressed 192-dim cuDNN SDPA backward), **never** cross-seed backward with forward's `(O, LSE)` summaries. On saturated sinks ($p_{j^*} \approx 1$), $V_{j^*} - O_i \to 0$ breaks under a 1-ULP parameterization mismatch; recompute `(O_unc, LSE_unc)` self-consistently in backward's parameterization (0 MiB extra cache; see `AsymmetricMLAFn`).

### 2. Tape Discrete Checkpointed Branches
1-ULP cuBLAS drift during `torch.utils.checkpoint` recomputation is harmless on smooth ops and fatal across step functions (`topk`, `argmax`, dynamic expert/KV gather, threshold loop halting, or prompt token cuts like CED `t_cut`):
- Break forward ties canonically with `(score, -index)` `int64` packing (`canonical_topk_indices`).
- Record only the discrete integer or boolean choices onto a per-invocation `DeterministicControlTape` via `asymmetric_checkpoint`, replaying those exact indices during fast cuBLAS recompute while continuous gate weights still differentiate through `torch.gather`.

### 3. Pin Outer Trees, Origin-0 Paging, and Markov Blankets
- **Paged KV & sliding windows:** Pass unambiguous `window_size` ($W$, inclusive of query) or `window_size_left` ($W - 1$, strictly left), never ambiguous tuples. Anchor 64-token paged tiles to sequence coordinate 0 (`p_start = max(q_pos_min - window_left, 0) // 64`), never to the first retained 16-token block. Mask `tl.load` on both `block_table` and `K`/`V` with `other=0.0` *before* `tl.dot` so freed slots pointing to physical block 0 never trigger `0.0 * NaN = NaN`, and guard all-masked multi-query tiles so `(m_i, l_i, acc)` stays bit-identical.
- **Long-context & recurrent sequence cuts:** Never replay an $L(W - 1)$ causal cone of raw tokens. Stream the minimal **Markov blanket** across each cut: each layer's final $W - 1$ KV pairs (`TwoSweepChunkedSWATrainer`, optionally offloaded over PCIe5 pinned RAM), periodic 64-token recurrent state snapshots (`asymmetric_gated_deltanet`), or taped prompt-cut indices (`record_or_replay_cut_index`).
- **Cross-TP & Split-KV slabs:** Fold fixed-width slabs in `.rn` fp32 along a $\text{ctz}(s + 1)$ Horton-Strahler carry stack so only the active working tile and slot 0 occupy general registers while deeper waiting subtrees park in shared memory, Tensor Memory, or L2.

### 4. Lock Intra-Kernel $\mathbb{F}_2$ Cosets and Per-Token Scales
When writing a custom Triton or CUDA forward kernel:
- Seal intra-thread fp32 sums and pre-exponential scaling (`mul.rn.f32(sub.rn.f32(x, m), log2e)`) with inline `.rn` PTX (`fleet_invariant_ops._prim_rn`) so `ptxas` cannot re-associate registers or fuse `FFMA` differently across tile configs.
- Compute every block-quantization `amax` scale strictly within one token's feature strip, never across batch rows or variable-length chunks.
- Match candidate autotuner layouts against the hardware atom's stabilizer chain ($\{I_d\} \subset U_d(\mathbb{F}_2) \subset P_{k, d-k}(\mathbb{F}_2) \subset \mathrm{GL}_d(\mathbb{F}_2)$) using `check_schedule_equivalence` and `synthesize_canonical_shuffle` from `fleet_invariant_ops.verify`.

### 5. Falsify with the Four Targeted Adversaries
Smooth `torch.randn` inputs hide ~99% of tie, cancellation, and freed-memory bugs. Before declaring an adaptation complete, test target hardware against all four adversaries in Section 5 of [adapting_new_architectures.md](./references/adapting_new_architectures.md):
1. **Sparse cancellation witnesses** (`synthesize_divergence_witness`, $\le 4$ nonzeros).
2. **Solo-vs.-batched and cross-SKU/cross-TP SHA-256 bit parity** (`gpu_tree_sha256_commit`, requiring 0 raw `uint16`/`uint32` flips).
3. **Freed physical-block-0 `NaN` poison + exact duplicate score ties** (including `-0.0` vs. `+0.0`).
4. **Saturated BOS attention sinks** (`logit gap >= 15`, requiring `> 0.999` gradient cosine vs. `float64` or `1.0000` match to stock BF16 cuDNN).
