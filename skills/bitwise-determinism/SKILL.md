---
name: bitwise-determinism
description: >-
  Make PyTorch, Triton, CUDA, vLLM, or veRL neural networks, serving pipelines,
  and reinforcement-learning loops (across LLMs, diffusion/flow-matching, vision,
  audio/video, and robotics/continuous control) bitwise deterministic across
  batch sizes, dynamic shapes, parallel shards, and accelerator generations
  (KL = 0) while keeping backward passes at unconstrained stock speed. Use
  whenever asked to eliminate train-inference or rollout-learner mismatch, fix
  floating-point drift across batching/CFG/resolutions/TP/GPUs, stabilize
  activation checkpointing across discrete branches, or add Merkle inference
  auditing.
---

# Bitwise Determinism: Strict Forwards and Fast Backwards

Make forward reductions bitwise identical across batch sizes, dynamic shapes, rollout-vs.-training paths, parallel shards, and target accelerators while leaving `loss.backward()` on unconstrained stock kernels. Read [adapting_new_architectures.md](./references/adapting_new_architectures.md) for runnable `torch.autograd.Function` templates, $\mathbb{F}_2$ layout verifiers, homogeneous-vs.-mixed fleet shortcuts (Section 6), and non-LLM modality mappings across diffusion, vision, audio/video, and robotics (Section 7).

## Workflow

### 0. Classify Drift Triggers and Fleet Scope First
Request batching is only one cause of float drift; outputs also flip at fixed B = 1 across different hardware SKUs, TP/CP/EP sharding, step-by-step rollout vs. parallel prefill kernels, and intra-sample dynamic shapes (variable resolution/clip length, classifier-free guidance 1× vs. 2×, patch pruning, early exit, or MoE bucket sizes).
- **Homogeneous single-SKU vs. mixed-generation vs. cross-vendor fleet:** Consult Section 6 of [adapting_new_architectures.md](./references/adapting_new_architectures.md). Single-SKU fleets can run native SKU BF16 atoms, native low-bit Tensor Cores (e.g., FP8 `wgmma` on all-H100; NVFP4/MXFP8 `tcgen05` on all-B200) under per-element scales, and `.rn`-input-sealed `ex2.approx`. Mixed fleets sharing a 16-bit atom (e.g., Hopper + Blackwell) use 16-bit MMAs (unpacking 4-bit/8-bit caches via software RNE before the dot product) and IEEE `libdevice` `expf`/`logf`. Cross-vendor fleets (mixing NVIDIA, AMD, and TPUs) require 64-chunk E8M0-scaled `int8` into `int32`.
- **Matched TP vs. mismatched TP:** Use 4-slab single-GPU GEMMs (`asymmetric_linear` / `batch_invariant_linear`) whenever $\text{TP}_{\text{sampler}} == \text{TP}_{\text{learner}}$; only pay for the 16-slab Horton-Strahler butterfly GEMM (`strahler_butterfly_linear` / `RowParallelLinear(..., n_slabs_global=16)`) when $\text{TP}_{\text{sampler}} \neq \text{TP}_{\text{learner}}$.
- **Mandatory even on a single GPU:** Fixed $K$-slabs, `.rn` intra-thread fp32 reductions, coordinate-0 paged-cache anchoring + pre-`tl.dot` `NaN` masking, Markov-blanket cuts, and discrete `topk`/cut control tapes can **never** be disabled on homogeneous fleets; all five break bitwise parity on a single chip.

### 1. Draw the Forward-Backward Boundary
Only tensors crossing between machines (rollout token/action/step log-probabilities in LLM, diffusion/flow-matching, or robotics RL; or committed activations in remote spot-auditing) require a canonical forward schedule:
1. For standard PyTorch / vLLM models, enable `set_batch_invariant_mode(True)` or `enable_vllm_fleet_invariant_mode()` (`fleet_invariant_ops.vllm_backend`).
2. For training layers, wrap operators so `forward` executes the canonical schedule (`asymmetric_linear`, `asymmetric_mla_attention`, `csa2`, `TwoSweepChunkedSWATrainer`, `asymmetric_gated_deltanet`, `asymmetric_mamba2_ssd`) and `backward` calls stock cuBLAS, cuDNN SDPA, or parallel chunked WY matmuls.
3. **BOS-sink cancellation rule:** When serving forward and training backward use algebraically different parameterizations (such as absorbed 576-dim MLA forward vs. uncompressed 192-dim cuDNN SDPA backward), **never** cross-seed backward with forward's `(O, LSE)` summaries. On saturated sinks ($p_{j^*} \approx 1$), $V_{j^*} - O_i \to 0$ breaks under a 1-ULP parameterization mismatch; recompute `(O_unc, LSE_unc)` self-consistently in backward's parameterization (0 MiB extra cache; see `AsymmetricMLAFn`).

### 2. Tape Discrete Checkpointed Branches
1-ULP cuBLAS drift during `torch.utils.checkpoint` recomputation is harmless on smooth ops and fatal across step functions (`topk`, `argmax`, dynamic expert/KV/patch gather, threshold halting in looped or adaptive solvers, or prompt token cuts like CED `t_cut`):
- Break forward ties canonically with `(score, -index)` `int64` packing (`canonical_topk_indices`).
- Record only the discrete integer or boolean choices onto a per-invocation `DeterministicControlTape` via `asymmetric_checkpoint`, replaying those exact indices during fast cuBLAS recompute while continuous gate weights still differentiate through `torch.gather`.

### 3. Pin Outer Trees, Coordinate-0 Paging, and Markov Blankets
- **Paged KV & local windows:** Pass unambiguous `window_size` ($W$, inclusive of query) or `window_size_left` ($W - 1$, strictly left), never ambiguous tuples. Anchor 64-wide paged tiles to sequence coordinate 0 (`p_start = max(q_pos_min - window_left, 0) // 64`), never to the first retained 16-wide block. Mask `tl.load` on both `block_table` and `K`/`V` with `other=0.0` *before* `tl.dot` so freed slots pointing to physical block 0 never trigger `0.0 * NaN = NaN`, and guard all-masked multi-query tiles so `(m_i, l_i, acc)` stays bit-identical.
- **Directed sequence & temporal cuts:** Along any **directed (causal)** axis (text chunks, streaming audio frames, causal video chunks, or sequential recurrent steps — *not* bidirectional 2D spatial tiles), never replay an $L(W - 1)$ causal cone. Stream the minimal **Markov blanket** across each cut: each layer's final $W - 1$ KV pairs (`TwoSweepChunkedSWATrainer`), periodic 64-step state snapshots (`asymmetric_gated_deltanet`), or taped cut indices (`record_or_replay_cut_index`).
- **Cross-TP & Split-KV slabs:** Fold fixed-width slabs in `.rn` fp32 along a $\text{ctz}(s + 1)$ Horton-Strahler carry stack so only the active working tile and slot 0 occupy general registers while deeper waiting subtrees park in shared memory, Tensor Memory, or L2.

### 4. Lock Intra-Kernel $\mathbb{F}_2$ Cosets and Per-Element Scales
When writing a custom Triton or CUDA forward kernel:
- Seal intra-thread fp32 sums and pre-exponential scaling (`mul.rn.f32(sub.rn.f32(x, m), log2e)`) with inline `.rn` PTX (`fleet_invariant_ops._prim_rn`) so `ptxas` cannot re-associate registers or fuse `FFMA` differently across tile configs.
- Compute every norm reduction and block-quantization `amax` scale strictly within one independent element's feature strip `[1, D]` (one token, patch, frame, or step), never across batch rows or variable-length chunks.
- Match candidate autotuner layouts against the hardware atom's stabilizer chain ($\{I_d\} \subset U_d(\mathbb{F}_2) \subset P_{k, d-k}(\mathbb{F}_2) \subset \mathrm{GL}_d(\mathbb{F}_2)$) using `check_schedule_equivalence` and `synthesize_canonical_shuffle` from `fleet_invariant_ops.verify`.
- **Watch the four non-tile primitives** (untested in `fleet-invariant-ops`, documented as solvable starting points in Section 7 of [adapting_new_architectures.md](./references/adapting_new_architectures.md)): (1) replace irregular GNN/point-cloud forward `atomicAdd` / `scatter_add` with canonically sorted `(dst, src)` segmented `.rn` scans; (2) pin forward `Conv2d`/`Conv3d` to implicit-GEMM with fixed $K$-slabs so cuDNN does not switch between Winograd, FFT, and implicit-GEMM across batch sizes; (3) freeze stats or replace training-mode `BatchNorm` when solo-vs.-batched sample invariance is required; and (4) use per-request counter-based Philox RNG instead of batch-wide `torch.randn(B, ...)` whenever random draws themselves (rather than post-hoc RL log-prob scoring) must match across batch sizes.

### 5. Falsify with the Four Targeted Adversaries
Smooth `torch.randn` inputs hide ~99% of tie, cancellation, and freed-memory bugs. Before declaring an adaptation complete, test target hardware against all four adversaries in Section 5 of [adapting_new_architectures.md](./references/adapting_new_architectures.md):
1. **Sparse cancellation witnesses** (`synthesize_divergence_witness`, $\le 4$ nonzeros).
2. **Solo-vs.-batched and cross-SKU/cross-TP SHA-256 bit parity** (`gpu_tree_sha256_commit`, requiring 0 raw `uint16`/`uint32` flips).
3. **Freed physical-block-0 `NaN` poison + exact duplicate score ties** (including `-0.0` vs. `+0.0`).
4. **Saturated attention sinks** (`logit gap >= 15`, requiring `> 0.999` gradient cosine vs. `float64` or `1.0000` match to stock BF16 cuDNN).
