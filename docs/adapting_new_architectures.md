# Adapting a New Architecture for Fleet-Invariant Execution (KL = 0)

This guide unifies the Part 1 ($\mathbb{F}_2$ reduction algebra) and Part 2 (strict-forward, unconstrained-backward) frameworks into a top-down engineering process for making any neural network layer, serving pipeline, or RL loop (across language, vision, diffusion, audio, video, and continuous control) bitwise deterministic across batch sizes, dynamic shapes, tensor-parallel degrees, and homogeneous or mixed-generation accelerator fleets (e.g., Hopper paired with Blackwell, or cross-vendor `int8`) without sacrificing training speed.

## How Part 1 and Part 2 Fit Together

1. **Level 1 — Graph Boundary (Part 2):** Decide *where* bitwise agreement is required. Only tensors that cross between machines (rollout log-probabilities in RL, or committed activations in remote auditing) require a canonical forward schedule. `loss.backward()` and continuous activation recomputation stay on stock cuBLAS, cuDNN, or parallel chunked kernels, bridged by self-consistent backward summaries and compact control tapes across discrete branches.
2. **Level 2 — Cross-Launch & Sequence Topology (Parts 1 & 2):** Pin *outer* reduction trees and temporal cuts across kernel launches, chunks, and GPUs using origin-0 logical tiling, $\text{ctz}(s + 1)$ Horton-Strahler carry stacks, and minimal per-layer **Markov blankets** (the narrow intermediate boundary state across a cut that shields future tokens from earlier history) instead of $L$-layer causal-cone replay.
3. **Level 3 — Intra-Kernel $\mathbb{F}_2$ Stabilizer Hierarchy (Part 1):** Lock *inner* forward reductions and block-quantization scales within each token strip by matching hardware rounding boundaries to the nested $\mathbb{F}_2$ subgroup chain $\{I_d\} \subset U_d(\mathbb{F}_2) \subset P_{k, d-k}(\mathbb{F}_2) \subset \mathrm{GL}_d(\mathbb{F}_2)$.
4. **Level 4 — Adversarial Falsification (Parts 1 & 2):** Verify invariance with sparse cancellation witnesses, exact ties, poisoned freed cache blocks, and saturated attention sinks rather than smooth Gaussian noise.

---

## Quick Symptom-to-Primitive Lookup

| Where drift or slowdown appears | Root cause | Fix and `fleet_invariant_ops` primitive |
| :--- | :--- | :--- |
| Training backward runs 3× to 15× slower under deterministic mode | Locking `loss.backward()` to a serving schedule | Keep forward canonical and run backward on stock cuBLAS or cuDNN (`torch.autograd.Function`, `asymmetric_linear`) |
| Two Triton or CUTLASS tile configs flip bits across batch sizes | Tile swizzling moves elements across rounding parentheses | Filter configs to one $\mathbb{F}_2$ left coset (`filter_coset_configs`) or repair mismatched axes (`synthesize_canonical_shuffle`) |
| 4-bit or 8-bit KV quantization flips bits between B = 1 and B = 16 | Quantization scale aggregates across batch or sequence axes | Compute scales strictly per token strip (`quantize_fp4_e2m1_e4m3(..., scale_scope="per_token")`) |
| Cross-TP prefill mismatches decode or spills registers at large batches | Holding 5 live FP32 butterfly tiles in registers | Stream the 16-slab tree with a $\text{ctz}(s + 1)$ stack (`strahler_butterfly_linear`) when TP differs, or use `asymmetric_linear` when TP matches |
| Paged SWA serving drifts after prefix eviction or produces `NaN` | Tile origin shifts with first kept block, or freed `block_table` slot 0 enters `tl.dot` | Anchor logical tiles to token 0 (`p = k_pos // 64`) and mask `tl.load` on expired slots to `0.0` (`fleet_packed_paged_attention_forward`, `swa_forward`) |
| Long-context chunked SWA or recurrent SSM training replays history or runs sequential BPTT | Replaying the $L \times W$ causal cone or differentiating step by step | Save only the narrow boundary state across cuts (`TwoSweepChunkedSWATrainer`, `asymmetric_gated_deltanet`, `asymmetric_mamba2_ssd`) |
| `torch.utils.checkpoint` raises `CheckpointError` or jumps gradients on routers, loops, or sparse indexers | 1-ULP cuBLAS recompute drift crosses `topk`, `argmax`, or an early-exit cut | Break ties with `(score, -index)` `int64` keys and replay discrete choices from `DeterministicControlTape` via `asymmetric_checkpoint` |

---

## 1. Split Forward Exactness from Backward Throughput

Only the forward log-probabilities enter KL = 0. When you wrap a new operator, run the canonical `.rn` kernel inside `forward` and call unconstrained stock kernels inside `backward`:

```python
import torch
from fleet_invariant_ops import batch_invariant_linear


class CustomAsymmetricLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x, weight)
        with torch.no_grad():
            return batch_invariant_linear(x, weight)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, weight = ctx.saved_tensors
        g2d = grad_out.reshape(-1, grad_out.shape[-1])
        x2d = x.reshape(-1, x.shape[-1])
        # Stock cuBLAS backward: never compared against the sampler.
        grad_x = torch.matmul(g2d, weight).view_as(x)
        grad_w = torch.matmul(g2d.t(), x2d)
        return grad_x, grad_w
```

**BOS-sink cancellation rule.** If your backward pass switches to an algebraically different parameterization than forward (for example, absorbed 512-dim MLA decode vs. uncompressed 128-dim cuDNN SDPA backward), do not seed backward with the forward pass's `(O, LSE)` tensors. On sharp attention sinks where $p_{j^*} \approx 1$, softmax backward relies on $V_{j^*} - O_i \to 0$ cancelling to machine precision. Recompute `(O_unc, LSE_unc)` in backward's own parameterization (see `AsymmetricMLAFn` in `src/fleet_invariant_ops/mla.py`).

---

## 2. Check Intra-Kernel $\mathbb{F}_2$ Cosets and Per-Token Scale Scope

Before you ship a custom reduction or MMA epilogue across multiple autotuner tile shapes, check whether the candidate layouts lie in the same left coset of the hardware atom's stabilizer:

- **Externally seeded sequential chain:** stabilizer $\{I_d\}$ (only one exact schedule).
- **Pairwise `.rn` butterfly tree:** Borel subgroup $U_d(\mathbb{F}_2)$ (unit upper-triangular transitions).
- **Block-scaled MMA atom (`tcgen05` NVFP4, MXFP4, or MXFP8):** parabolic subgroup $P_{k, d-k}(\mathbb{F}_2)$ (`k = 4` for four 16-element NVFP4 scale blocks in a 64-wide MMA; `k = 5` for 32-element MXFP4/MXFP8 scale blocks).
- **Unscaled fixed-point atom (16-element BF16 MMA or `int8` into `int32`):** full $\mathrm{GL}_d(\mathbb{F}_2)$ inside the atom.

You can check equivalence, synthesize a minimal $\le 4$-nonzero divergence witness when two layouts disagree, or synthesize the minimal `__shfl_xor_sync` repair schedule directly in Python:

```python
from fleet_invariant_ops.verify import (
    check_schedule_equivalence,
    make_triton_mma_reduce_schedule,
    synthesize_canonical_shuffle,
    synthesize_divergence_witness,
)

target = make_triton_mma_reduce_schedule(block_m=128, block_n=64, mma_version="wgmma_m64n64")
candidate = make_triton_mma_reduce_schedule(block_m=16, block_n=64, mma_version="blocked_1x4")

if not check_schedule_equivalence(target, candidate):
    witness = synthesize_divergence_witness(target, candidate)
    repair_plan = synthesize_canonical_shuffle(candidate, target)
    print("Nonzero witness positions:", witness.nonzero_positions)
    print("Required warp-shuffle exchanges:", len(repair_plan.exchange_steps))
```

**Quantization scale rule (Proposition 1).** Whenever a layer quantizes activations, weights, or KV caches to FP4, MXFP4, FP8, or E8M0-scaled `int8`, compute each scale strictly within a single token's feature strip. Never reduce `amax` across batch rows or variable-length sequence chunks. See `quantize_fp4_e2m1_e4m3` and `quantize_mxfp4_e2m1_ue8m0` in `src/fleet_invariant_ops/csa2.py`.

---

## 3. Anchor Cross-Launch Parentheses: Strahler TP Slabs and Origin-0 Paging

### Cross-TP vs. matched-TP linear layers
- **Same TP degree on sampler and learner:** Call `asymmetric_linear(x, weight)` (`fleet_invariant_ops.mla`). Forward runs single-GPU fixed-chunk GEMMs (77% to 83% of large-batch cuBLAS throughput, matching cuBLAS at small decode batches) while backward runs stock cuBLAS.
- **Different TP degrees across sampler and learner (TP in {1, 2, 4, 8, 16}):** Call `strahler_butterfly_linear(x_2d, weight, n_local_slabs=16 // tp)` (`fleet_invariant_ops.strahler_gemm`, taking 2D `[M, K]` input `x_2d`), or use `RowParallelLinear(..., tp_size=tp, n_slabs_global=16)` (`fleet_invariant_ops.collectives`). Forward folds 16 canonical slabs along one `.rn` FP32 binary tree using a $\text{ctz}(s + 1)$ carry stack that keeps inactive partial tiles out of general registers, while backward runs cuBLAS.

### Paged and sliding-window KV caches
When you write a paged attention kernel with prefix block eviction (such as vLLM with 16-token physical blocks and a 64-token kernel tile):

1. Anchor loop iterations to sequence position 0: `p_start = max(q_pos_min - window_left, 0) // 64`. Never start 64-token tiles at the first retained 16-token block.
2. On the left window-boundary tile, mask `tl.load` on both `block_table` and `K`/`V` with `in_window = (k_pos >= q_pos_min - window_left) & (k_pos < seq_len)` and `other=0.0`. Freed `block_table` slots point to physical block 0, where unmasked loads feed `0.0 * NaN = NaN` into `tl.dot`.
3. Guard multi-query boundary tiles with `tl.where(row_has_any_valid_key, new_acc, old_acc)` so an all-masked tile leaves `(m_i, l_i, acc)` bit-identical.

---

## 4. Cut Long Sequences Along Narrow Markov Blankets

On a causal computation graph, the **Markov blanket** of all tokens after a sequence cut is the minimal set of per-layer boundary states across the cut that renders future tokens conditionally independent of earlier raw inputs and lower-layer states. Saving only that blanket avoids replaying an $L(W - 1)$ causal cone across layers or running token-by-token backward propagation on long sequences:

- **Chunked Sliding-Window Attention:** Layer $\ell$ in chunk $c$ depends on chunk $c - 1$ only through the final $W - 1$ keys and values of layer $\ell$ (stored as a 64-aligned $W$-token slice). Stream chunks left-to-right once under `torch.no_grad()`, offload each layer's $W$-token boundary KV slice asynchronously to pinned host RAM via `TwoSweepChunkedSWATrainer(..., offload_boundaries_to_cpu=True)`, and walk chunks right-to-left in backward carrying `d_Boundary_KV` (see `TwoSweepChunkedSWATrainer` in `src/fleet_invariant_ops/swa.py`).
- **Recurrent State-Space and Linear-Attention Layers:** Run the exact 1-token recurrence in forward so prefill, 1-token decode, and multi-token speculative verification agree bit for bit, saving state $\mathbf{S}_t$ only once every 64 tokens. Reconstruct intra-chunk states from those 64-token checkpoints inside backward and differentiate using parallel chunkwise WY block matmuls (see `asymmetric_gated_deltanet` and `asymmetric_mamba2_ssd` in `src/fleet_invariant_ops/asymmetric_general.py`).

---

## 5. Tape Discrete Checkpointed Branches and Run the Four Silicon Adversaries

### Taping routers, sparse indexers, and early-exit cuts
Under activation checkpointing, pair canonical `(score, -index)` tie-breaking with `DeterministicControlTape` and `asymmetric_checkpoint`. Each checkpointed block binds its own isolated tape frame so multi-layer stacks and gradient-accumulation microbatches never overwrite one another:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from fleet_invariant_ops import (
    DeterministicControlTape,
    asymmetric_checkpoint,
    batch_invariant_linear,
    canonical_topk_indices,
)


class CustomRoutedBlock(nn.Module):
    def __init__(self, d_model: int, num_items: int, top_k: int) -> None:
        super().__init__()
        self.num_items = num_items
        self.top_k = top_k
        self.score_proj = nn.Linear(d_model, num_items, bias=False, dtype=torch.bfloat16)
        self.value_proj = nn.Linear(d_model, d_model, bias=False, dtype=torch.bfloat16)
        self.item_values = nn.Parameter(
            torch.randn(num_items, d_model, dtype=torch.bfloat16) * (d_model**-0.5)
        )

    def _run(self, x: torch.Tensor, tape: DeterministicControlTape, *, canonical: bool) -> torch.Tensor:
        scores = (
            batch_invariant_linear(x, self.score_proj.weight)
            if canonical
            else F.linear(x, self.score_proj.weight)
        ).float()

        if tape.mode == "replay":
            # Skip top-k search in backward recompute and replay exact forward indices.
            sel_idx = tape.record_or_replay_indices(
                torch.empty(0, device=x.device, dtype=torch.int64),
                max_value=self.num_items - 1,
                key="topk_idx",
            )
        else:
            sel_idx, _ = canonical_topk_indices(scores, self.top_k)
            sel_idx = tape.record_or_replay_indices(
                sel_idx, max_value=self.num_items - 1, key="topk_idx"
            )

        # Continuous gate weights still differentiate cleanly through torch.gather.
        gates = torch.softmax(torch.gather(scores, -1, sel_idx), dim=-1).to(x.dtype)
        vals = (
            batch_invariant_linear(x, self.value_proj.weight)
            if canonical
            else F.linear(x, self.value_proj.weight)
        )
        routed = (gates.unsqueeze(-1) * self.item_values[sel_idx]).sum(dim=-2)
        return vals + routed

    def forward(self, x: torch.Tensor, tape: DeterministicControlTape | None = None) -> torch.Tensor:
        active_tape = tape if tape is not None else DeterministicControlTape()
        if not torch.is_grad_enabled():
            return self._run(x, active_tape, canonical=True)
        return asymmetric_checkpoint(
            lambda inp: self._run(inp, active_tape, canonical=True),
            lambda inp: self._run(inp, active_tape, canonical=False),
            x,
            tape=active_tape,
            params=tuple(self.parameters()),
        )
```

If your model drops prompt tokens partway through the network during serving (such as Causal Encoder-Decoder's Decoder SWA Bounded Replay in DeepSeek-V4.1-Flash), record the prompt cut index with `t_cut = tape.record_or_replay_cut_index(t_cut, key="prompt_cut")` so the RL learner applies the identical cut during rollout scoring.

### Verification checklist before running RL
Smooth `torch.randn` inputs hide roughly 99% of tie, cancellation, and freed-memory bugs. Run four targeted adversarial checks on your target hardware before trusting a new operator in production:

1. **Sparse cancellation witnesses (`synthesize_divergence_witness`):** Test $\le 4$-nonzero large-cancellation vectors across solo vs. batched shapes, TP degrees, and target accelerator SKUs so any unsealed rounding re-association flips immediately.
2. **Batch and cross-fleet SHA-256 parity (`gpu_tree_sha256_commit`):** Compare B = 1 step-by-step decode against B = 16 prefill across every target SKU in your fleet (e.g., H100 and B200). Require 0 raw `uint16` or `uint32` bit flips (`torch.equal(a.view(torch.uint16), b.view(torch.uint16))`).
3. **Freed-block `NaN` and exact-tie poison tests:** Fill physical block 0 of your paged KV cache with `float("nan")` after window eviction, and inject exact duplicate floating-point scores (including `-0.0` vs. `+0.0`) across candidate positions in `topk`. Require 0 `NaN` outputs and 0 index flips across batch sizes.
4. **Sharp BOS-sink FP64 gradient check:** Boost position 0's key so its attention logit exceeds all other positions by at least 15 (`p_0 -> 1`). Compare all parameter and input gradients against a standalone `float64` reference and require cosine similarity above 0.999 (or 1.0000 match against stock BF16 cuDNN when BF16 input quantization itself limits FP64 cosine).

---

## 6. Homogeneous Fleets and Fixed-Deployment Shortcuts

The default `fleet_invariant_ops` contract guarantees bitwise forward identity across mixed-generation fleets that share a 16-bit MMA atom (e.g., `H100 == H200 == B200`, or cross-vendor fleets via E8M0-scaled `int8`), dynamic batch sizes (`B = 1 .. 4096`), arbitrary power-of-two tensor-parallel degrees (`TP in {1, 2, 4, 8, 16}`), and multi-token speculative decoding. When a deployment fixes one or more of those axes (for example, a single-SKU cluster, matched sampler/learner TP degrees, or 1-token-only decode), use the matrix below to determine which cross-chip guards can be relaxed and which single-chip invariants remain mandatory.

| Mechanism | Mixed-generation / general contract | Homogeneous-SKU or fixed-deployment shortcut | Silicon verification & caveats |
| :--- | :--- | :--- | :--- |
| **16-bit MMA atoms** | Must intersect on a shared hardware atom (`wgmma` `sm_90a` == `tcgen05` `sm_100a` 16-wide, 25-bit RTZ BF16 atom). Excludes Ada L4 (8-wide, 24-bit), AMD MI300X (24-bit RNE), and Google TPU v5e (4-wide MXU adder). | Any homogeneous single-SKU cluster (all-L4, all-MI300X, all-TPU v5e, all-H100, or all-B200) runs native 16-bit matmuls at full speed by filtering autotuner layouts to that SKU's discovered $\mathrm{GL}_k(\mathbb{F}_2)$ atom block (`discover_silicon_atom_cosets` in `src/fleet_invariant_ops/gemm.py`). | Even on a single TPU v5e or GPU SKU, batch-size switches still flip outputs without fixed $K$-slabs (`B = 1` vs. `B >= 2` flips 920/1,024 BF16 outputs on TPU v5e when XLA drops off its batched MXU path). |
| **4-bit & 8-bit Tensor Cores** | Quantize for HBM capacity/bandwidth via exact software round-to-nearest-even (RNE) and unpack to BF16 before 16-bit MMAs (`csa2.py`), because Hopper lacks native FP4/MXFP8 instructions and H100 `wgmma` FP8 truncates `[+448^2, -448^2, 2^-k]` to `0.0` while B200 `tcgen05` preserves `2^-k`. For **cross-vendor** fleets (mixing NVIDIA, AMD, and Google TPUs), use 64-element-chunked `int8` matmuls with per-token power-of-two (E8M0) scales accumulating into exact `int32` (verified SHA-256 identical across TPU v5e, Ada L4, H100, B200, and x86 CPU). | Run native low-bit Tensor Cores directly: FP8 `wgmma` on all-H100 ($\mathrm{GL}_5(\mathbb{F}_2)$ per 32-element MMA), or native NVFP4 ($P_{4,2}(\mathbb{F}_2)$, four 16-element E4M3 scale blocks per 64-element MMA) and MXFP8 ($\mathrm{GL}_5(\mathbb{F}_2)$ per 32-element MMA) via `tcgen05` on all-B200. | Both Part 1 scale rules remain mandatory on homogeneous and cross-vendor fleets: (1) compute every quantization scale strictly within a single token's feature strip ($\pi_{\text{batch}}(S) = \pi_{\text{seq}}(S) = \{0\}$), and (2) never route elements across scale-block boundaries inside a scaled MMA. |
| **Softmax transcendentals (`expf` vs. `ex2.approx`)** | Use IEEE-754 `libdevice` `expf` / `logf` (`_prim_rn.py`) plus `.rn` folds. NVIDIA's PTX ISA specifies `.approx` instructions (`ex2.approx`, `lg2.approx`, `rcp.approx`) only up to a max-ULP tolerance with no cross-SM architectural bit guarantee, and `expf` matches PyTorch's `aten::_log_softmax` directly. | Single-SKU deployments can substitute inline PTX `ex2.approx.ftz.f32` / `lg2.approx.ftz.f32`, recovering **+3.8% to +6.5%** on 512-dim CSA2 core attention and **+5.7% (B200: 443 → 468 TFLOP/s) to +6.2% (H100: 336 → 357 TFLOP/s)** on 16K DeepSeek-V3 absorbed MLA forward. | **Two mandatory guards on single-SKU `ex2.approx`:** (1) seal pre-exponential scaling as `mul.rn.f32(sub.rn.f32(x, m), log2e)`, since unsealed `(x - m) * log2e` vs. `ptxas`-fused `fma.rn.f32(x, log2e, -m * log2e)` across different tile configs flips **63.3% of `ex2.approx` outputs (up to 89 ULPs) on the exact same GPU**; (2) use the identical `ex2`/`lg2` kernel for both sampler and learner token logprobs, because `ex2.approx(x * log2e)` differs from IEEE `expf(x)` on **40.5% of 16K MLA FP32 LSE values** (0.27% of BF16 outputs). *(Note: on current CUDA 12.8 silicon, `.rn`-scaled `ex2.approx.ftz.f32` happened to return identical SHA-256 hashes on H100 `sm_90a` and B200 `sm_100a` across 16M floats and 1.07B 16K MLA outputs, while `lg2.approx`, `rcp.approx`, and `rsqrt.approx` remain unguaranteed by PTX across future SMs.)* |
| **TP linear reduction slabs** | Use the 16-slab Horton-Strahler butterfly GEMM (`strahler_butterfly_linear`, 47% to 66% of unsplit cuBLAS at `B = 4096`) whenever $\text{TP}_{\text{sampler}} \neq \text{TP}_{\text{learner}}$ across $\text{TP} \in \{1, 2, 4, 8, 16\}$. | Whenever $\text{TP}_{\text{sampler}} == \text{TP}_{\text{learner}}$ (even across mixed H100 samplers and B200 trainers), use single-GPU 4-slab `asymmetric_linear` / `batch_invariant_linear` (77% to 83% of unsplit cuBLAS at `B = 4096`, matching cuBLAS at small decode batches) paired with a fixed per-rank butterfly AllReduce. | The 16-slab tree is strictly a **cross-TP degree** requirement, not a cross-chip requirement. |
| **State-space forward scan** | Run the 1-token recurrent scan in forward (7.1 to 7.9 ms at 4K) and parallel WY block matmuls in backward (6.6 ms H100, 3.9 ms B200) via 64-token state checkpoints. | If multi-token speculative decoding and variable-step draft verification are disabled (1-token decode only), forward can switch to fixed 64-token Causal-WY chunks (where 1-token decode evaluates row $j$ against the open chunk tail and commits state at token 64, as in ByteDance's B200 stack). | Unaligned 64-wide WY block matmuls flip **67.1% of BF16 outputs** against 1-token recurrent decode on the same GPU; locking forward to a 64-token Causal-WY chunk grid requires rejecting speculative decoding at startup. |
| **Fixed $K$-slabs, `.rn` sums, origin-0 paging, Markov blankets & control tapes** | Required across all kernels and checkpointed blocks. | **Required in full even on a single GPU.** None of these may be disabled on homogeneous clusters. | Every failure mode below occurs on **one single H100 or B200**: (1) cuBLAS Split-K switches across batch sizes; (2) `ptxas` intra-thread `fadd` re-association across `BLOCK_M = 16` vs. `128` kernels without `add.rn.f32`; (3) vLLM paged-SWA block eviction shifting 64-token softmax groups + `0 * NaN` on freed physical block 0; (4) 17.84% logit flips from $R = W$ chunked-SWA halos vs. Two-Sweep Markov blankets; (5) 52%–62% MLA absorbed-vs.-uncompressed forward drift; and (6) 10/10 `CheckpointError` crashes on 256-expert MoE and 26.3% Top-$K$ index flips on CSA2 without `(score, -index)` tie-breaking + `DeterministicControlTape`. |

---

## 7. Beyond Text LLMs: Non-Batching Drift Triggers & Modality Mapping

> **Note on empirical scope:** All silicon benchmarks in this repository test transformer, MoE, MLA, CSA2, SWA, state-space, and MLP layers. The non-LLM modality mappings and non-tile recipes below are untested projections from the underlying hardware, CUDA/cuDNN, and autograd mechanisms, intended as concrete starting points to build on rather than verified benchmarks or closed limits.

Request batching is only one of five ways GPU and TPU outputs drift. Even at fixed B = 1, reductions flip bits whenever:
1. **Hardware SKUs differ** between rollout/client/edge workers and training/verifier nodes.
2. **Parallel sharding changes** across TP, context/ring parallelism (CP), or expert parallelism (EP).
3. **Step-by-step generation uses a different kernel or algebraic path than parallel training** (recurrent or KV-cached stepping vs. full-trajectory prefill, or unmerged multi-adapter LoRA vs. merged LoRA).
4. **Intra-sample tensor shapes vary dynamically** (variable image resolution or aspect ratio, audio/video clip length, classifier-free guidance toggling 1× unguided vs. 2× guided batching, dynamic patch pruning, adaptive-depth early exit, or routed MoE bucket counts).
5. **Compilers re-associate across specialized kernels** (`ptxas` `fadd` / `FFMA` fusion differences across tile specializations, or non-deterministic atomic scatter-adds).

Every "token strip" rule in Sections 1 to 6 generalizes to the independent feature vector `[1, D]` of one spatial patch, video/audio frame, denoising step, or state-action vector:

| Domain / Workload | What crosses between machines (strict forward contract) | What stays unconstrained in backward | Applicable primitives & structural caveats |
| :--- | :--- | :--- | :--- |
| **Diffusion & Flow-Matching RL (DDPO, Flow-GRPO)** | Per-step reverse-process Gaussian or SDE transition log-densities $\log p_\theta(x_{t-1} \mid x_t)$ across denoising steps | `loss.backward()` through the DiT / U-Net denoiser over sampled `(x_t, t)` steps | Lock denoiser forward linears/norms/attention (`asymmetric_linear`, canonical SDPA) and `.rn`-seal the Gaussian log-density reduction so CFG (1× vs. 2×), batch size, and cross-SKU samplers yield exact importance ratio 1.0 (KL = 0). |
| **Robotics & VLA Continuous-Control RL** | Action distribution parameters ($\mu_\theta, \log \sigma_\theta$ or discretized action logits) and behavior log-probabilities $\log \pi_\theta(a_t \mid s_t)$ | Policy/value backward pass and vision-backbone gradient recomputation on the learner cluster | Eliminates off-policy drift between small-batch or single-stream rollout workers and large-batch datacenter trainers; use E8M0-scaled `int8` into `int32` forward matmuls if rollout and trainer hardware do not share a 16-bit MMA atom. |
| **Vision & Multimodal (ViTs, Patch Merging, MoE-VLM)** | Patch/frame embeddings and multimodal projections under variable image resolution or dynamic patch count | Vision encoder and cross-attention cuBLAS / cuDNN backward | Keep quantization and norm reductions strictly per-patch (`[1, D]`) so variable aspect ratios or packed image mosaics never couple scales; tape discrete patch-dropping, token-merging, or MoE `topk` choices with `DeterministicControlTape` + `asymmetric_checkpoint`. |
| **Streaming Audio & Causal Video Models** | Frame-by-frame streaming hidden states and local-window / state-space outputs | Chunked local backward and parallel WY state-space backward | Two-Sweep Markov-blanket cuts (`TwoSweepChunkedSWATrainer`, 64-step SSM checkpoints) apply directly along any **directed (causal)** axis such as audio frames or autoregressive video chunks. *(Caveat: bidirectional 2D spatial window cuts couple left-to-right and right-to-left across layers and cannot use a one-way causal sweep.)* |
| **Remote Model & Embedding APIs (Auditing)** | Committed per-layer / per-patch / per-frame forward activations summarized into a 32-byte SHA-256 Merkle root | Inference-only (no backward pass) | Any image, video, audio, embedding, or policy provider running dynamic batches can be spot-audited at B = 1 on a single verifier GPU via `gpu_tree_sha256_commit`, pinpointing layer/element faults in $O(\log L)$ hashes. |

### Four Untested Primitives Outside Fixed Tensor Tiles

Pointwise `.rn` sealing and fixed-tile $\mathbb{F}_2$ reductions cover standard dense/sparse transformers, ViTs, DiTs, MLPs, MoEs, and state-space layers. None of the four primitives below is impossible to make deterministic; they simply sit outside the kernels built and tested in this repository and need their own forward rules:

1. **Irregular variable-degree scatters (`atomicAdd`, `scatter_add`, `index_add` in GNNs, 3D point clouds, and Gaussian Splatting):** Hardware `atomicAdd` sums variable-length neighbor lists in non-deterministic thread-arrival order. Replace forward `atomicAdd` with a canonical edge sort by `(dst_index, src_edge_id)` followed by a deterministic segmented `.rn` scan or padded binary tree (leaving backward `scatter_add` unconstrained if shapes stay fixed).
2. **Algorithm-switching convolutions and spectral/matrix solvers (cuDNN `Conv2d`/`Conv3d`, `cuFFT`, `cuSOLVER` SVD/Cholesky):** cuDNN autotunes convolutions across **implicit-GEMM, Winograd, and FFT** as batch sizes or spatial resolutions change, altering the algebraic formula itself. Pin forward convolutions to implicit-GEMM with fixed $K = C_{\text{in}} K_H K_W$ slabs (or `unfold` + `asymmetric_linear`), while letting `Conv` backward call unconstrained cuDNN. Spectral (`cuFFT`) and linear-algebra (`svd`, `cholesky`) forward layers require fixed-radix trees across batch sizes.
3. **Intentional cross-batch layers (training-mode `BatchNorm`, cross-batch whitening or Sinkhorn):** Training-mode `BatchNorm` couples sample 0's output to samples `1 .. B - 1` by mathematical definition ($\pi_{\text{batch}}(S) \neq \{0\}$). Freeze running statistics in forward (`eval()` mode) or replace with per-sample norms (`RMSNorm`, `LayerNorm`, `GroupNorm`).
4. **Stochastic draws inside forward (`temperature > 0` sampling, diffusion noise $\epsilon$, dropout):** RL `KL = 0` sidesteps RNG matching because the rollout worker sends its already-sampled actions or denoising steps $x_{t-1}$ to the learner for deterministic log-density scoring. When you instead need `B = 1` and `B = 16` generation to draw the *identical random sample*, pair deterministic kernels with a counter-based PRNG keyed per request (Philox keyed on `(seed, request_id, step)`) rather than a single batch-wide `torch.randn(B, ...)` cursor.
