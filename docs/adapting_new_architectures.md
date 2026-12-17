# Adapting a New Architecture for Fleet-Invariant Execution (KL = 0)

This guide unifies the Part 1 ($\mathbb{F}_2$ reduction algebra) and Part 2 (strict-forward, unconstrained-backward) frameworks into a top-down engineering process for making any new model layer or RL pipeline bitwise deterministic across batch sizes, tensor-parallel degrees, and Hopper-to-Blackwell GPU fleets without sacrificing training speed.

## How Part 1 and Part 2 Fit Together

1. **Level 1 — Graph Boundary (Part 2):** Decide *where* bitwise agreement is required. Only tensors that cross between machines (rollout log-probabilities in RL, or committed activations in remote auditing) require a canonical forward schedule. `loss.backward()` and continuous activation recomputation stay on stock cuBLAS, cuDNN, or parallel Tensor-Core kernels, bridged by self-consistent backward summaries and compact control tapes across discrete branches.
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

Only the forward log-probabilities enter KL = 0. When you wrap a new operator, run the canonical `.rn` kernel inside `forward` and call unconstrained Tensor-Core kernels inside `backward`:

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
        # Stock cuBLAS Tensor-Core backward: never compared against the sampler.
        grad_x = torch.matmul(g2d, weight).view_as(x)
        grad_w = torch.matmul(g2d.t(), x2d)
        return grad_x, grad_w
```

**BOS-sink cancellation rule.** If your backward pass switches to an algebraically different parameterization than forward (for example, absorbed 512-dim MLA decode vs. uncompressed 128-dim cuDNN SDPA backward), do not seed backward with the forward pass's `(O, LSE)` tensors. On sharp attention sinks where $p_{j^*} \approx 1$, softmax backward relies on $V_{j^*} - O_i \to 0$ cancelling to machine precision. Recompute `(O_unc, LSE_unc)` in backward's own parameterization (see `AsymmetricMLAFn` in `src/fleet_invariant_ops/mla.py`).

---

## 2. Check Intra-Kernel $\mathbb{F}_2$ Cosets and Per-Token Scale Scope

Before you ship a custom reduction or Tensor-Core epilogue across multiple autotuner tile shapes, check whether the candidate layouts lie in the same left coset of the hardware atom's stabilizer:

- **Externally seeded sequential chain:** stabilizer $\{I_d\}$ (only one exact schedule).
- **Pairwise `.rn` butterfly tree:** Borel subgroup $U_d(\mathbb{F}_2)$ (unit upper-triangular transitions).
- **Block-scaled Tensor Core (`tcgen05` NVFP4 or MXFP8):** parabolic subgroup $P_{k, d-k}(\mathbb{F}_2)$ (`k = 4` for 16-element NVFP4 scale blocks, `k = 5` for 32-element MXFP8 blocks).
- **Unscaled fixed-point atom (16-element BF16 MMA or `int8` $\to$ `int32`):** full $\mathrm{GL}_d(\mathbb{F}_2)$ inside the atom.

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

**Quantization scale rule (Proposition 1).** Whenever a layer quantizes activations or KV caches to FP4, MXFP4, or FP8, compute each scale strictly within a single token's feature strip. Never reduce `amax` across batch rows or variable-length sequence chunks. See `quantize_fp4_e2m1_e4m3` and `quantize_mxfp4_e2m1_ue8m0` in `src/fleet_invariant_ops/csa2.py`.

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
- **Recurrent State-Space and Linear-Attention Layers:** Run the exact 1-token recurrence in forward so prefill, 1-token decode, and multi-token speculative verification agree bit for bit, saving state $\mathbf{S}_t$ only once every 64 tokens. Reconstruct intra-chunk states from those 64-token checkpoints inside backward and differentiate using parallel chunkwise WY block matmuls on Tensor Cores (see `asymmetric_gated_deltanet` and `asymmetric_mamba2_ssd` in `src/fleet_invariant_ops/asymmetric_general.py`).

---

## 5. Tape Discrete Checkpointed Branches and Run the Three Silicon Adversaries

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
Run three adversarial checks on target GPU hardware before trusting a new operator in production:

1. **Batch and cross-chip SHA-256 parity (`gpu_tree_sha256_commit`):** Compare B = 1 step-by-step decode against B = 16 prefill across H100 and B200. Require 0 raw `uint16` or `uint32` bit flips (`torch.equal(a.view(torch.uint16), b.view(torch.uint16))`).
2. **Freed-block `NaN` and exact-tie poison tests:** Fill physical block 0 of your paged KV cache with `float("nan")` after window eviction, and inject exact duplicate floating-point scores across candidate positions in `topk`. Require 0 `NaN` outputs and 0 index flips across batch sizes.
3. **Sharp BOS-sink FP64 gradient check:** Boost position 0's key so its attention logit exceeds all other positions by at least 15 (`p_0 -> 1`). Compare all parameter and input gradients against a standalone `float64` reference and require cosine similarity above 0.999 (or 1.0000 match against stock BF16 cuDNN when BF16 input quantization itself limits FP64 cosine).
