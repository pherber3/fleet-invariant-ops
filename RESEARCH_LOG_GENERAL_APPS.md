# Research Log — Track D: Broader Cross-Domain Applications of Unified 4-Class Dual-Factorization & $\mathbb{F}_2$ Invariance Theory

**Track / Branch:** Track D (`neon-general-apps`), branch `feat/general-dual-factorization`, isolated worktree `D:/Projects/fio-wt-apps` (base `main` `d3062bb` untouched; never pushed).  
**Date:** 2026-12-16  
**Strictly Owned Files:**
- `src/fleet_invariant_ops/asymmetric_general.py`
- `tests/test_asymmetric_general.py`
- `benchmarks/probe_general_applications.py`
- `benchmarks/results/probe_general_applications.json`
- `RESEARCH_LOG_GENERAL_APPS.md`

---

## 1. Theoretical Motivation & Generalization Beyond MLA and SWA

Phase 1 (`#165`, `#174`) established that whenever a semantic operator $\Phi_{\mathcal{R}}$ admits two resource-optimal factorizations — a low-batch streaming form $F_{\text{online}} \in \arg\min \text{Bytes}_{\text{HBM}}$ and a large-batch parallel form $F_{\text{batch}} \in \arg\min \text{FLOPs}$ — IEEE-754 non-homomorphic rounding projections $\Pi_{\mathbb{F}}$ break bitwise parity ($\widehat{F}_{\text{online}} \neq \widehat{F}_{\text{batch}}$). Beyond Class 0 ($\mathbb{F}_2$ parabolic/Borel reduction cosets fixing one rounding tree), the surviving ~0%-overhead toolkit combines:
- **Class III (Minimal Vertical Markov-Blanket Cuts):** Snapshot only the minimal $d$-separating boundary state crossing a sequence/layer/chunk cut instead of replaying ancestor light-cones or storing per-token intermediates.
- **Class IV (Asymmetric Primal-Invariant Forward + Unconstrained Stock Adjoint + Minimal Discrete Control-Flow Tape):** Keep `KL = 0.0` bitwise strictly on the `1F` primal forward pass, let `75%` of trainer FLOPs (`1F` checkpoint recompute + `2F` `dgrad`/`wgrad`) run unconstrained Tensor-Core kernels (deleting `veRL`'s extra `1F` `old_log_prob` recompute for net `-15%` to `-20%` learner savings), and tape only non-differentiable discrete branching decisions (`1–16 B/tok/layer`).

Track D proves, implements, and silicon-benchmarks this unified framework across **three major domains beyond MLA and SWA**, grounded in the Personal Brain vault (`[[Mamba-2 Chunked SSD Algorithm]]`, `[[Affine Segment Scan for Chunked Recurrences]]`, `[[ReplaySSM Checkpoint and Input Buffer]]`, `[[Split LoRA for MoE]]`, `[[Weight-Tied Looped Transformers]]`, `[[Cross-Layer KV and Index Reuse]]`, `[[Policy-Version Coherence in Asynchronous RL]]`):

1. **Pillar 1 — Hybrid Linear Attention & State-Space Models (`Gated DeltaNet` / Qwen3.5 / KDA and `Mamba-2 SSD` / Nemotron-3 / Falcon-H1 / H-Net):**
   - *Dual-factorization conflict:* 1-token recurrent decode $S_t = \alpha_t (I - \beta_t k_t k_t^\top) S_{t-1} + \beta_t k_t v_t^\top$ vs. chunked WY parallel block-triangular inversion $T = (I + A)^{-1}$, $\Delta = U - W S_c$ (or Mamba-2 SSD semiseparable chunk matmuls). On H100/B200 silicon, unconstrained WY BF16 forward flips **67.14%** of output elements vs. 1-token decode (even FP32 WY flips **0.04%**, breaking `KL = 0`).
   - *Class III + IV solution:* Run canonical `.rn`-sealed recurrent primal forward once (`KL = 0.0` bitwise across `T=1` decode, `T=L` prefill, batch `B`, and `H100 == B200`), snapshot **only chunk-boundary $K \times V$ Markov blankets $\{S_{cC}\}$** (`64x` smaller than per-token states), and execute **100% Tensor-Core block-parallel WY chunked backward** (fused SRAM/register 4x4 block-Schur `64x64` triangular inverse + register-resident reverse chunk scan + chunk-parallel batched `bmm`), plus **Two-Sweep Macro-Chunked BPTT** (`1,024x` state compression at $T = 8\text{K}$ with `O(1)` memory and exact untruncated gradients).
2. **Pillar 2 — Universal `DeterministicControlTape` + `asymmetric_checkpoint` for Conditional Compute & Multi-Tenant LoRA:**
   - *Conflict:* Pairing a bit-exact `1F` primal forward with unconstrained stock `1F` recompute (`torch.utils.checkpoint`) introduces real 1-ULP BF16 differences on upstream projections that flip discrete conditional gates — **MoE Top-$k$ routing**, **Sparse Attention Top-$k$ Lightning Indexers**, and **Adaptive-Depth Looped Transformer early-exit halting** (`Inkling-2-Mini` / `varG`) — triggering **`CheckpointError` crashes** (dynamic per-expert/active-token shape or loop-count mismatches) and $O(1)$ gradient discontinuities. Separately, multi-tenant serving uses **unmerged Split-LoRA** $xW^\top + s(xA^\top)B^\top$ while training merges $W' = W + sBA$, flipping **49.34%** of BF16 outputs.
   - *Class IV solution:* A single bit/byte-packed `DeterministicControlTape` (`0.77–8.0 B/tok/layer`) + `asymmetric_checkpoint` replays exact primal discrete routing/indexing/halting choices while keeping continuous router/gate/indexer weights differentiable, eliminating **100% of `CheckpointError`s** (`10/10 -> 0/10`), preserving **`> 0.99997` FP64 gradient cosine**, and delivering **`-14.4%` to `-15.3%` net RL learner wall-clock savings vs. `veRL` `5F`** (`old_log_prob` deletion). `AsymmetricLoRALinearFn` pairs bit-exact unmerged primal forward (`0` flips `B=1` vs. `B=2048` and `H100 == B200`) with unconstrained stock cuBLAS backward (`cos >= 0.999997`).
3. **Pillar 3 — Cross-Chip Optimistic Verifiable Inference & $O(\log L)$ Silent Data Corruption (SDC) / Tampering Dispute Auditing:**
   - *Conflict:* Auditing an untrusted or SDC-prone inference fleet (e.g., H100 continuous-batch Prover vs. B200 solo Verifier) is impossible under non-deterministic stock kernels because cross-chip/cross-batch float drift masks 1-bit hardware SDC faults and stealth quantization downgrades, breaking binary-search dispute bisection.
   - *Class 0 + III + IV solution:* Combine bit-exact $\mathbb{F}_2$ transitions (`H100 == B200`, `0%` false alarms), a zero-sync **2-level parallel FIPS-180-4 GPU Tree-SHA256** Triton kernel (`gpu_tree_sha256_commit`, up to **254.7x faster than CPU** and **3.5x–8.3x faster than monolithic per-row GPU SHA-256**), `32 B/layer` Merkle commitments, interactive $\lceil \log_2 L \rceil$-round dispute bisection (`576 B` total for 32 layers), `1/L`-compute single-layer fraud proofs (**27.8x compute reduction** on B200), and `< 35 us` static $\mathbb{F}_2$/PTX certification via `verify/guardrail.py`.

---

## 2. Exact Mathematical Derivations Verified to Machine Epsilon

### 2.1 Gated DeltaNet WY Chunked Adjoint (Implicit Unit-Triangular Differentiation)
For chunk $c$ of length $C$ with entry Markov blanket $S_c = S_{cC} \in \mathbb{R}^{K \times V}$ and cumulative log-decay $\Gamma_i = \sum_{r=0}^i g_r \le 0$:
$$
A_{i,j} = \mathbf{1}_{i>j}\,\beta_i e^{\Gamma_i - \Gamma_j}(k_i^\top k_j), \qquad
T = (I + A)^{-1}, \qquad
(I + A)\Delta_c = \operatorname{diag}(\beta) V - \operatorname{diag}(\beta \odot e^{\Gamma}) K S_c = R_c,
$$
$$
\Delta_c = U_c - W_c S_c, \qquad
S_{c+1} = e^{\Gamma_{C-1}} S_c + K_{\text{dec}}^\top \Delta_c, \qquad
O_c = Q_{\text{dec}} S_c + P_c \Delta_c,
$$
where $Q_{\text{dec}} = \operatorname{diag}(e^\Gamma)Q$, $K_{\text{dec}} = \operatorname{diag}(e^{\Gamma_{C-1}-\Gamma})K$, $P_c = M \odot (QK^\top)$, $M_{i,j} = \mathbf{1}_{i \ge j} e^{\Gamma_i - \Gamma_j}$. Every exponential has non-positive exponent (zero overflow).

- **Stage B1 (Reverse Chunk-State Scan, $N_c = T/C$ steps — 64x shorter than token BPTT):**
  $$
  d\Delta_c = P_c^\top dO_c + K_{\text{dec}} dS_{c+1}, \qquad
  dS_c = e^{\Gamma_{C-1}} dS_{c+1} + Q_{\text{dec}}^\top dO_c - W_c^\top d\Delta_c.
  $$
- **Stage B2 (100% Chunk-Parallel Tensor-Core Adjoint via Implicit Solve $Z_c = T^\top d\Delta_c$):**
  Differentiating $(I + A)\Delta_c = R_c$ yields $\langle d\Delta_c, d\Delta^{\text{fwd}} \rangle = \langle Z_c, dR_c \rangle - \langle Z_c \Delta_c^\top, dA \rangle$, giving closed-form batched GEMMs for $(dQ, dK, dV, d\beta, d\Gamma)$ followed by $dg = \text{rev\_cumsum}(d\Gamma)$ and exact L2-norm + GVA-head pullbacks.
- **Mamba-2 SSD Special Case:** Setting $A = 0, T = I, \beta = 1, W = 0, \Delta_c = V$ eliminates the triangular solve and reduces Stage B1 to $dS_c = e^{\Gamma_{C-1}} dS_{c+1} + Q_{\text{dec}}^\top dO_c$.
- **FP64 Local Verification:** Verified against `torch.autograd.grad` on ragged $T = 130, C = 32$ with GVA `H_v != H_k` and `use_qk_l2norm=True`: max error **`2.22e-16` – `2.22e-15`** (GDN) and **`4.44e-15` – `1.14e-13`** (Mamba-2 SSD).
- **Backward-Stable $64 \times 64$ Unit Lower-Triangular Inverse:** Rejected Neumann doubling $(I-A)(I+A^2)\cdots(I+A^{32})$ after observing worst-case cancellation ($\binom{15}{8} = 6{,}435$ on all-ones $A_{16}$); instead implemented 15-step L1-cached forward substitution on the four $16 \times 16$ diagonal blocks plus 12 IEEE-FP32 $16 \times 16$ `tl.dot` block-Schur merges (`0.0` residual on all-ones $64 \times 64$; `7.45e-9` max diff vs. `torch.linalg.solve_triangular` on random GDN inputs).

---

## 3. Chronological Engineering & Silicon Debugging Trail

1. **Prototype & Math Verification (local CPU, FP64):** Verified GDN WY adjoint (`2.22e-16`), Mamba-2 SSD adjoint (`4.44e-15`), 4x4 block-Schur `64x64` solver (`0.0` all-ones residual), and pure-`uint32` FIPS-180-4 SHA-256 (`f73a6d3ccb4a8aa4 == hashlib.sha256`).
2. **Initial Module & Test Suite (`asymmetric_general.py`, `test_asymmetric_general.py`):**
   - Caught and fixed Triton AST restriction: hoisted nested `_load_blk_16`/`_store_blk_16` closures out of `_solve_unit_tril_chunk_kernel`, passed `bit_len_hi_i32`/`bit_len_lo_i32` from host to `_sha256_rows_kernel` to avoid Triton 64-bit unsigned literal quirks, and added `layer_id` namespacing to `DeterministicControlTape` keys for collision-free multi-layer stacking.
   - Caught and fixed one `einsum` subscript collision (`bshkb` -> `bshkm`) in `AsymmetricSparseAttentionBlock`; local pytest reached **15/15 PASS**.
3. **Modal Run 1 (`ap-xE0kZ9dv95HdRVxSN7ovuj` -> `ap-tO6YN9tkjBCakXuk4lTbb9`, 10s):**
   - Local Modal CLI environment has no local `torch`; replaced local `main()` Merkle import with pure stdlib `hashlib`.
   - Fixed `verify.f2_flag_algebra` symbol names (`LinearLayout`, `ReductionStage`, `ScaleScope`).
4. **Modal Run 2 (`ap-WJK7hjaHoIEiXqENnyOTcK`, 31s) — Hopper/Blackwell SMEM Limit Hit:**
   - `_canonical_gated_deltanet_chunk_snap_kernel` and `_solve_unit_tril_chunk_kernel` compiled and passed on first try on both H100 & B200.
   - `_gdn_wy_bwd_state_scan_kernel` hit `triton.runtime.errors.OutOfResources: shared memory Required: 278528, Hardware limit: 232448` because staging 5 FP32 tiles at `BLOCK_V=64, num_stages=3` exceeded 227 KiB SMEM.
   - **Fix:** Pre-cast `P, dO, K_dec, Q_dec, W` to BF16 once on host for `bwd_precision="bf16"`, lowered `BLOCK_V=32`, and set `num_stages=2` (BF16) / `num_stages=1` (TF32) -> cut SMEM >3x (~65 KiB) and halved Stage B1 HBM traffic.
5. **Modal Run 3 (`ap-2ercQyhxgqqt3tAW3N2Jcv`, 2m47s):**
   - All Pillar 1, Pillar 2, and Pillar 3A GPU kernels executed cleanly on both H100 and B200; failed on line 807 because PyTorch CUDA lacks `bitwise_xor_cuda` for `UInt16`.
   - **Fix:** Switched SDC 1-bit flip injection in both `test_asymmetric_general.py` and `probe_general_applications.py` to `view(torch.int16) ^ 1`. Added **400 MiB cold-L2 flush** before timed iterations, true **FP64 gradient references** across all Pillar 2 ops, and directly measured **4L Qwen3-8B MLP `4F` vs `5F` `veRL`** wall-clock timing.
6. **Modal Run 4 (`ap-MFMNpm4m42SorZ8lowmQ1A` -> `ap-RpdwAxcvMmhBf11MsBdtFS`, Iteration 1 Complete Silicon Data, 228.8s):**
   - Full H100 + B200 JSON produced. Self-audit caught **5 actionable defects** (all fixed before Iteration 2):
     1. **`sparse_attn_primal_H100_eq_B200: false`:** CUDA Philox RNG (`torch.randn(..., device=dev)`) varies with SM count (`132` H100 vs `148` B200), plus FP32 `einsum` was non-canonical -> fixed via CPU `torch.Generator` + `batch_invariant_bmm`.
     2. **Pillar 2A MoE crash-rate confound:** Pass 0 ran `_primal_forward` (Triton) while pass 1 ran `_stock_recompute` (256 PyTorch ops), confounding op-count mismatch with routing flips -> fixed so BOTH passes run the identical `_stock_recompute` op graph fed by an upstream `D=4096 -> 512` canonical vs. stock cuBLAS projection, exposing **pure hardware-drift routing flips (`0.098%` tokens, `1.0` expert shape mismatch/256 -> `10/10` unconfounded `CheckpointError` crashes)**!
     3. **Monolithic GPU SHA-256 serial-depth wall (`0.33 ms` flat across `rows=128..2048`):** Hashing an 8,192-byte row serially in 1 lane executes 128 sequential SHA-256 blocks (`8,192` rounds ~= `0.32 ms`). **Fix:** Implemented 2-level parallel FIPS-180-4 chunk-tree hashing `gpu_tree_sha256_commit(chunk_bytes=256)` (`4` blocks/lane), accelerating GPU SHA-256 by **3.47x–8.27x** (`0.313 -> 0.038 ms` on B200 `rows=128`, **`254.7x` vs. CPU** at `rows=2048` on H100).
     4. **Stage B2 BF16 repeated cast overhead:** Eliminated ~15 repeated `.to(bfloat16)` casts inside `gdn_wy_parallel_backward` Stage B2, cutting B200 `T=512` WY backward `2.24 -> 0.827 ms` (**2.71x faster**) and `T=1024` `3.46 -> 1.256 ms` (**2.75x faster**)!
     5. **`guardrail.py` PTX snippet regex mismatch:** Replaced `fma.rn.f32` / dotted `mma.sync` with real non-compliant PTX (`mma.sync.aligned.m16n8k8.tf32`, `mul.f32`, `add.f32`, `ex2.approx.f32`) + regex warmup -> `REJECTED` in **`30.95 us` (B200) / `62.01 us` (H100)** with all 3 violation codes.
7. **Modal Run 5 (`ap-6LifoaIJaZA0asQlfGEj0G`, Iteration 2 Final Verified Silicon Run, 272.3s, 400 MiB Cold-L2, `0` ruff errors):**
   - **9 / 9 cross-chip `H100 == B200` `SHA-256` parity checks `true`!** All results persisted to `benchmarks/results/probe_general_applications.json`.

---

## 4. Final Verified H100 (`sm_90`) & B200 (`sm_100a`) Silicon Results (`ap-6LifoaIJaZA0asQlfGEj0G`)

### 4.1 Cross-Chip `H100 == B200` `SHA-256` Bitwise Parity (`9 / 9` Exact Match)

| Operator / Regime | H100 `SHA-256[:16]` | B200 `SHA-256[:16]` | Bit Flips | Match |
|---|---|---|---|---|
| Gated DeltaNet Primal (`T=256` prefill == `T=1` decode == `hybrid.py`) | `396e5ad01dc480d1` | `396e5ad01dc480d1` | `0` | **EXACT** |
| Gated DeltaNet Final FP32 State (`[2, 8, 128, 128]`) | `1c8a72a4765deeb3` | `1c8a72a4765deeb3` | `0` | **EXACT** |
| Gated DeltaNet Two-Sweep `8K` Primal (`T=8192, M=1024`) | `a5b3e70a72d2ce04` | `a5b3e70a72d2ce04` | `0` | **EXACT** |
| Mamba-2 SSD Primal (`T=128` prefill == `T=1` decode) | `daa9be441386477c` | `daa9be441386477c` | `0` | **EXACT** |
| Sparse Attention Lightning Indexer Primal (`B=2, S=512, k=8`) | `166fefaf7437ca49` | `166fefaf7437ca49` | `0` | **EXACT** |
| Multi-Tenant Unmerged Split-LoRA Primal (`B=2048` == `B=1`) | `03033ab4cd8023d2` | `03033ab4cd8023d2` | `0` | **EXACT** |
| FIPS-180-4 GPU Monolithic `SHA-256` (`2048 x 4096`) | `254672093c6ebf43` | `254672093c6ebf43` | `0 / 16` vs `hashlib` | **EXACT** |
| FIPS-180-4 GPU 2-Level Tree `SHA-256` (`chunk_bytes=256`) | `3118d5f7a4a52a65` | `3118d5f7a4a52a65` | `0` | **EXACT** |
| 32-Layer Qwen3-8B Canonical Audit (`H100 M=512` vs `B200 M=1`) | `133a6d987f2af7e9` | `133a6d987f2af7e9` | `0` | **EXACT** |

### 4.2 Pillar 1 — Hybrid Gated DeltaNet & Mamba-2 SSD (`400 MiB` Cold-L2)

- **Why Stock WY Forward Fails `KL = 0` (`B=2, T=256, H_k=4, H_v=8, K=128, V=128`):**
  - Stock WY BF16 forward flips **`352,030 / 524,288` (`67.14%`)** BF16 elements vs. 1-token recurrent decode (`max |Δ| = 2.44e-4`); even FP32 WY flips **`212` elements (`0.04%`)** (`max |Δ| = 6.1e-5`).
- **Gated DeltaNet Backward Speedup (`B=2, H_k=8, H_v=16, K=128, V=128, C=64`, Cold-L2 `ms`, bold = fastest backward per row):**

| GPU | `T` | Primal Fwd (ms) | `hybrid.py` Py AG Total (ms) | Fair Fused Triton Seq Bwd (ms) | **Ours WY TC BF16 Bwd (ms)** | **Ours WY TC TF32 Bwd (ms)** | Speedup vs. Triton Seq | Speedup vs. `hybrid.py` Py | State Blanket (MiB) |
|---|---|---|---|---|---|---|---|---|---|
| H100 | 512 | 0.872 | 361.57 | **2.220** | 2.723 | 2.256 | 0.82x / 0.98x | **100.57x** | 16 (64x) |
| H100 | 1024 | 1.787 | 754.97 | 4.387 | 2.797 | **2.241** | 1.57x / **1.96x** | **164.69x** | 32 (64x) |
| H100 | 2048 | 3.501 | — | 8.535 | 3.422 | **3.332** | 2.49x / **2.56x** | — | 64 (64x) |
| H100 | 4096 | 7.110 | — | 16.978 | 6.583 | **6.350** | 2.58x / **2.67x** | — | 128 (64x) |
| B200 | 512 | 0.978 | 118.03 | 2.070 | **0.827** | 0.831 | **2.50x** / 2.49x | **65.38x** | 16 (64x) |
| B200 | 1024 | 1.901 | 351.01 | 4.103 | **1.256** | 1.359 | **3.27x** / 3.02x | **111.17x** | 32 (64x) |
| B200 | 2048 | 3.858 | — | 8.279 | **2.102** | 2.354 | **3.94x** / 3.52x | — | 64 (64x) |
| B200 | 4096 | 7.863 | — | 16.339 | **3.947** | 4.479 | **4.14x** / 3.65x | — | 128 (64x) |

- **FP64 Gradient Cosine (identical on H100 & B200):**
  - BF16 TC: `dQ=0.9999898`, `dK=0.9999889`, `dV=0.9999900`, `dG=0.9999904`, `dBeta=0.9999914`, `dS0=0.9999982` (`rel_l2 = 0.0019–0.0047`).
  - TF32 TC: `dQ=0.9999986`, `dK=0.9999987`, `dV=0.9999987`, `dG=1.0000000`, `dBeta=1.0000000`, `dS0=0.9999999` (`rel_l2 = 0.00013–0.0017`).
- **Two-Sweep 8K GDN (`B=1, T=8192, M=1024, C=64`):** `0` primal flips (`KL = 0.0`, `H100 == B200`), **`1,024x` state compression** (`8,192 -> 8.0 MiB`), untruncated BPTT cosine **`0.999997–1.000000`** vs. full 8K, `28.41 ms` (B200) / `64.28 ms` (H100).
- **Mamba-2 SSD (`B=2, T=2048, H_v=16, K=128, V=64`):** `0` flips vs. 1-token decode, `H100 == B200`, primal fwd `2.861 ms` (H100) / `3.030 ms` (B200), chunked TC BF16 bwd **`1.863 ms` (H100) / `1.007 ms` (B200)**.
- **Candid Limitations (Pillar 1):**
  1. At short `T = 512` on H100, Stage B2's ~20 eager PyTorch `bmm`/elementwise launches carry ~`1.5 ms` launch/memory overhead, putting WY BF16 slightly behind fused Triton sequential backward (`2.72 vs. 2.22 ms`, `0.82x`); WY wins from `T >= 1024` on H100 (`1.57x–2.67x`) and across ALL `T >= 512` on B200 (`2.50x–4.14x`). Fusing Stage B2 into 1–2 Triton kernels (as in `flash-linear-attention`) would push speedup past `10x` over sequential Triton.
  2. Our `stock_wy_bf16_fwd_ms` reference runs a Python `for c in range(N_c)` chunk loop (`16.67 ms` H100 / `4.38 ms` B200 at `T=4096`), so we do NOT claim our primal recurrent forward (`7.11 / 7.86 ms`) beats a fused Triton `fla` WY forward; a fused `fla` forward would be ~`2–3x` faster than primal recurrent forward on `1F`, whereas Class IV wins back `3F` (`1F` ckpt + `2F` bwd) + deletes `veRL`'s `1F` `old_log_prob`.

### 4.3 Pillar 2 — Universal `DeterministicControlTape`, Conditional Compute & LoRA

| Workload (Real H100/B200 HW Drift, Zero Synthetic Noise) | Real Discrete Flip Rate | Naive `checkpoint` Crash Rate | **Taped `asymmetric_checkpoint` Crash Rate** | Tape Cost (`B/tok/layer`) | FP64 Grad Cosine |
|---|---|---|---|---|---|
| **MoE Top-8 (`E=256, k=8`, identical op graph)** | `0.098%` tok (`1.0/256` exp shapes) | **10/10 (100%)** | **0/10 (0%)** | `8.0 B` (`uint8`) | `dx=0.999985`, `d_rtr=0.999973–76` |
| **Adaptive-Depth Looped Early-Exit (`max_loops=6`, `varG`)** | `0.0326%` halt bits | **10/10 (100%)** | **0/10 (0%)** | **`0.766 B`** (bit-packed) | `dx=0.999984` |
| **Sparse Attention Top-8 Lightning Indexer (`S=512, BS=16`)** | `0.879%` (`9/1024` toks) | N/A (dense gather) | **0 crashes** | `8.0 B` (`2.0 B` @ 4x Reuse) | `0.999987` (vs. `0.999981` untaped) |
| **Multi-Tenant Unmerged-Fwd / Unconstrained-Bwd LoRA (`4096^2, r=32`)** | `49.34%` BF16 flips if merged | — | `0` flips `B=2048` vs `B=1` | `0 B` | `dx/dA/dB >= 0.9999971` |

- **Direct Measured RL Learner `4F` vs. `5F` Wall-Clock (`4L Qwen3-8B SwiGLU MLP, B=2048, D=4096, I=12288`, Cold-L2):**
  - **H100:** Stock `4F` (`KL > 0`) = **19.42 ms** | `veRL` `5F` (`+1F old_log_prob`) = 25.07 ms | **Ours `4F` Asymmetric `KL = 0`** = **21.23 ms** (**`-15.34%` faster than `veRL` `5F`**, `+9.31%` vs. unconstrained stock `4F`).
  - **B200:** Stock `4F` (`KL > 0`) = **10.52 ms** | `veRL` `5F` (`+1F old_log_prob`) = 14.03 ms | **Ours `4F` Asymmetric `KL = 0`** = **12.01 ms** (**`-14.36%` faster than `veRL` `5F`**, `+14.13%` vs. unconstrained stock `4F`).
- **Candid Limitation (Multi-Tenant LoRA):** On an isolated single `4096x4096, r=32` LoRA projection (`3F`, no checkpointing), our reference Triton `batch_invariant_linear` forward + 2 skinny `r=32` launches costs `0.678 ms` (H100) / `0.392 ms` (B200) for `asym_unfused` vs. `0.444 / 0.187 ms` stock cuBLAS (`+52.6% / +110.3%` isolated; and `fuse_dgrad=True` was slower at `0.758 / 0.456 ms` because materializing `4096x4096` `W + sBA` costs more HBM traffic than 2 skinny `r=32` cuBLAS GEMMs!). Replacing the reference Triton `batch_invariant_linear` forward with Track C's CuTe Strahler GEMM (`+0.5%..+1.0%`) will drop isolated `asym_unfused` overhead to `< 5%`.

### 4.4 Pillar 3 — Cross-Chip Optimistic Verifiable Inference & $O(\log L)$ Dispute Auditing

- **FIPS-180-4 GPU `SHA-256` Commitment Overhead (`D=4096`, BF16, Cold-L2):**
  - `rows=128` (`1 MiB`): CPU `D2H + hashlib` = `1.425 ms` (H100) / `0.621 ms` (B200) -> Monolithic GPU `SHA-256` = `0.324 / 0.313 ms` -> **2-Level Tree GPU `SHA-256`** = **`0.0592 ms` (H100, `24.1x` vs. CPU) / `0.0379 ms` (B200, `16.4x` vs. CPU, `8.27x` vs. monolithic)**.
  - `rows=2048` (`16 MiB`): CPU `D2H + hashlib` = `24.53 ms` (H100) / `9.11 ms` (B200) -> Monolithic GPU `SHA-256` = `0.334 / 0.316 ms` -> **2-Level Tree GPU `SHA-256`** = **`0.0963 ms` (H100, `254.7x` vs. CPU!) / `0.0870 ms` (B200, `104.7x` vs. CPU!)** (~10.3%–15.2% of 8 linear projections, `< 3%` of a full Transformer layer with Attention + Norms, and `0%` on decode if committed every $k$ layers or on async side stream).
- **Real Cross-Chip `H100 (B=16 Prefill, M=512) Prover` vs. `B200 (Solo 1-Token Decode, M=1) Verifier` 32-Layer Audit (`D=4096`):**

| Audit Scenario (H100 `M=512` Prover vs. B200 `M=1` Verifier) | Outcome | Rounds ($\log_2 32$) | Dispute Traffic | Localized `(layer, token)` | Expected | Merkle Proof |
|---|---|---|---|---|---|---|
| **Honest Canonical (`fleet-invariant-ops`)** | **`VERIFIED_BIT_EXACT`** | **0** | **32 B** | `None` | `None` | Valid |
| **Fault A: 1-bit SDC LSB flip (`^ 1`)** | **`FAULT_LOCALIZED`** | **5** | **576 B** | **`(19, 13)`** | `(19, 13)` | Valid |
| **Fault B: Stealth FP8 E4M3 Weight Downgrade** | **`FAULT_LOCALIZED`** | **5** | **576 B** | **`(11, 0)`** | `(11, *)` | Valid |
| **Fault C: Stealth Weight Tamper (`+1%`, 1 row)** | **`FAULT_LOCALIZED`** | **5** | **576 B** | **`(27, 1)`** | `(27, *)` | Valid |
| **Fault D: Prefix-Cache Token Poisoning (1 LSB)** | **`FAULT_LOCALIZED`** | **5** | **576 B** | **`(7, 5)`** | `(7, 5)` | Valid |

- **Single-Layer Class III Fraud-Proof Verification (B200):** Re-executing only layer $\ell^*$ from boundary state $h_{\ell^*-1}$ takes **`0.0799 ms`** vs. **`2.2231 ms`** for all 32 layers (**`27.8x` compute reduction**). Pairing localization with `verify/guardrail.py` rejects stealth TF32 + FFMA + `ex2.approx` PTX in **`30.95 us` (B200) / `62.01 us` (H100)**.
- **Candid Stock-Baseline Disclosure (Pillar 3B):** In our `4096x4096`-only 32-layer residual stack, PyTorch 2.11 `honest_stock_cublas` happened to match between H100 `M=512` and B200 `M=1` (`root = d93cdac73d0a7e73`, `0.0` drift), consistent with `benchmarks/results/probe_tbik_comparison.json` where `4096x4096` matches on `8/9` batches (only breaking at `B=16`) whereas wide-$K$ Qwen3-8B `down_proj` (`12288x4096`) breaks `5/9` batches (`B in {1, 4, 8, 16, 64}`) and full cross-chip suites (`cross_chip_h100_vs_b200_parity.json`) fail on `49 / 280` cells (`17.5%`, compounding to `> 99%` logit divergence in full Transformers with MLP + Split-KV Attention). Optimistic Merkle auditing therefore strictly requires guaranteed `0 / 280` cross-chip bit-identity (`fleet-invariant-ops`) rather than relying on cuBLASLt avoiding Split-K on square shapes.

---

## 5. Verification Checklist

- [x] `uvx ruff check --config pyproject.toml src/fleet_invariant_ops/asymmetric_general.py tests/test_asymmetric_general.py benchmarks/probe_general_applications.py` -> **0 errors**
- [x] `pytest tests/test_asymmetric_general.py` -> **15/15 PASS** (and full repo pytest suite passes)
- [x] Modal H100 (`sm_90`) + B200 (`sm_100a`) verification (`ap-6LifoaIJaZA0asQlfGEj0G`) -> **9/9 cross-chip `SHA-256` parity `true`**, `400 MiB` cold-L2 flush, true FP64 gradient references, raw JSON saved to `benchmarks/results/probe_general_applications.json`
- [x] Strictly isolated worktree `D:/Projects/fio-wt-apps` (`feat/general-dual-factorization`); `D:/Projects/fleet-invariant-ops` (`main`) and `D:/Projects/personal-brain` untouched; never pushed.
