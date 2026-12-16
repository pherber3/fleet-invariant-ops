# Research Log — Mechanism #3: Zero-Overhead `KL = 0` Multi-Head Latent Attention (MLA)

**Branch:** `feat/asymmetric-mla` (`D:/Projects/fio-wt-mla`)  
**Owner:** `neon-mla`  
**Base Commit:** `d3062bb` (`fleet-invariant-ops` `main`)  

---

## Entry 1 — 2026-12-16: Architecture & Kernel Design

### Problem Statement & Blueprints (`#165`, `#166`, `#168`, `#170`, `#172`, `#173`, `#174`)
DeepSeek-V2/V3 Multi-Head Latent Attention (`H=128, d_nope=128, d_rope=64, d_c=512, d_v=128`) creates an irreducible two-factorization paradox:
- **Decode ($S_q \ll 170.67$):** Must use **absorbed** form $F_1$ (`q_abs = q_nope @ W_UK`, MQA over latent `[c_KV, k_rope]` of dim `576 -> 512`, `O_abs = O_lat @ W_UV^T`) to avoid a `6.3x–80.2x` HBM/compute wall.
- **Prefill / Trainer ($S_q \ge 171$):** Standard trainers use **uncompressed** form $F_2$ (`K_nope = c_KV @ W_UK^T`, `V = c_KV @ W_UV^T`, FlashAttention-3 / cuDNN SDPA) because $F_1$ has `3.40x` higher attention FLOPs.
- **Mismatch:** Non-associativity of BF16 trilinear contraction $(q W^{UK}) c^\top \neq q (c W^{UK^\top})^\top$ causes ~51% BF16 output bit flips and `KL(sampler || trainer) > 0`.

### Design Decisions for `src/fleet_invariant_ops/mla.py`
1. **Fleet-Invariant Absorbed MLA Forward (`mla_absorbed_forward`):**
   - Query absorption `q_abs` and output absorption `O_abs` use `batch_invariant_bmm` (`_gpu_canonical_bmm`: fixed `BLOCK_M=16, BLOCK_N=64, CANONICAL_BK=64`, canonical slab folding), guaranteeing 0-ULP invariance across `B`, `S_q`, and `H100 == B200`.
   - Latent MQA attention uses canonical page size `BLOCK_N = 64` and coarse fixed split size `S_split = 2048` (`32` pages/split) in FP32 (`Part_O` stays FP32, avoiding the `39.6%` BF16 bit-flip RMSE regression caught in `#168`).
   - Head tile size `BLOCK_H` depends strictly on model head count `H` (`64` when `H >= 64`, `32` when `H >= 32`, `16` otherwise), giving `120.9 FLOP/B` KV reuse on DeepSeek-V3 (`H=128`) while remaining 100% invariant across `B`, `S_q`, and `S_kv`.
   - `d_c` is tiled in `128`-wide chunks (`N_CHUNKS in {1, 2, 4}` for `d_c <= 512`) so every `tl.dot` stays within native `wgmma`/`tcgen05` `N <= 128` limits without register spill.
   - **Pairwise guarded binary-tree merge (`_merge_split_pair_rn`):** Empty split `(0.0, -1e30)` is a strict 0-ULP IEEE-754 identity element (`merge(A, EMPTY) === A`). Thus:
     - **Path A (Decode Split-KV, `B * S_q < 16` and `N_SPLITS > 1`):** Parallel Stage-1 splits write FP32 `Part_O` (`4–32 MiB` at `B=1..8`, fitting 100% inside H100 `50 MiB` L2 and B200 `126 MiB` L2) + Stage-2 vectorized binary tree merge (`tl.reshape` + `tl.split` over power-of-2 `BLOCK_SP`).
     - **Path B (Prefill / `B * S_q >= 16` or `N_SPLITS == 1`):** Single-launch persistent kernel (`NUM_CTAS = num_sms`) executes an exact in-kernel **Horton-Strahler binary-tree stack** using a bounded per-CTA L2 scratchpad (`16.5 MiB/level` on H100), producing **bit-for-bit identical (`0` ULP flips)** results to Path A across arbitrary `S_kv`, `T_cap`, `B`, `S_q`, and `H100 == B200`.
2. **`AsymmetricMLAFn` + `MLAPrimalCacheTape` + `MoETopKReplayTape`:**
   - Primal forward executes `mla_absorbed_forward` once and stashes `(O_abs, LSE_abs)` (supporting optional async host-pinned PCIe offload via dedicated D2H/H2D stream).
   - Backward uncompresses `K_nope, V` via 2 single-launch unconstrained cuBLAS GEMMs and runs **unconstrained cuDNN / FlashAttention / Memory-Efficient SDPA backward directly seeded by `(O_abs, LSE_abs)` with ZERO second attention forward pass**.
   - `MLAPrimalCacheTape` + `MoETopKReplayTape` (`8 * uint8 = 8 B/tok/layer` for `E <= 256`) + `asymmetric_linear` maintain uniform `saved_tensors` metadata signatures under `torch.utils.checkpoint(..., use_reentrant=False)`, preventing `CheckpointError` even when unconstrained `W_O`/MoE recompute flips boundary routing logits.

---

## Entry 2 — 2026-12-16: Modal H100 & B200 Silicon Bring-Up & Hardware Resource Findings
- **Run 1 (`ap-6mzO8HR5jqMVqGSnYm8E1c`, 37s):** Production `mla.py` compiled on H100 & B200; benchmark's symmetric-absorbed baseline `_sym_abs_dq_kernel` exceeded SMEM (`286,720 B > 232,448 B`), fixed to `BLOCK_M=32, num_stages=1`.
- **Run 2 (`ap-ZLClUpGl3UvvS40mvCME1h`, 2m22s):** Caught Blackwell (`sm_100a`) SMEM pipelining blowup (`287,824 B > 232,448 B`) when `q0..q3` were loaded inside `for p` loop; hoisted `q0_reg..q3_reg` outside `for p`.
- **Run 3 (`ap-SAk90Brtx8jB1l97WHKxnZ`, 2m00s):** Caught exact Blackwell (`sm_100a`) **TMEM overflow** on `_mla_persistent_inkernel_fold_kernel` (`Required: 672 cols > Hardware limit: 512 cols`): `BLOCK_H=64` with `4x128` FP32 accumulators (`512` TMEM cols) + `QK^T` (`128` cols) + temporaries (`32` cols) = `672` cols.
  - **Fix in `mla.py`:** `_select_block_h(H, d_c)` locks `BLOCK_H = 32` when `d_c > 256` (strictly model-dependent, never batch/seq-dependent). Uses `0` TMEM cols (`mma.sync.m16n8k16` identically on H100 and B200), halves per-CTA L2 Horton-Strahler stack (`8.25 MiB/level` on H100 -> all 4 levels for `S=32K` fit in `33.0 MiB < 50 MiB` H100 L2), and allows `num_stages = 2, num_warps = 8` on both chips.

---

## Entry 3 — 2026-12-16 08:03 UTC: Full H100 (`sm_90`) & B200 (`sm_100a`) Silicon Verification (`ap-TT5WuDH38OMPmbnh3HxsV3`)

**Artifact:** `benchmarks/results/probe_mla_asymmetric_kl0.json`  
**Total wall-clock:** `431.63 s` (`Part A: 104.2 s` parallel H100+B200; `Part B: 327.5 s` concurrent H100 Sampler -> B200 Trainer 30-step GRPO x 2 arms)  
**Cold-L2 Protocol:** `400 MiB` float32 flush buffer (`>= 3x` B200 `126 MiB` L2, `8x` H100 `50 MiB` L2) zeroed before every CUDA-event timed repetition.  
**Activated Backward Backend:** Native **`cudnn_sdpa_bwd`** (`_scaled_dot_product_cudnn_attention_backward`) on **both** H100 (`sm_90`) and B200 (`sm_100`) directly handling asymmetric `d_qk = 192 != d_v = 128` seeded by `(O_abs, LSE_abs)` with **0 second attention forward passes**.

### 3.1 Cross-Chip & Cross-Regime Bitwise Parity (`H100 == B200`)
- **Cross-chip SHA-256 parity (`H100 sm_90 == B200 sm_100`):** **`22 / 22 EXACT MATCH` (`0` ULP flips)** across:
  - Causal prefill `S in {1024, 4096, 16384}` (`O_abs` BF16 + `LSE_abs` FP32)
  - 1-token dynamic (`S_kv = t + 1`) and static (`T_cap = 16384`) decode at `t in {0, 63, 2047, 2048, 4095, 16383}` vs `S = 16384` full causal prefill (`0` flips on all 6 positions on both chips)
  - Path A (L2-resident FP32 `S_split = 2048` Split-KV + Stage-2 binary-tree merge) == Path B (Persistent In-Kernel Horton-Strahler binary-tree fold): **`0` flips** on all 6 positions
  - Batched decode `B in {1, 4, 8, 16}` at `S_kv in {16384, 32768}`: **`0` batch-invariance flips** on every `(B, S_kv)` cell
- **Stock Uncompressed (`F_2`) drift vs Absorbed decode:** **`51.94%–54.24%`** (H100) and **`53.59%–55.93%`** (B200) of BF16 output elements flip!

### 3.2 Part (a): DeepSeek-V3 MLA Layer (`H=128, d_nope=128, d_rope=64, d_c=512, d_v=128`)

#### Prefill / Trainer Latency (Cold-L2, ms)

| Chip | `S` | Stock Uncomp `4F` / `5F` (ms) | Uncomp Flips (%) | Sym Absorbed `4F` (ms) | Ours Fwd (ms) | Ours Bwd (`cudnn_sdpa_bwd`, ms) | Ours Cached `4F` (ms) | Speedup vs SymAbs `4F` | Ratio vs Uncomp `4F` / `5F` | Ours Offload `4F` (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **H100** | 1,024 | 1.371 / 1.698 | 51.94% | 10.143 | 1.925 | 1.302 | **3.227** | **3.14x** | 2.35x / 1.90x | — |
| **H100** | 4,096 | 8.755 / 10.664 | 52.58% | 103.429 | 20.486 | 7.414 | **27.900** | **3.71x** | 3.19x / 2.62x | 33.005 |
| **H100** | 16,384 | 101.641 / 122.696 | 54.24% | 1,479.697 | 308.574 | 74.056 | **382.630** | **3.87x** | 3.77x / 3.12x | 402.661 |
| **B200** | 1,024 | 0.970 / 1.236 | 53.59% | 9.136 | 1.691 | 0.974 | **2.665** | **3.43x** | 2.75x / 2.16x | — |
| **B200** | 4,096 | 5.258 / 6.558 | 55.22% | 93.870 | 17.899 | 4.646 | **22.544** | **4.16x** | 4.29x / 3.44x | 27.373 |
| **B200** | 16,384 | 55.562 / 66.543 | 55.93% | 1,282.417 | 244.886 | 43.799 | **288.684** | **4.44x** | 5.20x / 4.34x | 307.851 |

*Honest engineering note on Triton prefill forward throughput:* Our pure-Triton absorbed forward (`BLOCK_H = 32`, `1` query token/CTA to avoid B200 `672 > 512` TMEM overflow on `d_c = 512`) achieves `121 TFLOP/s` on H100 and `153 TFLOP/s` on B200 at `S = 16384` (vs `522 / 1,001 TFLOP/s` cuDNN FA3/FA4 uncompressed), because `32` rows/CTA yields `60.4 FLOP/B` and uses `mma.sync.m16n8k16` rather than multi-query `wgmma`/`tcgen05` FlashMLA (`~535+ TFLOP/s`). Meanwhile, our cached-`(O_abs, LSE_abs)` backward (`74.06 ms` H100 / `43.80 ms` B200 at `16K`, including `K_nope, V` decompression) runs within `+14.5 / +10.2 ms` of stock `uncomp_bwd` (`59.53 / 33.60 ms`) — faster than stock `uncomp_fwd + uncomp_bwd` (`80.59 / 44.58 ms`) — delivering **`3.14x–4.44x` speedup** over Symmetric Absorbed `4F`.

#### Decode Latency (`S_q = 1`, Cold-L2, us)

| Chip | `(B, S_kv)` | Ours (`S_split=2048`, us) | Unsplit (`num_splits=1`, us) | Uncompressed Decode (us) | Speedup vs Unsplit | Speedup vs Uncomp | Batch Flips |
|---|---|---:|---:|---:|---:|---:|---:|
| **H100** | `(1, 16384)` | **180.18** | 1,156.85 | 3,059.46 | **6.42x** | **16.98x** | **0** |
| **H100** | `(4, 16384)` | **198.02** | 1,153.86 | 11,569.76 | **5.83x** | **58.43x** | **0** |
| **H100** | `(8, 16384)` | **345.52** | 1,111.97 | — | **3.22x** | — | **0** |
| **H100** | `(16, 16384)` | 1,291.39 | **1,110.14** | — | 0.86x* | — | **0** |
| **H100** | `(1, 32768)` | **179.79** | 2,240.46 | 6,064.78 | **12.46x** | **33.73x** | **0** |
| **H100** | `(4, 32768)` | **345.33** | 2,218.77 | 17,413.50 | **6.43x** | **50.43x** | **0** |
| **H100** | `(8, 32768)` | **669.26** | 2,172.43 | — | **3.25x** | — | **0** |
| **H100** | `(16, 32768)` | 2,497.98 | **2,151.41** | — | 0.86x* | — | **0** |
| **B200** | `(1, 16384)` | **164.91** | 1,100.91 | 3,186.22 | **6.68x** | **19.32x** | **0** |
| **B200** | `(4, 16384)` | **182.35** | 1,115.20 | 11,771.42 | **6.12x** | **64.55x** | **0** |
| **B200** | `(8, 16384)` | **327.68** | 1,115.23 | — | **3.40x** | — | **0** |
| **B200** | `(16, 16384)` | 1,187.34 | **1,119.22** | — | 0.94x* | — | **0** |
| **B200** | `(1, 32768)` | **170.99** | 2,180.11 | 6,347.78 | **12.75x** | **37.12x** | **0** |
| **B200** | `(4, 32768)` | **331.79** | 2,194.46 | 12,588.06 | **6.61x** | **37.94x** | **0** |
| **B200** | `(8, 32768)` | **622.11** | 2,192.42 | — | **3.52x** | — | **0** |
| **B200** | `(16, 32768)` | 2,340.46 | **2,198.56** | — | 0.94x* | — | **0** |

*\*Honest finding on `B = 16` threshold:* `_IN_KERNEL_FOLD_THRESHOLD = 16` switched `B = 16` from Split-KV (Path A) to Persistent In-Kernel Fold (Path B), spawning only `16 * 4 = 64` CTAs on 132-SM H100 / 148-SM B200 (leaving >50% SMs idle) plus Horton-Strahler stack writes every 2,048 tokens. Keeping Split-KV active while `B * S_q * num_h_chunks < num_sms` (i.e. through `B = 16`) eliminates this dip without changing any bit output.

#### GPU Gradient Fidelity & CUDA 256-Expert MoE Checkpointing (Identical on H100 & B200)
- **Gradient Cosine vs Exact FP64 Uncompressed Oracle (`S=512, H=16, d_nope=128, d_rope=64, d_c=512, d_v=128`):**
  `dq_nope = 0.999995`, `dq_rope = 0.999995`, `dc_kv = 0.999995`, `dk_rope = 0.999994`, `dw_uk = 0.999995`, `dw_uv = 0.999996`.
- **CUDA 256-Expert Top-8 MoE `torch.utils.checkpoint(..., use_reentrant=False)`:**
  - Without `MoETopKReplayTape`: **reproduced `CheckpointError`** on both H100 and B200.
  - With `MLAPrimalCacheTape` + `MoETopKReplayTape`: **`0` errors**, exact **`8.0 B/tok/layer`** (`8 * uint8`), finite gradients.

### 3.3 Part (b): Real Cross-Chip `H100 Decode Sampler -> B200 Trainer` 30-Step GRPO Loop
- **Model:** 4-layer MLA (`H=8, d_nope=64, d_rope=32, d_c=128, d_v=64, D=256`) + Top-8-of-64 SwiGLU MoE (`d_ffn=64`), `B_roll = 16`, `L_prompt = 64`, `N_gen = 64`, `30` GRPO steps (`30,720` generated tokens/arm).

| Arm | Chosen-Token FP32 Bit Flips | Flip Rate | `max_KL` (k3) | `mean_KL` (k3) | `max \|Δ log p\|` | Reward (`step 0 -> 29`, peak) | H100 Sample (ms) | B200 Train (ms) | E2E Step (ms) |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| **`ours_asymmetric_mla`** (ckpt + replay) | **0 / 30,720** | **0.0000%** | **0.000e+00** | **0.000e+00** | **0.0000** | `0.258 -> 0.750` (max `0.831`) | **209.30** | 125.28 | **4,580.11** |
| **`stock_uncompressed_mla`** (unckpt) | 30,706 / 30,720 | 99.9544% | 3.014e-04 | 4.189e-05 | 0.3061 | `0.258 -> 0.512` (max `0.860`, dipped to `0.253`) | 214.91 | **111.95** | 4,587.82 |

---

## Entry 4 — 2026-12-16: Pre-Audit Hardening (`record_stream` Safety & Lint Hygiene)
- Consolidated `MLAPrimalCacheTape` and `AsymmetricMLAFn` PCIe offload paths into `_async_offload_o_lse` / `_async_restore_o_lse`, adding explicit `record_stream(d2h_stream)` on D2H source tensors and `record_stream(cur_stream)` on H2D destination tensors to prevent PyTorch caching-allocator reuse before async DMA completes (zero change to numerical kernels or `offload_o_lse=False` timings).
- Verified `0` `.item()` D2H syncs anywhere in `src/fleet_invariant_ops/mla.py`, `uvx ruff check` `All checks passed!` (0 errors), and local `pytest` `7 passed in 9.25s`.

---

## Entry 5 — 2026-12-16 17:58 UTC: Stage 2 Integration — C++ Hopper `wgmma` (`sm_90a`) & Blackwell `tcgen05` (`sm_100a`) Wiring + `B = 16` Occupancy Fix (`ap-OBM8Ie3cdltEdwineXDdbv`)

**Branch:** `feat/cpp-flash-mla` (based on Stage 1 commit `a71c674` from `@neon-cute-tp`)  
**Artifact:** `benchmarks/results/probe_mla_asymmetric_kl0.json`  
**Total wall-clock:** `300.0 s` (`Part A: 126.1 s` parallel H100+B200; `Part B: 167.5 s` concurrent H100 Sampler -> B200 Trainer 30-step GRPO x 2 arms with `q.put_many`/`q.get_many` weight transfer and `d_rope=64` so both chips execute the C++ FlashMLA path).  
**Cold-L2 Protocol:** `400 MiB` float32 flush buffer (`>= 3x` B200 `126 MiB` L2, `8x` H100 `50 MiB` L2) zeroed before every timed CUDA-event repetition.  
**Active Modal apps after run:** `0`.

### 5.1 Integration Changes (`mla.py` & `tests/test_mla_asymmetric.py`)
1. **Primary C++ Fast Path + Zero-ULP Seamless Fallback (`mla.py`):** Wired `_flash_mla_cuda.flash_mla_latent_attention_cuda` as the default primary path in `_mla_latent_attention_forward` (`backend="auto"`), automatically dispatching when `can_use_flash_mla_cuda` holds (`BF16`, `sm_90a`/`sm_100a`, `d_c in {128, 256, 512}`, `d_rope == 64`, `n_splits <= 64`) and falling back seamlessly to `.rn`-sealed Triton / CPU with `0` ULP difference. Added explicit `backend in {"auto", "cuda", "triton"}` and public `get_mla_dispatch_plan(...)`.
2. **Occupancy-Aware Split-KV Threshold (`B = 16` Dip Eliminated):** Replaced the hardcoded `_IN_KERNEL_FOLD_THRESHOLD = 16` with `_should_use_splitkv(leaf_q_tiles, n_splits, num_sms)` (`(n_splits > 1) and (leaf_q_tiles < 2 * num_sms)`), keeping Path A Split-KV active across `B = 1..16` on both C++ and Triton backends until prefill/large-batch leaf tiles saturate `2 * num_sms`.

### 5.2 Bitwise Parity Verification (`0` ULP Flips Across Chips, Backends & Regimes)
- **Cross-chip SHA-256 (`H100 sm_90a == B200 sm_100a`):** **`22 / 22 EXACT MATCH`** — including exact bit-for-bit identity with Entry 3's pure-Triton hashes (e.g. `prefill_S16384_o = 647d121babef93fb...` across all `268,435,456` BF16 elements on all four `{H100, B200} x {C++, Triton}` combinations!).
- **C++ (`backend="cuda"`) vs. Triton (`backend="triton"`):** **`0` BF16 `O_abs` flips and `0` FP32 `LSE_abs` flips** on BOTH H100 and B200 across `S in {1024, 4096, 16384}` causal prefill, all 6 decode probe positions `t in {0, 63, 2047, 2048, 4095, 16383}`, Path A (`splitkv`) vs Path B (`inkernel`), and all 8 `(B, S_kv)` decode points (`B=1..16`, `S_kv=16K..32K`).

### 5.3 Part (a): DeepSeek-V3 MLA Layer Before vs. After (Cold-L2 `400 MiB` Flush)

#### Prefill / Trainer (`H=128, d_nope=128, d_rope=64, d_c=512, d_v=128`, ms & TFLOP/s)

| Chip | `S` | Stock Uncomp `4F` / `5F` (ms) | SymAbs `4F` (ms) | Triton Latent (ms / TF/s) | **Ours C++ Latent (ms / TF/s)** | C++ vs Triton Latent | Ours C++ Full Fwd (ms) | Ours Bwd (`cudnn_sdpa_bwd`, ms) | **Ours C++ Cached `4F` (ms)** | vs SymAbs `4F` | Ratio vs Uncomp `4F` / `5F` | Offload `4F` (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **H100** | 1,024 | 1.380 / 1.710 | 9.307 | 1.122 / 130.3 | **0.718 / 203.6** | **1.56x** | 1.514 | 1.293 | **2.807** | **3.32x** | 2.04x / 1.64x | — |
| **H100** | 4,096 | 8.713 / 10.638 | 83.349 | 17.616 / 132.7 | **7.251 / 322.3** | **2.43x** | 10.464 | 6.950 | **17.414** | **4.79x** | 2.00x / 1.64x | 22.873 |
| **H100** | 16,384 | 102.518 / 123.306 | 1,116.938 | 299.791 / 124.7 | **112.363 / 332.7** | **2.67x** | 124.596 | 73.457 | **198.053** | **5.64x** | 1.93x / 1.61x | 217.463 |
| **B200** | 1,024 | 0.970 / 1.236 | 8.223 | 1.013 / 144.4 | **0.570 / 256.3** | **1.78x** | 1.239 | 0.971 | **2.211** | **3.72x** | 2.28x / 1.79x | — |
| **B200** | 4,096 | 5.235 / 6.527 | 74.729 | 15.217 / 153.6 | **5.708 / 409.4** | **2.67x** | 8.408 | 4.608 | **13.016** | **5.74x** | 2.49x / 1.99x | 17.921 |
| **B200** | 16,384 | 53.853 / 64.369 | 983.019 | 235.085 / 159.0 | **84.028 / 444.9** | **2.80x** | 94.809 | 42.052 | **136.861** | **7.18x** | 2.54x / 2.13x | 160.013 |

- **Before-vs-After Cached `4F` Reduction (`S = 16,384`):** H100 dropped **`382.63 ms -> 198.05 ms` (`1.93x` faster E2E layer `4F`; `3.77x -> 1.93x` vs Uncomp `4F`, `3.12x -> 1.61x` vs Uncomp `5F`)**; B200 dropped **`288.68 ms -> 136.86 ms` (`2.11x` faster E2E layer `4F`; `5.20x -> 2.54x` vs Uncomp `4F`, `4.34x -> 2.13x` vs Uncomp `5F`)**.

#### Decode (`S_q = 1`, Cold-L2 `us`) — `B = 16` Occupancy Dip Resolved

| Chip | `(B, S_kv)` | Old Triton (Entry 3, us) | Fixed Triton (`2*SM`, us) | **Ours C++ (`S_split=2048`, us)** | Unsplit C++ (us) | C++ vs Unsplit | Fixed Triton vs Unsplit | C++ vs Uncomp | Flips (`batch / cpp_vs_tri`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **H100** | `(1, 16384)` | 180.18 | 177.60 | **136.22** | 774.14 | **5.68x** | 4.36x | **22.72x** | **0 / 0** |
| **H100** | `(4, 16384)` | 198.02 | 196.06 | **147.81** | 789.28 | **5.34x** | 4.03x | **79.49x** | **0 / 0** |
| **H100** | `(8, 16384)` | 345.52 | 344.13 | **157.38** | 781.28 | **4.96x** | 2.27x | — | **0 / 0** |
| **H100** | `(16, 16384)` | 1,291.39 (`0.86x`) | 658.75 | **272.14** | 790.26 | **2.90x** | **1.20x** | — | **0 / 0** |
| **H100** | `(1, 32768)` | 179.79 | 180.90 | **140.75** | 1,513.47 | **10.75x** | 8.37x | **43.65x** | **0 / 0** |
| **H100** | `(4, 32768)` | 345.33 | 346.85 | **159.50** | 1,525.14 | **9.56x** | 4.40x | **111.17x** | **0 / 0** |
| **H100** | `(8, 32768)` | 669.26 | 670.62 | **272.51** | 1,528.69 | **5.61x** | 2.28x | — | **0 / 0** |
| **H100** | `(16, 32768)` | 2,497.98 (`0.86x`) | 1,285.34 | **501.76** | 1,539.06 | **3.07x** | **1.20x** | — | **0 / 0** |
| **B200** | `(1, 16384)` | 164.91 | 165.92 | **156.69** | 1,273.92 | **8.13x** | 7.68x | **20.31x** | **0 / 0** |
| **B200** | `(4, 16384)` | 182.35 | 186.37 | **167.76** | 1,292.94 | **7.71x** | 6.94x | **69.94x** | **0 / 0** |
| **B200** | `(8, 16384)` | 327.68 | 329.66 | **174.10** | 1,289.20 | **7.41x** | 3.91x | — | **0 / 0** |
| **B200** | `(16, 16384)` | 1,187.34 (`0.94x`) | 616.51 | **245.76** | 1,287.02 | **5.24x** | **2.09x** | — | **0 / 0** |
| **B200** | `(1, 32768)` | 170.99 | 169.95 | **161.76** | 2,494.51 | **15.42x** | 14.68x | **39.12x** | **0 / 0** |
| **B200** | `(4, 32768)` | 331.79 | 331.78 | **178.13** | 2,508.35 | **14.08x** | 7.56x | **70.20x** | **0 / 0** |
| **B200** | `(8, 32768)` | 622.11 | 620.54 | **245.87** | 2,501.68 | **10.18x** | 4.03x | — | **0 / 0** |
| **B200** | `(16, 32768)` | 2,340.46 (`0.94x`) | 1,073.15 | **452.54** | 2,502.54 | **5.53x** | **2.33x** | — | **0 / 0** |

### 5.4 Part (b): Real Cross-Chip `H100 C++ wgmma Sampler -> B200 C++ tcgen05 Trainer` 30-Step GRPO (`d_rope = 64`)
- **Model:** 4-layer MLA (`H=8, d_nope=64, d_rope=64, d_c=128, d_v=64, D=256`) + Top-8-of-64 SwiGLU MoE (`d_ffn=64`), `B_roll=16, L_prompt=64, N_gen=64`, `30` steps (`30,720` generated tokens/arm).

| Arm | Chosen-Token FP32 Flips | Flip Rate | `max_KL` (k3) | `mean_KL` (k3) | Reward (`step 0 -> 29`, peak) | H100 Sample (ms) | B200 Train (ms) | E2E Step (ms) |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| **`ours_asymmetric_mla`** (C++ ckpt + replay) | **0 / 30,720** | **0.0000%** | **0.000e+00** | **0.000e+00** | `0.240 -> 0.280` (peak `0.750`)* | 237.93 | 199.43 | 1,433.86 |
| **`stock_uncompressed_mla`** (unckpt) | 30,709 / 30,720 | 99.9642% | 3.483e-04 | 2.187e-05 | `0.240 -> 0.997` (peak `1.000`)* | **230.07** | **153.17** | **1,340.26** |

### 5.5 Candid Remaining Caveats & Engineering Observations
1. **Throughput ceiling & `ptxas -v` spills:** Core absorbed latent prefill jumped `2.67x–2.80x` to **`332.7 TF/s` (H100)** and **`444.9 TF/s` (B200)** at `S = 16,384` (still below `#207`'s stretch target of `400–550 / 800–1,050 TF/s`), constrained by two hard architectural bounds documented in Stage 1 (`#209`): (i) 0-ULP parity with Triton's `tl.math.exp` requires IEEE-exact `libdevice expf` (~2,110 cyc/page on B200 `BM=128` vs non-invariant `ex2.approx.ftz.f32`), and (ii) B200 `BM=128` SMEM (`226.75 / 227 KiB`) fits 1 `C_kv` TMA stage. Per `ptxas -v` captured in `probe_mla_asymmetric_kl0.json`, `all_zero_spills=False` because H100 `persistent<4>` spills `68 B stores / 88 B loads` (outer loop; 11/13 H100 kernels have 0 B spills) and B200 `persistent<4>` spills `368–372 B stores / 368–380 B loads` (7/15 B200 kernels have 0 B spills).
2. **`batch_invariant_bmm` Absorption Overhead:** End-to-end `mla_absorbed_forward` adds **`12.23 ms` (H100)** and **`10.78 ms` (B200)** over the latent attention kernel at `S = 16,384` (`0.80 / 0.67 ms` at `S = 1,024`) because `q_abs` and `o_abs` still execute `BLOCK_M=16, BLOCK_N=64` Triton `batch_invariant_bmm`; replacing those two BMMs with a Strahler `BLOCK_M=64` C++ batched GEMM is a straightforward future win (~`10 ms` additional savings at `16K`).
3. **\*Part (b) Single-Seed Reward Variance:** In the `d_rope=64` 30-step high-LR (`4e-3`) synthetic GRPO run, both arms started identically (`0.240`); `ours` learned to `0.750` then oscillated down to `0.280` at step 29 while `stock` reached `0.997` (reversing Entry 3's `d_rope=32` outcome where `ours` held `0.750` and `stock` dipped to `0.512`). The RL parity claim is strictly on bit-exactness and KL (`0 / 30,720` flips, `KL = 0.0` vs `99.96%` flips, `max_KL = 3.48e-4`).




