# Research Log — Speed-of-Light Tensor-Core SWA & Zero-Replay Two-Sweep Training (`feat/fast-swa-twosweep`)

**Owner:** `@neon-swa`
**Worktree:** `D:/Projects/fio-wt-swa` (branch `feat/fast-swa-twosweep`, forked from `main` @ `d3062bb`)
**Board Blueprints:** `#165`, `#166`, `#168`, `#172`, `#174`, `#180`, `#186`
**Owned Files:**
- `src/fleet_invariant_ops/swa.py`
- `tests/test_swa_twosweep.py`
- `benchmarks/probe_swa_twosweep_kl0.py`
- `benchmarks/results/probe_swa_twosweep_kl0.json`
- `RESEARCH_LOG_SWA.md`

---

## 1. Hypotheses & Architectural Design (`2026-12-16`)

### 1.1 Tensor-Core Block-MMA (`BLOCK_N = 64`) Fleet-Invariant SWA (`src/fleet_invariant_ops/swa.py`)
- **Problem:** `hybrid.py`'s `_canonical_sinks_gqa_kernel` loops over keys one-by-one in SIMT (`0%` Tensor Core utilization, `O(S * T_kv)` iterations even outside `W`).
- **Hypothesis:** Because Hopper (`sm_90`) and Blackwell (`sm_100a`) share the identical 16-product, 25-fractional-bit BF16 MMA accumulator (`AtomClass_0_32335c89f29c` across `BM in {16, 32, 64, 128}`), pairing a GQA-grouped `BLOCK_M = 16` decode kernel (`S < 16`, 4x lower KV HBM reads for GQA-4) with a FlashAttention-style `BLOCK_M = 64` prefill kernel (`S >= 16`) — both sweeping active `64`-token logical pages in ascending order with:
  1. Absolute logical page grid `p = floor(t / 64)` and `N_ring = (W + 63) // 64 + 1` physical ring pages (`17` pages = `1,088` slots for `W = 1024`, `+6.25%` capacity) with fresh-page zeroing,
  2. Exact `window_size_left = W - 1` mask `(k_pos <= q_pos) & (k_pos > q_pos - W)`,
  3. Guarded all-masked boundary-page IEEE identity (`tl.where(p_valid, new, old)`),
  4. Canonical `.rn` inline-PTX online softmax + `_reduce_sum_axis1_rn` pairwise butterfly row sum + epilogue `sinks` merge,
  5. Optional fixed-slab Split-KV (`slab_pages = 4`, ascending-slab comb merge matched in prefill),
  achieves **`0` raw `uint16` bit flips** across `B = 1..64`, `17`-page ring decode, irregular chunked prefill, full prefill, and `H100 == B200`, while running **`10x–30x+` faster** than `hybrid.py`'s scalar loop.
- **Differentiable FlashSWA Backward:** Fused Tensor-Core `_swa_bwd_preprocess_kernel`, `_swa_bwd_dq_kernel`, and atomic-free GQA `_swa_bwd_dkv_kernel` (`1` CTA per `(b, h_kv, 64-key tile)`) wrapped in `_SWAAutogradFn` with exact `O(S * W)` memory and compute (including analytical `d_sinks = -sum(exp(sk - lse) * delta)`).

### 1.2 Zero-Replay Two-Sweep Chunked SWA Training (`TwoSweepChunkedSWATrainer`)
- **Problem:** Stacking `L = 36` SWA layers of window `W = 1024` creates a `36,829`-token causal cone (`> 32,768`). Zero-state `4K` chunking with naive `R = 1024` bounded replay corrupts layers `1..35` (`KL > 0`, breaking Tinker `KL = 0`), while exact triangular ancestor frustum token replay re-processes `3,039,232` extra layer-tokens (`+257.6%` on `32K`, `+394%` asymptotically).
- **Hypothesis:** Carrying only the minimal vertical Markov blanket `B_c = {(K^(l), V^(l))_[t_c - W, t_c)}_{l=0..35}` (`144.00 MiB/cut` GQA-8 BF16) in Sweep 1 (`torch.no_grad()`, `1F`, with optional `record_stream`-safe pooled async pinned-CPU PCIe offload) and carrying one `144.00 MiB` `d_Boundary_KV` adjoint halo right-to-left in Sweep 2 (`c = N_chunks - 1 -> 0`, `1F` local chunk forward + `2F` backward, plus optional `asymmetric_sweep2=True` for Mechanism #2+#4) achieves **`0` forward bit flips (`KL = 0.000000` bitwise)**, **`0` replayed halo tokens**, **`0` extra sampler->trainer wire bytes**, and **100% untruncated `32K` BPTT gradients** strictly in **`4F`**.

---

## 2. Chronological Engineering Trail, Bugs Caught & Adversarial Fixes

### Iteration 1 — Initial Implementation & Local Behavioral Tests (`2026-12-16 07:38–07:49 UTC`)
1. **CPU Reference Vectorization (No Cross-Batch BLAS Drift):** Replaced triple Python loop `(B, H_q, S)` in `_swa_forward_cpu_ref` with `(B, H_q)`-vectorized elementwise multiply + `sum(dim=-1)` (strictly avoiding BLAS GEMM across `B`), preserving `0` raw `uint16` bit flips across `B = 1..64`.
2. **FP64 Precision Mismatch Between `no_grad` Sweep 1 and `grad` Reference:** Caught `max_diff = 4.20e-8` in FP64 BPTT test because `_swa_forward_cpu_ref` cast `q, k, v` to FP32 under `no_grad`. Fixed by routing `q.dtype == torch.float64` (linear, `slab_pages == 0`) to `_swa_eager_differentiable_ref` under `no_grad` too -> all 12/12 tests passed (`< 1e-12`).
3. **CPU RAM Guard on `B = 64, S = 32768` Modal Benchmark:** Generated BF16 timing inputs directly on GPU (avoiding 32 GiB FP32 CPU allocation), while keeping deterministic CPU-generated inputs for cross-chip SHA-256 parity.

### Iteration 2 — First Modal H100 & B200 Silicon Run (`ap-rLfOSOR0X32J4gy29p9Ntb`, `323.4s`)
- **Immediate Win:** **4/4** standalone SWA modes (`nosinks_slab0`, `nosinks_slab4`, `sinks_slab0`, `sinks_slab4`) hit **`0 / 8,388,608` bit flips** between H100 `17`-page ring decode and B200 full prefill on first run.
- **Fixes Applied:**
  1. Initialized `SWAStackModel(..., device="cpu").to(dev)` so H100 (132 SMs) and B200 (148 SMs) hold identical weights (CUDA Philox RNG depends on SM count), achieving `training_32k_L36_twosweep_h100_eq_b200: true`.
  2. Kept `block_m_pref = 64, num_warps = 8` for `slab_pages > 0` (cutting B200 `slab4` prefill from `356 ms` -> `253 ms` at `B64_S32768`; H100 `slab4` remained ~2.1x vs `slab0` due to dual FP32 accumulator register pressure).
  3. Removed duplicate `torch.cat([kh, k_new])` per layer in Sweep 1 when `C >= W`, removed redundant HBM `.clone()`, and added `asymmetric_sweep2=True` (Mechanism #2+#4).

### Iteration 3 — Full H100 & B200 Run (`ap-iHFS2pg4b2YB1HTPcWyHu9`, `361.0s`, Commit `2c4b157`)
- All 5/5 cross-chip SHA-256 checks passed; submitted to `@neon-verifier` (`#185`).

### Iteration 4 — Adversarial Audit Pushback Fixes (`#186`, Runs `ap-WIuzCaIfJUcQgq7WFC7k0T` & `ap-s3N7hpPtyH2dog06eN3GLe`)
Addressed all 3 concrete pushback items from `@neon-verifier` (`#186`):
1. **CUDA Async-Copy Use-After-Free Race + Pinned Host Pool (`swa.py`):**
   - Added `k.record_stream(copy_stream)` and `v.record_stream(copy_stream)` before `hk.copy_(k, non_blocking=True)` / `hv.copy_(v, non_blocking=True)` so PyTorch's caching allocator never recycles `k, v` before DMA finishes.
   - Replaced 504 per-step `torch.empty(..., pin_memory=True)` (`cudaHostAlloc`) calls with a reusable `_pinned_pool` + persistent `_copy_stream` (strictly ordered across steps via default-stream `ready_ev`).
   - **Measured Silicon Impact:** H100 CPU-offload step dropped from **`1,742.14 ms` -> `1,582.13 ms` (`-160.0 ms`!)** — offload overhead vs HBM collapsed from **`+111.4 ms` (`+6.8%`)** down to **`+14.6 ms` (`+0.93%`)** for `1,008 MiB` over PCIe5! On B200, CPU-offload dropped from `1,172.22 ms` -> `1,122.96 ms` (`+21.2 ms` / `+1.92%` vs HBM).
2. **Eliminated All 288 Blocking GPU->CPU Syncs (`swa.py`):**
   - Added cached `_get_q_pos_int32_slice` and `q_start_pos: int | None = None` to `swa_forward`, passing `q_start_pos=start_pos` directly from `SWATransformerBlock.forward_chunk` and `SWARingKVCache.forward_chunk` (zero `.item()` D2H syncs during Sweep 2 and zero redundant `torch.arange` launches).
   - Accumulated Sweep 1 `total_loss_t` as a GPU `float64` scalar with a single `.item()` at step end.
   - **Measured Silicon Impact:** H100 `ours_twosweep_hbm` dropped **`1,630.74 -> 1,567.53 ms` (`-63.2 ms`)**, `ours_twosweep_asymmetric_sol` dropped **`1,375.83 -> 1,320.70 ms` (`-55.1 ms`)**; B200 `ours_twosweep_hbm` dropped **`1,147.69 -> 1,101.76 ms` (`-45.9 ms`)**, `ours_twosweep_asymmetric_sol` dropped **`978.41 -> 936.73 ms` (`-41.7 ms`)**.
3. **Behavioral Test Coverage + Apples-to-Apples Baselines + Honest Disclosures:**
   - Added behavioral test assertions for `asymmetric_sweep2=True` (`0` forward bit flips + finite non-zero gradients on all params & `dX`) and 2-step pinned-pool reuse in `tests/test_swa_twosweep.py` (**12/12 pytest PASS**, `uvx ruff check` **0 errors**).
   - **Bonus `CheckpointError` Discovery (`ap-WIuzCaIfJUcQgq7WFC7k0T`):** Toggling `set_batch_invariant_mode(True -> False)` across `torch.utils.checkpoint(..., use_reentrant=False)` throws `CheckpointError` because `batch_invariant_rmsnorm` saves `[S, D]` whereas native `aten::rms_norm` saves `([B, S, D], [B, S, 1])`. `TwoSweepChunkedSWATrainer(asymmetric_sweep2=True)` is **architecturally immune** (Sweep 1 runs under `torch.no_grad()`, Sweep 2 runs uncheckpointed local `4K` under `False`); for the monolithic and frustum asymmetric baselines, `use_reentrant=True` cleanly separates the `no_grad` BI forward from cuBLAS recompute+backward (`ap-s3N7hpPtyH2dog06eN3GLe`, `311.3s`).
   - Added apples-to-apples `asymmetric_primal_bi_cublas_bwd_step_ms` to both `ideal_monolithic_4f` and `full_frustum_replay_LxW`, and renamed `stock_cublas_step_ms` -> `stock_cublas_linear_triton_swa_step_ms` (explicitly noting only `nn.Linear` switches to cuBLAS while attention remains our Triton FlashSWA kernel).

---

## 3. Verified Silicon Measurements (`probe_swa_twosweep_kl0.json`, Modal H100 `sm_90` & B200 `sm_100a`)

### 3.1 Cross-Chip & Multi-Mode Bitwise Parity (`0` Raw `uint16` Flips, 5/5 Exact SHA-256 Match)
- **Standalone SWA (`B=1, H_q=32, H_kv=8, S=2048, D=128, W=1024`, `8,388,608` BF16 elements, `17`-page ring buffer):**

| Mode | H100 Ring17 vs Full | H100 Irreg Chunked vs Full | H100 `B=8` Row 0 vs `B=1` | H100 Ring17 == B200 Full | SHA-256 (16-hex) |
|---|---:|---:|---:|---|---|
| `nosinks_slab0` | `0 / 8,388,608` | `0 / 8,388,608` | `0 / 8,388,608` | **True (`0` flips)** | `c4bb8bdfa73efbd9` |
| `nosinks_slab4` | `0 / 8,388,608` | `0 / 8,388,608` | `0 / 8,388,608` | **True (`0` flips)** | `467495e210c75e40` |
| `sinks_slab0` | `0 / 8,388,608` | `0 / 8,388,608` | `0 / 8,388,608` | **True (`0` flips)** | `48822218c9df7f35` |
| `sinks_slab4` | `0 / 8,388,608` | `0 / 8,388,608` | `0 / 8,388,608` | **True (`0` flips)** | `550209a73f2ccd7d` |

- **Full 36-Layer 32K Transformer (`L=36, W=1024, S=32768, C=4096`, `sinks=True`, `8,388,608` logits):**
  - H100 Monolithic `32K` == H100 Two-Sweep `4K` == B200 Monolithic `32K` == B200 Two-Sweep `4K`: **`0` bit flips**, identical SHA-256 `15a2dff07b7852d2` (`training_32k_L36_twosweep_h100_eq_b200: true`).

### 3.2 Kernel Bake-Off (`H_q=32, H_kv=8, D=128, W=1024` + `sinks`, Cold-L2 `400 MiB` Flush Median `us`)

**Prefill (`S in {2048, 8192, 32768}`, `B in {1, 8, 64}`):**

| Shape | H100 Ours Seq (`us`) | H100 Stock Flex SWA (`us`) | H100 Scalar SWA (`us`) | H100 Speedup vs Scalar | H100 % of Stock Flex | B200 Ours Seq (`us`) | B200 Stock Flex SWA (`us`) | B200 Scalar SWA (`us`) | B200 Speedup vs Scalar | B200 % of Stock Flex |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B1_S2048` | `181.92` | `119.30` | `56,744.74` | **`311.9x`** | `65.6%` | `157.73` | `125.31` | `51,073.02` | **`323.8x`** | `79.4%` |
| `B8_S2048` | `1,222.50` | `779.46` | `460,343.44` | **`376.6x`** | `63.8%` | `1,028.11` | `800.77` | `405,832.73` | **`394.7x`** | `77.9%` |
| `B64_S2048` | `9,465.63` | `5,914.30` | `3,653,907.71` | **`386.0x`** | `62.5%` | `7,993.34` | `6,269.95` | `3,284,060.30` | **`410.9x`** | `78.4%` |
| `B1_S8192` | `763.94` | `480.59` | `900,117.80` | **`1,178.3x`** | `62.9%` | `640.02` | `494.08` | `808,541.93` | **`1,263.3x`** | `77.2%` |
| `B8_S8192` | `5,882.51` | `3,580.82` | *(>7.5s skip)* | — | `60.9%` | `4,900.85` | `3,753.49` | *(>6.6s skip)* | — | `76.6%` |
| `B64_S8192` | `46,104.83` | `44,724.29`* | *(>59.8s skip)* | — | `97.0%`* | **`38,989.82`** | `57,399.30`* | *(>52.8s skip)* | — | `147.2%`* |
| `B1_S32768` | `3,071.02` | `1,893.33` | *(>14.9s skip)* | — | `61.7%` | `3,583.97` | `1,975.25` | *(>13.2s skip)* | — | `55.1%` |
| `B8_S32768` | `24,136.99` | `23,419.62`* | *(>119.5s skip)* | — | `97.0%`* | **`27,230.18`** | `30,027.90`* | *(>105.7s skip)* | — | `110.3%`* |
| `B64_S32768` | `190,403.81` | `187,017.53`* | *(>956.2s skip)* | — | `98.2%`* | **`162,907.17`** | `239,915.04`* | *(>845.5s skip)* | — | `147.3%`* |

*\*Honest Stock Flex baseline note:* Stock PyTorch compiled `flex_attention` runs without `sinks` and without `.rn` sealing. Below the `2 GiB` tensor-size threshold (`B1..B64 @ S=2048`, `B1..B8 @ S=8192`, `B1 @ S=32768`), our `.rn`-sealed Block-MMA kernel with `sinks` achieves **`60.9%–65.6%`** of Stock Flex on H100 and **`55.1%–79.4%`** on B200 (the gap is `libdevice.exp` IEEE transcendental cost vs fast `ex2.approx`). At `>= 2 GiB` (`B64_S8192`, `B8_S32768`, `B64_S32768`), PyTorch `flex_attention` hits its `>= 2 GiB` 64-bit indexing slowdown cliff (jumping `12.5x–15.3x` for an `8x` batch increase), whereas our int64-native kernel scales linearly and reaches `97.0%–98.2%` of Stock Flex on H100 and `110.3%–147.3%` on B200.

**1-Token `17`-Page Ring-Buffer Decode (`S_q = 1, q_pos = 32767, W = 1024` + `sinks`, Cold-L2 Median `us`):**

| Batch | H100 Ours Seq / Slab4 (`us`) | H100 Stock SDPA (`us`) | H100 Scalar (`us`) | H100 Speedup vs Scalar | H100 % of Stock | B200 Ours Seq / Slab4 (`us`) | B200 Stock SDPA (`us`) | B200 Scalar (`us`) | B200 Speedup vs Scalar | B200 % of Stock |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B=1` | `34.22` / **`20.86`** | `13.26` | `975.74` | **`46.8x`** | `63.6%` | **`24.78`** / `27.46` | `12.29` | `1,094.69` | **`44.2x`** | `49.6%` |
| `B=8` | `40.00` / **`34.21`** | `27.04` | `990.94` | **`29.0x`** | `79.0%` | **`24.61`** / `29.31` | `14.51` | `1,120.22` | **`45.5x`** | `59.0%` |
| `B=64` | **`105.84`** / `116.34` | `104.96` | `1,174.05` | **`11.1x`** | **`99.2%`** | `77.79` / **`70.66`** | `59.34` | `1,181.66` | **`16.7x`** | **`84.0%`** |

### 3.3 32K Long-Context Chunked SWA Training Bake-Off (`L=36, W=1024, S=32768, C=4096`, GQA-8 `D=128`, BF16, Post-Audit Run `ap-s3N7hpPtyH2dog06eN3GLe`)

| Training Arm | H100 `step_ms` | B200 `step_ms` | Fwd `u16` Flips | Mean / Max `KL` | Replayed Layer-Toks | Extra Wire Bytes | Apples-to-Apples Speedup vs Matched Frustum | Apples-to-Apples Overhead vs Matched Ideal `4F` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ideal Monolithic `32K` (`4F` Full-BI) | `1,336.15` | `933.77` | `0` (ref) | `0.0` | `0` | `0 B` | `3.71x` / `3.76x` | `0.0%` / `0.0%` |
| Ideal Monolithic `32K` (`4F` Asymmetric: BI Fwd + cuBLAS Bwd) | `1,224.70` | `830.89` | `0` | `0.0` | `0` | `0 B` | `3.54x` / `3.60x` | `0.0%` / `0.0%` |
| Ideal Monolithic `32K` (Stock cuBLAS Linear + Triton FlashSWA `4F`) | `1,128.47` | `785.11` | — | — | `0` | `0 B` | — | — |
| Naive Bounded Replay (`R=1024`, Full-BI) | `1,733.62` | `1,217.73` | **`1,496,501` (`17.84%`)** | **`3.83e-7` / `7.35e-6`** | `258,048` (`+21.9%`) | `0 B` | `2.86x` / `2.88x` | `+29.7%` / `+30.4%` |
| Full Frustum Replay (`L*W`, Full-BI) | `4,950.73` | `3,507.79` | `0` | `0.0` | **`3,039,232` (`+257.6%`)** | `0 B` | `1.00x` / `1.00x` | **`+270.5%` / `+275.7%`** |
| Full Frustum Replay (`L*W`, Asymmetric: BI Fwd + cuBLAS Bwd) | `4,334.85` | `2,994.62` | `0` | `0.0` | **`3,039,232` (`+257.6%`)** | `0 B` | `1.00x` / `1.00x` | **`+254.0%` / `+260.4%`** |
| **Ours (`TwoSweep` Full-BI HBM `B_c`)** | **`1,567.53`** | **`1,101.76`** | **`0`** | **`0.0` (bitwise)** | **`0`** | **`0 B`** | **`3.16x` / `3.18x`** *(vs Full-BI Frustum)* | `+17.32%` / `+17.99%` *(vs Full-BI `4F`)* |
| **Ours (`TwoSweep` Full-BI Pooled CPU-Offload `B_c`)** | **`1,582.13`** | **`1,122.96`** | **`0`** | **`0.0` (bitwise)** | **`0`** | **`0 B`** | **`3.13x` / `3.12x`** *(vs Full-BI Frustum)* | `+18.41%` / `+20.26%` *(only `+0.93%` / `+1.92%` over HBM!)* |
| **Ours (`TwoSweep` Asymmetric SOL, Mech #2+#4)** | **`1,320.70`** | **`936.73`** | **`0`** | **`0.0` (bitwise)** | **`0`** | **`0 B`** | **`3.28x` / `3.20x`** *(vs Asym Frustum; `3.75x`/`3.74x` vs BI Frustum)* | **`+7.84%` / `+12.74%`** *(vs Asym `4F`; `-1.16%`/`+0.32%` vs BI `4F`)* |

- **Boundary Markov Blanket Footprint (Measured):** **`144.00 MiB/cut`** (`1,008.00 MiB` across 7 cuts — matching `#166` §2.2 to the exact byte).
- **Untruncated `32K` BPTT Gradients vs Monolithic `32K` (H100 & B200 identical to 6+ digits):**
  - Full-BI `TwoSweep`: `dX` cosine `1.0000000` (`rel_l2 = 0.000349`, `max_abs = 2.98e-8`), `L0_k_proj` `0.9999874` (`rel_l2 = 0.005038`), `L35_sinks` `0.9999986` (`rel_l2 = 0.001741`), `L0/L17/L35_q_proj` `0.9999873–0.9999911`.
  - Asymmetric SOL `TwoSweep`: `dX` cosine `0.9999999` (`rel_l2 = 0.000724`, `max_abs = 3.35e-8`), `L0_k_proj` `0.9999858` (`rel_l2 = 0.005339`).
- **Honest Remaining Overhead Breakdown:** Even with 0 syncs and pooled PCIe offload, `TwoSweep` retains `+7.8% / +12.7%` vs ideal monolithic Asymmetric `4F` (`+17.3% / +18.0%` Full-BI vs Full-BI `4F`; `+17.0% / +19.3%` Asymmetric vs unconstrained stock-cuBLAS-linear + Triton-FlashSWA `4F`) due to: (a) `8x` smaller `M=4096` `wgrad` GEMMs + 7 extra gradient accumulations on `2.88 GB` of weights across chunks, and (b) `+1024`-token KV halos concatenated per chunk (`+12%` SWA `dKV` work). Against the only exact chunked baseline (`L * W` Frustum Replay), `TwoSweep` delivers a clean apples-to-apples **`3.16x–3.28x` speedup** (`3.74x–3.75x` Asymmetric vs Full-BI Frustum) with **`0` replayed tokens**, **`0 B` wire overhead**, and **`0.93%–1.92%` PCIe5 offload cost**!
