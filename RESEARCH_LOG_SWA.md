# Research Log — Speed-of-Light Tensor-Core SWA & Zero-Replay Two-Sweep Training (`feat/fast-swa-twosweep`)

**Owner:** `@neon-swa`
**Worktree:** `D:/Projects/fio-wt-swa` (branch `feat/fast-swa-twosweep`, forked from `main` @ `d3062bb`)
**Board Blueprints:** `#165`, `#166`, `#168`, `#172`, `#174`, `#180`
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
  will achieve **`0` raw `uint16` bit flips** across `B = 1..64`, `17`-page ring decode, irregular chunked prefill, full prefill, and `H100 == B200`, while running **`10x–30x+` faster** than `hybrid.py`'s scalar loop.
- **Differentiable FlashSWA Backward:** Fused Tensor-Core `_swa_bwd_preprocess_kernel`, `_swa_bwd_dq_kernel`, and atomic-free GQA `_swa_bwd_dkv_kernel` (`1` CTA per `(b, h_kv, 64-key tile)`) wrapped in `_SWAAutogradFn` with exact `O(S * W)` memory and compute (including analytical `d_sinks = -sum(exp(sk - lse) * delta)`).

### 1.2 Zero-Replay Two-Sweep Chunked SWA Training (`TwoSweepChunkedSWATrainer`)
- **Problem:** Stacking `L = 36` SWA layers of window `W = 1024` creates a `36,829`-token causal cone (`> 32,768`). Zero-state `4K` chunking with naive `R = 1024` bounded replay corrupts layers `1..35` (`KL > 0`, breaking Tinker `KL = 0`), while exact triangular ancestor frustum token replay re-processes `3,039,232` extra layer-tokens (`+257.6%` on `32K`, `+394%` asymptotically).
- **Hypothesis:** Carrying only the minimal vertical Markov blanket `B_c = {(K^(l), V^(l))_[t_c - W, t_c)}_{l=0..35}` (`144.00 MiB/cut` GQA-8 BF16) in Sweep 1 (`torch.no_grad()`, `1F`, with optional async pinned-CPU PCIe offload) and carrying one `144.00 MiB` `d_Boundary_KV` adjoint halo right-to-left in Sweep 2 (`c = N_chunks - 1 -> 0`, `1F` local chunk forward + `2F` backward, plus optional `asymmetric_sweep2=True` for Mechanism #2+#4) achieves:
  - **`0` forward bit flips (`KL = 0.000000` bitwise)** vs monolithic `32K` rollout,
  - **`0` replayed halo tokens** and **`0` extra sampler->trainer wire bytes**,
  - **100% untruncated `32K` BPTT gradients** strictly in **`4F`**.

---

## 2. Chronological Engineering Trail, Bugs Caught & Tuning Iterations

### Iteration 1 — Initial Implementation & Local Behavioral Tests (`2026-12-16 07:38–07:49 UTC`)
1. **CPU Reference Vectorization (No Cross-Batch BLAS Drift):**
   - Initial triple-loop `(B, H_q, S)` in `_swa_forward_cpu_ref` exceeded 40s on local CPU at `B=64, S=192`.
   - Replaced with `(B, H_q)`-vectorized elementwise multiply + `sum(dim=-1)` (strictly avoiding CPU BLAS GEMM across `B`), cutting runtime while preserving `0` raw `uint16` bit flips across `B = 1..64`.
2. **Bug Caught by Test — FP64 Cast Mismatch Between `no_grad` Sweep 1 and `grad` Monolithic Reference:**
   - First pytest run hit `9 passed, 3 failed` on `test_twosweep_exact_forward_and_untruncated_bptt_gradients_fp64`: `max_diff = 4.20e-8` (FP32 precision floor) because `_swa_forward_cpu_ref` cast `q, k, v` to `.float()` during `no_grad` Sweep 1 while `_swa_eager_differentiable_ref` stayed in `float64`.
   - **Fix:** Route `q.dtype == torch.float64` (linear, `slab_pages == 0`) to `_swa_eager_differentiable_ref` under `no_grad` too. All **12/12** behavioral tests passed (`< 1e-12` FP64 forward, `dX`, and parameter gradients across `C == W`, `C < W` multi-chunk adjoint overflow, and non-divisible `S = 300`, plus BF16 `0` bit flips `KL = 0.0`).
3. **CPU RAM Guard on `B = 64, S = 32768` Modal Benchmark:**
   - Avoided allocating 32 GiB FP32 CPU tensors in the timing loop by generating BF16 timing inputs directly on GPU while keeping deterministic CPU-generated inputs for the `S = 2048` cross-chip SHA-256 parity suite.

### Iteration 2 — First Modal H100 & B200 Silicon Run (`ap-rLfOSOR0X32J4gy29p9Ntb`, `323.4s`)
- **Immediate Win:** **4/4** standalone SWA modes (`nosinks_slab0`, `nosinks_slab4`, `sinks_slab0`, `sinks_slab4`) hit **`0 / 8,388,608` bit flips** between H100 `17`-page ring decode and B200 full prefill on the very first run!
- **Three Diagnostics Identified & Fixed:**
  1. `training_32k_L36_twosweep_h100_eq_b200` returned `false` (even though H100 Two-Sweep == H100 Monolithic and B200 Two-Sweep == B200 Monolithic both had `0` flips!) because `SWAStackModel(..., device=dev)` used CUDA Philox RNG whose initialization depends on SM count (`132` on H100 vs `148` on B200). **Fix:** initialize `SWAStackModel(..., device="cpu").to(dev)`.
  2. `ours_block_mma_slab4_us` was ~2x slower than `slab0` in prefill because `block_m_pref` dropped from `64` to `32` (doubling K/V HBM reads). **Fix:** keep `block_m_pref = 64` with `num_warps = 8` for `slab_pages > 0` (cut B200 `slab4` prefill from `356 ms` -> `253 ms` at `B64_S32768` and `301 us` -> `219 us` at `B1_S2048`; H100 `slab4` remained ~2x vs `slab0` due to dual FP32 accumulator register pressure — documented honestly).
  3. `ours_twosweep_hbm` ran `+20.7%` vs `ideal_monolithic_4f` (`1,618.9 ms` vs `1,341.1 ms` on H100) due to: (a) duplicate `torch.cat([kh, k_new])` per layer in Sweep 1 even when `C >= W`, (b) redundant `.clone()` in HBM snapshot/restore, and (c) running all `3F` backward GEMMs through `batch_invariant_mm` at `8x` smaller `M = 4096` chunks. **Fix:** eliminated duplicate concat & redundant HBM clones, added `asymmetric_sweep2=True` (Mechanism #2+#4: Sweep 1 `set_batch_invariant_mode(True)` for bitwise `KL = 0.0`, Sweep 2 native cuBLAS backward), and added `stock_cublas_step_ms` + scientific `max_abs` formatting.
  4. Fixed all 9 `ruff check` lint items (`SIM108`, `RUF059`, `I001`) -> `uvx ruff check` passes with 0 errors.

### Iteration 3 — Final Verified Modal H100 & B200 Silicon Run (`ap-iHFS2pg4b2YB1HTPcWyHu9`, `361.0s`)
- **`benchmarks/results/probe_swa_twosweep_kl0.json`** saved cleanly; **5/5 cross-chip H100 == B200 SHA-256 checks `true`** (all 4 standalone SWA modes + full 36-layer 32K Two-Sweep transformer!).
- Local `pytest tests/test_swa_twosweep.py -v`: **12/12 PASSED**; `uvx ruff check`: **All checks passed!**

---

## 3. Verified Silicon Measurements (`probe_swa_twosweep_kl0.json`, Modal H100 `sm_90` & B200 `sm_100a`)

### 3.1 Cross-Chip & Multi-Mode Bitwise Parity (`0` Raw `uint16` Flips)
- **Standalone SWA (`B=1, H_q=32, H_kv=8, S=2048, D=128, W=1024`, `8,388,608` BF16 elements, `17`-page ring buffer):**

| Mode | H100 Ring17 vs Full | H100 Irreg Chunked vs Full | H100 `B=8` Row 0 vs `B=1` | H100 Ring17 == B200 Full | SHA-256 (16-hex) |
|---|---:|---:|---:|---|---|
| `nosinks_slab0` | `0 / 8,388,608` | `0 / 8,388,608` | `0 / 8,388,608` | **True (`0` flips)** | `c4bb8bdfa73efbd9` |
| `nosinks_slab4` | `0 / 8,388,608` | `0 / 8,388,608` | `0 / 8,388,608` | **True (`0` flips)** | `467495e210c75e40` |
| `sinks_slab0` | `0 / 8,388,608` | `0 / 8,388,608` | `0 / 8,388,608` | **True (`0` flips)** | `48822218c9df7f35` |
| `sinks_slab4` | `0 / 8,388,608` | `0 / 8,388,608` | `0 / 8,388,608` | **True (`0` flips)** | `550209a73f2ccd7d` |

- **Full 36-Layer 32K Transformer (`L=36, W=1024, S=32768, C=4096`, `sinks=True`, `8,388,608` logits):**
  - H100 Monolithic `32K` == H100 Two-Sweep `4K` == B200 Monolithic `32K` == B200 Two-Sweep `4K`: **`0` bit flips**, identical SHA-256 `15a2dff07b7852d2` (`training_32k_L36_twosweep_h100_eq_b200: true`)!

### 3.2 Kernel Bake-Off (`H_q=32, H_kv=8, D=128, W=1024` + `sinks`, Cold-L2 Median `us`)

**Prefill (`S in {2048, 8192, 32768}`, `B in {1, 8, 64}`):**

| Shape | H100 Ours Seq (`us`) | H100 Stock Flex SWA (`us`) | H100 Scalar SWA (`us`) | H100 Speedup vs Scalar | H100 % of Stock Flex | B200 Ours Seq (`us`) | B200 Stock Flex SWA (`us`) | B200 Scalar SWA (`us`) | B200 Speedup vs Scalar | B200 % of Stock Flex |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B1_S2048` | `181.92` | `119.30` | `56,744.74` | **`311.9x`** | `65.6%` | `157.73` | `125.31` | `51,073.02` | **`323.8x`** | `79.4%` |
| `B8_S2048` | `1,222.50` | `779.46` | `460,343.44` | **`376.6x`** | `63.8%` | `1,028.11` | `800.77` | `405,832.73` | **`394.7x`** | `77.9%` |
| `B64_S2048` | `9,465.63` | `5,914.30` | `3,653,907.71` | **`386.0x`** | `62.5%` | `7,993.34` | `6,269.95` | `3,284,060.30` | **`410.9x`** | `78.4%` |
| `B1_S8192` | `763.94` | `480.59` | `900,117.80` | **`1,178.3x`** | `62.9%` | `640.02` | `494.08` | `808,541.93` | **`1,263.3x`** | `77.2%` |
| `B8_S8192` | `5,882.51` | `3,580.82` | *(>7.5s skip)* | — | `60.9%` | `4,900.85` | `3,753.49` | *(>6.6s skip)* | — | `76.6%` |
| `B64_S8192` | `46,104.83` | `44,724.29` | *(>59.8s skip)* | — | **`97.0%`** | **`38,989.82`** | `57,399.30` | *(>52.8s skip)* | — | **`147.2%`** |
| `B1_S32768` | `3,071.02` | `1,893.33` | *(>14.9s skip)* | — | `61.7%` | `3,583.97` | `1,975.25` | *(>13.2s skip)* | — | `55.1%` |
| `B8_S32768` | `24,136.99` | `23,419.62` | *(>119.5s skip)* | — | **`97.0%`** | **`27,230.18`** | `30,027.90` | *(>105.7s skip)* | — | **`110.3%`** |
| `B64_S32768` | `190,403.81` | `187,017.53` | *(>956.2s skip)* | — | **`98.2%`** | **`162,907.17`** | `239,915.04` | *(>845.5s skip)* | — | **`147.3%`** |

*(Note: Stock PyTorch compiled `flex_attention` runs without `sinks` and without `.rn` sealing; our Block-MMA kernel includes `sinks` and `.rn`-sealed cross-chip 0-bit invariance.)*

**1-Token `17`-Page Ring-Buffer Decode (`S_q = 1, q_pos = 32767, W = 1024` + `sinks`, Cold-L2 Median `us`):**

| Batch | H100 Ours Seq / Slab4 (`us`) | H100 Stock SDPA (`us`) | H100 Scalar (`us`) | H100 Speedup vs Scalar | H100 % of Stock | B200 Ours Seq / Slab4 (`us`) | B200 Stock SDPA (`us`) | B200 Scalar (`us`) | B200 Speedup vs Scalar | B200 % of Stock |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B=1` | `34.22` / **`20.86`** | `13.26` | `975.74` | **`46.8x`** | `63.6%` | **`24.78`** / `27.46` | `12.29` | `1,094.69` | **`44.2x`** | `49.6%` |
| `B=8` | `40.00` / **`34.21`** | `27.04` | `990.94` | **`29.0x`** | `79.0%` | **`24.61`** / `29.31` | `14.51` | `1,120.22` | **`45.5x`** | `59.0%` |
| `B=64` | **`105.84`** / `116.34` | `104.96` | `1,174.05` | **`11.1x`** | **`99.2%`** | `77.79` / **`70.66`** | `59.34` | `1,181.66` | **`16.7x`** | **`84.0%`** |

### 3.3 32K Long-Context Chunked SWA Training Bake-Off (`L=36, W=1024, S=32768, C=4096`, GQA-8 `D=128`, BF16)

| Training Arm | H100 `step_ms` | B200 `step_ms` | Fwd `u16` Flips | Mean / Max `KL` | Replayed Layer-Toks | Extra Wire Bytes | Speedup vs Frustum (H100 / B200) | Overhead vs Ideal BI `4F` (H100 / B200) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ideal Monolithic `32K` (`4F` BI) | `1,347.10` | `941.15` | `0` (ref) | `0.0` | `0` | `0 B` | `3.65x` / `3.68x` | `0.0%` / `0.0%` |
| Ideal Monolithic `32K` (Stock cuBLAS `4F`) | `1,131.11` | `793.20` | — | — | `0` | `0 B` | `4.35x` / `4.37x` | `-16.0%` / `-15.7%` |
| Naive Bounded Replay (`R=1024`) | `1,837.25` | `1,299.79` | **`1,496,501` (`17.84%`)** | **`3.83e-7` / `7.35e-6`** | `258,048` (`+21.9%`) | `0 B` | `2.68x` / `2.67x` | `+36.4%` / `+38.1%` |
| Full Frustum Replay (`L*W` cone) | `4,923.53` | `3,465.97` | `0` | `0.0` | **`3,039,232` (`+257.6%`)** | `0 B` | `1.00x` / `1.00x` | **`+265.5%` / `+268.3%`** |
| **Ours (`TwoSweep` Full-BI HBM `B_c`)** | `1,630.74` | `1,147.69` | **`0`** | **`0.0` (bitwise)** | **`0`** | **`0 B`** | **`3.02x` / `3.02x`** | `+21.1%` / `+22.0%` |
| **Ours (`TwoSweep` CPU-Offload `B_c`)** | `1,742.14` | `1,172.22` | **`0`** | **`0.0` (bitwise)** | **`0`** | **`0 B`** | **`2.83x` / `2.96x`** | `+29.3%` / `+24.6%` |
| **Ours (`TwoSweep` Asymmetric SOL, Mech #2+#4)** | **`1,375.83`** | **`978.41`** | **`0`** | **`0.0` (bitwise)** | **`0`** | **`0 B`** | **`3.58x` / `3.54x`** | **`+2.13%` / `+3.96%`** |

- **Boundary Markov Blanket Footprint (Measured):** **`144.00 MiB/cut`** (`1,008.00 MiB` across 7 cuts — matching `#166` §2.2 to the exact byte).
- **Untruncated `32K` BPTT Gradients vs Monolithic `32K` (H100 & B200 identical to 6+ digits):**
  - Full-BI `TwoSweep`: `dX` cosine `1.0000000` (`rel_l2 = 0.000349`), `L0_k_proj` `0.9999874` (`rel_l2 = 0.005038`), `L35_sinks` `0.9999986` (`rel_l2 = 0.001741`), `L0/L17/L35_q_proj` `0.9999873–0.9999911`.
  - Asymmetric SOL `TwoSweep`: `dX` cosine `0.9999999` (`rel_l2 = 0.000724`), `L0_k_proj` `0.9999858` (`rel_l2 = 0.005339`).
  - Note on Full-BI `TwoSweep` (`+21%`) vs Asymmetric SOL (`+2.1% / +4.0%` vs BI `4F`, `+21.6% / +23.4%` vs stock cuBLAS `4F`): chunking `32K` into `8 x 4K` splits `wgrad` GEMMs into 8 smaller `K=4096` accumulations + `7` weight-grad adds and adds `+1024`-token KV halos in SWA backward; pairing primal-invariant Sweep 1 with native cuBLAS Sweep 2 (Mechanism #2+#4) eliminates the BI-GEMM backward penalty while maintaining bitwise `KL = 0.0` and `3.54x–3.58x` speedup over frustum replay.
