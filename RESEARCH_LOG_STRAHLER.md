# Research Log — Streaming Horton-Strahler `S=16` FP32 Butterfly GEMM & `SwapAB` $\mathbb{F}_2$ Repair

- **Branch:** `feat/strahler-tp-gemm` (isolated worktree `D:/Projects/fio-wt-cute-tp`, branched from `d3062bb`)
- **Owner:** `neon-cute-tp`
- **Target:** Eliminate the Table 7 16-slab TP GEMM register-spill cliff (`131.1/159.1` TF/s H100, `161.3/156.1` TF/s B200 at `B=2048`) while preserving exact `0`-ULP bitwise parity against `tp_layers.py` (`TP in {1, 2, 4, 8, 16}`, `H100 sm_90a wgmma == B200 sm_100a tcgen05`, FP64 RMSE `0.00166`, arbitrary `K` including `1152` and `4128`) and silicon-verifying the H100 `SwapAB` 1-shuffle $\mathbb{F}_2$ row-reduction repair (`39.8%` -> `0%` flips).

---

## Baseline Reference (Table 7, `probe_tbik_comparison.json`)

| GPU | Shape | Stock cuBLAS (`B=2048`) | TBIK Triton (`B=2048`) | TBIK CuTe `wgmma` (`B=2048`) | Old 16-slab Triton TP (`B=2048`) | `ours_single_gpu` (`B=2048`) | Decode `B=1` Old TP vs cuBLAS |
|---|---|---:|---:|---:|---:|---:|---|
| H100 (`sm_90a`) | `o_proj` (`4096x4096`) | 748.2 TF | 176.1 TF | 289.7 TF | 131.1 TF | 596.0 TF | 28.7 us vs 21.8 us |
| H100 (`sm_90a`) | `down_proj` (`12288x4096`) | 815.9 TF | 162.7 TF | 356.2 TF | 159.1 TF | 655.6 TF | 60.0 us vs 51.7 us |
| B200 (`sm_100a`) | `o_proj` (`4096x4096`) | 1341.4 TF | 201.0 TF | N/A (`sm_90a`-only) | 161.3 TF | 1016.9 TF | 19.5 us vs 20.5 us |
| B200 (`sm_100a`) | `down_proj` (`12288x4096`) | 1647.3 TF | 163.8 TF | N/A (`sm_90a`-only) | 156.1 TF | 1212.8 TF | 35.8 us vs 47.1 us |

---

## Iteration 1 — Initial Kernel Architecture & Design Hypotheses

### Design Choices
1. **Streaming Horton-Strahler (`merges = __ffs(s + 1) - 1 = ctz(s + 1)`) Butterfly Stack:**
   - Streams `s = 0 .. S_local - 1` (`S_local in {1, 2, 4, 8, 16}`) left-to-right, folding completed binary subtrees immediately upon finishing each right child.
   - **Blackwell B200 (`sm_100a`, `tcgen05.mma`):**
     - Mode `B0` (`BM=128, BN=128`, 384 threads = 2 Fold WGs + 1 Producer/UMMA WG, `setmaxnreg 232 / 32`, `6` TMA stages = `192 KiB` + `20 KiB` coalesced epilogue = `212.5 KiB <= 227 KiB` SMEM, `512` TMEM cols = Ping `0..127` + Pong `128..255` + `stack[2]` `256..383` + `stack[3]` `384..511`, `stack[0..1]` in Fold WG RF = `128` regs/thr). Zero HBM/L2 scratch, zero pipeline teardown between slabs, zero spills.
     - Mode `B1` (`BM=128, BN=64`, 192 threads, `4` TMA stages, `256` TMEM cols) for medium `M` (`B = 128..512`) to double SM tile occupancy (`128` tiles on `148` SMs at `B=256, N=4096`).
     - Mode `B2` (`BM=128, BN=256`, `4` TMA stages, `512` TMEM cols) for `S_local in {1, 2}` (`TP in {8, 16}`).
   - **Hopper H100 (`sm_90a`, `wgmma.m64n128k16`):**
     - Mode `H0` (`BM=128, BN=128`, 384 threads = 2 Consumer WGs + 1 TMA Producer WG, `setmaxnreg 240 / 32`, `stack[0..1]` in Consumer RF = `128` regs + `64` `acc` regs = `192/240` regs/thr; `stack[2]` `64 KiB` + `stack[3]` `64 KiB` in SMEM alongside `3` TMA stages `96 KiB` = `225 / 227 KiB` SMEM at `S_local=16`, `5` TMA stages at `S_local=8`, `6` TMA stages at `S_local<=4`, reusing `stack[2]` SMEM for coalesced epilogue). Zero L2/HBM scratch, zero spills.
     - Mode `H1` (`BM=64, BN=128`, 256 threads = 1 Consumer WG + 1 TMA Producer WG, `6` TMA stages + `32 KiB` `stack[2]` + `32 KiB` `stack[3]` = `209 / 227 KiB` SMEM) for medium `M` (`B = 64..512`, launching `128` CTAs on `132` H100 SMs at `B=256, N=4096`).
   - **Small-Batch Decode (`M <= 64`) & Arbitrary-`K` (`K = 1152, 4128`, etc.):**
     - Single-launch L2-semaphore parallel Split-K butterfly kernel (`mma.sync.m16n8k16`, `AtomClass_0_32335c89f29c` bit-identical across H100 & B200) across all `S_local` slabs (`BM in {16, 32, 64}, BN = 64, BK = 64`), with `cp.async` pipelined aligned path and predicated zero-masked tail + `+0.0f` empty-slab path for arbitrary `K`.
     - Sequential `mma.sync` Strahler fallback when `M` is large and `k_slab % 64 != 0` (e.g., `K = 1152` or `K = 4128` at large `M`).
   - **`SwapAB` (`M < 64`) `wgmma.m64n16k16` Row-Reduction $\mathbb{F}_2$ Repair Probe:**
     - Computes `S^T = K @ Q^T` (`64 x 16`) via physical `wgmma.m64n16k16` on H100 (and `tcgen05` on B200) and compares native unrepaired reduction (`e_3` first -> `M = (0 1 2 3) \notin U_6(F_2)`) vs Algorithm 1's single `__shfl_xor_sync(0xffffffff, val, 4)` repair (`e_0 -> e_1 -> e_2 -> e_3 -> e_4 -> e_5`) against canonical FP32 binary butterfly reference.

### Iteration 1 Silicon Results (`ap-D25pyr80nO3oTssxOkowrm`, 180.5s wall)
- **Correctness (ALL PASSED on first silicon run):**
  - `0` raw `uint16` flips vs `tp_layers.tp_slab_butterfly_linear(..., n_local_slabs=16)` across all `18/18` `(shape, B)` cells on both H100 and B200.
  - **`18/18` bitwise `H100 (sm_90a wgmma) == B200 (sm_100a tcgen05)` `SHA-256` exact match**.
  - `0` flips across `TP in {1, 2, 4, 8, 16}` shard emulation (`B in {1, 16, 256, 2048}`).
  - `0` flips on non-256-multiple and arbitrary `K` (`1152x2304`, `4128x4096`, `300x512`) with exact `H100 == B200` `SHA-256` match; FP64 RMSE `0.00166` (vs TBIK's `0.00395/0.00458`).
- **Performance & Diagnostics:**
  - B200 `128x128` immediately reached `761.7 / 1,027.0 TF` (`B=2048`) and `919.1 / 1,154.7 TF` (`B=4096`), and Split-K `B=1` `o_proj` hit `18.5 us` (beating stock cuBLAS `20.5 us`).
  - **Bug #1 (H100 register-cap cliff):** H100 Mode 0 (`384` threads with `__launch_bounds__(384)` + `setmaxnreg`) was statically capped by `nvcc`/`ptxas` 12.8 at `168` regs/thr (`floor(65536/384)`), spilling `2,424 B` (`43.7 / 98.8 TF`).
  - **Bug #2 (`SwapAB` async-proxy hazard):** H100 `SwapAB` probe showed `7,299 / 16,000` repaired flips because generic SMEM writes (`STS.128`) into `sK`/`sQ` were missing `fence.proxy.async.shared::cta;` before `wgmma.mma_async` (async proxy).

---

## Iteration 2 — Async-Proxy Fence (`SwapAB` Proof) & Hopper Narrow-Tile Breakthrough (`ap-4i2GI70Svo5ZTwJaw6ZzTc`, 163.0s wall)

- **Changes:** Added `fence.proxy.async.shared::cta;` after `__syncthreads()` in `h100_swapab_wgmma_f2_probe_kernel` and snapshotted `out_unrep`/`out_rep`/`out_scores` before the warm timing loop; compacted templates from `81` -> `14` kernels with `-t 4` (compile time dropped from `> 8 min` to `11–14 s`); added H100 Mode 1 (`64x128`, 1 Consumer WG).
- **Silicon Outcomes:**
  - **Physical H100 `SwapAB` $\mathbb{F}_2$ Repair Verified:** `backend="h100_wgmma_m64n16k16_silicon"`, `unrepaired_flips = 4,155 / 16,000 (25.97%)`, **`repaired_flips = 0 / 16,000 (0.0%)`**, `wgmma_score_max_rel_err_vs_fp64 = 1e-6`, `kernel_us = 4.975 us`.
  - **H100 Mode 1 (`64x128`)** jumped to `238.6 / 355.6 TF` at `B=256` (beating `ours_single_gpu` `340.5 TF` on `down_proj`) and `300.7 / 426.6 TF` at `B=2048` / `306.2 / 431.8 TF` at `B=4096` — already surpassing `tbik_cuda_hopper` (`287.1 / 360.4 TF`) with a single Consumer WG.
  - **Diagnosed Remaining Bottlenecks:**
    1. `__launch_bounds__(384)` still capped Mode 0 at `168` regs/thr (`1,640–2,312 B` spill) on both H100 and B200.
    2. Runtime-indexed `float vx[16]..vw[16]` in Split-K created a `320 B` stack frame (`B=1` slowed `18.5 -> 31.6 us` B200 / `27.3 -> 33.0 us` H100).

---

## Iteration 3 — Zero-Spill Pure-RF Split-K & Discovery of Sub-Partition Register Cap + Local Stack Demotion (`ap-83yizwDDO5iAMKiagzwz3x`, 168.1s wall)

- **Changes:** Replaced Split-K `vx[16]..vw[16]` with pure-register `float4 s0, s1, s2, s3` Horton-Strahler `ctz(s + 1)` fold + `2`-stage `cp.async`; tested `288`-thread H100 Mode 0, `320`-thread B200 Mode 0, and `#pragma unroll 2` on SMEM/epilogue loops; added both `exp_lp` and `raw_scores` `SwapAB` silicon probes.
- **Silicon Outcomes & Root-Cause Discoveries:**
  - **All Split-K & Generic Kernels hit `0 B` stack frame, `0 B` spills** (`48–96` regs); B200 `B=1` dropped back to `21.5 / 42.0 us` (beating stock cuBLAS `46.1 us` on `down_proj`).
  - **Both `SwapAB` silicon probes passed (`0 / 16,000` repaired flips):** `exp_lp` `25.97% -> 0.0%` (`5.108 us`), `raw_scores` `64.69% -> 0.0%` (`5.023 us`).
  - **Hardware Discovery #1 (Sub-Partition Register Granularity):** Hopper/Blackwell register files are partitioned across 4 warp schedulers (`16,384` regs each). Both `288` threads (`9` warps -> `3,2,2,2`) and `320` threads (`10` warps -> `3,3,2,2`) put `3` warps on sub-partition 0, still capping static registers at `floor(16384 / 96) = 168` regs/thr! Only `<= 8` warps (`<= 256` threads) unlock `255` regs/thr statically.
  - **Compiler Discovery #2 (Array Stack Demotion):** Using `#pragma unroll 2` on loops indexing `acc[64]` / `out[32]` introduced runtime array indexing, forcing `nvcc` to demote the accumulator arrays into a `256 B` local stack frame (`STL`/`LDL` on every `wgmma`/`tcgen05`!), regressing throughput (`132.2 / 248.3 TF` H100, `261.5 / 615.7 TF` B200).

---

## Iteration 4 — Unlocking 255 Static Regs/Thr (`<= 8` Warps) & Full Unroll (`ap-dub38qQh2XCeJRPfgFdvRA`, 177.3s wall)

- **Changes:** Moved H100 Mode 0 to `256` threads (`8` warps = 2 Consumer WGs with warp-0 inline-pipelined TMA, `255` regs/thr), B200 Mode 0 to `192` threads (`6` warps, `255` regs/thr), and restored `#pragma unroll` with atomic 4-float `smem_load_fadd_4f`.
- **Silicon Outcomes:**
  - **B200 Mode 1 (`128x64`, 192 thr) hit `0 B` stack, `0 B` spills (`196` regs):** `o_proj B=256` jumped to **`308.8 TF`** (beating `ours_single_gpu` `288.9 TF`), `B=64` hit `77.5 TF` (matching `ours_single_gpu` `77.6 TF`), and `down_proj B=1` hit **`38.1 us`** (matching `ours_single_gpu` `37.9 us`, `1.26x` faster than cuBLAS `48.1 us`).
  - **H100 Mode 0 (`128x128`, 256 thr)** jumped to **`294.2 / 407.1 TF` (`B=2048`)** and **`306.1 / 414.8 TF` (`B=4096`)**, beating `tbik_cuda_hopper` (`291.0 / 370.5 TF` and `298.1 / 355.5 TF`) on both shapes; **B200 Mode 0** hit `615.3 / 871.6 TF` (`B=2048`) and `741.3 / 999.0 TF` (`B=4096`).
  - **Diagnosed Last Spill Source:** B200 Mode 0 held `128` RF regs (`stk0_0..3`) across 4 inlined chunk calls (`255` regs + `1,408 B` spill); H100 Mode 0 & Mode 1 held `192` RF regs (`acc + stk0 + stk1`) alongside the unrolled BF16/FP32 epilogue (`255` regs + `240 B` / `2,024 B` spill).

---

## Iteration 5 — Zero-Spill B200 & 5-Stage Hopper Breakthrough (`ap-xXCmdptI9nlrjV2J2KUqFe`, 183.2s wall)

- **Changes:**
  - **B200 Mode 0 (`128x128`, 192 thr):** Moved `stk0` and `stk1` into TMEM (`cols 256..511`), `stk2` and `stk3` into SMEM (`3` TMA stages at `S=16`, `5` stages at `S<=8`, `0 B` L2/HBM scratch), with `#pragma unroll 1` over the 4 32-col chunks.
  - **H100 Mode 0 (`128x128`, 256 thr):** Dropped `stk1` from RF to SMEM (`64 KiB`, reused for epilogue) -> only `acc + stk0` (`128` regs) in RF, unlocking **`5` full TMA stages (`160 KiB`)** in SMEM and staging `stk2`/`stk3` (written `3x` / read `3x` per tile) in a per-CTA L2-resident slice (`16.5 MiB` / `50 MiB` L2, `st.global.wb` / `ld.global.ca`, `0` HBM traffic).
  - **H100 Mode 1 (`64x128`, 160 thr):** Dropped `stk1` from RF to SMEM (`acc + stk0 = 128` regs in RF, `5` TMA stages `120 KiB` + `stk1..stk3` `96 KiB` = `216.5 KiB` SMEM, `0 B` L2/HBM scratch).
- **Silicon Outcomes:**
  - **H100 jumped dramatically:** `o_proj B=2048` jumped `294.2 -> 367.5 TF` (`B=256`: `75.5 -> 225.7 TF`); `down_proj B=2048` jumped `407.1 -> 525.1 TF` (`B=256`: `176.6 -> 332.1 TF`, beating `ours_single_gpu` `319.0 TF`!). H100 Mode 0 spills collapsed `240 B -> 8 B` (TN) / `32 B` (NN).
  - **B200 hit `all_zero_spills == True`** (`121` regs Mode 0, `196` regs Mode 1, `56–96` regs Split-K/Generic, `0 B` stack & `0 B` spills across all 14 kernels, `4.0 s` compile time), **but** `NUM_STAGES = 3` starved Blackwell's `tcgen05` TMA pipeline (`down_proj B=2048` dropped `871.6 -> 653.6 TF`), proving B200 requires `5–6` TMA stages to hide HBM3e latency.

---

## Iteration 6 (Final) — 6-Stage Zero-Spill B200 + 5-Stage H100 Speed-of-Light Rematch (`ap-zaMTInAa3Mo3q6cI4R2vbU`, 183.8s wall)

- **Changes:** Moved B200 Mode 0 `stk2`/`stk3` (`3` writes + `3` reads per tile at `S=16`) to the same per-CTA L2-resident slice (`148 * 128 KiB = 18.5 MiB` / `128 MiB` B200 L2, `st.global.wb` / `ld.global.ca`), freeing SMEM for **`6` full TMA stages (`192 KiB`)** + dedicated `10 KiB` `epi_smem` (`202.5 / 227 KiB`) while preserving **`124` regs, `0 B` stack, `0 B` spills (`all_zero_spills == True`)**.
- **Result:** B200 `down_proj` jumped **`653.6 -> 954.0 TF` (`B=2048`, `6.20x` old TP, `80.1%` of `ours_single_gpu`)** and **`765.5 -> 1,062.8 TF` (`B=4096`, `6.69x` old TP, `85.8%` of `ours_single_gpu`)**, while H100 hit **`370.9 / 527.0 TF` (`B=2048`)** and **`381.9 / 513.1 TF` (`B=4096`)** (`+28.4% / +42.8%` over TBIK CuTe `wgmma`, `2.86x / 3.33x` over old Triton TP).

### Final Table 7 Rematch — Cold-L2 (`320 MB` `>= 3x` L2 Flush, `benchmarks/results/probe_strahler_tp_sol.json`)

*(Truthful column-winner bolding across all arms in each latency/throughput column; RMSE lower is better; `Inv` = 0 flips across all 9 batches `B in {1..4096}`.)*

#### Hopper H100 80GB HBM3 (`sm_90a`)

**Qwen3-8B `o_proj` (`K=4096, N=4096`):**

| Arm | FP64 RMSE | Batch Inv | `B=1` (us) | `B=16` (us) | `B=64` (TF) | `B=256` (TF) | `B=1024` (TF) | `B=2048` (TF) | `B=4096` (TF) |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| Stock cuBLAS (`torch.mm`) | **0.00166** | No | **22.1** | **24.9** | **95.2** | **293.1** | **702.1** | **749.3** | **773.5** |
| TBIK Triton ('26) | 0.00395 | Yes | 59.7 | 60.6 | 33.1 | 134.0 | 165.0 | 175.8 | 180.7 |
| TBIK CuTe `wgmma` | 0.00395 | Yes | 90.6 | 91.3 | 25.8 | 96.0 | 278.0 | 288.9 | 290.5 |
| Old 16-slab Triton TP (`tp_layers.py`) | **0.00166** | Yes | 45.5 | 40.8 | 45.6 | 105.7 | 124.8 | 129.8 | 137.1 |
| `ours_single_gpu` (`batch_invariant_linear`) | **0.00166** | Yes | 25.1 | 25.3 | 61.7 | 240.8 | 548.8 | 598.3 | 629.0 |
| **Strahler `S=16` CUDA/PTX TP (Ours)** | **0.00166** | Yes | 30.3 | 35.7 | 57.6 | 224.3 | 352.3 | 370.9 | 381.9 |

**Qwen3-8B `down_proj` (`K=12288, N=4096`):**

| Arm | FP64 RMSE | Batch Inv | `B=1` (us) | `B=16` (us) | `B=64` (TF) | `B=256` (TF) | `B=1024` (TF) | `B=2048` (TF) | `B=4096` (TF) |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| Stock cuBLAS (`torch.mm`) | **0.00166** | No | **52.2** | **52.1** | **120.5** | **448.2** | **788.1** | **816.5** | **822.7** |
| TBIK Triton ('26) | 0.00458 | Yes | 169.7 | 169.2 | 35.6 | 144.9 | 159.3 | 161.9 | 162.8 |
| TBIK CuTe `wgmma` | 0.00396 | Yes | 178.5 | 173.0 | 39.5 | 142.3 | 364.8 | 369.0 | 357.0 |
| Old 16-slab Triton TP (`tp_layers.py`) | **0.00166** | Yes | 61.1 | 61.7 | 62.4 | 140.8 | 154.5 | 158.1 | 160.7 |
| `ours_single_gpu` (`batch_invariant_linear`) | **0.00166** | Yes | 53.3 | 53.6 | 113.6 | 318.4 | 645.0 | 666.4 | 682.3 |
| **Strahler `S=16` CUDA/PTX TP (Ours)** | **0.00166** | Yes | 60.3 | 65.7 | 84.9 | 333.7 | 515.3 | 527.0 | 513.1 |

#### Blackwell B200 (`sm_100a`)

*(TBIK CuTe `wgmma` is `sm_90a`-only and does not run on `sm_100a`.)*

**Qwen3-8B `o_proj` (`K=4096, N=4096`):**

| Arm | FP64 RMSE | Batch Inv | `B=1` (us) | `B=16` (us) | `B=64` (TF) | `B=256` (TF) | `B=1024` (TF) | `B=2048` (TF) | `B=4096` (TF) |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| Stock cuBLAS (`torch.mm`) | **0.00166** | Yes* | 21.3 | **15.4** | **139.8** | **441.4** | **1156.9** | **1369.5** | **1508.0** |
| TBIK Triton ('26) | 0.00395 | Yes | 66.6 | 62.5 | 31.3 | 127.3 | 162.1 | 200.3 | 215.5 |
| Old 16-slab Triton TP (`tp_layers.py`) | **0.00166** | Yes | 37.3 | 37.2 | 44.6 | 98.7 | 141.6 | 160.2 | 168.8 |
| `ours_single_gpu` (`batch_invariant_linear`) | **0.00166** | Yes | **19.5** | 19.5 | 72.3 | 310.3 | 817.7 | 947.5 | 1156.9 |
| **Strahler `S=16` CUDA/PTX TP (Ours)** | **0.00166** | Yes | 21.5 | 30.9 | 77.7 | 298.9 | 549.2 | 594.0 | 710.1 |

**Qwen3-8B `down_proj` (`K=12288, N=4096`):**

| Arm | FP64 RMSE | Batch Inv | `B=1` (us) | `B=16` (us) | `B=64` (TF) | `B=256` (TF) | `B=1024` (TF) | `B=2048` (TF) | `B=4096` (TF) |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| Stock cuBLAS (`torch.mm`) | **0.00166** | Yes* | 42.0 | **31.6** | **203.0** | **615.6** | **1502.4** | **1635.9** | **1616.7** |
| TBIK Triton ('26) | 0.00458 | Yes | 195.5 | 199.6 | 29.8 | 123.9 | 137.3 | 158.8 | 160.6 |
| Old 16-slab Triton TP (`tp_layers.py`) | **0.00166** | Yes | 38.0 | 38.0 | 56.7 | 122.7 | 150.7 | 153.9 | 158.8 |
| `ours_single_gpu` (`batch_invariant_linear`) | **0.00166** | Yes | **37.9** | 37.9 | 179.5 | 535.4 | 1105.4 | 1190.4 | 1238.8 |
| **Strahler `S=16` CUDA/PTX TP (Ours)** | **0.00166** | Yes | 39.9 | 48.2 | 103.0 | 399.0 | 890.6 | 954.0 | 1062.8 |

*\*Note: Stock cuBLAS fails cross-chip `H100 == B200` parity on `1/9` `o_proj` cells (`B=16`) and `5/9` `down_proj` cells (`B in {1, 4, 8, 16, 64}`), and fails intra-chip batch invariance on H100 on both shapes.*

### Parity, Arbitrary-`K`, `SwapAB`, and `ptxas` Verification Summary (`ap-zaMTInAa3Mo3q6cI4R2vbU`)

- **Cross-chip `H100 == B200` `SHA-256` exact match:** **`18/18`** (`9/9` `o_proj` + `9/9` `down_proj`), plus **`6/6`** non-256/arbitrary `K` (`1152x2304`, `4128x4096`, `300x512` at `B=16, 256`).
- **Bitwise parity vs `tp_layers.py` (`old_tp_butterfly_16slab`):** **`0` raw `uint16` flips** on all `18/18` `(shape, B)` cells on both H100 and B200, plus `0` flips for NN (`strahler_butterfly_mm`) vs TN (`strahler_butterfly_linear`).
- **TP shard-emulation invariance (`TP in {1, 2, 4, 8, 16}`):** **`0` flips** across all `80/80` `(GPU, shape, B in {1,16,256,2048}, TP)` checks, plus **`0` flips** across `TP in {1..16}` on `K=1152` (`1152x2304`, RMSE `0.001662`) and `K=4128` (`4128x4096`, RMSE `0.001658`), and `0` batch flips on odd `K=300` (`300x512`, RMSE `0.001732`, empty trailing slabs contributing `+0.0f`).
- **Physical H100 `SwapAB` (`M=64, N=16`) `wgmma.m64n16k16` 1-shuffle $\mathbb{F}_2$ Repair Probe:**
  - `exp_lp` (`exp(S^T * 0.125)`): `4,155 / 16,000` (`25.97%`) unrepaired flips -> **`0 / 16,000` (`0.0%`) repaired flips** (`wgmma_score_max_rel_err_vs_fp64 = 1e-6`, `5.199 us`).
  - `raw_scores` (`S^T = K @ Q^T`): `10,351 / 16,000` (`64.69%`) unrepaired flips -> **`0 / 16,000` (`0.0%`) repaired flips** (`5.125 us`).
- **`ptxas` Register & Spill Accounting:**
  - **B200 (`sm_100a`, `6.2 s` compile):** **`all_zero_spills == True`** across all 12 compiled kernels (`0 B` stack, `0 B` spill stores/loads): Mode 0 `124` regs, Mode 1 `196` regs, Split-K `56–96` regs, Generic `72–96` regs.
  - **H100 (`sm_90a`, `10.0 s` compile):** `0 B` stack / `0 B` spills on all Split-K (`48–64` regs), Generic (`72–80` regs), and `SwapAB` (`34` regs); tiny residual scalar spills on Mode 0 (`8 B` TN / `32 B` NN) and Mode 1 (`172 B` stores outside `wgmma` loop from dual BF16/FP32 epilogue).

### Candid Engineering Disclosures & Remaining Gaps
1. **Short-`K` (`o_proj`, `4` K-tiles/slab) vs Long-`K` (`down_proj`, `12` K-tiles/slab):** On `down_proj`, Strahler reaches `79.1%` of `ours_single_gpu` on H100 (`527.0` vs `666.4 TF` at `B=2048`) and `80.1%–85.8%` on B200 (`954.0 / 1,062.8` vs `1,190.4 / 1,238.8 TF`). On `o_proj`, mandatory 16-slab pipeline drains every `4` K-tiles plus the `128x128` tile (vs `ours_single_gpu`'s `128x256`) bound throughput to `62.0%` (H100 `370.9 TF`) and `62.7%` (B200 `594.0 TF`) of `ours_single_gpu` — still `2.86x` (H100) / `3.71x–4.21x` (B200) over old 16-slab Triton TP and `+28.4%–31.5%` over TBIK CuTe `wgmma` on H100.
2. **Per-CTA L2-Resident `stk2`/`stk3` Slice in Mode 0 at `S >= 8`:** Rather than zero global memory allocations in Mode 0 at `S=16`, Mode 0 stages `stk2` (2 R/W per tile) and `stk3` (1 R/W per tile) in a per-CTA L2-resident slice (`num_sms * 128 KiB` = `16.5 MiB` of H100's `50 MiB` L2, `18.5 MiB` of B200's `128 MiB` L2, `st.global.wb` / `ld.global.ca`) to preserve `5` (H100) and `6` (B200) TMA stages in SMEM with zero HBM spill. Mode 1 (`64x128` H100 / `128x64` B200) and Mode 0 at `S <= 4` (`TP >= 4`) allocate `0 B` global/L2 scratch.
3. **Small-Batch `B=16` Decode:** Split-K `B=16` (`35.7 / 65.7 us` H100, `30.9 / 48.2 us` B200) beats TBIK Triton and TBIK CuTe by `1.7x–4.1x`, but trails `ours_single_gpu` (`25.3 / 53.6 us` H100, `19.5 / 37.9 us` B200) and stock cuBLAS (`24.9 / 52.1 us` H100, `15.4 / 31.6 us` B200) due to the `16`-way FP32 butterfly L2 reduction across all 16 rows.
