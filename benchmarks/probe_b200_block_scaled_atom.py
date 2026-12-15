"""Quick standalone Modal probe on 1x NVIDIA B200 (sm_100a):
Empirically verifies the block-scaled MMA atom rule on live Blackwell silicon:
  1. Within-block permutation (G_within): 0 bit flips
  2. Whole-block permutation (G_block, moving scales with blocks): 0 bit flips
  3. Cross-block permutation (non-zero lower-left corner): immediate bit flips
  4. Scale-scope disjointness: 1x32 row-strip (0 batch flips) vs 32x32 square tile (flips bits)
Tests MXFP8 (1x32 UE8M0) via Triton `tl.dot_scaled` and NVFP4 (1x16 E4M3) via `torch._scaled_mm` / `tl.dot_scaled`.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import modal

APP_NAME = "fio-probe-b200-block-scaled"
app = modal.App(APP_NAME)
REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = REPO_ROOT / "benchmarks" / "results" / "probe_b200_block_scaled_atom.json"

# Reuse the exact cached Modal image from probe_tml_cudagraph_and_fp8.py
image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
    .apt_install("git")
    .pip_install(
        "torch==2.11.0",
        "transformers>=4.51.0",
        "accelerate",
        "safetensors",
        "sentencepiece",
        "numpy",
        extra_index_url="https://download.pytorch.org/whl/cu128",
    )
)


@app.function(image=image, gpu="B200", timeout=300)
def probe_b200_block_scaled() -> dict[str, Any]:
    import numpy as np
    import torch
    import triton
    import triton.language as tl

    dev = torch.device("cuda:0")
    out: dict[str, Any] = {
        "device_name": torch.cuda.get_device_name(0),
        "compute_capability": f"sm_{torch.cuda.get_device_capability(0)[0]}{torch.cuda.get_device_capability(0)[1]}",
        "torch_version": str(torch.__version__),
        "triton_version": str(triton.__version__),
    }

    # ------------------------------------------------------------------
    # Part 1: MXFP8 (K = 128 = 4 blocks of 32 elements, UE8M0 scales)
    # ------------------------------------------------------------------
    @triton.jit
    def mxfp8_dot_k128(a_ptr, a_sc_ptr, b_ptr, b_sc_ptr, c_ptr):
        rm = tl.arange(0, 128)[:, None]
        rk = tl.arange(0, 128)[None, :]
        rn = tl.arange(0, 128)[None, :]
        rks = tl.arange(0, 4)[None, :]  # 128 / 32 = 4 scale blocks
        a = tl.load(a_ptr + rm * 128 + rk)
        b = tl.load(b_ptr + tl.arange(0, 128)[:, None] * 128 + rn)
        a_sc = tl.load(a_sc_ptr + rm * 4 + rks)
        b_sc = tl.load(b_sc_ptr + tl.arange(0, 128)[:, None] * 4 + rks)
        acc = tl.dot_scaled(a, a_sc, "e4m3", b, b_sc, "e4m3")
        tl.store(c_ptr + rm * 128 + rn, acc)

    def run_mxfp8(a_f32: np.ndarray, a_sc: np.ndarray, b_f32: np.ndarray, b_sc: np.ndarray) -> np.ndarray:
        a_t = torch.from_numpy(a_f32).to(dev).to(torch.float8_e4m3fn).contiguous()
        b_t = torch.from_numpy(b_f32).to(dev).to(torch.float8_e4m3fn).contiguous()
        as_t = torch.from_numpy(a_sc).to(dev).to(torch.uint8).contiguous()
        bs_t = torch.from_numpy(b_sc).to(dev).to(torch.uint8).contiguous()
        c_t = torch.zeros((128, 128), device=dev, dtype=torch.float32)
        mxfp8_dot_k128[(1,)](a_t, as_t, b_t, bs_t, c_t, num_warps=4)
        torch.cuda.synchronize(dev)
        return c_t.view(torch.int32).cpu().numpy()

    try:
        rng = np.random.default_rng(42)
        # 4 scale blocks of 32 elements each, with distinct NET product scales (1.0, 4.0, 0.25, 8.0)
        a_base = rng.standard_normal(size=(128, 128)).astype(np.float32)
        b_base = rng.standard_normal(size=(128, 128)).astype(np.float32)
        a_sc_base = np.tile(np.array([127, 129, 125, 130], dtype=np.uint8), (128, 1))
        b_sc_base = np.tile(np.array([127, 127, 127, 127], dtype=np.uint8), (128, 1))

        ref_u32 = run_mxfp8(a_base, a_sc_base, b_base, b_sc_base)

        # (a) Within-block permutations (G_within): 8 random permutations inside each 32-element block
        within_flips = []
        for _ in range(8):
            perm = np.concatenate([blk * 32 + rng.permutation(32) for blk in range(4)])
            u32 = run_mxfp8(a_base[:, perm], a_sc_base, b_base[perm, :], b_sc_base)
            within_flips.append(int(np.sum(u32 != ref_u32)))

        # (b) Whole-block permutations (G_block): permute the 4 blocks together with their scales
        block_flips = []
        for bperm in ([1, 0, 3, 2], [2, 3, 0, 1], [3, 1, 2, 0]):
            perm = np.concatenate([np.arange(b * 32, (b + 1) * 32) for b in bperm])
            u32 = run_mxfp8(a_base[:, perm], a_sc_base[:, bperm], b_base[perm, :], b_sc_base[:, bperm])
            block_flips.append(int(np.sum(u32 != ref_u32)))

        # (c) Cross-block permutation (non-zero lower-left corner): swap k=0 (block 0) with k=32 (block 1), scales fixed
        perm_cross = np.arange(128)
        perm_cross[0], perm_cross[32] = 32, 0
        u32_cross = run_mxfp8(a_base[:, perm_cross], a_sc_base, b_base[perm_cross, :], b_sc_base)
        cross_flips = int(np.sum(u32_cross != ref_u32))

        # (d) Scale-scope test: row-0 solo (rows 1..127 zero) vs row-0 co-batched with huge rows 1..31
        a_solo = a_base.copy()
        a_solo[1:, :] = 0.0
        a_co = a_base.copy()
        a_co[1:32, :] *= 16.0  # large neighbor tokens

        def quant_row_strip(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            sc = np.zeros((128, 4), dtype=np.uint8)
            xq = np.zeros_like(x)
            for blk in range(4):
                sub = x[:, blk * 32 : (blk + 1) * 32]
                amax = np.max(np.abs(sub), axis=1, keepdims=True)
                exp = np.where(amax > 0, np.ceil(np.log2(np.maximum(amax / 448.0, 1e-30))), 0).astype(np.int32)
                sc[:, blk] = np.clip(exp[:, 0] + 127, 1, 254).astype(np.uint8)
                scale_f = np.ldexp(1.0, sc[:, blk : blk + 1].astype(np.int32) - 127)
                xq[:, blk * 32 : (blk + 1) * 32] = sub / scale_f
            return xq, sc

        def quant_square_32x32(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            sc = np.zeros((128, 4), dtype=np.uint8)
            xq = np.zeros_like(x)
            for rb in range(4):
                for blk in range(4):
                    sub = x[rb * 32 : (rb + 1) * 32, blk * 32 : (blk + 1) * 32]
                    amax = float(np.max(np.abs(sub)))
                    exp = int(np.ceil(np.log2(max(amax / 448.0, 1e-30)))) if amax > 0 else 0
                    sc_u8 = int(np.clip(exp + 127, 1, 254))
                    sc[rb * 32 : (rb + 1) * 32, blk] = sc_u8
                    xq[rb * 32 : (rb + 1) * 32, blk * 32 : (blk + 1) * 32] = sub / np.ldexp(1.0, sc_u8 - 127)
            return xq, sc

        xs_r, ss_r = quant_row_strip(a_solo)
        xc_r, sc_r = quant_row_strip(a_co)
        u_solo_r = run_mxfp8(xs_r, ss_r, b_base, b_sc_base)
        u_co_r = run_mxfp8(xc_r, sc_r, b_base, b_sc_base)
        row_strip_row0_flips = int(np.sum(u_solo_r[0] != u_co_r[0]))

        xs_q, ss_q = quant_square_32x32(a_solo)
        xc_q, sc_q = quant_square_32x32(a_co)
        u_solo_q = run_mxfp8(xs_q, ss_q, b_base, b_sc_base)
        u_co_q = run_mxfp8(xc_q, sc_q, b_base, b_sc_base)
        square_tile_row0_flips = int(np.sum(u_solo_q[0] != u_co_q[0]))

        out["mxfp8"] = {
            "status": "ok",
            "total_outputs": 128 * 128,
            "within_block_flips_8_perms": within_flips,
            "whole_block_flips_3_perms": block_flips,
            "cross_block_flips": cross_flips,
            "scale_scope_1x32_row_strip_row0_flips": row_strip_row0_flips,
            "scale_scope_32x32_square_tile_row0_flips": square_tile_row0_flips,
        }
    except Exception as exc:
        out["mxfp8"] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

    # ------------------------------------------------------------------
    # Part 2: NVFP4 (e2m1 packed uint8, K = 64 = 4 blocks of 16, E4M3 scales via tcgen05)
    # ------------------------------------------------------------------
    @triton.jit
    def nvfp4_dot_k64(a_ptr, a_sc_ptr, b_ptr, b_sc_ptr, c_ptr):
        # K = 64 fp4 elements -> 32 packed uint8 bytes along K; 64/16 = 4 E4M3 scale blocks
        rm = tl.arange(0, 128)[:, None]
        rkb = tl.arange(0, 32)[None, :]
        rn = tl.arange(0, 128)[None, :]
        rks = tl.arange(0, 4)[None, :]
        a = tl.load(a_ptr + rm * 32 + rkb)
        b = tl.load(b_ptr + tl.arange(0, 32)[:, None] * 128 + rn)
        a_sc = tl.load(a_sc_ptr + rm * 4 + rks)
        b_sc = tl.load(b_sc_ptr + tl.arange(0, 128)[:, None] * 4 + rks)
        acc = tl.dot_scaled(a, a_sc, "e2m1", b, b_sc, "e2m1")
        tl.store(c_ptr + rm * 128 + rn, acc)

    @triton.jit
    def nvfp4_dot_k64_acc(a_ptr, a_sc_ptr, b_ptr, b_sc_ptr, c_in_ptr, c_out_ptr):
        rm = tl.arange(0, 128)[:, None]
        rkb = tl.arange(0, 32)[None, :]
        rn = tl.arange(0, 128)[None, :]
        rks = tl.arange(0, 4)[None, :]
        a = tl.load(a_ptr + rm * 32 + rkb)
        b = tl.load(b_ptr + tl.arange(0, 32)[:, None] * 128 + rn)
        a_sc = tl.load(a_sc_ptr + rm * 4 + rks)
        b_sc = tl.load(b_sc_ptr + tl.arange(0, 128)[:, None] * 4 + rks)
        c_init = tl.load(c_in_ptr + rm * 128 + rn)
        acc = tl.dot_scaled(a, a_sc, "e2m1", b, b_sc, "e2m1", acc=c_init)
        tl.store(c_out_ptr + rm * 128 + rn, acc)

    def pack_fp4_k64(nibbles: np.ndarray) -> np.ndarray:
        # nibbles: (M, 64) uint8 in 0..15 -> packed (M, 32) uint8 (low nibble = even k, high = odd k)
        return (nibbles[:, 0::2] | (nibbles[:, 1::2] << 4)).astype(np.uint8)

    def pack_fp4_b_k64(nibbles: np.ndarray) -> np.ndarray:
        # nibbles: (64, N) uint8 -> packed (32, N) uint8
        return (nibbles[0::2, :] | (nibbles[1::2, :] << 4)).astype(np.uint8)

    def run_nvfp4(a_nib: np.ndarray, a_sc: np.ndarray, b_nib: np.ndarray, b_sc: np.ndarray) -> np.ndarray:
        a_t = torch.from_numpy(pack_fp4_k64(a_nib)).to(dev).contiguous()
        b_t = torch.from_numpy(pack_fp4_b_k64(b_nib)).to(dev).contiguous()
        as_t = torch.from_numpy(a_sc).to(dev).to(torch.float8_e4m3fn).contiguous()
        bs_t = torch.from_numpy(b_sc).to(dev).to(torch.float8_e4m3fn).contiguous()
        c_t = torch.zeros((128, 128), device=dev, dtype=torch.float32)
        nvfp4_dot_k64[(1,)](a_t, as_t, b_t, bs_t, c_t, num_warps=4)
        torch.cuda.synchronize(dev)
        return c_t.view(torch.int32).cpu().numpy()

    def run_nvfp4_raw_scales(
        a_nib: np.ndarray,
        a_sc_u8: np.ndarray,
        b_nib: np.ndarray,
        b_sc_u8: np.ndarray,
        c_f32_scalar: float = 0.0,
        *,
        include_ptx: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        a_t = torch.from_numpy(pack_fp4_k64(a_nib)).to(dev).contiguous()
        b_t = torch.from_numpy(pack_fp4_b_k64(b_nib)).to(dev).contiguous()
        as_t = torch.from_numpy(a_sc_u8).to(dev).view(torch.float8_e4m3fn).contiguous()
        bs_t = torch.from_numpy(b_sc_u8).to(dev).view(torch.float8_e4m3fn).contiguous()
        c_in = torch.full((128, 128), c_f32_scalar, device=dev, dtype=torch.float32)
        c_out = torch.zeros((128, 128), device=dev, dtype=torch.float32)
        compiled = nvfp4_dot_k64_acc[(1,)](a_t, as_t, b_t, bs_t, c_in, c_out, num_warps=4)
        torch.cuda.synchronize(dev)
        ptx_lines = []
        if include_ptx and hasattr(compiled, "asm") and "ptx" in compiled.asm:
            ptx_lines = [
                ln.strip()
                for ln in compiled.asm["ptx"].splitlines()
                if "tcgen05.mma" in ln
            ][:8]
        c_f32 = c_out.cpu().numpy()
        return c_f32, c_f32.view(np.int32), ptx_lines

    try:
        rng4 = np.random.default_rng(77)
        a_nib = rng4.integers(0, 16, size=(128, 64), dtype=np.uint8)
        b_nib = rng4.integers(0, 16, size=(64, 128), dtype=np.uint8)
        # Distinct NET E4M3 scales across the 4 blocks of 16 elements (1.0, 2.0, 0.5, 4.0)
        a_sc4 = np.tile(np.array([1.0, 2.0, 0.5, 4.0], dtype=np.float32), (128, 1))
        b_sc4 = np.tile(np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32), (128, 1))

        ref4 = run_nvfp4(a_nib, a_sc4, b_nib, b_sc4)

        within4 = []
        for _ in range(8):
            perm = np.concatenate([blk * 16 + rng4.permutation(16) for blk in range(4)])
            u32 = run_nvfp4(a_nib[:, perm], a_sc4, b_nib[perm, :], b_sc4)
            within4.append(int(np.sum(u32 != ref4)))

        block4 = []
        for bperm in ([1, 0, 3, 2], [2, 3, 0, 1], [3, 1, 2, 0]):
            perm = np.concatenate([np.arange(b * 16, (b + 1) * 16) for b in bperm])
            u32 = run_nvfp4(a_nib[:, perm], a_sc4[:, bperm], b_nib[perm, :], b_sc4[:, bperm])
            block4.append(int(np.sum(u32 != ref4)))

        perm_c4 = np.arange(64)
        perm_c4[0], perm_c4[16] = 16, 0
        u32_c4 = run_nvfp4(a_nib[:, perm_c4], a_sc4, b_nib[perm_c4, :], b_sc4)
        cross4 = int(np.sum(u32_c4 != ref4))

        # ------------------------------------------------------------------
        # Part 2b: Adversarial Partial-Flag Audit (V_2 subset V_4 subset V_6)
        # 1) Test A (Product-dominant V_2 subset V_4, C = 0):
        #    scales = (2^-9 [0x01], 2^8 [0x78], 1.0 [0x38], 1.0 [0x38]) on both A and B.
        #    k in {0, 1}: A=0.5 (0x1), B=0.5 (0x1) -> two 2^-20 products in same 4-group -> carry to 2^-19.
        #    k in {16, 17}: (1, 1) [0x2, 0x2] and (-1, 1) [0xA, 0x2] -> cancel, anchoring scale floor at 2^-19.
        #    Swap bit 0 and bit 2 inside block 0 (k=1 <-> k=4, inside P_{4,2} but outside P_{2,2,2}):
        #    splits the two 2^-20 products across 4-groups {0..3} and {4..7}.
        # ------------------------------------------------------------------
        def build_sparse_fp4(entries: Sequence[tuple[int, int, int]]) -> tuple[np.ndarray, np.ndarray]:
            aa = np.zeros((128, 64), dtype=np.uint8)
            bb = np.zeros((64, 128), dtype=np.uint8)
            for k_idx, a_nib_val, b_nib_val in entries:
                aa[:, k_idx] = a_nib_val
                bb[k_idx, :] = b_nib_val
            return aa, bb

        a_v2, b_v2 = build_sparse_fp4(((0, 0x1, 0x1), (1, 0x1, 0x1), (16, 0x2, 0x2), (17, 0xA, 0x2)))
        sc_v2 = np.tile(np.array([0x01, 0x78, 0x38, 0x38], dtype=np.uint8), (128, 1))

        f_same4, u_same4, ptx_mma = run_nvfp4_raw_scales(
            a_v2, sc_v2, b_v2, sc_v2, c_f32_scalar=0.0, include_ptx=True
        )

        threshold_probe = None
        for sc1_byte in (0x78, 0x7E):
            for abig_nib in (0x2, 0x4, 0x6, 0x7):
                for sc0_byte in (0x08, 0x04, 0x02, 0x01):
                    sc_try = np.tile(np.array([sc0_byte, sc1_byte, sc0_byte, 0x38], dtype=np.uint8), (128, 1))
                    a_1, b_1 = build_sparse_fp4(
                        ((0, 0x1, 0x1), (16, abig_nib, abig_nib), (17, abig_nib | 0x8, abig_nib))
                    )
                    _, u1, _ = run_nvfp4_raw_scales(a_1, sc_try, b_1, sc_try, c_f32_scalar=0.0)
                    v1 = int(u1[0, 0]) & 0xFFFFFFFF

                    a_2 = a_1.copy()
                    b_2 = b_1.copy()
                    a_2[:, 1] = 0x1
                    b_2[1, :] = 0x1
                    f2, u2, _ = run_nvfp4_raw_scales(a_2, sc_try, b_2, sc_try, c_f32_scalar=0.0)
                    v2 = int(u2[0, 0]) & 0xFFFFFFFF
                    if v1 == 0 and v2 != 0:
                        threshold_probe = (sc0_byte, sc1_byte, abig_nib, v1, v2, float(f2[0, 0]), sc_try)
                        break
                if threshold_probe is not None:
                    break
            if threshold_probe is not None:
                break

        a_subq1 = a_v2.copy()
        b_subq1 = b_v2.copy()
        a_subq1[:, 1] = 0
        b_subq1[1, :] = 0
        f_subq1, u_subq1, _ = run_nvfp4_raw_scales(a_subq1, sc_v2, b_subq1, sc_v2, c_f32_scalar=0.0)

        active_sc = threshold_probe[6] if threshold_probe is not None else sc_v2
        active_abig = threshold_probe[2] if threshold_probe is not None else 0x2

        all_within_and_cross_pairs: dict[str, str] = {}
        for j in [*range(1, 16), 32, 33]:
            aj, bj = build_sparse_fp4(
                ((0, 0x1, 0x1), (j, 0x1, 0x1), (16, active_abig, active_abig), (17, active_abig | 0x8, active_abig))
            )
            _, uj, _ = run_nvfp4_raw_scales(aj, active_sc, bj, active_sc, c_f32_scalar=0.0)
            all_within_and_cross_pairs[f"0_and_{j}"] = hex(int(uj[0, 0]) & 0xFFFFFFFF)

        # Check all P_{2,2,2} permutations on Test A (permute within each 4-group, permute 4-groups within 16-blocks, permute 16-blocks + scales)
        p222_flips_on_testA = []
        for _ in range(16):
            # Random within-4-group + random 4-group-within-16-block + random whole-16-block
            bperm16 = rng4.permutation(4)
            perm64 = []
            for blk16 in bperm16:
                g4_order = rng4.permutation(4)
                for g4 in g4_order:
                    base = blk16 * 16 + g4 * 4
                    perm64.extend(base + rng4.permutation(4))
            perm64_arr = np.array(perm64, dtype=np.int64)
            _, u_p222, _ = run_nvfp4_raw_scales(
                a_v2[:, perm64_arr],
                sc_v2[:, bperm16],
                b_v2[perm64_arr, :],
                sc_v2[:, bperm16],
                c_f32_scalar=0.0,
            )
            p222_flips_on_testA.append(int(np.sum(u_p222 != u_same4)))

        # ------------------------------------------------------------------
        # 2) Test B (Accumulator-dominant V_4 subset V_6 with ALL FOUR SCALES EQUAL = 1.0 [0x38], C = +2^34):
        #    Exact mathematical dot product is 100% invariant to ANY permutation of K=0..63!
        #    Two products of -0.25 (-0.5 * +0.5 -> 0x9 * 0x1), quantum = 2^(34-35) = 0.5:
        #    - k=(0, 1) [same 4-group]: sum = -0.5 -> C - 0.5 truncates down 1 ULP under RZ!
        #    - k=(0, 4) [diff 4-group, SAME 16-block]: sum = -0.5 -> also truncates down 1 ULP!
        #    - k=(0, 16) [SPLIT across 16-blocks, EQUAL scales=1.0]: each block -0.25 truncates to 0 -> stays C!
        # ------------------------------------------------------------------
        sc_eq = np.full((128, 4), 0x38, dtype=np.uint8)
        c_dom = float(2**34)

        def make_pair_case(idx0: int, idx1: int) -> int:
            aa, bb = build_sparse_fp4(((idx0, 0x9, 0x1), (idx1, 0x9, 0x1)))
            _, uu, _ = run_nvfp4_raw_scales(aa, sc_eq, bb, sc_eq, c_f32_scalar=c_dom)
            return int(uu[0, 0])

        u_b_01 = make_pair_case(0, 1)
        u_b_04 = make_pair_case(0, 4)
        u_b_0_16 = make_pair_case(0, 16)

        out["nvfp4"] = {
            "status": "ok",
            "ptx_mma_instructions": ptx_mma,
            "total_outputs": 128 * 128,
            "within_block_flips_8_perms": within4,
            "whole_block_flips_3_perms": block4,
            "cross_block_scale_ownership_flips": cross4,
            "partial_flag_audit": {
                "testA_product_dominant_V2_in_V4": {
                    "subquantum_1term_k0_only_f32": float(f_subq1[0, 0]),
                    "subquantum_1term_k0_only_hex": hex(int(u_subq1[0, 0]) & 0xFFFFFFFF),
                    "subquantum_2term_k0_k1_f32": float(f_same4[0, 0]),
                    "subquantum_2term_k0_k1_hex": hex(int(u_same4[0, 0]) & 0xFFFFFFFF),
                    "calibrated_threshold_params": (
                        {
                            "sc0_byte": hex(threshold_probe[0]),
                            "sc1_byte": hex(threshold_probe[1]),
                            "abig_nib": hex(threshold_probe[2]),
                            "one_term_hex": hex(threshold_probe[3]),
                            "two_term_k0_k1_hex": hex(threshold_probe[4]),
                            "two_term_k0_k1_f32": threshold_probe[5],
                        }
                        if threshold_probe is not None
                        else None
                    ),
                    "all_pairs_at_threshold_hex": all_within_and_cross_pairs,
                    "within_block0_carry_count_of_15": sum(
                        1 for j in range(1, 16) if all_within_and_cross_pairs[f"0_and_{j}"] != "0x0"
                    ),
                    "within_block0_zero_count_of_15": sum(
                        1 for j in range(1, 16) if all_within_and_cross_pairs[f"0_and_{j}"] == "0x0"
                    ),
                    "p222_stabilizer_16_random_perms_flips": p222_flips_on_testA,
                },
                "testB_c_dominant_equal_scales_V4_in_V6": {
                    "c_init_f32": c_dom,
                    "c_init_hex": hex(int(np.float32(c_dom).view(np.uint32))),
                    "all_block_scales": "1.0 (0x38)",
                    "k0_k1_same_4group_hex": hex(u_b_01 & 0xFFFFFFFF),
                    "k0_k4_diff_4group_same_16block_hex": hex(u_b_04 & 0xFFFFFFFF),
                    "k0_k16_split_16block_equal_scale_hex": hex(u_b_0_16 & 0xFFFFFFFF),
                    "same_16block_matches_same_4group": bool(u_b_01 == u_b_04),
                    "split_16block_diverges_under_equal_scales": bool(u_b_04 != u_b_0_16),
                },
            },
        }
    except Exception as exc:
        out["nvfp4"] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

    return out


@app.local_entrypoint()
def main() -> None:
    t0 = time.perf_counter()
    res = probe_b200_block_scaled.remote()
    res["wall_seconds"] = round(time.perf_counter() - t0, 1)
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    print(f"Saved to {OUT_JSON}")
