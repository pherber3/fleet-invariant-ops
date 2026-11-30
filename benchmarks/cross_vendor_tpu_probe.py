"""Zero-custom-kernel Google TPU MXU silicon probe (`TPU v5e` / `v6e`).

Measures:
1. MXU internal `bf16` K-atom width, fractional window bits, and leaf rounding mode (`RNE` vs `RZ`).
2. Stock `XLA` batch-size bit flips on Deep-K (`14,336 x 1,024`) across `B = 1..1,024` (both dyadic and multi-exponent `bf16`).
3. Canonical `K = 256` chunked `bf16` matmul (`B = 1` == `B = 256` parity).
4. Cross-vendor `MXINT8` (`int8 -> int32` + `E8M0` power-of-two scales, `K = 64` chunks) matching NVIDIA `L4`/`H100`/`B200` and `x86` CPU bit-for-bit.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys

import numpy as np

try:
    import jax
    import jax.numpy as jnp
except ImportError:
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "jax[tpu]",
            "-f",
            "https://storage.googleapis.com/jax-releases/libtpu_releases.html",
        ]
    )
    import jax
    import jax.numpy as jnp


@jax.jit
def mxu_f32(a: jax.Array, b: jax.Array) -> jax.Array:
    return jax.lax.dot_general(a, b, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)


@jax.jit
def mxu_i32(a: jax.Array, b: jax.Array) -> jax.Array:
    return jax.lax.dot_general(a, b, (((1,), (0,)), ((), ())), preferred_element_type=jnp.int32)


def det_bf16(rows: int, cols: int, salt: int) -> jax.Array:
    r = np.arange(rows, dtype=np.uint64)[:, None]
    c = np.arange(cols, dtype=np.uint64)[None, :]
    h = (r * np.uint64(6364136223846793005) + c * np.uint64(1442695040888963407) + np.uint64(salt)) >> np.uint64(48)
    vals = ((h.astype(np.int32) % 511) - 255).astype(np.float32) * (1.0 / 128.0)
    return jnp.asarray(vals, dtype=jnp.bfloat16)


def det_bf16_wide(rows: int, cols: int, salt: int) -> jax.Array:
    r = np.arange(rows, dtype=np.uint64)[:, None]
    c = np.arange(cols, dtype=np.uint64)[None, :]
    h = (r * np.uint64(6364136223846793005) + c * np.uint64(1442695040888963407) + np.uint64(salt)) >> np.uint64(32)
    u = h.astype(np.uint32)
    mant = 1.0 + ((u & 0x7F).astype(np.float32) / 128.0)
    exp = (((u >> 7) % 13).astype(np.int32)) - 6
    sign = np.where(((u >> 12) & 1) == 0, 1.0, -1.0).astype(np.float32)
    return jnp.asarray(sign * np.ldexp(mant, exp), dtype=jnp.bfloat16)


def det_i8(rows: int, cols: int, salt: int) -> np.ndarray:
    r = np.arange(rows, dtype=np.uint64)[:, None]
    c = np.arange(cols, dtype=np.uint64)[None, :]
    h = (r * np.uint64(2862933555777941757) + c * np.uint64(3037000493) + np.uint64(salt)) >> np.uint64(48)
    return ((h.astype(np.int32) % 251) - 125).astype(np.int8)


def main() -> None:
    dev = jax.devices()[0]
    info: dict[str, object] = {
        "backend": jax.default_backend(),
        "device_kind": dev.device_kind,
        "num_devices": len(jax.devices()),
        "jax_version": jax.__version__,
    }

    # 1. MXU atom-width, window, and RNE-vs-RZ probe (256x256 forces MXU systolic execution)
    swap_probe: dict[str, object] = {}
    a_ones = jnp.ones((256, 256), dtype=jnp.bfloat16)
    for d in (1, 2, 4, 8, 16, 32, 64):
        b0 = np.zeros((256, 256), dtype=np.float32)
        b1 = np.zeros((256, 256), dtype=np.float32)
        b0[0, :] = float(2**24)
        b0[d, :] = -float(2**24)
        b0[2 * d, :] = 1.0
        b1[0, :] = float(2**24)
        b1[d, :] = 1.0
        b1[2 * d, :] = -float(2**24)
        v0 = float(mxu_f32(a_ones, jnp.asarray(b0, dtype=jnp.bfloat16))[0, 0])
        v1 = float(mxu_f32(a_ones, jnp.asarray(b1, dtype=jnp.bfloat16))[0, 0])
        swap_probe[f"stride_{d}"] = {"cancel_first": v0, "add_small_first": v1, "order_free": v0 == v1}

    b_adj0 = np.zeros((256, 256), dtype=np.float32)
    b_adj1 = np.zeros((256, 256), dtype=np.float32)
    b_adj0[0, :], b_adj0[1, :], b_adj0[2, :] = float(2**24), -float(2**24), 1.0
    b_adj1[0, :], b_adj1[1, :], b_adj1[2, :] = 1.0, float(2**24), -float(2**24)
    swap_probe["pair_01_vs_12"] = {
        "2p24_neg2p24_1": float(mxu_f32(a_ones, jnp.asarray(b_adj0, dtype=jnp.bfloat16))[0, 0]),
        "1_2p24_neg2p24": float(mxu_f32(a_ones, jnp.asarray(b_adj1, dtype=jnp.bfloat16))[0, 0]),
    }

    window_probe: dict[str, float] = {}
    for k in (0, 1, 2):
        bw = np.zeros((256, 256), dtype=np.float32)
        bw[0, :], bw[1, :], bw[2, :] = float(2**24), float(2.0 ** (-k)), -float(2**24)
        window_probe[f"cancel_2^-{k}"] = float(mxu_f32(a_ones, jnp.asarray(bw, dtype=jnp.bfloat16))[0, 0])

    btie_even = np.zeros((256, 256), dtype=np.float32)
    btie_even[0, :], btie_even[1, :] = 1.0, float(2.0**-24)
    btie_odd = np.zeros((256, 256), dtype=np.float32)
    btie_odd[0, :], btie_odd[1, :], btie_odd[2, :] = 1.0, float(2.0**-23), float(2.0**-24)
    btie_three_q = np.zeros((256, 256), dtype=np.float32)
    btie_three_q[0, :], btie_three_q[1, :] = 1.0, float(2.0**-24) + float(2.0**-25)
    window_probe["tie_even_1_plus_half_ulp_minus_1"] = float(
        np.asarray(mxu_f32(a_ones, jnp.asarray(btie_even, dtype=jnp.bfloat16))[0, 0], dtype=np.float32) - np.float32(1.0)
    )
    window_probe["tie_odd_1p1ulp_plus_half_ulp_minus_1"] = float(
        np.asarray(mxu_f32(a_ones, jnp.asarray(btie_odd, dtype=jnp.bfloat16))[0, 0], dtype=np.float32) - np.float32(1.0)
    )
    window_probe["three_quarter_ulp_minus_1"] = float(
        np.asarray(mxu_f32(a_ones, jnp.asarray(btie_three_q, dtype=jnp.bfloat16))[0, 0], dtype=np.float32)
        - np.float32(1.0)
    )

    # 2. Stock XLA batch-invariance sweeps (dyadic & wide multi-exponent bf16 on 14,336 x 1,024)
    k_dim, n_dim = 14336, 1024
    x_full = det_bf16(1024, k_dim, 101)
    w_kn = det_bf16(k_dim, n_dim, 202)
    ref_f32 = np.asarray(mxu_f32(x_full[:1], w_kn)[0], dtype=np.float32)
    ref_u16 = np.asarray(jax.lax.bitcast_convert_type(jnp.asarray(ref_f32, dtype=jnp.bfloat16), jnp.uint16))

    batch_flips: dict[str, dict[str, int]] = {}
    for b_sz in (1, 2, 4, 6, 8, 12, 16, 32, 64, 128, 256, 512, 1024):
        yb_f32 = np.asarray(mxu_f32(x_full[:b_sz], w_kn)[0], dtype=np.float32)
        yb_u16 = np.asarray(jax.lax.bitcast_convert_type(jnp.asarray(yb_f32, dtype=jnp.bfloat16), jnp.uint16))
        batch_flips[str(b_sz)] = {
            "f32_flips": int((yb_f32.view(np.uint32) != ref_f32.view(np.uint32)).sum()),
            "bf16_flips": int((yb_u16 != ref_u16).sum()),
        }

    xw_full = det_bf16_wide(1024, k_dim, 101)
    ww_kn = det_bf16_wide(k_dim, n_dim, 202)
    ref_w_f32 = np.asarray(mxu_f32(xw_full[:1], ww_kn)[0], dtype=np.float32)
    ref_w_u16 = np.asarray(jax.lax.bitcast_convert_type(jnp.asarray(ref_w_f32, dtype=jnp.bfloat16), jnp.uint16))
    wide_flips: dict[str, dict[str, int]] = {}
    for b_sz in (1, 2, 4, 6, 8, 12, 16, 32, 64, 128, 256, 512, 1024):
        yb_f32 = np.asarray(mxu_f32(xw_full[:b_sz], ww_kn)[0], dtype=np.float32)
        yb_u16 = np.asarray(jax.lax.bitcast_convert_type(jnp.asarray(yb_f32, dtype=jnp.bfloat16), jnp.uint16))
        wide_flips[str(b_sz)] = {
            "f32_flips": int((yb_f32.view(np.uint32) != ref_w_f32.view(np.uint32)).sum()),
            "bf16_flips": int((yb_u16 != ref_w_u16).sum()),
        }

    def run_bf16_chunk256(x_in: jax.Array, w_in: jax.Array) -> np.ndarray:
        b_cur = x_in.shape[0]
        pad_b = ((b_cur + 15) // 16) * 16
        x_p = jnp.pad(x_in, ((0, pad_b - b_cur), (0, 0))) if pad_b > b_cur else x_in
        acc = jnp.zeros((pad_b, w_in.shape[1]), dtype=jnp.float32)
        for c_idx in range(w_in.shape[0] // 256):
            s0, s1 = c_idx * 256, (c_idx + 1) * 256
            acc = acc + mxu_f32(x_p[:, s0:s1], w_in[s0:s1, :])
        return np.asarray(acc[:b_cur], dtype=np.float32)

    bf16_c256_b1 = run_bf16_chunk256(x_full[:1], w_kn)[0]
    bf16_c256_b256 = run_bf16_chunk256(x_full[:256], w_kn)[0]

    # 3. Cross-vendor MXINT8 (int8 -> int32 + E8M0 power-of-two scales, K=64 chunks)
    kc, nc = 4096, 1024
    a_i8 = det_i8(256, kc, 303)
    b_i8 = det_i8(kc, nc, 404)
    sa = (2.0 ** ((np.abs(det_i8(256, kc // 64, 505)).astype(np.int32) % 6) - 10)).astype(np.float32)
    sb = (2.0 ** ((np.abs(det_i8(kc // 64, nc, 606)).astype(np.int32) % 6) - 10)).astype(np.float32)

    def run_mxint8_chunk64(a_np: np.ndarray, b_np: np.ndarray, permute_within_chunk: bool = False) -> np.ndarray:
        b_cur = a_np.shape[0]
        acc = jnp.zeros((b_cur, nc), dtype=jnp.float32)
        for c_idx in range(kc // 64):
            s0, s1 = c_idx * 64, (c_idx + 1) * 64
            ac, bc = a_np[:, s0:s1], b_np[s0:s1, :]
            if permute_within_chunk:
                p = (np.arange(64) * 19 + 7) % 64
                ac, bc = ac[:, p], bc[p, :]
            prod_i32 = mxu_i32(jnp.asarray(ac), jnp.asarray(bc))
            scale = jnp.asarray(sa[:b_cur, c_idx : c_idx + 1] * sb[c_idx : c_idx + 1, :])
            acc = acc + prod_i32.astype(jnp.float32) * scale
        return np.asarray(acc, dtype=np.float32)

    raw_i32 = np.asarray(mxu_i32(jnp.asarray(a_i8), jnp.asarray(b_i8)), dtype=np.int32)
    out_b1 = run_mxint8_chunk64(a_i8[:1], b_i8, False)[0]
    out_b256 = run_mxint8_chunk64(a_i8, b_i8, False)[0]
    out_perm = run_mxint8_chunk64(a_i8, b_i8, True)[0]

    info["mxu_swap_probe"] = swap_probe
    info["mxu_window_probe"] = window_probe
    info["bf16_stock_b1_row0_f32_sha256"] = hashlib.sha256(ref_f32.tobytes()).hexdigest()
    info["bf16_stock_b256_row0_f32_sha256"] = hashlib.sha256(
        np.asarray(mxu_f32(x_full[:256], w_kn)[0], dtype=np.float32).tobytes()
    ).hexdigest()
    info["bf16_chunk256_b1_row0_f32_sha256"] = hashlib.sha256(bf16_c256_b1.tobytes()).hexdigest()
    info["bf16_chunk256_b1_eq_b256"] = bool(np.array_equal(bf16_c256_b1.view(np.uint32), bf16_c256_b256.view(np.uint32)))
    info["xla_bf16_batch_flips_K14336xN1024"] = batch_flips
    info["wide_bf16_b1_f32_sha256"] = hashlib.sha256(ref_w_f32.tobytes()).hexdigest()
    info["xla_wide_bf16_batch_flips_K14336xN1024"] = wide_flips
    info["mxint8_bridge"] = {
        "raw_i32_256x1024_sha256": hashlib.sha256(raw_i32.tobytes()).hexdigest(),
        "mxint8_chunk64_row0_f32_sha256": hashlib.sha256(out_b256.tobytes()).hexdigest(),
        "b1_eq_b256_zero_flips": bool(np.array_equal(out_b1.view(np.uint32), out_b256.view(np.uint32))),
        "intra_chunk_perm_zero_flips": bool(np.array_equal(out_b256.view(np.uint32), out_perm.view(np.uint32))),
    }
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
