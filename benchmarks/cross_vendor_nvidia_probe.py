"""Matching zero-custom-kernel NVIDIA multi-generation probe (`L4`, `H100!`, `B200`).

Runs the exact same deterministic inputs as `cross_vendor_tpu_probe.py` to test:
1. `bf16` Tensor Core K-atom width, fractional window bits, and leaf rounding mode (`RZ` vs `RNE`).
2. `INT8 -> INT32` Tensor Core (`torch._int_mm`) + `E8M0` `K = 64` chunk bridge (`L4 == H100 == B200 == TPU == CPU`).
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

app = modal.App("fio-cross-vendor-int8-probe")
image = modal.Image.debian_slim(python_version="3.12").pip_install("torch", "numpy")
OUT_JSON = Path(__file__).resolve().parent / "results" / "cross_vendor_tpu_nvidia_probe.json"


def _probe_gpu() -> str:
    import hashlib

    import numpy as np
    import torch

    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    info: dict[str, object] = {
        "device_name": str(torch.cuda.get_device_name(0)),
        "cc": f"sm_{props.major}{props.minor}",
        "torch_version": str(torch.__version__),
    }

    def bf16_mm_f32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.mm(a, b, out_dtype=torch.float32)

    a_ones = torch.ones((256, 256), device=dev, dtype=torch.bfloat16)
    swap_probe: dict[str, object] = {}
    for d in (1, 2, 4, 8, 16, 32):
        b0 = np.zeros((256, 256), dtype=np.float32)
        b1 = np.zeros((256, 256), dtype=np.float32)
        b0[0, :], b0[d, :], b0[2 * d, :] = float(2**24), -float(2**24), 1.0
        b1[0, :], b1[d, :], b1[2 * d, :] = float(2**24), 1.0, -float(2**24)
        v0 = float(bf16_mm_f32(a_ones, torch.from_numpy(b0).to(dev, torch.bfloat16))[0, 0].item())
        v1 = float(bf16_mm_f32(a_ones, torch.from_numpy(b1).to(dev, torch.bfloat16))[0, 0].item())
        swap_probe[f"stride_{d}"] = {"cancel_first": v0, "add_small_first": v1, "order_free": v0 == v1}

    window_probe: dict[str, float] = {}
    for k in (0, 1, 2):
        bw = np.zeros((256, 256), dtype=np.float32)
        bw[0, :], bw[1, :], bw[2, :] = float(2**24), float(2.0 ** (-k)), -float(2**24)
        window_probe[f"cancel_2^-{k}"] = float(
            bf16_mm_f32(a_ones, torch.from_numpy(bw).to(dev, torch.bfloat16))[0, 0].item()
        )

    btie_even = np.zeros((256, 256), dtype=np.float32)
    btie_even[0, :], btie_even[1, :] = 1.0, float(2.0**-24)
    btie_odd = np.zeros((256, 256), dtype=np.float32)
    btie_odd[0, :], btie_odd[1, :], btie_odd[2, :] = 1.0, float(2.0**-23), float(2.0**-24)
    btie_three_q = np.zeros((256, 256), dtype=np.float32)
    btie_three_q[0, :], btie_three_q[1, :] = 1.0, float(2.0**-24) + float(2.0**-25)
    window_probe["tie_even_1_plus_half_ulp_minus_1"] = float(
        bf16_mm_f32(a_ones, torch.from_numpy(btie_even).to(dev, torch.bfloat16))[0, 0].item() - 1.0
    )
    window_probe["tie_odd_1p1ulp_plus_half_ulp_minus_1"] = float(
        bf16_mm_f32(a_ones, torch.from_numpy(btie_odd).to(dev, torch.bfloat16))[0, 0].item() - 1.0
    )
    window_probe["three_quarter_ulp_minus_1"] = float(
        bf16_mm_f32(a_ones, torch.from_numpy(btie_three_q).to(dev, torch.bfloat16))[0, 0].item() - 1.0
    )

    def det_bf16_np(rows: int, cols: int, salt: int) -> np.ndarray:
        r = np.arange(rows, dtype=np.uint64)[:, None]
        c = np.arange(cols, dtype=np.uint64)[None, :]
        h = (r * np.uint64(6364136223846793005) + c * np.uint64(1442695040888963407) + np.uint64(salt)) >> np.uint64(48)
        return ((h.astype(np.int32) % 511) - 255).astype(np.float32) * (1.0 / 128.0)

    k_dim, n_dim = 14336, 1024
    x_full = torch.from_numpy(det_bf16_np(256, k_dim, 101)).to(dev, torch.bfloat16)
    w_kn = torch.from_numpy(det_bf16_np(k_dim, n_dim, 202)).to(dev, torch.bfloat16)
    bf16_b1_f32 = bf16_mm_f32(x_full[:1], w_kn)[0].cpu().numpy()
    bf16_b256_f32 = bf16_mm_f32(x_full, w_kn)[0].cpu().numpy()

    acc_c256 = torch.zeros((16, n_dim), device=dev, dtype=torch.float32)
    x_p16 = torch.zeros((16, k_dim), device=dev, dtype=torch.bfloat16)
    x_p16[0] = x_full[0]
    for c_idx in range(k_dim // 256):
        s0, s1 = c_idx * 256, (c_idx + 1) * 256
        acc_c256 = acc_c256 + bf16_mm_f32(x_p16[:, s0:s1], w_kn[s0:s1, :])
    bf16_c256_b1 = acc_c256[0].cpu().numpy()

    def det_i8(rows: int, cols: int, salt: int) -> np.ndarray:
        r = np.arange(rows, dtype=np.uint64)[:, None]
        c = np.arange(cols, dtype=np.uint64)[None, :]
        h = (r * np.uint64(2862933555777941757) + c * np.uint64(3037000493) + np.uint64(salt)) >> np.uint64(48)
        return ((h.astype(np.int32) % 251) - 125).astype(np.int8)

    kc, nc = 4096, 1024
    a_i8 = det_i8(256, kc, 303)
    b_i8 = det_i8(kc, nc, 404)
    sa = (2.0 ** ((np.abs(det_i8(256, kc // 64, 505)).astype(np.int32) % 6) - 10)).astype(np.float32)
    sb = (2.0 ** ((np.abs(det_i8(kc // 64, nc, 606)).astype(np.int32) % 6) - 10)).astype(np.float32)

    def int_mm_tc(a_mat_np: np.ndarray, b_mat_np: np.ndarray) -> torch.Tensor:
        b_orig = a_mat_np.shape[0]
        m_pad = max(32, ((b_orig + 31) // 32) * 32)
        if m_pad > b_orig:
            a_pad = np.zeros((m_pad, a_mat_np.shape[1]), dtype=np.int8)
            a_pad[:b_orig] = a_mat_np
        else:
            a_pad = a_mat_np
        a_t = torch.from_numpy(a_pad).to(dev).contiguous()
        b_col = torch.from_numpy(b_mat_np.T).to(dev).contiguous().t()
        return torch._int_mm(a_t, b_col)[:b_orig]

    def run_mxint8_chunk64(a_np: np.ndarray, b_np: np.ndarray, permute_within_chunk: bool = False) -> np.ndarray:
        b_cur = a_np.shape[0]
        acc = torch.zeros((b_cur, nc), device=dev, dtype=torch.float32)
        for c_idx in range(kc // 64):
            s0, s1 = c_idx * 64, (c_idx + 1) * 64
            ac, bc = a_np[:, s0:s1], b_np[s0:s1, :]
            if permute_within_chunk:
                p = (np.arange(64) * 19 + 7) % 64
                ac, bc = ac[:, p], bc[p, :]
            prod_i32 = int_mm_tc(ac, bc)
            scale = torch.from_numpy(sa[:b_cur, c_idx : c_idx + 1] * sb[c_idx : c_idx + 1, :]).to(dev)
            acc = acc + prod_i32.float() * scale
        return acc.cpu().numpy()

    raw_i32 = int_mm_tc(a_i8, b_i8).cpu().numpy()
    out_b1 = run_mxint8_chunk64(a_i8[:1], b_i8, False)[0]
    out_b256 = run_mxint8_chunk64(a_i8, b_i8, False)[0]
    out_perm = run_mxint8_chunk64(a_i8, b_i8, True)[0]

    info["swap_probe"] = swap_probe
    info["window_probe"] = window_probe
    info["bf16_stock_b1_row0_f32_sha256"] = hashlib.sha256(bf16_b1_f32.tobytes()).hexdigest()
    info["bf16_stock_b256_row0_f32_sha256"] = hashlib.sha256(bf16_b256_f32.tobytes()).hexdigest()
    info["bf16_chunk256_b1_row0_f32_sha256"] = hashlib.sha256(bf16_c256_b1.tobytes()).hexdigest()
    info["bf16_b1_vs_b256_f32_flips"] = int((bf16_b1_f32.view(np.uint32) != bf16_b256_f32.view(np.uint32)).sum())
    info["mxint8_bridge"] = {
        "raw_i32_256x1024_sha256": hashlib.sha256(raw_i32.tobytes()).hexdigest(),
        "mxint8_chunk64_row0_f32_sha256": hashlib.sha256(out_b256.tobytes()).hexdigest(),
        "b1_eq_b256_zero_flips": bool(np.array_equal(out_b1.view(np.uint32), out_b256.view(np.uint32))),
        "intra_chunk_perm_zero_flips": bool(np.array_equal(out_b256.view(np.uint32), out_perm.view(np.uint32))),
    }
    return json.dumps(info)


@app.function(image=image, gpu="L4", timeout=300)
def run_l4() -> str:
    return _probe_gpu()


@app.function(image=image, gpu="H100!", timeout=300)
def run_h100() -> str:
    return _probe_gpu()


@app.function(image=image, gpu="B200", timeout=300)
def run_b200() -> str:
    return _probe_gpu()


@app.local_entrypoint()
def main() -> None:
    h_l4, h_h100, h_b200 = run_l4.spawn(), run_h100.spawn(), run_b200.spawn()
    existing = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}
    existing.update({"l4": json.loads(h_l4.get()), "h100": json.loads(h_h100.get()), "b200": json.loads(h_b200.get())})
    OUT_JSON.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
    print(f"Saved -> {OUT_JSON}")
