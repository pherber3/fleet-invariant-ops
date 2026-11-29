"""
Hardware-Independent Canonical Slab Plan & F2 Coset Config Filter (`slab_plan.py`).

Defines:
  - `CANONICAL_BK = 64`
  - `canonical_slab_plan(K, N)` — purely a function of `(K, N)` (never batch size `M`,
    never `num_sms`), guaranteeing bit-exact cross-chip (`H100 == H200 == B200`) parity.
  - `build_coset_schedule(...)` and `filter_coset_configs(...)`,
    which lazily import `fleet_invariant_ops.verify.f2_flag_algebra` so package import
    incurs zero eager verification-stack overhead.
  - `make_adversarial_probe_tensors(...)` for silicon MMA atom coset discovery.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import torch

CANONICAL_BK: int = 64


def canonical_slab_plan(K: int, N: int, block_k: int = CANONICAL_BK) -> tuple[int, int]:
    """
    Compute `(n_slabs, slab_tiles)` strictly from `(K, N)` — never from `M` (batch size)
    and never from `num_sms`, ensuring bit-exact cross-chip (`H100 == B200`) identity.

    First-principles occupancy formula:
      `n_tiles_64 = cdiv(N, 64)`; `target = pow2_ceil(cdiv(224, n_tiles_64))` capped at `8`.
      At `M <= 64`, `n_tiles_64 * n_slabs >= 224` keeps 1.5+ CTAs per SM across Hopper and
      Blackwell while leaving wide projections (`N >= 14336`) at `n_slabs = 1`.
    """
    k_tiles = (K + block_k - 1) // block_k
    if k_tiles <= 1:
        return 1, 1
    n_tiles_64 = max(1, (N + 63) // 64)
    raw_target = (224 + n_tiles_64 - 1) // n_tiles_64
    target = 1
    while target < raw_target and target < 8:
        target <<= 1
    target = min(target, k_tiles)
    slab_tiles = (k_tiles + target - 1) // target
    n_slabs = (k_tiles + slab_tiles - 1) // slab_tiles
    return n_slabs, slab_tiles


def build_coset_schedule(
    block_k: int,
    split_k: int,
    n_slabs_cap: int,
    k_bits_total: int = 12,
    atom_tag: str = "Atom_Silicon",
) -> tuple[Any, str]:
    """Model a canonical slab-folded reduction schedule in `f2_flag_algebra` (lazy import)."""
    from .verify.f2_flag_algebra import (
        LinearLayout,
        ReductionStage,
        TypedReductionSchedule,
    )

    d_bk = block_k.bit_length() - 1
    if n_slabs_cap <= 1:
        if split_k != 1:
            d_cta = split_k.bit_length() - 1
            d_iter = max(d_bk, k_bits_total - d_cta)
            hw_dims = {"Reg": 0, "Thr": 0, "Wrp": 0, "CTA_K": d_cta, "Iter_K": d_iter}
            d_tot = d_cta + d_iter
            L_red = tuple(1 << (d_iter + i) for i in range(d_cta)) + tuple(1 << i for i in range(d_iter))
            lay = LinearLayout(hw_dims, 0, d_tot, (0,) * d_tot, L_red)
            sched = TypedReductionSchedule(
                lay,
                [
                    ReductionStage("Comb", tuple(1 << (d_cta + i) for i in range(d_bk))),
                    ReductionStage("Comb", tuple(1 << (d_cta + i) for i in range(d_bk, d_iter))),
                    ReductionStage("Comb", tuple(1 << i for i in range(d_cta))),
                ],
                name=f"coset_n1_bk{block_k}_sk{split_k}",
            )
            return sched, atom_tag
        hw_dims = {"Reg": 0, "Thr": 0, "Wrp": 0, "CTA_K": 0, "Iter_K": k_bits_total}
        lay = LinearLayout(
            hw_dims, 0, k_bits_total, (0,) * k_bits_total, tuple(1 << i for i in range(k_bits_total))
        )
        sched = TypedReductionSchedule(
            lay,
            [
                ReductionStage("Comb", tuple(1 << i for i in range(d_bk))),
                ReductionStage("Comb", tuple(1 << i for i in range(d_bk, k_bits_total))),
            ],
            name=f"coset_n1_bk{block_k}_sk1",
        )
        return sched, atom_tag

    d_slabs = min(n_slabs_cap.bit_length() - 1, max(1, k_bits_total - d_bk))
    d_slab_inner = k_bits_total - d_slabs
    d_cta = split_k.bit_length() - 1
    if d_bk > d_slab_inner or split_k > n_slabs_cap:
        hw_dims = {"Reg": 0, "Thr": 0, "Wrp": 0, "CTA_K": 0, "Iter_K": k_bits_total}
        lay = LinearLayout(
            hw_dims, 0, k_bits_total, (0,) * k_bits_total, tuple(1 << i for i in range(k_bits_total))
        )
        return (
            TypedReductionSchedule(
                lay, [ReductionStage("Comb", tuple(1 << i for i in range(k_bits_total)))], name="invalid"
            ),
            atom_tag,
        )

    d_cta_eff = min(d_cta, d_slabs)
    d_iter_slab = d_slabs - d_cta_eff
    hw_dims = {"Reg": 0, "Thr": 0, "Wrp": 0, "CTA_K": d_cta_eff, "Iter_K": d_slab_inner + d_iter_slab}
    L_out = (0,) * k_bits_total
    L_red = [0] * k_bits_total
    iter_lo = d_cta_eff
    for i in range(d_slab_inner):
        L_red[iter_lo + i] = 1 << i
    slab_basis: list[int] = []
    for j in range(d_iter_slab):
        L_red[iter_lo + d_slab_inner + j] = 1 << (d_slab_inner + j)
        slab_basis.append(1 << (iter_lo + d_slab_inner + j))
    for j in range(d_cta_eff):
        L_red[j] = 1 << (d_slab_inner + d_iter_slab + j)
        slab_basis.append(1 << j)
    lay = LinearLayout(hw_dims, 0, k_bits_total, L_out, tuple(L_red))
    stages = [ReductionStage("Comb", tuple(1 << (iter_lo + i) for i in range(d_bk)))]
    if d_slab_inner > d_bk:
        stages.append(ReductionStage("Comb", tuple(1 << (iter_lo + i) for i in range(d_bk, d_slab_inner))))
    stages.append(ReductionStage("Comb", tuple(slab_basis)))
    return TypedReductionSchedule(lay, stages, name=f"coset_n{n_slabs_cap}_bk{block_k}_sk{split_k}"), atom_tag


def filter_coset_configs(
    raw_configs: Sequence[Any],
    n_slabs_cap: int,
    allowed_atom_class: str | None = None,
    atom_class_by_key: dict[tuple[int, int, int, int, bool], str] | None = None,
) -> tuple[list[Any], dict[str, Any]]:
    """Filter candidate kernel configs by silicon MMA atom class and F2 schedule equivalence."""
    from .verify.f2_flag_algebra import check_schedule_equivalence

    ref_atom = allowed_atom_class or "Atom_Default"
    ref_sched, _ = build_coset_schedule(CANONICAL_BK, 1, n_slabs_cap=n_slabs_cap, atom_tag=ref_atom)
    accepted: list[Any] = []
    rejected: list[dict[str, Any]] = []
    t0 = time.perf_counter_ns()
    for cfg in raw_configs:
        kw = cfg.kwargs if hasattr(cfg, "kwargs") else cfg
        bm = int(kw["BLOCK_M"])
        bn = int(kw["BLOCK_N"])
        bk = int(kw["BLOCK_K"])
        sk = int(kw.get("SPLIT_K", 1))
        nw = int(getattr(cfg, "num_warps", kw.get("num_warps", 4)))
        use_tma = bool(kw.get("USE_TMA", False))
        cand_atom = ref_atom
        if atom_class_by_key is not None:
            cand_atom = atom_class_by_key.get(
                (bm, bn, bk, nw, use_tma), f"UNPROBED_{bm}_{bn}_{bk}_{nw}_{use_tma}"
            )
        cand_sched, _ = build_coset_schedule(bk, sk, n_slabs_cap=n_slabs_cap, atom_tag=cand_atom)
        atom_ok = (allowed_atom_class is None) or (cand_atom == allowed_atom_class)
        sched_ok = check_schedule_equivalence(ref_sched, cand_sched)
        if atom_ok and sched_ok:
            accepted.append(cfg)
        else:
            rejected.append({
                "BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk, "SPLIT_K": sk,
                "num_warps": nw, "USE_TMA": use_tma,
                "reason": "atom_mismatch" if not atom_ok else "f2_schedule_mismatch",
            })
    dt_us = (time.perf_counter_ns() - t0) / 1000.0
    return accepted, {
        "n_slabs_cap": n_slabs_cap,
        "total_candidates": len(raw_configs),
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "rejected_samples": rejected[:6],
        "total_filter_time_us": round(dt_us, 2),
        "us_per_config": round(dt_us / max(1, len(raw_configs)), 3),
    }


def make_adversarial_probe_tensors(device: torch.device | str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """Build deterministic adversarial BF16 tensors sensitive to MMA atom truncation/order."""
    gen = torch.Generator(device="cpu").manual_seed(20261128)
    a16 = torch.randn((16, 64), generator=gen, dtype=torch.float32) * 2.0
    b64 = torch.randn((64, 256), generator=gen, dtype=torch.float32) * 2.0
    pattern_a = torch.tensor(
        [1024.0, -1024.0, 1.0, -0.5, -0.0, 1e-5, -1e-5, 2.0**-7] * 8, dtype=torch.float32
    )
    pattern_b = torch.tensor([1.0, 1.0, 1.0, 1.0, -0.0, 1.0, -1.0, 1.5] * 8, dtype=torch.float32)
    a16[0] = pattern_a
    a16[1] = -pattern_a
    a16[2, :16] = torch.tensor(
        [1024.0, 1.0, -1024.0, -0.5, 512.0, -512.0, 0.125, -0.125] * 2, dtype=torch.float32
    )
    a16[3] = torch.full((64,), -0.0, dtype=torch.float32)
    b64[:, 0] = pattern_b
    b64[:, 1] = pattern_b.flip(0)
    b64[:, 2] = torch.full((64,), -0.0, dtype=torch.float32)
    return (
        a16.repeat(16, 1).to(torch.bfloat16).to(device).contiguous(),
        b64.to(torch.bfloat16).to(device).contiguous(),
    )


__all__ = [
    "CANONICAL_BK",
    "build_coset_schedule",
    "canonical_slab_plan",
    "filter_coset_configs",
    "make_adversarial_probe_tensors",
]
