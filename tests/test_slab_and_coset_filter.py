"""Canonical slab plan, F2 coset config filter, and non-aligned K parity tests."""

from __future__ import annotations

import torch

from fleet_invariant_ops import (
    CANONICAL_BK,
    canonical_slab_plan,
    filter_v5_configs,
)


def test_canonical_slab_plan_depends_only_on_k_and_n() -> None:
    plans = {
        (4096, 14336): canonical_slab_plan(4096, 14336),
        (4096, 4096): canonical_slab_plan(4096, 4096),
        (4128, 4096): canonical_slab_plan(4128, 4096),
        (4096, 2048): canonical_slab_plan(4096, 2048),
        (14336, 1024): canonical_slab_plan(14336, 1024),
        (4096, 512): canonical_slab_plan(4096, 512),
        (4096, 256): canonical_slab_plan(4096, 256),
    }
    for (K, _N), (ns, st) in plans.items():
        k_tiles = (K + CANONICAL_BK - 1) // CANONICAL_BK
        assert ns >= 1 and st >= 1
        assert (ns - 1) * st < k_tiles <= ns * st

    assert plans[(4096, 14336)][0] == 1
    assert plans[(4096, 4096)][0] == 1
    assert plans[(4128, 4096)][0] == 1
    assert plans[(4096, 2048)][0] == 2
    assert plans[(14336, 1024)][0] == 4
    assert plans[(4096, 512)][0] == 8
    assert plans[(4096, 256)][0] == 16


def test_f2_coset_and_atom_filter_rejects_invalid_candidates() -> None:
    amap = {
        (16, 64, 64, 4, False): "Atom_A",
        (128, 256, 64, 8, True): "Atom_A",
        (64, 64, 32, 4, False): "Atom_B",
    }
    cands = [
        {"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 64, "SPLIT_K": 1, "num_warps": 4, "USE_TMA": False},
        {"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 64, "SPLIT_K": 4, "num_warps": 4, "USE_TMA": False},
        {"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 64, "SPLIT_K": 1, "num_warps": 8, "USE_TMA": True},
        {"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 64, "SPLIT_K": 16, "num_warps": 4, "USE_TMA": False},
        {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "SPLIT_K": 1, "num_warps": 4, "USE_TMA": False},
    ]
    accepted, meta = filter_v5_configs(cands, n_slabs_cap=4, allowed_atom_class="Atom_A", atom_class_by_key=amap)
    assert len(accepted) == 3
    assert meta["rejected_count"] == 2
    reasons = {r["reason"] for r in meta["rejected_samples"]}
    assert reasons == {"f2_schedule_mismatch", "atom_mismatch"}


def test_nonaligned_k_splitk_slab_parity() -> None:
    torch.manual_seed(0)
    M, K, N = 3, 4128, 16
    a = torch.randn((M, K), dtype=torch.bfloat16)
    b = torch.randn((K, N), dtype=torch.bfloat16)
    n_slabs, slab_tiles = canonical_slab_plan(K, 512)
    k_tiles = (K + CANONICAL_BK - 1) // CANONICAL_BK

    def simulate(split_k: int) -> torch.Tensor:
        ws = [None] * n_slabs
        spc = (n_slabs + split_k - 1) // split_k
        for pk in range(split_k):
            for s in range(pk * spc, min((pk + 1) * spc, n_slabs)):
                acc_s = torch.full((M, N), -0.0, dtype=torch.float32)
                for ki in range(s * slab_tiles, min((s + 1) * slab_tiles, k_tiles)):
                    k0, k1 = ki * CANONICAL_BK, min((ki + 1) * CANONICAL_BK, K)
                    acc_s = acc_s + (a[:, k0:k1].float() @ b[k0:k1, :].float())
                ws[s] = acc_s
        tot = ws[0].clone()
        for s in range(1, n_slabs):
            tot = tot + ws[s]
        return tot.to(torch.bfloat16)

    ref = simulate(1).view(torch.uint16)
    for sk in (2, 4, 8, 16):
        assert torch.equal(ref, simulate(sk).view(torch.uint16))
