"""Unit tests for 5D Parallelism (`PP`, `CP`, `EP`) and Multi-Node RDMA `F2` schedules."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from fleet_invariant_ops.collectives.rdma_5d_parallel import (
    ContextParallelPageLSE,
    ExpertParallelCanonicalCombine,
    make_hierarchical_nvlink_rdma_schedule,
)
from fleet_invariant_ops.verify.f2_flag_algebra import check_schedule_equivalence
from tests._helpers import bit_equal


def test_hierarchical_nvlink_rdma_f2_equivalence() -> None:
    """1 GPU == 1x4 NVLink == 2x2 RDMA == 2x4 RDMA == 2x8 RDMA under hierarchical butterfly."""
    ref_1gpu = make_hierarchical_nvlink_rdma_schedule(n_nodes=1, gpus_per_node=1, n_slabs=16)

    for n_nodes, gpus_per_node in [(1, 2), (1, 4), (1, 8), (2, 1), (2, 2), (2, 4), (2, 8), (4, 4)]:
        cand = make_hierarchical_nvlink_rdma_schedule(
            n_nodes=n_nodes, gpus_per_node=gpus_per_node, n_slabs=16, mode="hierarchical_butterfly"
        )
        res = check_schedule_equivalence(ref_1gpu, cand)
        assert res is True, f"Expected ({n_nodes}, {gpus_per_node}) equivalent, got {res}"

    # Stock NCCL multi-stage ring/comb across nodes breaks equivalence vs 1 GPU
    stock_2x8 = make_hierarchical_nvlink_rdma_schedule(
        n_nodes=2, gpus_per_node=8, n_slabs=16, mode="stock_nccl_tree_ring"
    )
    res_stock = check_schedule_equivalence(ref_1gpu, stock_2x8)
    assert res_stock is False


def test_context_parallel_page_lse_partition_invariance() -> None:
    """ContextParallelPageLSE produces identical bits regardless of how pages are split across ranks."""
    torch.manual_seed(17)
    B, H_q, H_kv, D = 3, 8, 2, 64
    T_kv = 700  # non-multiple of page_kv=256 to exercise partial tail page!
    page_kv = 256
    n_pages = (T_kv + page_kv - 1) // page_kv  # 3 pages (256, 256, 188)

    q = torch.randn((B, H_q, D), dtype=torch.bfloat16)
    # Pad global KV to full page buffer for clean slicing
    k_pad = torch.randn((B, n_pages * page_kv, H_kv, D), dtype=torch.bfloat16)
    v_pad = torch.randn((B, n_pages * page_kv, H_kv, D), dtype=torch.bfloat16)

    cp = ContextParallelPageLSE(page_kv=page_kv, block_kv=32)

    # CP = 1: all 3 pages on rank 0
    out_cp1 = cp.forward_distributed(q, k_pad, v_pad, [0, 1, 2], n_pages, T_kv)

    # Simulate CP = 3 with permuted page ownership `[2]`, `[0]`, `[1]`
    by_pid: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for pid in [2, 0, 1]:
        ks = k_pad[:, pid * page_kv : (pid + 1) * page_kv]
        vs = v_pad[:, pid * page_kv : (pid + 1) * page_kv]
        mp, lp, ap = cp.forward_local_pages(q, ks, vs, [pid], T_kv)
        by_pid[pid] = (ap[:, :, 0, :], mp[:, :, 0], lp[:, :, 0])

    out_cp3 = cp.merge_page_summaries(
        [by_pid[p][0] for p in range(n_pages)],
        [by_pid[p][1] for p in range(n_pages)],
        [by_pid[p][2] for p in range(n_pages)],
        out_dtype=torch.bfloat16,
    )
    assert bit_equal(out_cp1, out_cp3)


def test_expert_parallel_canonical_combine_order_and_cotraffic_invariance() -> None:
    """Permuting top-k router slot order or swapping co-traffic leaves token 0 bit-exact."""
    torch.manual_seed(42)
    E, k, D, I_dim = 16, 4, 128, 128
    gate_up = torch.randn((E, 2 * I_dim, D), dtype=torch.bfloat16) * 0.1
    down = torch.randn((E, D, I_dim), dtype=torch.bfloat16) * 0.1

    x_base = torch.randn((8, D), dtype=torch.bfloat16)
    x_alt = torch.randn((8, D), dtype=torch.bfloat16)
    x_alt[0] = x_base[0]

    logits_b = torch.randn((8, E), dtype=torch.float32)
    logits_a = torch.randn((8, E), dtype=torch.float32)
    logits_a[0] = logits_b[0]

    tk_b = torch.topk(logits_b, k, dim=-1)
    tk_a = torch.topk(logits_a, k, dim=-1)
    wt_b = F.softmax(tk_b.values, dim=-1)
    wt_a = F.softmax(tk_a.values, dim=-1)

    # Reverse slot order on `alt` to simulate unsorted `topk(..., sorted=False)` or rank-grouped arrival
    perm_rev = torch.tensor([3, 1, 2, 0], dtype=torch.long)
    idx_a_perm = tk_a.indices[:, perm_rev]
    wt_a_perm = wt_a[:, perm_rev]

    ep = ExpertParallelCanonicalCombine(num_experts=E, top_k=k)
    y_solo = ep.forward_ep(x_base[:1], tk_b.indices[:1], wt_b[:1], gate_up, down)
    y_alt8 = ep.forward_ep(x_alt, idx_a_perm, wt_a_perm, gate_up, down)

    assert bit_equal(y_solo[0], y_alt8[0])


def test_mean_no_dim_scalar_under_mode() -> None:
    """`x.mean()` (passing `dim=[]` in ATen) returns a true 0D scalar under `set_batch_invariant_mode(True)`."""
    from fleet_invariant_ops import set_batch_invariant_mode

    x = torch.arange(32, dtype=torch.float32)
    with set_batch_invariant_mode(True):
        m = x.mean()
    assert m.ndim == 0
    assert abs(float(m.item()) - 15.5) < 1e-6


def test_context_parallel_non_pow2_head_dim_and_permuted_partial_pages() -> None:
    """
    Verify ContextParallelPageLSE with non-power-of-2 `HEAD_DIM=96`, permuted multi-page
    ownership `[2, 0]` where page `2` is partial (with garbage tail tokens in `[188..255)`),
    and empty-sequence (`total_seq_len=0`) zero-NaN clamping.
    """
    torch.manual_seed(314)
    B, H_q, H_kv, D = 2, 6, 2, 96  # Non-power-of-2 HEAD_DIM = 96!
    T_kv = 700
    page_kv = 256
    n_pages = 3  # page 0: 256, page 1: 256, page 2: 188 valid tokens

    q = torch.randn((B, H_q, D), dtype=torch.bfloat16)
    k_pad = torch.randn((B, n_pages * page_kv, H_kv, D), dtype=torch.bfloat16)
    v_pad = torch.randn((B, n_pages * page_kv, H_kv, D), dtype=torch.bfloat16)
    # Poison the invalid tail of partial page 2 `[700 .. 768)` so unmasked reads would corrupt output
    k_pad[:, T_kv:, :, :] = 1.0e4
    v_pad[:, T_kv:, :, :] = -1.0e4

    cp = ContextParallelPageLSE(page_kv=page_kv, block_kv=32)
    out_cp1 = cp.forward_distributed(q, k_pad, v_pad, [0, 1, 2], n_pages, T_kv)
    assert torch.isfinite(out_cp1).all()

    # Rank 0 owns permuted `[2, 0]` (partial page 2 BEFORE full page 0!); Rank 1 owns `[1]`
    k_r0 = torch.cat([k_pad[:, 2 * page_kv : 3 * page_kv], k_pad[:, 0 * page_kv : 1 * page_kv]], dim=1)
    v_r0 = torch.cat([v_pad[:, 2 * page_kv : 3 * page_kv], v_pad[:, 0 * page_kv : 1 * page_kv]], dim=1)
    m_r0, l_r0, acc_r0 = cp.forward_local_pages(q, k_r0, v_r0, [2, 0], T_kv)

    k_r1 = k_pad[:, 1 * page_kv : 2 * page_kv]
    v_r1 = v_pad[:, 1 * page_kv : 2 * page_kv]
    m_r1, l_r1, acc_r1 = cp.forward_local_pages(q, k_r1, v_r1, [1], T_kv)

    out_perm = cp.merge_page_summaries(
        [acc_r0[:, :, 1], acc_r1[:, :, 0], acc_r0[:, :, 0]],
        [m_r0[:, :, 1], m_r1[:, :, 0], m_r0[:, :, 0]],
        [l_r0[:, :, 1], l_r1[:, :, 0], l_r0[:, :, 0]],
        out_dtype=torch.bfloat16,
    )
    assert bit_equal(out_cp1, out_perm)

    # Empty sequence (`total_seq_len = 0`) must clamp `l_run` and never emit NaN
    out_empty = cp.forward_distributed(q, k_pad[:, :page_kv], v_pad[:, :page_kv], [0], 1, 0)
    assert torch.isfinite(out_empty).all()
    assert float(out_empty.abs().max().item()) == 0.0


def test_expert_parallel_top_k_6_and_16_binary_tree_combine_parity() -> None:
    """
    Verify ExpertParallelCanonicalCombine uses the exact power-of-2 `-0.0`-padded binary
    butterfly (`K_PAD=8` for `TOP_K=6`, `K_PAD=16` for `TOP_K=16`) and exact `.rn` SwiGLU.
    """
    from fleet_invariant_ops.collectives.canonical_allreduce import canonical_butterfly_fold_slabs
    from fleet_invariant_ops.ops import batch_invariant_linear

    for k, num_e, k_pad in [(6, 16, 8), (16, 32, 16)]:
        torch.manual_seed(100 + k)
        D, I_dim = 96, 128
        gate_up = torch.randn((num_e, 2 * I_dim, D), dtype=torch.bfloat16) * 0.12
        down = torch.randn((num_e, D, I_dim), dtype=torch.bfloat16) * 0.12

        x = torch.randn((5, D), dtype=torch.bfloat16)
        logits = torch.randn((5, num_e), dtype=torch.float32)
        tk = torch.topk(logits, k, dim=-1)
        wts = F.softmax(tk.values, dim=-1)

        # Permute slot order + co-traffic
        gen = torch.Generator(device="cpu").manual_seed(77 + k)
        perm = torch.randperm(k, generator=gen)
        x_alt = torch.randn((9, D), dtype=torch.bfloat16)
        x_alt[2] = x[0]
        idx_alt = torch.topk(torch.randn((9, num_e), dtype=torch.float32), k, dim=-1).indices
        wt_alt = torch.rand((9, k), dtype=torch.float32)
        idx_alt[2] = tk.indices[0, perm]
        wt_alt[2] = wts[0, perm]

        ep = ExpertParallelCanonicalCombine(num_experts=num_e, top_k=k)
        y_batch = ep.forward_ep(x, tk.indices, wts, gate_up, down)
        y_alt = ep.forward_ep(x_alt, idx_alt, wt_alt, gate_up, down)
        assert bit_equal(y_batch[0], y_alt[2])

        # Verify against explicit K_PAD `-0.0`-padded binary butterfly reference on token 0
        sort_pos = tk.indices[0].argsort(dim=-1, stable=True)
        eids = tk.indices[0].gather(-1, sort_pos)
        ewts = wts[0].float().gather(-1, sort_pos)
        leaves = torch.full((k_pad, 1, D), -0.0, dtype=torch.float32)
        for s_i in range(k):
            eid = int(eids[s_i].item())
            gu = batch_invariant_linear(x[0:1], gate_up[eid])
            g = gu[:, :I_dim].float()
            u = gu[:, I_dim:].float()
            act = ((g * (1.0 / (1.0 + torch.exp(-g)))) * u).to(torch.bfloat16)
            ye = batch_invariant_linear(act, down[eid]).float() * ewts[s_i]
            leaves[s_i] = ye
        ref_bfly = canonical_butterfly_fold_slabs(leaves, out_dtype=torch.bfloat16)[0]
        assert bit_equal(y_batch[0], ref_bfly)
