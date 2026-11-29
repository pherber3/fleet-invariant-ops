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
    m_all = torch.empty((B, H_q, n_pages), dtype=torch.float32)
    l_all = torch.empty((B, H_q, n_pages), dtype=torch.float32)
    acc_all = torch.empty((B, H_q, n_pages, D), dtype=torch.float32)
    for pid in [2, 0, 1]:
        ks = k_pad[:, pid * page_kv : (pid + 1) * page_kv]
        vs = v_pad[:, pid * page_kv : (pid + 1) * page_kv]
        mp, lp, ap = cp.forward_local_pages(q, ks, vs, [pid], T_kv)
        m_all[:, :, pid] = mp[:, :, 0]
        l_all[:, :, pid] = lp[:, :, 0]
        acc_all[:, :, pid, :] = ap[:, :, 0, :]

    # Merge in canonical ascending page order `0 .. n_pages - 1`
    m_run = torch.full((B, H_q), -float("inf"), dtype=torch.float32)
    l_run = torch.zeros((B, H_q), dtype=torch.float32)
    acc_run = torch.zeros((B, H_q, D), dtype=torch.float32)
    for p in range(n_pages):
        mp, lp, ap = m_all[:, :, p], l_all[:, :, p], acc_all[:, :, p, :]
        m_new = torch.maximum(m_run, mp)
        a_old = torch.where(m_run == -float("inf"), torch.zeros_like(m_run), torch.exp(m_run - m_new))
        a_new = torch.exp(mp - m_new)
        l_run = l_run * a_old + lp * a_new
        acc_run = acc_run * a_old[..., None] + ap * a_new[..., None]
        m_run = m_new
    out_cp3 = (acc_run / l_run[..., None]).to(torch.bfloat16)

    assert torch.equal(out_cp1.view(torch.uint16), out_cp3.view(torch.uint16))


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

    assert torch.equal(y_solo[0].view(torch.uint16), y_alt8[0].view(torch.uint16))


def test_mean_no_dim_scalar_under_mode() -> None:
    """`x.mean()` (passing `dim=[]` in ATen) returns a true 0D scalar under `set_batch_invariant_mode(True)`."""
    from fleet_invariant_ops import set_batch_invariant_mode

    x = torch.arange(32, dtype=torch.float32)
    with set_batch_invariant_mode(True):
        m = x.mean()
    assert m.ndim == 0
    assert abs(float(m.item()) - 15.5) < 1e-6

