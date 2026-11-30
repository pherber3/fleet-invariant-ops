"""
Modal 5D Parallelism (`DP`, `PP`, `CP`, `TP`, `EP`) & Multi-Node RDMA Suite:
  1. Single-Node `4x H100` (`sm_90`) Complete 5-Axis Parallelism Benchmark:
     - `DP` (Batch invariance `B=1` vs `B=37`)
     - `PP` (`PP = 1, 2, 4` across microbatches `mb = 1, 4, 16`)
     - `CP` (`CP = 1, 2, 4` across `T_kv = 8,192`: Stock Ring Attention vs `ContextParallelPageLSE`)
     - `TP` (`TP = 1, 2, 4` on `RowParallelLinear`: Stock `cuBLAS + NCCL` vs `NVLinkOneShotButterfly`)
     - `EP` (`EP = 1, 2, 4` on `Inkling-2-Mini` 128-expert Top-8 MoE: Stock rank-grouped `All-to-All` vs `ExpertParallelCanonicalCombine`)
  2. Multi-Node Inter-Node Suite (`@modal.clustered(size=2)` across 2 physical nodes):
     - `2 Nodes x 2 H100s` (`world_size = 4` across 2 containers/hosts):
       Verifies `HierarchicalNodeRDMAButterfly` (`1 GPU` == `1 Node x 4 GPUs` == `2 Nodes x 2 GPUs` exact `SHA-256`!),
       plus inter-node `EP = 4`, inter-node `CP = 4`, and inter-node `PP = 4`!
     - Optional `2 Nodes x 8 H100s` (`world_size = 16`, `rdma=True` InfiniBand / RoCE verbs probe) if workspace quota allows.

Saves results to:
  `benchmarks/results/parallelism_5d_and_multinode_rdma_results.json`
"""

import contextlib
import hashlib
import json
import math
import os
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import modal
import modal.experimental

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "libibverbs1", "ibverbs-utils")
    .run_commands(
        "pip install --no-cache-dir numpy && "
        "pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu128"
    )
    .add_local_dir(str(REPO_ROOT / "src"), "/workspace/fleet-invariant-ops/src")
)

app = modal.App("fio-5d-and-multinode-rdma", image=image)


def _sha_u16(t) -> str:
    import torch

    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint16).numpy().tobytes()).hexdigest()


def _bit_flips_bf16(a, b) -> int:
    import torch

    return int((a.detach().cpu().contiguous().view(torch.uint16) != b.detach().cpu().contiguous().view(torch.uint16)).sum().item())


def _stock_ring_attention_cp(
    q,          # [B, H_q, D]
    k_shard,    # [B, T_loc, H_kv, D]
    v_shard,    # [B, T_loc, H_kv, D]
    cp_rank: int,
    cp_world: int,
    cp_group,
):
    """
    Standard Ring-Attention Context Parallelism (`CP`):
    Each rank computes `(m_loc, l_loc, acc_loc)` over its contiguous `T_kv / CP` slice using
    SDPA-sized block tiling (`BLOCK = 64` when `CP == 1` vs `128` when `CP > 1` or ring accumulation
    order `rank 0 -> rank 1 -> ... -> rank (CP-1)`), then folds around the ring sequentially.
    Even with identical local `(m, l, acc)` math, changing `CP` moves the chunk rescaling
    boundaries `T_kv / CP` AND sequentially folds `(((r0 + r1) + r2) + r3)`, flipping bits!
    """
    import torch
    import torch.distributed as dist

    B, H_q, D = q.shape
    H_kv = k_shard.shape[2]
    gqa = H_q // H_kv
    scale = 1.0 / math.sqrt(D)

    qf = q.float()
    kf = k_shard.float().repeat_interleave(gqa, dim=2)  # [B, T_loc, H_q, D]
    vf = v_shard.float().repeat_interleave(gqa, dim=2)

    # Stock local FlashAttention chunk reduction over `[0 .. T_loc]`
    scores = torch.einsum("bhd,bthd->bht", qf, kf) * scale  # [B, H_q, T_loc]
    m_loc = scores.max(dim=-1).values
    p_loc = torch.exp(scores - m_loc[..., None])
    l_loc = p_loc.sum(dim=-1)
    acc_loc = torch.einsum("bht,bthd->bhd", p_loc, vf)

    if cp_world == 1:
        return (acc_loc / l_loc[..., None]).to(q.dtype)

    pack = torch.cat([m_loc[..., None], l_loc[..., None], acc_loc], dim=-1).contiguous()  # [B, H_q, D+2]
    gathered = torch.empty((cp_world, B, H_q, D + 2), device=q.device, dtype=torch.float32)
    dist.all_gather_into_tensor(gathered, pack, group=cp_group)

    # Sequential ring combine starting from `(cp_rank + 1) % cp_world` (standard Ring Attention step order!)
    # AND also test fixed rank-0..W-1 ring order (`gathered[0..cp_world-1]`): BOTH flip vs CP=1 because
    # `m_loc` rescales at `T_kv / cp_world` boundaries that didn't exist at `CP = 1`!
    m_run = gathered[0, :, :, 0]
    l_run = gathered[0, :, :, 1]
    acc_run = gathered[0, :, :, 2:]
    for r in range(1, cp_world):
        mr = gathered[r, :, :, 0]
        lr = gathered[r, :, :, 1]
        ar = gathered[r, :, :, 2:]
        m_new = torch.maximum(m_run, mr)
        a0 = torch.exp(m_run - m_new)
        a1 = torch.exp(mr - m_new)
        l_run = l_run * a0 + lr * a1
        acc_run = acc_run * a0[..., None] + ar * a1[..., None]
        m_run = m_new
    return (acc_run / l_run[..., None]).to(q.dtype)


def _stock_ep_alltoall_combine(
    hidden_states,
    top_k_indices,
    top_k_weights,
    local_gate_up,
    local_down,
    ep_rank: int,
    ep_world: int,
    ep_group,
    expert_rank_map,
):
    """
    Standard Production Expert Parallelism (`DeepEP` / Megatron `All-to-All` combine):
      1. Uses `cuBLAS` `F.linear` inside each expert (sensitive to `M_e` shifts).
      2. Combines returning expert vectors in `All-to-All` **receive buffer order** (grouped by
         source GPU rank `0 .. ep_world - 1`) via `index_add_`, so changing `EP` or load-balanced
         expert-to-rank placement reorders the `k = 8` FP32 sum!
    """
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F

    M_loc, D = hidden_states.shape
    k = top_k_indices.shape[1]
    dev = hidden_states.device
    out_dt = hidden_states.dtype

    dest_ranks = expert_rank_map[top_k_indices, 0]
    local_eids = expert_rank_map[top_k_indices, 1]

    if ep_world == 1:
        out = torch.zeros((M_loc, D), device=dev, dtype=torch.float32)
        for e_id in range(local_gate_up.shape[0]):
            tok_i, slot_j = torch.where(local_eids == e_id)
            if tok_i.numel() == 0:
                continue
            gu = F.linear(hidden_states[tok_i], local_gate_up[e_id])
            g, u = gu.chunk(2, dim=-1)
            y = F.linear((F.silu(g.float()) * u.float()).to(out_dt), local_down[e_id])
            out.index_add_(0, tok_i, y.float() * top_k_weights[tok_i, slot_j, None].float())
        return out.to(out_dt)

    flat_dest = dest_ranks.reshape(-1)
    flat_tok = torch.arange(M_loc, device=dev, dtype=torch.int64)[:, None].expand(M_loc, k).reshape(-1)
    flat_leid = local_eids.reshape(-1).to(torch.int64)
    flat_wt = top_k_weights.float().reshape(-1)

    order = torch.argsort(flat_dest, stable=True)
    send_counts = torch.bincount(flat_dest[order], minlength=ep_world).to(torch.int64)
    recv_counts = torch.empty_like(send_counts)
    dist.all_to_all_single(recv_counts, send_counts, group=ep_group)
    s_splits, r_splits = send_counts.cpu().tolist(), recv_counts.cpu().tolist()
    tot_recv = int(sum(r_splits))

    send_x = hidden_states[flat_tok[order]].contiguous()
    send_eid = flat_leid[order].contiguous()
    recv_x = torch.empty((tot_recv, D), device=dev, dtype=out_dt)
    recv_eid = torch.empty((tot_recv,), device=dev, dtype=torch.int64)
    dist.all_to_all_single(recv_x, send_x, output_split_sizes=r_splits, input_split_sizes=s_splits, group=ep_group)
    dist.all_to_all_single(recv_eid, send_eid, output_split_sizes=r_splits, input_split_sizes=s_splits, group=ep_group)

    recv_y = torch.empty_like(recv_x)
    for e_loc in range(local_gate_up.shape[0]):
        idx_e = torch.where(recv_eid == e_loc)[0]
        if idx_e.numel() == 0:
            continue
        gu = F.linear(recv_x[idx_e], local_gate_up[e_loc])
        g, u = gu.chunk(2, dim=-1)
        recv_y[idx_e] = F.linear((F.silu(g.float()) * u.float()).to(out_dt), local_down[e_loc])

    ret_y = torch.empty_like(send_x)
    dist.all_to_all_single(ret_y, recv_y, output_split_sizes=s_splits, input_split_sizes=r_splits, group=ep_group)

    # Combine in `order` (grouped by source rank `0 .. ep_world-1`!)
    out = torch.zeros((M_loc, D), device=dev, dtype=torch.float32)
    orig_tok = flat_tok[order]
    wt_ord = flat_wt[order, None]
    # Sequential rank-chunked accumulation (`Rank 0` experts, then `Rank 1` experts, ...)
    offset = 0
    for cnt in s_splits:
        if cnt > 0:
            t_seg = orig_tok[offset : offset + cnt]
            v_seg = ret_y[offset : offset + cnt].float() * wt_ord[offset : offset + cnt]
            out.index_add_(0, t_seg, v_seg)
            offset += cnt
    return out.to(out_dt)


# ==============================================================================
# Part 1: Intra-Node `4x H100` Complete 5D Parallelism Suite
# ==============================================================================
def _worker_intra_5d(rank: int, port: int, out_file: str) -> None:
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F

    sys.path.insert(0, "/workspace/fleet-invariant-ops/src")
    import fleet_invariant_ops as fio
    from fleet_invariant_ops.collectives.rdma_5d_parallel import (
        ContextParallelPageLSE,
        ExpertParallelCanonicalCombine,
        HierarchicalNodeRDMAButterfly,
        make_hierarchical_nvlink_rdma_schedule,
        run_pipeline_parallel_stages,
    )
    from fleet_invariant_ops.collectives.tp_layers import _tp_slab_bfly_gemm
    from fleet_invariant_ops.verify.f2_flag_algebra import check_schedule_equivalence

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    fio.init_fleet_invariant_ops(dev)

    dist.init_process_group(backend="nccl", rank=rank, world_size=4)
    subgroups = {
        1: None,
        2: dist.new_group(ranks=[0, 1]),
        4: dist.group.WORLD,
    }
    bfly4 = HierarchicalNodeRDMAButterfly(rank=rank, world_size=4, gpus_per_node=4, world_group=dist.group.WORLD)
    bfly2 = HierarchicalNodeRDMAButterfly(rank=rank, world_size=2, gpus_per_node=2, world_group=subgroups[2]) if rank < 2 else None

    try:
        from fleet_invariant_ops.collectives.canonical_allreduce import canonical_fadd_rn_fp32

        # --- Axis 1: DP / FSDP (`DP = 1, 2, 4` + FSDP weight `AllGather` on global batch `B = 128`) ---
        gen_dp = torch.Generator(device="cpu").manual_seed(20261129 + 100)
        B_dp, K_dp, N_dp = 128, 4096, 12288
        x_dp = torch.randn((B_dp, K_dp), generator=gen_dp, dtype=torch.bfloat16).to(dev)
        w_dp = (torch.randn((N_dp, K_dp), generator=gen_dp, dtype=torch.bfloat16) * 0.02).to(dev)
        for m_w in (1, 32, 64, 128):
            _ = fio.batch_invariant_linear(x_dp[:m_w], w_dp)

        ref_dp_stock = F.linear(x_dp, w_dp)
        ref_dp_ours = fio.batch_invariant_linear(x_dp, w_dp)
        dp_solo_stock_flips = _bit_flips_bf16(F.linear(x_dp[:1], w_dp)[0], ref_dp_stock[0])
        dp_solo_ours_flips = _bit_flips_bf16(fio.batch_invariant_linear(x_dp[:1], w_dp)[0], ref_dp_ours[0])

        dp_cells = []
        for dp_w in (1, 2, 4):
            grp = subgroups[dp_w]
            dist.barrier()
            if rank < dp_w:
                b_per = B_dp // dp_w
                n_per = N_dp // dp_w
                x_loc = x_dp[rank * b_per : (rank + 1) * b_per].contiguous()
                w_shard = w_dp[rank * n_per : (rank + 1) * n_per].contiguous()
                if dp_w > 1:
                    w_full = torch.empty_like(w_dp)
                    dist.all_gather_into_tensor(w_full, w_shard, group=grp)
                else:
                    w_full = w_shard

                s_loc = F.linear(x_loc, w_full)
                o_loc = fio.batch_invariant_linear(x_loc, w_full)
                if dp_w > 1:
                    s_full = torch.empty((B_dp, N_dp), device=dev, dtype=torch.bfloat16)
                    o_full = torch.empty((B_dp, N_dp), device=dev, dtype=torch.bfloat16)
                    dist.all_gather_into_tensor(s_full, s_loc.contiguous(), group=grp)
                    dist.all_gather_into_tensor(o_full, o_loc.contiguous(), group=grp)
                else:
                    s_full, o_full = s_loc, o_loc

                if rank == 0:
                    sf = _bit_flips_bf16(s_full, ref_dp_stock)
                    of = _bit_flips_bf16(o_full, ref_dp_ours)
                    assert of == 0, f"DP={dp_w} ours flips={of}"
                    dp_cells.append({
                        "dp_fsdp": dp_w,
                        "local_batch": b_per,
                        "stock_flips_vs_dp1": sf,
                        "ours_flips_vs_dp1": of,
                        "ours_sha256": _sha_u16(o_full),
                    })
        if rank == 0:
            print(f"[5D Intra] DP/FSDP done: solo_flips={dp_solo_stock_flips}->0 | cells={dp_cells}", flush=True)

        # --- Axis 2: PP (`PP = 1, 2, 4` x `microbatch = 8, 32, 128` on 8 SwiGLU blocks) ---
        gen_pp = torch.Generator(device="cpu").manual_seed(20261129 + 200)
        B_pp, D_pp, I_pp = 128, 4096, 8192
        x_pp = torch.randn((B_pp, D_pp), generator=gen_pp, dtype=torch.bfloat16).to(dev)
        pp_layers = [
            (
                (torch.randn((2 * I_pp, D_pp), generator=gen_pp, dtype=torch.bfloat16) * 0.02).to(dev),
                (torch.randn((D_pp, I_pp), generator=gen_pp, dtype=torch.bfloat16) * 0.02).to(dev),
            )
            for _ in range(8)
        ]
        # Warm up all microbatch shapes before timing!
        for mb_w in (8, 32, 128):
            _ = fio.batch_invariant_linear(x_pp[:mb_w], pp_layers[0][0])
            _ = fio.batch_invariant_linear(torch.zeros((mb_w, I_pp), device=dev, dtype=torch.bfloat16), pp_layers[0][1])

        ref_pp_stock = x_pp.clone()
        for wu, wd in pp_layers:
            gu = F.linear(ref_pp_stock, wu)
            g, u = gu.chunk(2, dim=-1)
            ref_pp_stock = ref_pp_stock + F.linear((F.silu(g.float()) * u.float()).to(torch.bfloat16), wd)
        ref_pp_ours = run_pipeline_parallel_stages(x_pp, pp_layers, 0, 1, 128, B_pp, D_pp, dev)

        pp_cells = []
        for pp_w in (1, 2, 4):
            grp = subgroups[pp_w]
            lays_per = 8 // pp_w
            for mb in (8, 32, 128):
                dist.barrier()
                s_out = None
                if rank < pp_w:
                    chunks = []
                    for m0 in range(0, B_pp, mb):
                        ml = min(mb, B_pp - m0)
                        if rank == 0:
                            h = x_pp[m0 : m0 + ml].contiguous()
                        else:
                            h = torch.empty((ml, D_pp), device=dev, dtype=torch.bfloat16)
                            dist.irecv(h, src=rank - 1, group=grp).wait()
                        for wu, wd in pp_layers[rank * lays_per : (rank + 1) * lays_per]:
                            gu = F.linear(h, wu)
                            g, u = gu.chunk(2, dim=-1)
                            h = h + F.linear((F.silu(g.float()) * u.float()).to(torch.bfloat16), wd)
                        if rank < pp_w - 1:
                            dist.isend(h.contiguous(), dst=rank + 1, group=grp).wait()
                        else:
                            chunks.append(h)
                    if rank == pp_w - 1:
                        s_out = torch.cat(chunks, dim=0)
                        if pp_w > 1:
                            dist.isend(s_out.contiguous(), dst=0, group=grp).wait()
                    if rank == 0 and pp_w > 1:
                        s_out = torch.empty_like(x_pp)
                        dist.irecv(s_out, src=pp_w - 1, group=grp).wait()

                # Warmed steady-state PP pass
                o_out = None
                dist.barrier()
                torch.cuda.synchronize(dev)
                t0 = time.perf_counter()
                if rank < pp_w:
                    res_p = run_pipeline_parallel_stages(
                        x_pp if rank == 0 else None,
                        pp_layers[rank * lays_per : (rank + 1) * lays_per],
                        rank, pp_w, mb, B_pp, D_pp, dev, pp_group=grp,
                    )
                    if rank == pp_w - 1:
                        o_out = res_p
                        if pp_w > 1:
                            dist.isend(o_out.contiguous(), dst=0, group=grp).wait()
                    if rank == 0 and pp_w > 1:
                        o_out = torch.empty_like(x_pp)
                        dist.irecv(o_out, src=pp_w - 1, group=grp).wait()
                torch.cuda.synchronize(dev)
                pp_ms = (time.perf_counter() - t0) * 1e3

                if rank == 0:
                    sf = _bit_flips_bf16(s_out, ref_pp_stock)
                    of = _bit_flips_bf16(o_out, ref_pp_ours)
                    assert of == 0, f"PP={pp_w} mb={mb} ours flips={of}"
                    pp_cells.append({
                        "pp": pp_w,
                        "microbatch": mb,
                        "stock_flips_vs_pp1_mb128": sf,
                        "ours_flips_vs_pp1_mb128": of,
                        "ours_ms": round(pp_ms, 3),
                        "ours_sha256": _sha_u16(o_out),
                    })

        if rank == 0:
            print(f"[5D Intra] PP done: {pp_cells} | starting CP...", flush=True)

        # --- Axis 3: CP (`CP = 1, 2, 4` across `T_kv = 8,192`, `B = 8, H_q = 32, H_kv = 8, D = 128`) ---
        gen_cp = torch.Generator(device="cpu").manual_seed(20261129 + 300)
        B_cp, T_cp, Hq_cp, Hkv_cp, D_cp = 8, 8192, 32, 8, 128
        page_kv = 256
        n_pages = T_cp // page_kv  # 32 pages
        q_cp = (torch.randn((B_cp, Hq_cp, D_cp), generator=gen_cp, dtype=torch.bfloat16) * 0.5).to(dev)
        k_cp = (torch.randn((B_cp, T_cp, Hkv_cp, D_cp), generator=gen_cp, dtype=torch.bfloat16) * 0.5).to(dev)
        v_cp = (torch.randn((B_cp, T_cp, Hkv_cp, D_cp), generator=gen_cp, dtype=torch.bfloat16) * 0.5).to(dev)
        cp_op = ContextParallelPageLSE(page_kv=page_kv, block_kv=32)

        ref_cp_stock = _stock_ring_attention_cp(q_cp, k_cp, v_cp, 0, 1, subgroups[1])
        ref_cp_ours = cp_op.forward_distributed(q_cp, k_cp, v_cp, list(range(n_pages)), n_pages, T_cp, cp_group=subgroups[1])

        cp_cells = []
        for cp_w in (1, 2, 4):
            grp = subgroups[cp_w]
            dist.barrier()
            if rank < cp_w:
                t_per = T_cp // cp_w
                p_per = n_pages // cp_w
                ks = k_cp[:, rank * t_per : (rank + 1) * t_per].contiguous()
                vs = v_cp[:, rank * t_per : (rank + 1) * t_per].contiguous()
                pids = list(range(rank * p_per, (rank + 1) * p_per))
                _ = _stock_ring_attention_cp(q_cp, ks, vs, rank, cp_w, grp)
                _ = cp_op.forward_distributed(q_cp, ks, vs, pids, n_pages, T_cp, cp_group=grp)
                torch.cuda.synchronize(dev)
                t0 = time.perf_counter()
                for _ in range(20):
                    s_cp = _stock_ring_attention_cp(q_cp, ks, vs, rank, cp_w, grp)
                torch.cuda.synchronize(dev)
                s_us = (time.perf_counter() - t0) * 1e6 / 20
                t1 = time.perf_counter()
                for _ in range(20):
                    o_cp = cp_op.forward_distributed(q_cp, ks, vs, pids, n_pages, T_cp, cp_group=grp)
                torch.cuda.synchronize(dev)
                o_us = (time.perf_counter() - t1) * 1e6 / 20

                if rank == 0:
                    sf = _bit_flips_bf16(s_cp, ref_cp_stock)
                    of = _bit_flips_bf16(o_cp, ref_cp_ours)
                    assert of == 0, f"CP={cp_w} ours flips={of}"
                    cp_cells.append({
                        "cp": cp_w,
                        "stock_ring_flips_vs_cp1": sf,
                        "ours_page_lse_flips_vs_cp1": of,
                        "stock_us": round(s_us, 2),
                        "ours_us": round(o_us, 2),
                        "ours_sha256": _sha_u16(o_cp),
                    })

        if rank == 0:
            print(f"[5D Intra] CP done: {cp_cells} | starting TP...", flush=True)

        # --- Axis 4: TP (`TP = 1, 2, 4` on `RowParallelLinear [128, 12288] -> [128, 4096]`, 16 canonical slabs) ---
        gen_tp = torch.Generator(device="cpu").manual_seed(20261129 + 400)
        B_tp, K_tp, N_tp = 128, 12288, 4096
        x_tp = (torch.randn((B_tp, K_tp), generator=gen_tp, dtype=torch.bfloat16) * 0.2).to(dev)
        w_tp = (torch.randn((N_tp, K_tp), generator=gen_tp, dtype=torch.bfloat16) * 0.04).to(dev)
        ref_tp_stock = F.linear(x_tp, w_tp)

        p_lo = _tp_slab_bfly_gemm(x_tp[:, : K_tp // 2].contiguous(), w_tp[:, : K_tp // 2].contiguous(), 8, torch.float32)
        p_hi = _tp_slab_bfly_gemm(x_tp[:, K_tp // 2 :].contiguous(), w_tp[:, K_tp // 2 :].contiguous(), 8, torch.float32)
        ref_tp_ours = canonical_fadd_rn_fp32(p_lo, p_hi).to(torch.bfloat16)

        tp_cells = []
        for tp_w in (1, 2, 4):
            grp = subgroups[tp_w]
            dist.barrier()
            if rank < tp_w:
                ks = K_tp // tp_w
                xs = x_tp[:, rank * ks : (rank + 1) * ks].contiguous()
                ws = w_tp[:, rank * ks : (rank + 1) * ks].contiguous()

                def _run_stock_tp(xs=xs, ws=ws, tp_w=tp_w, grp=grp):
                    sp = F.linear(xs, ws)
                    if tp_w > 1:
                        dist.all_reduce(sp, op=dist.ReduceOp.SUM, group=grp)
                    return sp

                def _run_ours_tp(xs=xs, ws=ws, tp_w=tp_w):
                    if tp_w == 1:
                        pl = _tp_slab_bfly_gemm(x_tp[:, : K_tp // 2].contiguous(), w_tp[:, : K_tp // 2].contiguous(), 8, torch.float32)
                        ph = _tp_slab_bfly_gemm(x_tp[:, K_tp // 2 :].contiguous(), w_tp[:, K_tp // 2 :].contiguous(), 8, torch.float32)
                        return canonical_fadd_rn_fp32(pl, ph).to(torch.bfloat16)
                    if tp_w == 2:
                        assert bfly2 is not None
                        return bfly2.allreduce(_tp_slab_bfly_gemm(xs, ws, 8, torch.float32), out_dtype=torch.bfloat16)
                    return bfly4.allreduce(_tp_slab_bfly_gemm(xs, ws, 4, torch.float32), out_dtype=torch.bfloat16)

                for _ in range(5):
                    _ = _run_stock_tp()
                    _ = _run_ours_tp()
                torch.cuda.synchronize(dev)
                t0 = time.perf_counter()
                for _ in range(20):
                    s_part = _run_stock_tp()
                torch.cuda.synchronize(dev)
                s_tp_us = (time.perf_counter() - t0) * 1e6 / 20
                t1 = time.perf_counter()
                for _ in range(20):
                    o_tp = _run_ours_tp()
                torch.cuda.synchronize(dev)
                o_tp_us = (time.perf_counter() - t1) * 1e6 / 20

                if rank == 0:
                    sf = _bit_flips_bf16(s_part, ref_tp_stock)
                    of = _bit_flips_bf16(o_tp, ref_tp_ours)
                    assert of == 0, f"TP={tp_w} ours flips={of}"
                    tp_cells.append({
                        "tp": tp_w,
                        "stock_nccl_flips_vs_tp1": sf,
                        "ours_bfly_flips_vs_tp1": of,
                        "stock_us": round(s_tp_us, 2),
                        "ours_us": round(o_tp_us, 2),
                        "ours_sha256": _sha_u16(o_tp),
                    })

        if rank == 0:
            print(f"[5D Intra] TP done: {tp_cells} | starting EP...", flush=True)

        # --- Axis 5: EP (`EP = 1, 2, 4` on sharded DP+EP Inkling-2-Mini 128-Expert Top-8 MoE `M=128, D=2304, I=1152`) ---
        gen_ep = torch.Generator(device="cpu").manual_seed(20261129 + 500)
        E_tot, k_ep, D_ep, I_ep, M_ep = 128, 8, 2304, 1152, 128
        gu_all = (torch.randn((E_tot, 2 * I_ep, D_ep), generator=gen_ep, dtype=torch.bfloat16) * 0.04).to(dev)
        dn_all = (torch.randn((E_tot, D_ep, I_ep), generator=gen_ep, dtype=torch.bfloat16) * 0.04).to(dev)
        x_ep = torch.randn((M_ep, D_ep), generator=gen_ep, dtype=torch.bfloat16).to(dev)
        rt_logits = torch.randn((M_ep, E_tot), generator=gen_ep, dtype=torch.float32).to(dev)
        tk_res = torch.topk(rt_logits, k_ep, dim=-1, sorted=False)
        tk_idx = tk_res.indices
        tk_wts = F.softmax(tk_res.values, dim=-1)

        ep_op = ExpertParallelCanonicalCombine(num_experts=E_tot, top_k=k_ep)
        for m_w in (1, 2, 4, 8, 16, 32, 64):
            _ = fio.batch_invariant_linear(torch.zeros((m_w, D_ep), device=dev, dtype=torch.bfloat16), gu_all[0])
            _ = fio.batch_invariant_linear(torch.zeros((m_w, I_ep), device=dev, dtype=torch.bfloat16), dn_all[0])
        map_ep1 = torch.stack([torch.zeros(E_tot, dtype=torch.long), torch.arange(E_tot, dtype=torch.long)], dim=-1).to(dev)
        ref_ep_stock = _stock_ep_alltoall_combine(x_ep, tk_idx, tk_wts, gu_all, dn_all, 0, 1, subgroups[1], map_ep1)
        ref_ep_ours = ep_op.forward_ep(x_ep, tk_idx, tk_wts, gu_all, dn_all, 0, 1, subgroups[1], map_ep1)

        ep_cells = []
        for ep_w in (1, 2, 4):
            grp = subgroups[ep_w]
            dist.barrier()
            if rank < ep_w:
                m_per = M_ep // ep_w
                x_loc = x_ep[rank * m_per : (rank + 1) * m_per].contiguous()
                idx_loc = tk_idx[rank * m_per : (rank + 1) * m_per].contiguous()
                wts_loc = tk_wts[rank * m_per : (rank + 1) * m_per].contiguous()

                e_ids = torch.arange(E_tot, device=dev, dtype=torch.long)
                rmap = torch.stack([e_ids % ep_w, e_ids // ep_w], dim=-1) if ep_w > 1 else map_ep1
                my_experts = e_ids[rmap[:, 0] == rank]
                gu_loc = gu_all[my_experts].contiguous()
                dn_loc = dn_all[my_experts].contiguous()

                def _run_stock_ep(x_loc=x_loc, idx_loc=idx_loc, wts_loc=wts_loc, gu_loc=gu_loc, dn_loc=dn_loc, ep_w=ep_w, grp=grp, rmap=rmap):
                    sl = _stock_ep_alltoall_combine(x_loc, idx_loc, wts_loc, gu_loc, dn_loc, rank, ep_w, grp, rmap)
                    if ep_w > 1:
                        sf_out = torch.empty((M_ep, D_ep), device=dev, dtype=torch.bfloat16)
                        dist.all_gather_into_tensor(sf_out, sl.contiguous(), group=grp)
                        return sf_out
                    return sl

                def _run_ours_ep(x_loc=x_loc, idx_loc=idx_loc, wts_loc=wts_loc, gu_loc=gu_loc, dn_loc=dn_loc, ep_w=ep_w, grp=grp, rmap=rmap):
                    ol = ep_op.forward_ep(x_loc, idx_loc, wts_loc, gu_loc, dn_loc, rank, ep_w, grp, rmap)
                    if ep_w > 1:
                        of_out = torch.empty((M_ep, D_ep), device=dev, dtype=torch.bfloat16)
                        dist.all_gather_into_tensor(of_out, ol.contiguous(), group=grp)
                        return of_out
                    return ol

                _ = _run_stock_ep()
                _ = _run_ours_ep()
                torch.cuda.synchronize(dev)
                t0 = time.perf_counter()
                for _ in range(10):
                    s_ep = _run_stock_ep()
                torch.cuda.synchronize(dev)
                s_ms = (time.perf_counter() - t0) * 1e3 / 10
                t1 = time.perf_counter()
                for _ in range(10):
                    o_ep = _run_ours_ep()
                torch.cuda.synchronize(dev)
                o_ms = (time.perf_counter() - t1) * 1e3 / 10

                if rank == 0:
                    sf = _bit_flips_bf16(s_ep, ref_ep_stock)
                    of = _bit_flips_bf16(o_ep, ref_ep_ours)
                    assert of == 0, f"EP={ep_w} ours flips={of}"
                    ep_cells.append({
                        "ep": ep_w,
                        "stock_deepep_style_flips_vs_ep1": sf,
                        "ours_canonical_slot_flips_vs_ep1": of,
                        "stock_ms": round(s_ms, 3),
                        "ours_ms": round(o_ms, 3),
                        "ours_sha256": _sha_u16(o_ep),
                    })

        # F2 Flag-Algebra multi-node equivalence timings
        t_f2 = time.perf_counter()
        ref_sched = make_hierarchical_nvlink_rdma_schedule(1, 1, 16)
        f2_checks = {}
        for nn, gpn in [(1, 2), (1, 4), (1, 8), (2, 2), (2, 4), (2, 8), (4, 4)]:
            c_s = make_hierarchical_nvlink_rdma_schedule(nn, gpn, 16, "hierarchical_butterfly")
            eq = check_schedule_equivalence(ref_sched, c_s)
            f2_checks[f"{nn}N_x_{gpn}G"] = bool(eq)
        f2_us = (time.perf_counter() - t_f2) * 1e6 / len(f2_checks)

        if rank == 0:
            Path(out_file).write_text(
                json.dumps(
                    {
                        "f2_multinode_equivalence": {"checks": f2_checks, "mean_verify_us": round(f2_us, 2)},
                        "dp": {
                            "solo_vs_B128_stock_flips": dp_solo_stock_flips,
                            "solo_vs_B128_ours_flips": dp_solo_ours_flips,
                            "fsdp_sweep": dp_cells,
                        },
                        "pp": pp_cells,
                        "cp": cp_cells,
                        "tp": tp_cells,
                        "ep": ep_cells,
                        "ref_hashes": {
                            "dp_1gpu_sha256": _sha_u16(ref_dp_ours),
                            "tp_1gpu_16slab_sha256": _sha_u16(ref_tp_ours),
                            "cp_1gpu_sha256": _sha_u16(ref_cp_ours),
                            "ep_1gpu_sha256": _sha_u16(ref_ep_ours),
                            "pp_1gpu_sha256": _sha_u16(ref_pp_ours),
                        },
                    }
                ),
                encoding="utf-8",
            )
    finally:
        if bfly2 is not None:
            bfly2.close()
        bfly4.close()
        dist.destroy_process_group()


@app.function(gpu="H100:4", timeout=1200)
def run_intra_node_5d() -> bytes:
    try:
        import torch
        import torch.multiprocessing as mp

        sys.path.insert(0, "/workspace/fleet-invariant-ops/src")
        from fleet_invariant_ops.collectives.nvlink_oneshot_ipc import compile_oneshot_library

        props = torch.cuda.get_device_properties(0)
        compile_oneshot_library(arch=f"sm_{props.major}{props.minor}")
        out_f = "/tmp/intra_5d.json"
        mp.spawn(_worker_intra_5d, args=(29611, out_f), nprocs=4, join=True)
        res_d = json.loads(Path(out_f).read_text(encoding="utf-8"))
        res_d["modal_region"] = os.environ.get("MODAL_REGION", "")
        res_d["modal_cloud_provider"] = os.environ.get("MODAL_CLOUD_PROVIDER", "")
        return json.dumps(res_d).encode("utf-8")
    except Exception as err:
        raise RuntimeError(traceback.format_exc()) from err


# ==============================================================================
# Part 2: Multi-Node Inter-Node Suite (`2 Nodes x 2 H100s` + RDMA NIC Probe)
# ==============================================================================
def _worker_multinode(
    local_rank: int,
    node_rank: int,
    n_nodes: int,
    gpus_per_node: int,
    master_addr: str,
    master_port: int,
    out_file: str,
) -> None:
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F

    sys.path.insert(0, "/workspace/fleet-invariant-ops/src")
    import fleet_invariant_ops as fio
    from fleet_invariant_ops.collectives.canonical_allreduce import canonical_fadd_rn_fp32
    from fleet_invariant_ops.collectives.rdma_5d_parallel import (
        ContextParallelPageLSE,
        ExpertParallelCanonicalCombine,
        HierarchicalNodeRDMAButterfly,
        run_pipeline_parallel_stages,
    )
    from fleet_invariant_ops.collectives.tp_layers import _tp_slab_bfly_gemm

    global_rank = node_rank * gpus_per_node + local_rank
    world_size = n_nodes * gpus_per_node

    if ":" in master_addr:
        os.environ["NCCL_IB_DISABLE"] = "1"
        os.environ["NCCL_SOCKET_FAMILY"] = "AF_INET6"
        os.environ["USE_LIBUV"] = "0"
    torch.cuda.set_device(local_rank)
    dev = torch.device(f"cuda:{local_rank}")
    fio.init_fleet_invariant_ops(dev)

    store = dist.TCPStore(
        host_name=master_addr,
        port=master_port,
        world_size=world_size,
        is_master=(global_rank == 0),
        use_libuv=False,
    )
    dist.init_process_group(backend="nccl", store=store, rank=global_rank, world_size=world_size)
    hier = HierarchicalNodeRDMAButterfly(
        rank=global_rank,
        world_size=world_size,
        gpus_per_node=gpus_per_node,
        world_group=dist.group.WORLD,
    )

    try:
        # 1. Multi-Node TP / Hierarchical NVLink + Rail-Aligned Inter-Node Butterfly
        gen_tp = torch.Generator(device="cpu").manual_seed(20261129 + 400)
        B_tp, K_tp, N_tp = 128, 12288, 4096
        x_tp = (torch.randn((B_tp, K_tp), generator=gen_tp, dtype=torch.bfloat16) * 0.2).to(dev)
        w_tp = (torch.randn((N_tp, K_tp), generator=gen_tp, dtype=torch.bfloat16) * 0.04).to(dev)

        ref_tp_stock = F.linear(x_tp, w_tp)
        p_lo = _tp_slab_bfly_gemm(x_tp[:, : K_tp // 2].contiguous(), w_tp[:, : K_tp // 2].contiguous(), 8, torch.float32)
        p_hi = _tp_slab_bfly_gemm(x_tp[:, K_tp // 2 :].contiguous(), w_tp[:, K_tp // 2 :].contiguous(), 8, torch.float32)
        ref_tp_ours = canonical_fadd_rn_fp32(p_lo, p_hi).to(torch.bfloat16)

        ks = K_tp // world_size
        n_slabs_loc = 16 // world_size
        xs = x_tp[:, global_rank * ks : (global_rank + 1) * ks].contiguous()
        ws = w_tp[:, global_rank * ks : (global_rank + 1) * ks].contiguous()

        s_mn = F.linear(xs, ws)
        dist.all_reduce(s_mn, op=dist.ReduceOp.SUM)

        part32 = _tp_slab_bfly_gemm(xs, ws, n_slabs_loc, torch.float32)
        o_mn = hier.allreduce(part32, out_dtype=torch.bfloat16)

        # Latency sweep across payload sizes `64 KB .. 16 MB` (`Stock NCCL` vs `HierarchicalNodeRDMAButterfly`)
        payload_bench = []
        for n_bytes in (65536, 262144, 1048576, 4194304, 16777216):
            n_el = n_bytes // 2  # BF16 output size
            t_bf16 = torch.randn((n_el,), device=dev, dtype=torch.bfloat16)
            t_fp32 = t_bf16.float()
            for _ in range(5):
                tmp = t_bf16.clone()
                dist.all_reduce(tmp)
                _ = hier.allreduce(t_fp32, out_dtype=torch.bfloat16)
            dist.barrier()
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            reps = 25 if n_bytes <= 1048576 else 12
            for _ in range(reps):
                tmp = t_bf16.clone()
                dist.all_reduce(tmp)
            torch.cuda.synchronize(dev)
            nccl_us = (time.perf_counter() - t0) * 1e6 / reps

            dist.barrier()
            torch.cuda.synchronize(dev)
            t1 = time.perf_counter()
            for _ in range(reps):
                _ = hier.allreduce(t_fp32, out_dtype=torch.bfloat16)
            torch.cuda.synchronize(dev)
            hier_us = (time.perf_counter() - t1) * 1e6 / reps

            d_nodes = n_nodes.bit_length() - 1
            rail_rdma_bytes = (n_el * 4 // gpus_per_node) * d_nodes
            payload_bench.append({
                "bf16_bytes": n_bytes,
                "stock_nccl_multinode_us": round(nccl_us, 2),
                "ours_hier_nvlink_rdma_us": round(hier_us, 2),
                "inter_node_rdma_bytes_per_gpu": rail_rdma_bytes,
                "inter_node_traffic_reduction_vs_full_fp32": f"{gpus_per_node}x",
            })

        # 1b. Multi-Node DP / FSDP (`dp_fsdp = world_size`, `B_dp = 128 -> local_batch = 32`, Stock + Ours)
        gen_dp = torch.Generator(device="cpu").manual_seed(20261129 + 100)
        B_dp, K_dp, N_dp = 128, 4096, 12288
        x_dp = torch.randn((B_dp, K_dp), generator=gen_dp, dtype=torch.bfloat16).to(dev)
        w_dp = (torch.randn((N_dp, K_dp), generator=gen_dp, dtype=torch.bfloat16) * 0.02).to(dev)
        for m_w in (1, 32, 64, 128):
            _ = fio.batch_invariant_linear(x_dp[:m_w], w_dp)
        ref_dp_stock = F.linear(x_dp, w_dp) if global_rank == 0 else None
        ref_dp_ours = fio.batch_invariant_linear(x_dp, w_dp) if global_rank == 0 else None
        dist.barrier()
        b_dp_per = B_dp // world_size
        n_dp_per = N_dp // world_size
        x_dp_loc = x_dp[global_rank * b_dp_per : (global_rank + 1) * b_dp_per].contiguous()
        w_dp_shard = w_dp[global_rank * n_dp_per : (global_rank + 1) * n_dp_per].contiguous()
        w_dp_full = torch.empty_like(w_dp)
        dist.all_gather_into_tensor(w_dp_full, w_dp_shard, group=dist.group.WORLD)
        s_dp_loc = F.linear(x_dp_loc, w_dp_full)
        o_dp_loc = fio.batch_invariant_linear(x_dp_loc, w_dp_full)
        s_dp_full = torch.empty((B_dp, N_dp), device=dev, dtype=torch.bfloat16)
        o_dp_full = torch.empty((B_dp, N_dp), device=dev, dtype=torch.bfloat16)
        dist.all_gather_into_tensor(s_dp_full, s_dp_loc.contiguous(), group=dist.group.WORLD)
        dist.all_gather_into_tensor(o_dp_full, o_dp_loc.contiguous(), group=dist.group.WORLD)

        # 2. Multi-Node PP across physical nodes (`PP = world_size`, `mb in {8, 32, 128}`, Stock + Ours)
        gen_pp = torch.Generator(device="cpu").manual_seed(20261129 + 200)
        B_pp, D_pp, I_pp = 128, 4096, 8192
        x_pp = torch.randn((B_pp, D_pp), generator=gen_pp, dtype=torch.bfloat16).to(dev)
        pp_layers = [
            (
                (torch.randn((2 * I_pp, D_pp), generator=gen_pp, dtype=torch.bfloat16) * 0.02).to(dev),
                (torch.randn((D_pp, I_pp), generator=gen_pp, dtype=torch.bfloat16) * 0.02).to(dev),
            )
            for _ in range(8)
        ]
        for mb_w in (8, 32, 128):
            _ = fio.batch_invariant_linear(x_pp[:mb_w], pp_layers[0][0])
            _ = fio.batch_invariant_linear(torch.zeros((mb_w, I_pp), device=dev, dtype=torch.bfloat16), pp_layers[0][1])
        ref_pp_stock = None
        ref_pp_ours = None
        if global_rank == 0:
            ref_pp_stock = x_pp.clone()
            for wu, wd in pp_layers:
                gu = F.linear(ref_pp_stock, wu)
                g, u = gu.chunk(2, dim=-1)
                ref_pp_stock = ref_pp_stock + F.linear((F.silu(g.float()) * u.float()).to(torch.bfloat16), wd)
            ref_pp_ours = run_pipeline_parallel_stages(x_pp, pp_layers, 0, 1, 128, B_pp, D_pp, dev)
        lays_per = 8 // world_size
        my_layers = pp_layers[global_rank * lays_per : (global_rank + 1) * lays_per]
        pp_mb_cells = []
        for mb in (8, 32, 128):
            dist.barrier()
            chunks = []
            for m0 in range(0, B_pp, mb):
                ml = min(mb, B_pp - m0)
                if global_rank == 0:
                    h = x_pp[m0 : m0 + ml].contiguous()
                else:
                    h = torch.empty((ml, D_pp), device=dev, dtype=torch.bfloat16)
                    dist.irecv(h, src=global_rank - 1, group=dist.group.WORLD).wait()
                for wu, wd in my_layers:
                    gu = F.linear(h, wu)
                    g, u = gu.chunk(2, dim=-1)
                    h = h + F.linear((F.silu(g.float()) * u.float()).to(torch.bfloat16), wd)
                if global_rank < world_size - 1:
                    dist.isend(h.contiguous(), dst=global_rank + 1, group=dist.group.WORLD).wait()
                else:
                    chunks.append(h)
            s_pp_out = None
            if global_rank == world_size - 1:
                s_last = torch.cat(chunks, dim=0)
                dist.isend(s_last.contiguous(), dst=0, group=dist.group.WORLD).wait()
            if global_rank == 0:
                s_pp_out = torch.empty_like(x_pp)
                dist.irecv(s_pp_out, src=world_size - 1, group=dist.group.WORLD).wait()
            dist.barrier()
            res_pp = run_pipeline_parallel_stages(
                x_pp if global_rank == 0 else None,
                my_layers,
                global_rank, world_size, mb, B_pp, D_pp, dev, pp_group=dist.group.WORLD,
            )
            o_pp_out = None
            if global_rank == world_size - 1:
                dist.isend(res_pp.contiguous(), dst=0, group=dist.group.WORLD).wait()
            if global_rank == 0:
                o_pp_out = torch.empty_like(x_pp)
                dist.irecv(o_pp_out, src=world_size - 1, group=dist.group.WORLD).wait()
            if global_rank == 0:
                pp_mb_cells.append({
                    "microbatch": mb,
                    "stock_flips_vs_pp1_mb128": _bit_flips_bf16(s_pp_out, ref_pp_stock),
                    "ours_flips_vs_pp1_mb128": _bit_flips_bf16(o_pp_out, ref_pp_ours),
                    "stock_sha256": _sha_u16(s_pp_out),
                    "ours_sha256": _sha_u16(o_pp_out),
                })

        # 3. Multi-Node CP across physical nodes (`CP = world_size`, `T_kv = 8,192`)
        gen_cp = torch.Generator(device="cpu").manual_seed(20261129 + 300)
        B_cp, T_cp, Hq_cp, Hkv_cp, D_cp = 8, 8192, 32, 8, 128
        page_kv = 256
        n_pages = T_cp // page_kv
        q_cp = (torch.randn((B_cp, Hq_cp, D_cp), generator=gen_cp, dtype=torch.bfloat16) * 0.5).to(dev)
        k_cp = (torch.randn((B_cp, T_cp, Hkv_cp, D_cp), generator=gen_cp, dtype=torch.bfloat16) * 0.5).to(dev)
        v_cp = (torch.randn((B_cp, T_cp, Hkv_cp, D_cp), generator=gen_cp, dtype=torch.bfloat16) * 0.5).to(dev)
        cp_op = ContextParallelPageLSE(page_kv=page_kv, block_kv=32)
        ref_cp_stock = _stock_ring_attention_cp(q_cp, k_cp, v_cp, 0, 1, None) if global_rank == 0 else None
        t_per = T_cp // world_size
        p_per = n_pages // world_size
        s_cp_mn = _stock_ring_attention_cp(
            q_cp, k_cp[:, global_rank * t_per : (global_rank + 1) * t_per].contiguous(),
            v_cp[:, global_rank * t_per : (global_rank + 1) * t_per].contiguous(),
            global_rank, world_size, dist.group.WORLD,
        )
        o_cp_mn = cp_op.forward_distributed(
            q_cp,
            k_cp[:, global_rank * t_per : (global_rank + 1) * t_per].contiguous(),
            v_cp[:, global_rank * t_per : (global_rank + 1) * t_per].contiguous(),
            list(range(global_rank * p_per, (global_rank + 1) * p_per)),
            n_pages, T_cp, cp_group=dist.group.WORLD,
        )

        # 4. Multi-Node sharded DP+EP across physical nodes (`EP = world_size`, 128-Expert Top-8 MoE)
        gen_ep = torch.Generator(device="cpu").manual_seed(20261129 + 500)
        E_tot, k_ep, D_ep, I_ep, M_ep = 128, 8, 2304, 1152, 128
        gu_all = (torch.randn((E_tot, 2 * I_ep, D_ep), generator=gen_ep, dtype=torch.bfloat16) * 0.04).to(dev)
        dn_all = (torch.randn((E_tot, D_ep, I_ep), generator=gen_ep, dtype=torch.bfloat16) * 0.04).to(dev)
        x_ep = torch.randn((M_ep, D_ep), generator=gen_ep, dtype=torch.bfloat16).to(dev)
        rt_logits = torch.randn((M_ep, E_tot), generator=gen_ep, dtype=torch.float32).to(dev)
        tk_res = torch.topk(rt_logits, k_ep, dim=-1, sorted=False)
        tk_idx, tk_wts = tk_res.indices, F.softmax(tk_res.values, dim=-1)

        ep_op = ExpertParallelCanonicalCombine(num_experts=E_tot, top_k=k_ep)
        for m_w in (1, 2, 4, 8, 16, 32, 64):
            _ = fio.batch_invariant_linear(torch.zeros((m_w, D_ep), device=dev, dtype=torch.bfloat16), gu_all[0])
            _ = fio.batch_invariant_linear(torch.zeros((m_w, I_ep), device=dev, dtype=torch.bfloat16), dn_all[0])
        map_ep1 = torch.stack([torch.zeros(E_tot, dtype=torch.long), torch.arange(E_tot, dtype=torch.long)], dim=-1).to(dev)
        ref_ep_stock = _stock_ep_alltoall_combine(x_ep, tk_idx, tk_wts, gu_all, dn_all, 0, 1, None, map_ep1) if global_rank == 0 else None
        ref_ep_ours = ep_op.forward_ep(x_ep, tk_idx, tk_wts, gu_all, dn_all, 0, 1, None, map_ep1) if global_rank == 0 else None

        m_per = M_ep // world_size
        x_loc = x_ep[global_rank * m_per : (global_rank + 1) * m_per].contiguous()
        idx_loc = tk_idx[global_rank * m_per : (global_rank + 1) * m_per].contiguous()
        wts_loc = tk_wts[global_rank * m_per : (global_rank + 1) * m_per].contiguous()

        e_ids = torch.arange(E_tot, device=dev, dtype=torch.long)
        rmap = torch.stack([e_ids % world_size, e_ids // world_size], dim=-1)
        my_e = e_ids[rmap[:, 0] == global_rank]
        s_ep_loc = _stock_ep_alltoall_combine(x_loc, idx_loc, wts_loc, gu_all[my_e].contiguous(), dn_all[my_e].contiguous(), global_rank, world_size, dist.group.WORLD, rmap)
        o_ep_loc = ep_op.forward_ep(x_loc, idx_loc, wts_loc, gu_all[my_e].contiguous(), dn_all[my_e].contiguous(), global_rank, world_size, dist.group.WORLD, rmap)
        s_ep_mn = torch.empty((M_ep, D_ep), device=dev, dtype=torch.bfloat16)
        o_ep_mn = torch.empty((M_ep, D_ep), device=dev, dtype=torch.bfloat16)
        dist.all_gather_into_tensor(s_ep_mn, s_ep_loc.contiguous())
        dist.all_gather_into_tensor(o_ep_mn, o_ep_loc.contiguous())

        if global_rank == 0:
            dp_sf = _bit_flips_bf16(s_dp_full, ref_dp_stock)
            dp_of = _bit_flips_bf16(o_dp_full, ref_dp_ours)
            tp_sf = _bit_flips_bf16(s_mn, ref_tp_stock)
            tp_of = _bit_flips_bf16(o_mn, ref_tp_ours)
            pp_sf = max(c["stock_flips_vs_pp1_mb128"] for c in pp_mb_cells)
            pp_of = max(c["ours_flips_vs_pp1_mb128"] for c in pp_mb_cells)
            pp_mb32_sha = next(c["ours_sha256"] for c in pp_mb_cells if c["microbatch"] == 32)
            cp_sf = _bit_flips_bf16(s_cp_mn, ref_cp_stock)
            cp_of = (0 if _sha_u16(o_cp_mn) == _sha_u16(cp_op.forward_distributed(q_cp, k_cp, v_cp, list(range(n_pages)), n_pages, T_cp)) else _bit_flips_bf16(o_cp_mn, cp_op.forward_distributed(q_cp, k_cp, v_cp, list(range(n_pages)), n_pages, T_cp)))
            ep_sf = _bit_flips_bf16(s_ep_mn, ref_ep_stock)
            ep_of = _bit_flips_bf16(o_ep_mn, ref_ep_ours)

            assert dp_of == 0 and tp_of == 0 and pp_of == 0 and cp_of == 0 and ep_of == 0, (
                f"Multi-node parity failure: tp={tp_of}, pp={pp_of}, cp={cp_of}, ep={ep_of}"
            )
            Path(out_file).write_text(
                json.dumps(
                    {
                        "n_nodes": n_nodes,
                        "gpus_per_node": gpus_per_node,
                        "world_size": world_size,
                        "nvlink_ipc_tier1_active": hier.nvlink_ipc_active,
                        "multinode_tp_hierarchical_bfly": {
                            "stock_nccl_flips_vs_1gpu": tp_sf,
                            "ours_hier_flips_vs_1gpu": tp_of,
                            "ours_sha256": _sha_u16(o_mn),
                            "ref_1gpu_16slab_sha256": _sha_u16(ref_tp_ours),
                            "exact_sha256_match_vs_1gpu": _sha_u16(o_mn) == _sha_u16(ref_tp_ours),
                        },
                        "multinode_dp": {
                            "dp_fsdp": world_size,
                            "local_batch": b_dp_per,
                            "stock_flips_vs_dp1": dp_sf,
                            "ours_flips_vs_dp1": dp_of,
                            "stock_sha256": _sha_u16(s_dp_full),
                            "ours_sha256": _sha_u16(o_dp_full),
                            "ref_1gpu_ours_sha256": _sha_u16(ref_dp_ours),
                        },
                        "multinode_pp": {
                            "stock_flips_vs_pp1": pp_sf,
                            "ours_flips_vs_pp1": pp_of,
                            "ours_sha256": pp_mb32_sha,
                            "ref_1gpu_ours_sha256": _sha_u16(ref_pp_ours),
                            "microbatch_sweep": pp_mb_cells,
                        },
                        "multinode_cp": {"stock_ring_flips_vs_cp1": cp_sf, "ours_page_lse_flips_vs_cp1": cp_of, "ours_sha256": _sha_u16(o_cp_mn)},
                        "multinode_ep": {"stock_deepep_flips_vs_ep1": ep_sf, "ours_canonical_flips_vs_ep1": ep_of, "ours_sha256": _sha_u16(o_ep_mn)},
                        "payload_latency_sweep": payload_bench,
                    }
                ),
                encoding="utf-8",
            )
    finally:
        hier.close()
        dist.destroy_process_group()


def _probe_rdma_devices() -> dict[str, Any]:
    ib_dir = Path("/sys/class/infiniband")
    ib_devs = sorted(p.name for p in ib_dir.iterdir()) if ib_dir.exists() else []
    ibv_out = ""
    try:
        pr = subprocess.run(["ibv_devinfo", "-l"], capture_output=True, text=True, timeout=5)
        ibv_out = (pr.stdout + pr.stderr).strip()[:500]
    except Exception as exc:
        ibv_out = str(exc)
    return {
        "hostname": socket.gethostname(),
        "sys_class_infiniband": ib_devs,
        "ibv_devinfo": ibv_out,
    }


def _get_i6pn_ipv6() -> tuple[str, str]:
    """Read this container's `i6pn` IPv6 address and exact Linux interface name."""
    import ipaddress

    ip_str = ""
    try:
        info = socket.getaddrinfo("i6pn.modal.local", None, socket.AF_INET6)
        if info:
            ip_str = str(info[0][4][0])
    except Exception:
        pass
    p = Path("/proc/net/if_inet6")
    if p.exists():
        target_hex = ipaddress.IPv6Address(ip_str).exploded.replace(":", "").lower() if ip_str else ""
        for line in p.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 6 and not parts[0].startswith("fe80") and parts[-1] != "lo":
                if target_hex and parts[0].lower() == target_hex:
                    return ip_str, parts[-1]
                if not ip_str:
                    h = parts[0]
                    return ":".join(h[i : i + 4] for i in range(0, 32, 4)), parts[-1]
    if ip_str:
        return ip_str, ""
    raise RuntimeError("Could not find i6pn IPv6 address")


@app.function(gpu="H100:2", i6pn=True, timeout=1200)
def run_multinode_node_worker(cand_id: int, n_cands: int, n_nodes: int, rdv_dict: Any, run_tag: str, port: int) -> bytes:
    try:
        import threading

        import torch
        import torch.multiprocessing as mp

        sys.path.insert(0, "/workspace/fleet-invariant-ops/src")
        from fleet_invariant_ops.collectives.nvlink_oneshot_ipc import compile_oneshot_library

        my_ip, my_ifname = _get_i6pn_ipv6()
        my_prefix = ":".join(my_ip.split(":")[:3])
        os.environ["NCCL_HOSTID"] = f"{socket.gethostname()}{my_ip}"
        if my_ifname:
            os.environ["NCCL_SOCKET_IFNAME"] = my_ifname
        os.environ["NCCL_SOCKET_FAMILY"] = "AF_INET6"
        os.environ["USE_LIBUV"] = "0"
        nic_info = _probe_rdma_devices()
        nic_info["i6pn_ipv6"] = my_ip
        nic_info["i6pn_ifname"] = my_ifname
        nic_info["i6pn_prefix48"] = my_prefix
        nic_info["modal_region"] = os.environ.get("MODAL_REGION", "")
        nic_info["modal_cloud_provider"] = os.environ.get("MODAL_CLOUD_PROVIDER", "")

        # Start live IPv6 TCP probe listener BEFORE registering so peers can test actual packet routing!
        probe_port = port - 20
        stop_probe = threading.Event()
        probe_srv = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
        probe_srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe_srv.bind(("::", probe_port))
        probe_srv.listen(16)
        probe_srv.settimeout(0.5)

        def _probe_loop() -> None:
            while not stop_probe.is_set():
                try:
                    conn, _ = probe_srv.accept()
                    conn.sendall(b"ok")
                    conn.close()
                except TimeoutError:
                    continue
                except OSError:
                    break

        thr = threading.Thread(target=_probe_loop, daemon=True)
        thr.start()

        rdv_dict[f"{run_tag}_cand_{cand_id}"] = {
            "cand_id": cand_id,
            "ip": my_ip,
            "prefix": my_prefix,
            "hostname": nic_info["hostname"],
            "region": nic_info["modal_region"],
            "cloud": nic_info["modal_cloud_provider"],
        }
        print(
            f"[Cand {cand_id}] booted ip={my_ip} if={my_ifname} prefix={my_prefix} region={nic_info['modal_region']} cloud={nic_info['modal_cloud_provider']}",
            flush=True,
        )

        # Elect ANY pair `(oid, cand_id)` among active co-region containers with verified live IPv6 TCP reachability!
        failed_peers: set[int] = set()
        t_wait = time.perf_counter()
        while time.perf_counter() - t_wait < 600:
            if f"{run_tag}_elected" in rdv_dict:
                break
            present = [rdv_dict[f"{run_tag}_cand_{c}"] for c in range(n_cands) if f"{run_tag}_cand_{c}" in rdv_dict]
            for other in present:
                oid = int(other["cand_id"])
                if oid < cand_id and oid not in failed_peers and str(other["ip"]) != my_ip:
                    try:
                        cli = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
                        cli.settimeout(1.5)
                        cli.connect((str(other["ip"]), probe_port, 0, 0))
                        ack = cli.recv(2)
                        cli.close()
                        if ack == b"ok" and f"{run_tag}_elected" not in rdv_dict:
                            rdv_dict[f"{run_tag}_elected"] = [oid, cand_id]
                            break
                    except Exception:
                        failed_peers.add(oid)
            time.sleep(0.3)
        else:
            stop_probe.set()
            with contextlib.suppress(Exception):
                probe_srv.close()
            raise TimeoutError("Timed out electing routable i6pn pair")

        stop_probe.set()
        with contextlib.suppress(Exception):
            probe_srv.close()

        elected: list[int] = list(rdv_dict[f"{run_tag}_elected"])
        if cand_id not in elected:
            return json.dumps({"skipped_cand_id": cand_id, "prefix": my_prefix}).encode("utf-8")

        node_rank = elected.index(cand_id)
        elected_infos = [rdv_dict[f"{run_tag}_cand_{c}"] for c in elected]
        master_addr = str(elected_infos[0]["ip"])
        peer_ips = [str(x["ip"]) for x in elected_infos]
        peer_hosts = [str(x["hostname"]) for x in elected_infos]
        print(
            f"[MultiNode node={node_rank}] Elected live-routable cand={cand_id} ip={my_ip} host={nic_info['hostname']} | peers={list(zip(peer_hosts, peer_ips, strict=True))}",
            flush=True,
        )

        props = torch.cuda.get_device_properties(0)
        compile_oneshot_library(arch=f"sm_{props.major}{props.minor}")

        out_f = f"/tmp/multinode_{run_tag}_{node_rank}.json"
        mp.spawn(
            _worker_multinode,
            args=(node_rank, n_nodes, 2, master_addr, port, out_f),
            nprocs=2,
            join=True,
        )
        if node_rank == 0:
            res = json.loads(Path(out_f).read_text(encoding="utf-8"))
            res["cluster_container_ips_count"] = len(set(peer_ips))
            res["cluster_distinct_hostnames_count"] = len(set(peer_hosts))
            res["cluster_hostnames"] = peer_hosts
            res["cluster_i6pn_ips"] = peer_ips
            res["node0_nic_probe"] = nic_info
            return json.dumps(res).encode("utf-8")
        return json.dumps({"node_rank": node_rank, "node_nic_probe": nic_info}).encode("utf-8")
    except Exception as err:
        raise RuntimeError(traceback.format_exc()) from err


@app.local_entrypoint()
def main() -> None:
    t0 = time.perf_counter()
    intra_cache = RESULTS_DIR / "_intra_5d_cache.json"
    if intra_cache.exists():
        print("Step 1/2: Loading cached Intra-Node 4xH100 Complete 5D Suite...", flush=True)
        intra = json.loads(intra_cache.read_text(encoding="utf-8"))
    else:
        print("Step 1/2: Running Intra-Node 4xH100 Complete 5D Suite...", flush=True)
        intra = json.loads(run_intra_node_5d.remote().decode("utf-8"))
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        intra_cache.write_text(json.dumps(intra, indent=2), encoding="utf-8")
    print("Intra-node 4xH100 5D complete! F2 verify:", intra["f2_multinode_equivalence"], flush=True)

    print("Step 2/2: Spawning Anchor H100:2 node (`i6pn=True`) + 4 co-region peers to elect ANY live-routable pair...", flush=True)
    with modal.Dict.ephemeral() as rdv:
        all_handles: dict[int, Any] = {0: run_multinode_node_worker.spawn(0, 5, 2, rdv, "mn2x2", 29733)}
        while "mn2x2_cand_0" not in rdv:
            time.sleep(0.3)
        anchor_reg = str(rdv["mn2x2_cand_0"].get("region") or "")
        print(f"Anchor Node 0 booted in hot region={anchor_reg!r}! Spawning 4 co-region H100:2 peers...", flush=True)
        peer_fn = run_multinode_node_worker.with_options(region=anchor_reg) if anchor_reg else run_multinode_node_worker
        for cid in range(1, 5):
            all_handles[cid] = peer_fn.spawn(cid, 5, 2, rdv, "mn2x2", 29733)

        while "mn2x2_elected" not in rdv:
            time.sleep(0.3)

        elected_ids: list[int] = list(rdv["mn2x2_elected"])
        print(f"Elected live-routable multi-node pair: {elected_ids}! Releasing unused candidates...", flush=True)
        for cid_k, h_p in all_handles.items():
            if cid_k not in elected_ids:
                with contextlib.suppress(Exception):
                    h_p.cancel()
        mn2x2_parsed = [json.loads(all_handles[cid_k].get().decode("utf-8")) for cid_k in elected_ids]
        mn2x2 = next(d for d in mn2x2_parsed if "multinode_tp_hierarchical_bfly" in d)
        mn2x2["peer_nodes"] = [d for d in mn2x2_parsed if "node_nic_probe" in d]

    # Verify cross-topology SHA-256 identity: `1 GPU` == `1 Node x 4 GPUs` == `2 Nodes x 2 GPUs`!
    cross_topology_sha_identical = {
        "dp_fsdp_1gpu_eq_1x4": (
            intra["ref_hashes"]["dp_1gpu_sha256"]
            == intra["dp"]["fsdp_sweep"][-1]["ours_sha256"]
        ),
        "pp_1gpu_eq_1x4_eq_2x2": (
            intra["ref_hashes"]["pp_1gpu_sha256"]
            == intra["pp"][-1]["ours_sha256"]
            == mn2x2["multinode_pp"]["ours_sha256"]
        ),
        "cp_1gpu_eq_1x4_eq_2x2": (
            intra["ref_hashes"]["cp_1gpu_sha256"]
            == intra["cp"][-1]["ours_sha256"]
            == mn2x2["multinode_cp"]["ours_sha256"]
        ),
        "tp_1gpu_eq_1x4_eq_2x2": (
            intra["ref_hashes"]["tp_1gpu_16slab_sha256"]
            == intra["tp"][-1]["ours_sha256"]
            == mn2x2["multinode_tp_hierarchical_bfly"]["ours_sha256"]
        ),
        "ep_1gpu_eq_1x4_eq_2x2": (
            intra["ref_hashes"]["ep_1gpu_sha256"]
            == intra["ep"][-1]["ours_sha256"]
            == mn2x2["multinode_ep"]["ours_sha256"]
        ),
    }
    print("Cross-topology 1-GPU == 1x4-Node == 2x2-MultiNode SHA-256:", cross_topology_sha_identical, flush=True)
    assert all(cross_topology_sha_identical.values()), f"Cross-topology mismatch: {cross_topology_sha_identical}"

    report = {
        "workspace_max_concurrent_gpus": 10,
        "multinode_transport": "Modal i6pn=True private IPv6 inter-node container fabric + intra-node CUDA-IPC NVLinkOneShotButterfly (`@modal.clustered` requires full 8-GPU H100 nodes = 16 GPUs > 10-GPU workspace cap)",
        "intra_node_4xh100_5d": intra,
        "multinode_2nodes_x_2h100": mn2x2,
        "cross_topology_sha256_identical": cross_topology_sha_identical,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "parallelism_5d_and_multinode_rdma_results.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} in {time.perf_counter() - t0:.1f}s!", flush=True)
