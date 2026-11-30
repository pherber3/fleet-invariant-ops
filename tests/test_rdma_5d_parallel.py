"""End-to-end behavioral tests for 5D Parallelism (`PP`, `CP`, `EP`) and Multi-Node RDMA collectives."""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable
from contextlib import contextmanager
from typing import Any, TypeVar

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from fleet_invariant_ops import batch_invariant_linear, batch_invariant_swiglu
from fleet_invariant_ops.collectives import (
    ContextParallelPageLSE,
    ExpertParallelCanonicalCombine,
    HierarchicalNodeRDMAButterfly,
    canonical_butterfly_fold_slabs,
    make_hierarchical_nvlink_rdma_schedule,
    run_pipeline_parallel_stages,
)
from fleet_invariant_ops.verify import check_schedule_equivalence
from tests._helpers import bit_equal

_T = TypeVar("_T")


class _DoneWork:
    def wait(self) -> bool:
        return True


class _RecvWork:
    def __init__(self, target: torch.Tensor, q: queue.Queue[torch.Tensor]) -> None:
        self._target = target
        self._q = q

    def wait(self) -> bool:
        self._target.copy_(self._q.get(timeout=30.0))
        return True


class _SimGroup:
    def __init__(self, ranks: tuple[int, ...]) -> None:
        self.ranks = ranks
        self.barrier = threading.Barrier(len(ranks))
        self.gather_slots: list[torch.Tensor | None] = [None] * len(ranks)
        self.a2a_slots: list[list[torch.Tensor] | None] = [None] * len(ranks)


class _SimP2POp:
    def __init__(self, op: Any, tensor: torch.Tensor, peer: int, group: Any = None, tag: int = 0) -> None:
        self.op = op
        self.tensor = tensor
        self.peer = peer
        self.group = group
        self.tag = tag


@contextmanager
def _in_process_dist(monkeypatch: pytest.MonkeyPatch, world_size: int):
    """Lightweight in-memory thread-barrier `torch.distributed` transport for multi-rank E2E tests."""
    tls = threading.local()
    p2p_queues: dict[tuple[int, int], queue.Queue[torch.Tensor]] = {
        (s, d): queue.Queue() for s in range(world_size) for d in range(world_size)
    }
    groups_lock = threading.Lock()
    world_group = _SimGroup(tuple(range(world_size)))
    groups: dict[tuple[int, ...], _SimGroup] = {world_group.ranks: world_group}

    def sim_is_initialized() -> bool:
        return True

    def sim_get_world_size(group: Any = None) -> int:
        grp: _SimGroup = world_group if group is None else group
        return len(grp.ranks)

    def sim_get_process_group_ranks(group: Any = None) -> list[int]:
        grp: _SimGroup = world_group if group is None else group
        return list(grp.ranks)

    def sim_new_group(ranks: list[int] | None = None, **_kwargs: Any) -> _SimGroup:
        key = tuple(range(world_size)) if ranks is None else tuple(int(r) for r in ranks)
        with groups_lock:
            grp = groups.get(key)
            if grp is None:
                grp = _SimGroup(key)
                groups[key] = grp
            return grp

    def sim_isend(tensor: torch.Tensor, dst: int, group: Any = None, tag: int = 0) -> _DoneWork:
        _ = (group, tag)
        p2p_queues[(int(tls.rank), int(dst))].put(tensor.detach().clone())
        return _DoneWork()

    def sim_irecv(tensor: torch.Tensor, src: int | None = None, group: Any = None, tag: int = 0) -> _RecvWork:
        _ = (group, tag)
        assert src is not None
        return _RecvWork(tensor, p2p_queues[(int(src), int(tls.rank))])

    def sim_batch_isend_irecv(p2p_op_list: list[_SimP2POp]) -> list[_DoneWork | _RecvWork]:
        works: list[_DoneWork | _RecvWork] = []
        for item in p2p_op_list:
            if item.op is sim_isend:
                works.append(sim_isend(item.tensor, item.peer, group=item.group))
            else:
                works.append(sim_irecv(item.tensor, item.peer, group=item.group))
        return works

    def sim_all_gather_into_tensor(output_tensor: torch.Tensor, input_tensor: torch.Tensor, group: Any = None) -> None:
        grp: _SimGroup = world_group if group is None else group
        idx = grp.ranks.index(int(tls.rank))
        grp.gather_slots[idx] = input_tensor.detach().clone()
        grp.barrier.wait()
        flat = torch.cat([t.reshape(-1) for t in grp.gather_slots if t is not None], dim=0)
        output_tensor.reshape(-1).copy_(flat)
        grp.barrier.wait()

    def sim_all_to_all_single(
        output: torch.Tensor,
        input: torch.Tensor,
        output_split_sizes: list[int] | None = None,
        input_split_sizes: list[int] | None = None,
        group: Any = None,
    ) -> None:
        _ = output_split_sizes
        grp: _SimGroup = world_group if group is None else group
        w = len(grp.ranks)
        idx = grp.ranks.index(int(tls.rank))
        in_splits = list(input_split_sizes) if input_split_sizes is not None else [input.shape[0] // w] * w
        grp.a2a_slots[idx] = [c.detach().clone() for c in torch.split(input, in_splits, dim=0)]
        grp.barrier.wait()
        chunks = [grp.a2a_slots[src_i][idx] for src_i in range(w) if grp.a2a_slots[src_i] is not None]  # type: ignore[index]
        if output.numel() > 0:
            output.copy_(torch.cat(chunks, dim=0))
        grp.barrier.wait()

    monkeypatch.setattr(dist, "is_initialized", sim_is_initialized)
    monkeypatch.setattr(dist, "get_world_size", sim_get_world_size)
    monkeypatch.setattr(dist, "get_process_group_ranks", sim_get_process_group_ranks)
    monkeypatch.setattr(dist, "new_group", sim_new_group)
    monkeypatch.setattr(dist, "P2POp", _SimP2POp)
    monkeypatch.setattr(dist, "isend", sim_isend)
    monkeypatch.setattr(dist, "irecv", sim_irecv)
    monkeypatch.setattr(dist, "batch_isend_irecv", sim_batch_isend_irecv)
    monkeypatch.setattr(dist, "all_gather_into_tensor", sim_all_gather_into_tensor)
    monkeypatch.setattr(dist, "all_to_all_single", sim_all_to_all_single)

    def run_ranks(fn: Callable[[int, _SimGroup], _T]) -> list[_T]:
        results: list[_T | None] = [None] * world_size
        errors: list[BaseException | None] = [None] * world_size

        def _worker(r: int) -> None:
            tls.rank = r
            try:
                results[r] = fn(r, world_group)
            except BaseException as exc:
                errors[r] = exc
                with groups_lock:
                    for g in groups.values():
                        g.barrier.abort()

        threads = [threading.Thread(target=_worker, args=(r,)) for r in range(world_size)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for err in errors:
            if err is not None and not isinstance(err, threading.BrokenBarrierError):
                raise err
        for err in errors:
            if err is not None:
                raise err
        return results  # type: ignore[return-value]

    yield run_ranks


def test_hierarchical_nvlink_rdma_f2_equivalence() -> None:
    """1 GPU == 1x4 NVLink == 2x2 RDMA == 2x4 RDMA == 2x8 RDMA under hierarchical butterfly."""
    ref_1gpu = make_hierarchical_nvlink_rdma_schedule(n_nodes=1, gpus_per_node=1, n_slabs=16)

    for n_nodes, gpus_per_node in [(1, 2), (1, 4), (1, 8), (2, 1), (2, 2), (2, 4), (2, 8), (4, 4)]:
        cand = make_hierarchical_nvlink_rdma_schedule(
            n_nodes=n_nodes, gpus_per_node=gpus_per_node, n_slabs=16, mode="hierarchical_butterfly"
        )
        assert check_schedule_equivalence(ref_1gpu, cand) is True

    stock_2x8 = make_hierarchical_nvlink_rdma_schedule(
        n_nodes=2, gpus_per_node=8, n_slabs=16, mode="stock_nccl_tree_ring"
    )
    assert check_schedule_equivalence(ref_1gpu, stock_2x8) is False


def test_hierarchical_node_rdma_butterfly_topologies_zero_bit_flips(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    `HierarchicalNodeRDMAButterfly` across `1x8` flat, `2x4` hierarchical, `4x2` hierarchical,
    and `8x1` RDMA topologies must produce 0 bit flips across all ranks and match
    `canonical_butterfly_fold_slabs` (including non-divisible shapes requiring `-0.0` rail padding).
    """
    gen = torch.Generator(device="cpu").manual_seed(2026)
    partials = torch.randn((8, 5, 19), generator=gen, dtype=torch.float32)  # numel=95 (non-multiple of 2/4/8)

    # Single-rank fast path (`world_size=1`)
    single = HierarchicalNodeRDMAButterfly(rank=0, world_size=1, gpus_per_node=1, use_nvlink_ipc=False)
    assert bit_equal(single.allreduce(partials[0], out_dtype=torch.bfloat16), partials[0].to(torch.bfloat16))
    single.close()

    for out_dt in (torch.bfloat16, torch.float32):
        ref = canonical_butterfly_fold_slabs(partials, out_dtype=out_dt)
        for gpus_per_node in (8, 4, 2, 1):
            with _in_process_dist(monkeypatch, world_size=8) as run_ranks:

                def _step(r: int, world_grp: _SimGroup, gpn: int = gpus_per_node, dt: torch.dtype = out_dt) -> torch.Tensor:
                    coll = HierarchicalNodeRDMAButterfly(
                        rank=r,
                        world_size=8,
                        gpus_per_node=gpn,
                        world_group=world_grp,  # type: ignore[arg-type]
                        use_nvlink_ipc=False,
                    )
                    out = coll.allreduce(partials[r], out_dtype=dt)
                    coll.close()
                    return out

                outs = run_ranks(_step)
                for r, out_r in enumerate(outs):
                    assert bit_equal(out_r, ref), f"Mismatch on topology {8 // gpus_per_node}x{gpus_per_node} rank {r}"


def _eval_cp_world(
    monkeypatch: pytest.MonkeyPatch,
    cp: ContextParallelPageLSE,
    q: torch.Tensor,
    k_pad: torch.Tensor,
    v_pad: torch.Tensor,
    page_kv: int,
    n_pages: int,
    t_kv: int,
    cp_world: int,
) -> list[torch.Tensor]:
    with _in_process_dist(monkeypatch, world_size=cp_world) as run_ranks:

        def _cp_rank(r: int, grp: _SimGroup) -> torch.Tensor:
            pids = [p for p in reversed(range(n_pages)) if (p % cp_world) == r]
            k_loc = (
                torch.cat([k_pad[:, p * page_kv : (p + 1) * page_kv] for p in pids], dim=1)
                if pids
                else k_pad[:, :0]
            )
            v_loc = (
                torch.cat([v_pad[:, p * page_kv : (p + 1) * page_kv] for p in pids], dim=1)
                if pids
                else v_pad[:, :0]
            )
            return cp.forward_distributed(q, k_loc, v_loc, pids, n_pages, t_kv, cp_group=grp)  # type: ignore[arg-type]

        return run_ranks(_cp_rank)


def test_context_parallel_ring_attention_cp1_2_4_zero_bit_flips(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    `ContextParallelPageLSE` across `CP=1, 2, 4` distributed execution, non-power-of-2 `HEAD_DIM=96`,
    poisoned partial tail pages, permuted page ownership `[2, 0]`, and `total_seq_len=0` clamping.
    """
    for head_dim, n_pages, t_kv in [(64, 4, 900), (96, 3, 700)]:
        torch.manual_seed(17 + head_dim)
        B, H_q, H_kv = 2, 6 if head_dim == 96 else 8, 2
        page_kv = 256
        q = torch.randn((B, H_q, head_dim), dtype=torch.bfloat16)
        k_pad = torch.randn((B, n_pages * page_kv, H_kv, head_dim), dtype=torch.bfloat16)
        v_pad = torch.randn((B, n_pages * page_kv, H_kv, head_dim), dtype=torch.bfloat16)
        # Poison invalid tail tokens past `t_kv` so any unmasked read corrupts the output
        k_pad[:, t_kv:, :, :] = 1.0e4
        v_pad[:, t_kv:, :, :] = -1.0e4

        cp = ContextParallelPageLSE(page_kv=page_kv, block_kv=32)
        out_cp1 = cp.forward_distributed(q, k_pad, v_pad, list(range(n_pages)), n_pages, t_kv)
        assert torch.isfinite(out_cp1).all()

        # Distributed `CP=2` and `CP=4` via `forward_distributed(..., cp_group=...)`
        for cp_world in (2, 4):
            cp_outs = _eval_cp_world(monkeypatch, cp, q, k_pad, v_pad, page_kv, n_pages, t_kv, cp_world)
            for out_r in cp_outs:
                assert bit_equal(out_r, out_cp1)

        # Explicit permuted multi-page `[2, 0]` + `[1]` via `forward_local_pages` + `merge_page_summaries`
        if n_pages == 3:
            k_r0 = torch.cat([k_pad[:, 2 * page_kv : 3 * page_kv], k_pad[:, 0 * page_kv : 1 * page_kv]], dim=1)
            v_r0 = torch.cat([v_pad[:, 2 * page_kv : 3 * page_kv], v_pad[:, 0 * page_kv : 1 * page_kv]], dim=1)
            m_r0, l_r0, acc_r0 = cp.forward_local_pages(q, k_r0, v_r0, [2, 0], t_kv)
            m_r1, l_r1, acc_r1 = cp.forward_local_pages(
                q, k_pad[:, page_kv : 2 * page_kv], v_pad[:, page_kv : 2 * page_kv], [1], t_kv
            )
            out_perm = cp.merge_page_summaries(
                [acc_r0[:, :, 1], acc_r1[:, :, 0], acc_r0[:, :, 0]],
                [m_r0[:, :, 1], m_r1[:, :, 0], m_r0[:, :, 0]],
                [l_r0[:, :, 1], l_r1[:, :, 0], l_r0[:, :, 0]],
                out_dtype=torch.bfloat16,
            )
            assert bit_equal(out_cp1, out_perm)

            out_empty = cp.forward_distributed(q, k_pad[:, :page_kv], v_pad[:, :page_kv], [0], 1, 0)
            assert torch.isfinite(out_empty).all() and float(out_empty.abs().max().item()) == 0.0


def test_expert_parallel_alltoall_moe_ep1_2_4_zero_bit_flips(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    `ExpertParallelCanonicalCombine` across `EP=1, 2, 4` All-to-All dispatch, router slot-order
    permutations, co-traffic invariance, and `top_k in (4, 6, 16)` `-0.0`-padded binary tree combine.
    """
    # 1. Real multi-rank All-to-All `EP=1 == EP=2 == EP=4` + slot permutation + co-traffic invariance
    torch.manual_seed(42)
    E, k, D, I_dim = 16, 4, 128, 128
    gate_up = torch.randn((E, 2 * I_dim, D), dtype=torch.bfloat16) * 0.1
    down = torch.randn((E, D, I_dim), dtype=torch.bfloat16) * 0.1

    x_batch = torch.randn((8, D), dtype=torch.bfloat16)
    logits = torch.randn((8, E), dtype=torch.float32)
    tk = torch.topk(logits, k, dim=-1)
    wts = F.softmax(tk.values, dim=-1)

    ep = ExpertParallelCanonicalCombine(num_experts=E, top_k=k)
    y_ep1 = ep.forward_ep(x_batch, tk.indices, wts, gate_up, down)
    y_solo0 = ep.forward_ep(x_batch[:1], tk.indices[:1], wts[:1], gate_up, down)
    assert bit_equal(y_solo0[0], y_ep1[0])

    perm_rev = torch.tensor([3, 1, 2, 0], dtype=torch.long)
    for ep_world in (2, 4):
        e_per_rank = E // ep_world
        m_per_rank = x_batch.shape[0] // ep_world
        with _in_process_dist(monkeypatch, world_size=ep_world) as run_ranks:

            def _ep_rank(r: int, grp: _SimGroup, ew: int = ep_world, epr: int = e_per_rank, mpr: int = m_per_rank) -> torch.Tensor:
                m_lo, m_hi = r * mpr, (r + 1) * mpr
                e_lo, e_hi = r * epr, (r + 1) * epr
                return ep.forward_ep(
                    x_batch[m_lo:m_hi],
                    tk.indices[m_lo:m_hi, perm_rev],
                    wts[m_lo:m_hi, perm_rev],
                    gate_up[e_lo:e_hi],
                    down[e_lo:e_hi],
                    ep_rank=r,
                    ep_world=ew,
                    ep_group=grp,  # type: ignore[arg-type]
                )

            y_ep = torch.cat(run_ranks(_ep_rank), dim=0)
            assert bit_equal(y_ep, y_ep1)

    # 2. `top_k in (6, 16)` (`K_PAD=8` and `K_PAD=16`) `-0.0`-padded binary butterfly + SwiGLU parity
    for top_k, num_e, k_pad in [(6, 16, 8), (16, 32, 16)]:
        torch.manual_seed(100 + top_k)
        D_k, I_k = 96, 128
        gu_w = torch.randn((num_e, 2 * I_k, D_k), dtype=torch.bfloat16) * 0.12
        dn_w = torch.randn((num_e, D_k, I_k), dtype=torch.bfloat16) * 0.12
        x = torch.randn((5, D_k), dtype=torch.bfloat16)
        tk_k = torch.topk(torch.randn((5, num_e), dtype=torch.float32), top_k, dim=-1)
        wts_k = F.softmax(tk_k.values, dim=-1)

        gen = torch.Generator(device="cpu").manual_seed(77 + top_k)
        perm = torch.randperm(top_k, generator=gen)
        x_alt = torch.randn((9, D_k), dtype=torch.bfloat16)
        x_alt[2] = x[0]
        idx_alt = torch.topk(torch.randn((9, num_e), dtype=torch.float32), top_k, dim=-1).indices
        wt_alt = torch.rand((9, top_k), dtype=torch.float32)
        idx_alt[2] = tk_k.indices[0, perm]
        wt_alt[2] = wts_k[0, perm]

        ep_k = ExpertParallelCanonicalCombine(num_experts=num_e, top_k=top_k)
        y_b = ep_k.forward_ep(x, tk_k.indices, wts_k, gu_w, dn_w)
        y_a = ep_k.forward_ep(x_alt, idx_alt, wt_alt, gu_w, dn_w)
        assert bit_equal(y_b[0], y_a[2])

        sort_pos = tk_k.indices[0].argsort(dim=-1, stable=True)
        eids = tk_k.indices[0].gather(-1, sort_pos)
        ewts = wts_k[0].float().gather(-1, sort_pos)
        leaves = torch.full((k_pad, 1, D_k), -0.0, dtype=torch.float32)
        for s_i in range(top_k):
            eid = int(eids[s_i].item())
            act = batch_invariant_swiglu(batch_invariant_linear(x[0:1], gu_w[eid]))
            leaves[s_i] = batch_invariant_linear(act, dn_w[eid]).float() * ewts[s_i]
        ref_bfly = canonical_butterfly_fold_slabs(leaves, out_dtype=torch.bfloat16)[0]
        assert bit_equal(y_b[0], ref_bfly)


def test_pipeline_parallel_stages_pp1_2_4_zero_bit_flips(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    `run_pipeline_parallel_stages` across `PP=1` single-stage vs `PP=2` and `PP=4` multi-stage
    execution and `microbatch_size in (1, 3, 7)` must produce 0 bit flips.
    """
    torch.manual_seed(2026)
    batch_size, D, I_dim = 7, 64, 128
    dev = torch.device("cpu")
    x_full = torch.randn((batch_size, D), dtype=torch.bfloat16)
    layers = [
        (
            torch.randn((2 * I_dim, D), dtype=torch.bfloat16) * 0.08,
            torch.randn((D, I_dim), dtype=torch.bfloat16) * 0.08,
        )
        for _ in range(4)
    ]

    y_pp1 = run_pipeline_parallel_stages(
        x_full=x_full,
        local_layers=layers,
        pp_rank=0,
        pp_world=1,
        microbatch_size=batch_size,
        batch_size=batch_size,
        hidden_dim=D,
        device=dev,
        dtype=torch.bfloat16,
    )
    assert y_pp1 is not None and y_pp1.shape == (batch_size, D)

    # Solo `B=1` parity check on row 3
    y_solo3 = run_pipeline_parallel_stages(
        x_full=x_full[3:4],
        local_layers=layers,
        pp_rank=0,
        pp_world=1,
        microbatch_size=1,
        batch_size=1,
        hidden_dim=D,
        device=dev,
        dtype=torch.bfloat16,
    )
    assert y_solo3 is not None and bit_equal(y_solo3[0], y_pp1[3])

    for pp_world in (2, 4):
        layers_per_stage = len(layers) // pp_world
        for mb_size in (1, 3, batch_size):
            with _in_process_dist(monkeypatch, world_size=pp_world) as run_ranks:

                def _pp_stage(r: int, grp: _SimGroup, pw: int = pp_world, lps: int = layers_per_stage, mb: int = mb_size) -> torch.Tensor | None:
                    return run_pipeline_parallel_stages(
                        x_full=x_full if r == 0 else None,
                        local_layers=layers[r * lps : (r + 1) * lps],
                        pp_rank=r,
                        pp_world=pw,
                        microbatch_size=mb,
                        batch_size=batch_size,
                        hidden_dim=D,
                        device=dev,
                        dtype=torch.bfloat16,
                        pp_group=grp,  # type: ignore[arg-type]
                    )

                stage_outs = run_ranks(_pp_stage)
                assert all(o is None for o in stage_outs[:-1])
                assert stage_outs[-1] is not None
                assert bit_equal(stage_outs[-1], y_pp1)
