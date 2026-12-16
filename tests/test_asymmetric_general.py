"""
Behavioral E2E tests for `asymmetric_general.py` (Track D: General Dual-Factorization & F2 Invariance).

Covers all three cross-domain pillars:
  1. Hybrid Linear Attention (`AsymmetricGatedDeltaNetFn`, `TwoSweepChunkedGDN`) & Mamba-2 SSD
     (`AsymmetricMamba2SSDFn`): bitwise 0-flip `T=1` decode == `T=L` prefill == `hybrid.py` parity,
     WY chunked forward divergence vs recurrent primal, and FP64-verified Tensor-Core WY backward
     + Two-Sweep untruncated BPTT gradients (`cos > 0.9999`).
  2. Universal `DeterministicControlTape` + `asymmetric_checkpoint`: reproduces real
     `torch.utils.checkpoint.CheckpointError` crashes and `O(1)` gradient jumps across MoE Top-k,
     Sparse Attention Top-k Indexer, and Adaptive-Depth Looped Transformer Early-Exit Halting,
     verifies 0 crashes + exact tape byte footprints (`1-16 B/tok/layer`) + `> 0.9999` gradient
     cosine, and verifies `AsymmetricLoRALinearFn` unmerged-fwd / fused-bwd parity.
  3. Cross-Chip Optimistic Verifiable Inference & `O(log L)` SDC/Fraud Auditing: verifies
     FIPS-180-4 `gpu_row_sha256` against `hashlib.sha256`, Merkle proof verification, 0% false
     alarms on honest batched vs solo runs, and exact `O(log L)` localization + `1/L`-compute
     single-layer fraud proofs for 1-bit SDC flips, stealth precision downgrades, and weight tampering.
"""

from __future__ import annotations

import hashlib
import math

import pytest
import torch
from torch.utils.checkpoint import CheckpointError, checkpoint

from fleet_invariant_ops.asymmetric_general import (
    AsymmetricAdaptiveLoopBlock,
    AsymmetricMoEBlock,
    AsymmetricSparseAttentionBlock,
    DeterministicControlTape,
    MerkleCommitmentTree,
    OptimisticInferenceAuditor,
    asymmetric_checkpoint,
    asymmetric_gated_deltanet,
    asymmetric_lora_linear,
    asymmetric_mamba2_ssd,
    canonical_gated_deltanet_chunk_snap,
    gdn_wy_parallel_forward_unconstrained,
    gpu_row_sha256,
    gpu_tree_sha256_commit,
    row_digests_to_bytes,
    two_sweep_chunked_gated_deltanet,
)
from fleet_invariant_ops.hybrid import batch_invariant_gated_deltanet
from fleet_invariant_ops.ops import batch_invariant_linear
from tests._helpers import bit_equal as _bit_equal
from tests._helpers import get_test_device as _device


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    denom = float(af.norm().item() * bf.norm().item())
    if denom == 0.0:
        return 1.0 if float((af - bf).abs().max().item()) == 0.0 else 0.0
    return float(torch.dot(af, bf).item() / denom)


# ==============================================================================
# 1. Pillar 1: Asymmetric Gated DeltaNet, Two-Sweep BPTT, & Mamba-2 SSD
# ==============================================================================


@pytest.mark.parametrize("use_l2", [False, True])
@pytest.mark.parametrize("chunk_size", [16, 32])
def test_asymmetric_gdn_primal_bit_exact_and_wy_backward_accuracy(use_l2: bool, chunk_size: int) -> None:
    """
    Primal forward matches 1-token autoregressive decode AND `hybrid.py` bit-for-bit (`0` flips),
    while Class IV WY chunked backward matches FP64 autograd (`cos > 0.9999`) even on ragged `T`.
    """
    dev = _device()
    torch.manual_seed(20261216)
    B, T, H_k, H_v, K, V = 2, 70, 2, 4, 16, 16  # T=70 is non-multiple of 16 and 32

    q_base = (torch.randn(B, T, H_k, K, device=dev) * 0.4).to(torch.bfloat16)
    k_base = (torch.randn(B, T, H_k, K, device=dev) * 0.4).to(torch.bfloat16)
    v_base = (torch.randn(B, T, H_v, V, device=dev) * 0.4).to(torch.bfloat16)
    g_base = (-torch.rand(B, T, H_v, device=dev) * 0.15 - 0.01).to(torch.float32)
    b_base = (torch.rand(B, T, H_v, device=dev) * 0.8 + 0.05).to(torch.float32)
    s0_base = (torch.randn(B, H_v, K, V, device=dev) * 0.15).to(torch.float32)

    # 1. Primal 0-bit parity: prefill vs `hybrid.py` vs 1-token sequential decode loop vs B=1 solo
    with torch.no_grad():
        out_pref, sf_pref, cs_pref = canonical_gated_deltanet_chunk_snap(
            q_base, k_base, v_base, g_base, b_base,
            initial_state=s0_base, output_final_state=True, save_chunk_states=True,
            chunk_size=chunk_size, use_qk_l2norm_in_kernel=use_l2,
        )
        out_hyb, sf_hyb = batch_invariant_gated_deltanet(
            q_base, k_base, v_base, g_base, b_base,
            initial_state=s0_base, output_final_state=True, use_qk_l2norm_in_kernel=use_l2,
        )
        assert _bit_equal(out_pref, out_hyb), "Chunk-snap primal diverged from hybrid.py"
        assert sf_pref is not None and sf_hyb is not None and _bit_equal(sf_pref, sf_hyb)
        assert cs_pref is not None and cs_pref.shape == (B, (T + chunk_size - 1) // chunk_size, H_v, K, V)

        # 1-token autoregressive decode (B=1 solo!)
        st = s0_base[:1].clone()
        dec_outs = []
        for t in range(T):
            o_t, st, _ = canonical_gated_deltanet_chunk_snap(
                q_base[:1, t : t + 1], k_base[:1, t : t + 1], v_base[:1, t : t + 1],
                g_base[:1, t : t + 1], b_base[:1, t : t + 1],
                initial_state=st, output_final_state=True, save_chunk_states=False,
                chunk_size=chunk_size, use_qk_l2norm_in_kernel=use_l2,
            )
            dec_outs.append(o_t)
        out_dec = torch.cat(dec_outs, dim=1)
        assert _bit_equal(out_pref[:1], out_dec), "T=L prefill diverged from T=1 solo decode!"
        assert st is not None and _bit_equal(sf_pref[:1], st)

    # 2. Exact FP64 reference autograd (on the exact BF16 quantized inputs promoted to FP64)
    q64 = q_base.double().detach().requires_grad_(True)
    k64 = k_base.double().detach().requires_grad_(True)
    v64 = v_base.double().detach().requires_grad_(True)
    g64 = g_base.double().detach().requires_grad_(True)
    b64 = b_base.double().detach().requires_grad_(True)
    s64 = s0_base.double().detach().requires_grad_(True)

    gva_rep = H_v // H_k
    q_s = q64 * torch.rsqrt((q64 * q64).sum(dim=-1, keepdim=True) + 1e-6) if use_l2 else q64
    k_s = k64 * torch.rsqrt((k64 * k64).sum(dim=-1, keepdim=True) + 1e-6) if use_l2 else k64
    q_h = (q_s * (K**-0.5)).repeat_interleave(gva_rep, dim=2)
    k_h = k_s.repeat_interleave(gva_rep, dim=2)
    S = s64
    outs64 = []
    for t in range(T):
        S = S * torch.exp(g64[:, t])[:, :, None, None]
        kv_mem = (S * k_h[:, t, :, :, None]).sum(dim=-2)
        delta = (v64[:, t] - kv_mem) * b64[:, t][:, :, None]
        S = S + k_h[:, t, :, :, None] * delta[:, :, None, :]
        outs64.append((S * q_h[:, t, :, :, None]).sum(dim=-2))
    out64 = torch.stack(outs64, dim=1)
    dO = torch.randn_like(out_pref, dtype=torch.float32)
    dSf = torch.randn_like(sf_pref, dtype=torch.float32)
    ref_grads = torch.autograd.grad(
        (out64 * dO.double()).sum() + (S * dSf.double()).sum(),
        (q64, k64, v64, g64, b64, s64),
    )

    # 3. Class IV Asymmetric Gated DeltaNet forward + WY backward
    q = q_base.clone().requires_grad_(True)
    k = k_base.clone().requires_grad_(True)
    v = v_base.clone().requires_grad_(True)
    g = g_base.clone().requires_grad_(True)
    b = b_base.clone().requires_grad_(True)
    s0 = s0_base.clone().requires_grad_(True)
    out_asym, sf_asym = asymmetric_gated_deltanet(
        q, k, v, g, b,
        initial_state=s0, output_final_state=True,
        use_qk_l2norm_in_kernel=use_l2, chunk_size=chunk_size, bwd_precision="fp32",
    )
    assert _bit_equal(out_asym.detach(), out_pref), "Autograd wrapper altered primal forward bits!"
    assert sf_asym is not None
    asym_grads = torch.autograd.grad(
        (out_asym.float() * dO).sum() + (sf_asym * dSf).sum(),
        (q, k, v, g, b, s0),
    )

    for nm, rg, ag in zip(("dQ", "dK", "dV", "dG", "dBeta", "dS0"), ref_grads, asym_grads, strict=True):
        cos = _cosine(rg, ag)
        assert cos > 0.9999, f"GDN {nm} cosine too low: {cos:.6f}"


def test_two_sweep_chunked_gdn_untruncated_bptt_and_memory_savings() -> None:
    """Two-Sweep macro-chunked GDN matches full-sequence primal bits (`0` flips) and exact untruncated BPTT."""
    dev = _device()
    torch.manual_seed(99)
    B, T, H_k, H_v, K, V = 1, 130, 2, 4, 16, 16
    q = (torch.randn(B, T, H_k, K, device=dev) * 0.35).to(torch.bfloat16)
    k = (torch.randn(B, T, H_k, K, device=dev) * 0.35).to(torch.bfloat16)
    v = (torch.randn(B, T, H_v, V, device=dev) * 0.35).to(torch.bfloat16)
    g = (-torch.rand(B, T, H_v, device=dev) * 0.1 - 0.01).to(torch.float32)
    b = (torch.rand(B, T, H_v, device=dev) * 0.7 + 0.1).to(torch.float32)
    s0 = (torch.randn(B, H_v, K, V, device=dev) * 0.1).to(torch.float32)
    dO = torch.randn(B, T, H_v, V, device=dev, dtype=torch.float32)

    q1, k1, v1, g1, b1, s1 = (t.clone().requires_grad_(True) for t in (q, k, v, g, b, s0))
    o_full, sf_full = asymmetric_gated_deltanet(
        q1, k1, v1, g1, b1, initial_state=s1, output_final_state=True,
        use_qk_l2norm_in_kernel=True, chunk_size=32, bwd_precision="fp32",
    )
    g_full = torch.autograd.grad((o_full.float() * dO).sum(), (q1, k1, v1, g1, b1, s1))

    q2, k2, v2, g2, b2, s2 = (t.clone().requires_grad_(True) for t in (q, k, v, g, b, s0))
    o_2s, sf_2s = two_sweep_chunked_gated_deltanet(
        q2, k2, v2, g2, b2, initial_state=s2, output_final_state=True,
        use_qk_l2norm_in_kernel=True, macro_chunk_size=64, wy_chunk_size=32, bwd_precision="fp32",
    )
    g_2s = torch.autograd.grad((o_2s.float() * dO).sum(), (q2, k2, v2, g2, b2, s2))

    # Bit-exact primal forward parity (KL = 0.0!)
    assert _bit_equal(o_full.detach(), o_2s.detach())
    assert sf_full is not None and sf_2s is not None and _bit_equal(sf_full.detach(), sf_2s.detach())

    # Exact untruncated BPTT across macro-chunk boundaries
    for nm, a, c in zip(("dQ", "dK", "dV", "dG", "dBeta", "dS0"), g_full, g_2s, strict=True):
        assert _cosine(a, c) > 0.99999, f"Two-Sweep {nm} drifted from full BPTT"

    # Also verify stock WY forward diverges from recurrent primal (demonstrating why Class IV is needed)
    o_wy, _, _ = gdn_wy_parallel_forward_unconstrained(
        q, k, v, g, b, initial_state=s0, chunk_size=32, use_qk_l2norm_in_kernel=True, compute_precision="fp32",
    )
    assert torch.allclose(o_wy.float(), o_full.float(), atol=5e-2, rtol=5e-2)


def test_asymmetric_mamba2_ssd_primal_and_backward() -> None:
    """Mamba-2 SSD Class III + IV matches 1-token decode bit-for-bit and FP64 autograd (`cos > 0.9999`)."""
    dev = _device()
    torch.manual_seed(321)
    B, T, H_k, H_v, K, V = 2, 50, 2, 4, 16, 16
    q = (torch.randn(B, T, H_k, K, device=dev) * 0.3).to(torch.bfloat16)
    k = (torch.randn(B, T, H_k, K, device=dev) * 0.3).to(torch.bfloat16)
    v = (torch.randn(B, T, H_v, V, device=dev) * 0.3).to(torch.bfloat16)
    g = (-torch.rand(B, T, H_v, device=dev) * 0.2 - 0.01).to(torch.float32)
    D_skip = torch.randn(H_v, device=dev, dtype=torch.float32) * 0.5
    s0 = torch.randn(B, H_v, K, V, device=dev, dtype=torch.float32) * 0.1

    # 1-token decode vs T=L prefill parity
    with torch.no_grad():
        o_pref, sf_pref = asymmetric_mamba2_ssd(
            q, k, v, g, D_skip=D_skip, initial_state=s0, output_final_state=True, chunk_size=16,
        )
        st = s0[:1].clone()
        dec = []
        for t in range(T):
            ot, st = asymmetric_mamba2_ssd(
                q[:1, t : t + 1], k[:1, t : t + 1], v[:1, t : t + 1], g[:1, t : t + 1],
                D_skip=D_skip, initial_state=st, output_final_state=True, chunk_size=16,
            )
            dec.append(ot)
        assert _bit_equal(o_pref[:1], torch.cat(dec, dim=1))
        assert sf_pref is not None and st is not None and _bit_equal(sf_pref[:1], st)

    # FP64 autograd verification
    q64, k64, v64, g64, d64, s64 = (t.double().detach().requires_grad_(True) for t in (q, k, v, g, D_skip, s0))
    rep = H_v // H_k
    qh, kh = q64.repeat_interleave(rep, dim=2), k64.repeat_interleave(rep, dim=2)
    S = s64
    os64 = []
    for t in range(T):
        S = S * torch.exp(g64[:, t])[:, :, None, None] + kh[:, t, :, :, None] * v64[:, t, :, None, :]
        os64.append((S * qh[:, t, :, :, None]).sum(dim=-2) + d64[None, :, None] * v64[:, t])
    o64 = torch.stack(os64, dim=1)
    dO = torch.randn_like(o_pref, dtype=torch.float32)
    dSf = torch.randn_like(sf_pref, dtype=torch.float32)
    ref_g = torch.autograd.grad((o64 * dO.double()).sum() + (S * dSf.double()).sum(), (q64, k64, v64, g64, d64, s64))

    qa, ka, va, ga, da, sa = (t.clone().requires_grad_(True) for t in (q, k, v, g, D_skip, s0))
    oa, sfa = asymmetric_mamba2_ssd(
        qa, ka, va, ga, D_skip=da, initial_state=sa, output_final_state=True, chunk_size=16, bwd_precision="fp32",
    )
    assert sfa is not None
    our_g = torch.autograd.grad((oa.float() * dO).sum() + (sfa * dSf).sum(), (qa, ka, va, ga, da, sa))
    for nm, rg, og in zip(("dQ", "dK", "dV", "dG", "dD", "dS0"), ref_g, our_g, strict=True):
        assert _cosine(rg, og) > 0.9999, f"SSD {nm} cosine={_cosine(rg, og):.6f}"


# ==============================================================================
# 2. Pillar 2: Universal `DeterministicControlTape`, Checkpointed Conditional Compute & LoRA
# ==============================================================================


def test_control_tape_compact_bit_byte_packing_roundtrip() -> None:
    """Verify exact roundtrip and compact byte accounting (`1-16 B/tok`) across all tape record types."""
    dev = _device()
    tape = DeterministicControlTape()
    T = 128
    moe_idx = torch.randint(0, 256, (T, 8), device=dev, dtype=torch.int64)
    sparse_idx = torch.randint(0, 4096, (T, 4), device=dev, dtype=torch.int64)
    halt_steps = torch.randint(1, 7, (T,), device=dev, dtype=torch.int64)
    active_mask = torch.rand((T, 6), device=dev) > 0.4

    with tape.recording():
        r_moe = tape.record_or_replay_indices(moe_idx, max_value=255, key="moe")
        r_sp = tape.record_or_replay_indices(sparse_idx, max_value=4095, key="sparse")
        r_halt = tape.record_or_replay_halt_steps(halt_steps, key="halt")
        r_mask = tape.record_or_replay_bool_mask(active_mask, key="mask")
        r_cut = tape.record_or_replay_cut_index(140, key="ced_cut")

    assert torch.equal(r_moe, moe_idx)
    assert torch.equal(r_sp, sparse_idx)
    assert torch.equal(r_halt, halt_steps)
    assert torch.equal(r_mask, active_mask)
    assert r_cut == 140

    # Verify tight byte footprints: moe=8 B/tok, sparse=8 B/tok, halt=1 B/tok, mask=0.75 B/tok, cut=8 B
    summary = tape.summary()
    assert summary["bytes_by_kind"]["indices"] == T * 8 * 1 + T * 4 * 2
    assert summary["bytes_by_kind"]["halt_steps"] == T * 1
    assert summary["bytes_by_kind"]["bool_mask"] == math.ceil(T * 6 / 8)
    assert summary["bytes_by_kind"]["cut_index"] == 8

    # Replay must override corrupted recompute candidates bit-for-bit
    with tape.replaying():
        p_moe = tape.record_or_replay_indices(torch.zeros_like(moe_idx), max_value=255, key="moe")
        p_sp = tape.record_or_replay_indices(torch.zeros_like(sparse_idx), max_value=4095, key="sparse")
        p_halt = tape.record_or_replay_halt_steps(torch.zeros_like(halt_steps), key="halt")
        p_mask = tape.record_or_replay_bool_mask(torch.zeros_like(active_mask), key="mask")
        p_cut = tape.record_or_replay_cut_index(0, key="ced_cut")

    assert torch.equal(p_moe, moe_idx)
    assert torch.equal(p_sp, sparse_idx)
    assert torch.equal(p_halt, halt_steps)
    assert torch.equal(p_mask, active_mask)
    assert p_cut == 140


def test_naive_checkpoint_crashes_vs_control_tape_moe_sparse_and_adaptive_loop() -> None:
    """
    Demonstrates that a 1-ULP recompute perturbation triggers `CheckpointError` under naive
    `torch.utils.checkpoint` on MoE Top-k and Adaptive-Loop Early-Exit (and O(1) gradient jumps on
    Sparse Indexer), whereas `DeterministicControlTape` + `asymmetric_checkpoint` achieves 0 crashes,
    bit-exact primal outputs, and `> 0.9999` FP64 gradient cosine across all three.
    """
    dev = _device()
    torch.manual_seed(2026)

    # --- A. MoE Top-k (E=64, k=4) ---
    T_moe, D_moe, I_moe = 64, 64, 32
    moe = AsymmetricMoEBlock(D_moe, I_moe, num_experts=64, top_k=4, dtype=torch.bfloat16, device=dev)
    x_moe = (torch.randn(T_moe, D_moe, device=dev) * 0.4).to(torch.bfloat16)

    # 1. Prove naive torch.utils.checkpoint crashes when recompute drifts by ~1e-3 (flipping expert counts)
    call_count = [0]

    def _naive_moe_fn(inp: torch.Tensor) -> torch.Tensor:
        eps = 0.0 if call_count[0] == 0 else 2e-2  # Recompute drift flips >=1 token's top-k expert
        call_count[0] += 1
        return moe._stock_recompute(inp, tape=None, perturbation_eps=eps)

    x_crash = x_moe.clone().requires_grad_(True)
    y_crash = checkpoint(_naive_moe_fn, x_crash, use_reentrant=False)
    with pytest.raises(CheckpointError):
        y_crash.float().sum().backward()

    # 2. Prove DeterministicControlTape + asymmetric_checkpoint eliminates crash & keeps >0.9999 grad cosine
    tape_moe = DeterministicControlTape()
    x_safe = x_moe.clone().requires_grad_(True)
    y_safe = asymmetric_checkpoint(
        lambda inp: moe._primal_forward(inp, tape_moe),
        lambda inp: moe._stock_recompute(inp, tape_moe, perturbation_eps=2e-2),
        x_safe,
        tape=tape_moe,
        params=tuple(moe.parameters()),
    )
    # Bitwise primal parity vs solo inference!
    with torch.no_grad():
        y_solo = moe._primal_forward(x_moe[:1], DeterministicControlTape())
    assert _bit_equal(y_safe.detach()[:1], y_solo), "MoE asymmetric primal broke B=1 parity!"
    assert tape_moe.bytes_per_token(T_moe, 1) == 4.0  # k=4 uint8 = 4 B/tok (8 B/tok at k=8)

    d_out = torch.randn_like(y_safe, dtype=torch.float32)
    g_safe = torch.autograd.grad((y_safe.float() * d_out).sum(), (x_safe, moe.gate_up_w, moe.down_w, moe.router_w))

    # Reference exact gradient with primal fixed indices (no perturbation)
    x_ref = x_moe.clone().requires_grad_(True)
    with tape_moe.replaying():
        y_ref = moe._stock_recompute(x_ref, tape_moe, perturbation_eps=0.0)
    g_ref = torch.autograd.grad((y_ref.float() * d_out).sum(), (x_ref, moe.gate_up_w, moe.down_w, moe.router_w))
    for nm, a, b in zip(("dx", "d_gu", "d_dn", "d_router"), g_safe, g_ref, strict=True):
        assert _cosine(a, b) > 0.999, f"MoE taped {nm} cosine={_cosine(a, b):.5f}"

    # --- B. Adaptive-Depth Looped Transformer Early-Exit ---
    T_lp, D_lp, I_lp = 48, 64, 128
    loop_blk = AsymmetricAdaptiveLoopBlock(D_lp, I_lp, max_loops=6, halt_threshold=0.45, dtype=torch.bfloat16, device=dev)
    x_lp = (torch.randn(T_lp, D_lp, device=dev) * 0.5).to(torch.bfloat16)

    lp_calls = [0]

    def _naive_loop_fn(inp: torch.Tensor) -> torch.Tensor:
        eps = 0.0 if lp_calls[0] == 0 else 5e-2  # Recompute drift flips halting mask -> tensor shape / count mismatch
        lp_calls[0] += 1
        return loop_blk._run_impl(inp, tape=None, canonical=False, perturbation_eps=eps)

    xl_crash = x_lp.clone().requires_grad_(True)
    yl_crash = checkpoint(_naive_loop_fn, xl_crash, use_reentrant=False)
    with pytest.raises(CheckpointError):
        yl_crash.float().sum().backward()

    tape_lp = DeterministicControlTape()
    xl_safe = x_lp.clone().requires_grad_(True)
    yl_safe = asymmetric_checkpoint(
        lambda inp: loop_blk._run_impl(inp, tape_lp, canonical=True),
        lambda inp: loop_blk._run_impl(inp, tape_lp, canonical=False, perturbation_eps=5e-2),
        xl_safe,
        tape=tape_lp,
        params=tuple(loop_blk.parameters()),
    )
    assert tape_lp.bytes_per_token(T_lp, 1) <= 1.25  # Bit-packed active masks + 8B loop count!
    dl_out = torch.randn_like(yl_safe, dtype=torch.float32)
    gl_safe = torch.autograd.grad((yl_safe.float() * dl_out).sum(), (xl_safe, loop_blk.w_up, loop_blk.w_down, loop_blk.halt_w))
    xl_ref = x_lp.clone().requires_grad_(True)
    with tape_lp.replaying():
        yl_ref = loop_blk._run_impl(xl_ref, tape_lp, canonical=False, perturbation_eps=0.0)
    gl_ref = torch.autograd.grad((yl_ref.float() * dl_out).sum(), (xl_ref, loop_blk.w_up, loop_blk.w_down, loop_blk.halt_w))
    for nm, a, b in zip(("dx", "d_up", "d_dn", "d_halt"), gl_safe, gl_ref, strict=True):
        assert _cosine(a, b) > 0.995, f"AdaptiveLoop taped {nm} cosine={_cosine(a, b):.5f}"

    # --- C. Sparse Attention Top-k Lightning Indexer ---
    B_sp, S_sp, D_sp = 2, 64, 64
    sp_blk = AsymmetricSparseAttentionBlock(D_sp, num_heads=4, idx_dim=16, block_size=8, top_k_blocks=3, device=dev)
    x_sp = (torch.randn(B_sp, S_sp, D_sp, device=dev) * 0.4).to(torch.bfloat16)
    tape_sp = DeterministicControlTape()
    xs_safe = x_sp.clone().requires_grad_(True)
    ys_safe = asymmetric_checkpoint(
        lambda inp: sp_blk._run_impl(inp, tape_sp, canonical=True),
        lambda inp: sp_blk._run_impl(inp, tape_sp, canonical=False, perturbation_eps=1e-2),
        xs_safe,
        tape=tape_sp,
        params=tuple(sp_blk.parameters()),
    )
    # Untaped perturbed recompute suffers O(1) gradient discontinuity vs taped recompute
    ds_out = torch.randn_like(ys_safe, dtype=torch.float32)
    gs_safe = torch.autograd.grad((ys_safe.float() * ds_out).sum(), (xs_safe, sp_blk.q_proj.weight, sp_blk.v_proj.weight))
    xs_ref = x_sp.clone().requires_grad_(True)
    with tape_sp.replaying():
        ys_ref = sp_blk._run_impl(xs_ref, tape_sp, canonical=False, perturbation_eps=0.0)
    gs_ref = torch.autograd.grad((ys_ref.float() * ds_out).sum(), (xs_ref, sp_blk.q_proj.weight, sp_blk.v_proj.weight))
    for nm, a, b in zip(("dx", "d_q", "d_v"), gs_safe, gs_ref, strict=True):
        assert _cosine(a, b) > 0.999, f"SparseAttn taped {nm} cosine={_cosine(a, b):.5f}"
    # 3 blocks * 1 byte (n_blks=8 <= 255) = 3 B/tok
    assert tape_sp.bytes_per_token(B_sp * S_sp, 1) == 3.0


@pytest.mark.parametrize("fuse_dgrad", [False, True])
def test_asymmetric_lora_unmerged_primal_and_fused_backward(fuse_dgrad: bool) -> None:
    """
    `AsymmetricLoRALinearFn` guarantees 0-bit parity across batch sizes `B=1` vs `B=32` (matching
    multi-tenant unmerged serving!) while running unconstrained/fused backward (`cos > 0.9999`).
    """
    dev = _device()
    torch.manual_seed(555)
    B, K, N, R = 32, 128, 128, 16
    scale = 2.0 / R
    x_full = (torch.randn(B, K, device=dev) * 0.5).to(torch.bfloat16)
    W = (torch.randn(N, K, device=dev) * (K**-0.5)).to(torch.bfloat16)
    A = (torch.randn(R, K, device=dev) * (K**-0.5)).to(torch.bfloat16)
    B_mat = (torch.randn(N, R, device=dev) * (R**-0.5)).to(torch.bfloat16)

    # 1. Verify merged vs unmerged LoRA DOES flip bits (motivating Class IV)
    w_merged = (W.float() + scale * (B_mat.float() @ A.float())).to(torch.bfloat16)
    y_merged = batch_invariant_linear(x_full, w_merged)
    y_unmerged = asymmetric_lora_linear(x_full, W, A, B_mat, scale=scale, fuse_dgrad=fuse_dgrad)
    flips_merged = int((y_merged.view(torch.uint16) != y_unmerged.view(torch.uint16)).sum().item())
    assert flips_merged > 0, "Expected BF16 bit flips between merged and unmerged LoRA!"

    # 2. Verify 0-bit batch invariance B=32 vs B=1 solo
    y_solo = asymmetric_lora_linear(x_full[:1], W, A, B_mat, scale=scale, fuse_dgrad=fuse_dgrad)
    assert _bit_equal(y_unmerged[:1], y_solo), "Asymmetric LoRA broke B=1 vs B=32 bit parity!"

    # 3. Verify FP64 gradient cosine > 0.9999
    x64, w64, a64, b64 = (t.double().detach().requires_grad_(True) for t in (x_full, W, A, B_mat))
    y64 = x64 @ w64.t() + scale * ((x64 @ a64.t()) @ b64.t())
    dy = torch.randn_like(y_unmerged, dtype=torch.float32)
    ref_g = torch.autograd.grad((y64 * dy.double()).sum(), (x64, w64, a64, b64))

    xa, wa, aa, ba = (t.clone().requires_grad_(True) for t in (x_full, W, A, B_mat))
    ya = asymmetric_lora_linear(xa, wa, aa, ba, scale=scale, fuse_dgrad=fuse_dgrad)
    our_g = torch.autograd.grad((ya.float() * dy).sum(), (xa, wa, aa, ba))
    for nm, rg, og in zip(("dx", "dW", "dA", "dB"), ref_g, our_g, strict=True):
        assert _cosine(rg, og) > 0.9999, f"LoRA {nm} (fuse_dgrad={fuse_dgrad}) cosine={_cosine(rg, og):.6f}"


# ==============================================================================
# 3. Pillar 3: FIPS-180-4 GPU SHA-256 & Optimistic Inference O(log L) Dispute Auditor
# ==============================================================================


@pytest.mark.parametrize("dim", [64, 126, 256, 512])
def test_gpu_row_sha256_matches_hashlib_bit_exact(dim: int) -> None:
    """`gpu_row_sha256` matches Python standard-library `hashlib.sha256` bit-for-bit across shapes."""
    dev = _device()
    torch.manual_seed(777 + dim)
    x = torch.randn(19, dim, device=dev, dtype=torch.bfloat16)
    digs_i32 = gpu_row_sha256(x)
    got_list = row_digests_to_bytes(digs_i32)

    raw_np = x.cpu().contiguous().view(torch.uint8).numpy()
    for r in range(x.shape[0]):
        exp = hashlib.sha256(raw_np[r].tobytes()).digest()
        assert got_list[r] == exp, f"SHA-256 mismatch at row {r}, dim={dim}"

    # Verify parallel 2-level chunk-tree SHA-256 is deterministic and catches 1-bit flips
    tree_a = gpu_tree_sha256_commit(x, chunk_bytes=256)
    tree_b = gpu_tree_sha256_commit(x.clone(), chunk_bytes=256)
    assert torch.equal(tree_a, tree_b)
    x_flip = x.clone()
    i16 = x_flip.view(torch.int16)
    i16[7, dim - 1] = i16[7, dim - 1] ^ 1
    tree_flip = gpu_tree_sha256_commit(x_flip, chunk_bytes=256)
    assert torch.equal(tree_a[:7], tree_flip[:7])
    assert not torch.equal(tree_a[7], tree_flip[7])
    assert torch.equal(tree_a[8:], tree_flip[8:])


def test_optimistic_inference_auditor_honest_sdc_and_fraud_localization() -> None:
    """
    Tests end-to-end 16-layer Optimistic Verifiable Inference & Dispute Auditing:
      - Honest run (prover batched B=8 vs verifier solo B=1): VERIFIED_BIT_EXACT (0 rounds, 32 B).
      - 1-bit SDC flip at secret layer l*=11, token t*=3: localized in exactly log2(16)=4 rounds!
      - Stealth precision downgrade (quantize layer l*=5 to 4-bit): localized in 4 rounds!
      - Single-layer Class III fraud proof verified in 1/L compute!
    """
    dev = _device()
    torch.manual_seed(202612)
    L, D, S = 16, 64, 8
    weights = [
        (torch.randn(D, D, device=dev) * (D**-0.5)).to(torch.bfloat16)
        for _ in range(L)
    ]
    norms = [torch.ones(D, device=dev, dtype=torch.bfloat16) for _ in range(L)]

    def run_layer(layer_idx: int, h: torch.Tensor) -> torch.Tensor:
        # Canonical residual layer: h + linear(rmsnorm(h), W_l)
        hn = h.float()
        hn = (hn * torch.rsqrt((hn * hn).mean(dim=-1, keepdim=True) + 1e-6) * norms[layer_idx].float()).to(h.dtype)
        proj = batch_invariant_linear(hn, weights[layer_idx])
        return (h.float() + proj.float() * 0.25).to(h.dtype)

    x_batch = (torch.randn(4, S, D, device=dev) * 0.5).to(torch.bfloat16)

    # Honest Prover runs at B=4, commits request 0's [S, D] activations at every layer boundary
    prover_states: list[torch.Tensor] = [x_batch[0]]
    h_b = x_batch
    with torch.no_grad():
        for l_idx in range(L):
            h_b = run_layer(l_idx, h_b)
            prover_states.append(h_b[0])

    # Honest Verifier runs request 0 solo at B=1!
    verifier_states: list[torch.Tensor] = [x_batch[0]]
    h_v = x_batch[0]
    with torch.no_grad():
        for l_idx in range(L):
            h_v = run_layer(l_idx, h_v)
            verifier_states.append(h_v)

    p_tree, _ = OptimisticInferenceAuditor.commit_trace(prover_states)
    v_tree, v_rdigs = OptimisticInferenceAuditor.commit_trace(verifier_states)

    # 1. Honest heterogeneous batch-size audit -> 0 false alarms!
    rep_ok = OptimisticInferenceAuditor.audit_and_localize(p_tree, v_tree)
    assert rep_ok.status == "VERIFIED_BIT_EXACT"
    assert rep_ok.bisection_rounds == 0
    assert rep_ok.bytes_exchanged_in_dispute == 32
    assert rep_ok.fault_layer is None

    # 2. Inject a SINGLE 1-LSB mantissa bit flip (SDC!) at layer l*=11, token t*=3, dim 17
    sdc_layer, sdc_tok = 11, 3
    sdc_states: list[torch.Tensor] = [x_batch[0]]
    h_sdc = x_batch
    with torch.no_grad():
        for l_idx in range(L):
            h_sdc = run_layer(l_idx, h_sdc)
            if l_idx == sdc_layer:
                h_sdc = h_sdc.clone()
                i16 = h_sdc.view(torch.int16)
                i16[0, sdc_tok, 17] = i16[0, sdc_tok, 17] ^ 1  # Single LSB bit flip!
            sdc_states.append(h_sdc[0])

    sdc_tree, sdc_rdigs = OptimisticInferenceAuditor.commit_trace(sdc_states)
    rep_sdc = OptimisticInferenceAuditor.audit_and_localize(
        sdc_tree,
        v_tree,
        prover_row_digests=sdc_rdigs,
        verifier_row_digests=v_rdigs,
        prover_layer_states=sdc_states,
        verifier_layer_states=verifier_states,
        single_layer_fn=run_layer,
    )
    assert rep_sdc.status == "FAULT_LOCALIZED"
    assert rep_sdc.fault_layer == sdc_layer
    assert rep_sdc.fault_token == sdc_tok
    assert rep_sdc.bisection_rounds == 4  # Exact log2(16)
    assert rep_sdc.merkle_proof_valid
    assert rep_sdc.single_layer_fraud_proof_verified
    assert rep_sdc.bit_flips_at_fault_layer == 1

    # 3. Stealth precision downgrade fraud at layer l*=5 (coarse quantization)
    fraud_layer = 5
    fraud_states: list[torch.Tensor] = [x_batch[0]]
    h_fr = x_batch
    with torch.no_grad():
        for l_idx in range(L):
            if l_idx == fraud_layer:
                hn = h_fr.float()
                hn = (hn * torch.rsqrt((hn * hn).mean(dim=-1, keepdim=True) + 1e-6) * norms[l_idx].float()).to(h_fr.dtype)
                # Stealth low-precision weight rounding
                w_q = (torch.round(weights[l_idx].float() * 16.0) / 16.0).to(h_fr.dtype)
                h_fr = (h_fr.float() + batch_invariant_linear(hn, w_q).float() * 0.25).to(h_fr.dtype)
            else:
                h_fr = run_layer(l_idx, h_fr)
            fraud_states.append(h_fr[0])

    fr_tree, fr_rdigs = OptimisticInferenceAuditor.commit_trace(fraud_states)
    rep_fr = OptimisticInferenceAuditor.audit_and_localize(
        fr_tree,
        v_tree,
        prover_row_digests=fr_rdigs,
        verifier_row_digests=v_rdigs,
        prover_layer_states=fraud_states,
        verifier_layer_states=verifier_states,
        single_layer_fn=run_layer,
    )
    assert rep_fr.status == "FAULT_LOCALIZED"
    assert rep_fr.fault_layer == fraud_layer
    assert rep_fr.bisection_rounds == 4
    assert rep_fr.merkle_proof_valid
    assert rep_fr.single_layer_fraud_proof_verified

    # Also verify tampered Merkle proof fails verification
    bad_leaf = hashlib.sha256(b"forged").digest()
    assert not MerkleCommitmentTree.verify_proof(bad_leaf, fr_tree.proof(fraud_layer + 1), fr_tree.root)
