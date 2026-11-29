"""Tests for fused grouped coset MoE (`moe.py`), hybrid kernels (`hybrid.py`), TTGIR F2 coset parity, and GEMM CUDAGraph autotune retention."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import fleet_invariant_ops as fio
from fleet_invariant_ops.gemm import _FAST_TUNER_BEST, HAS_TRITON
from fleet_invariant_ops.hybrid import (
    batch_invariant_attn_res,
    batch_invariant_causal_conv1d,
    batch_invariant_gated_deltanet,
    batch_invariant_hf_attention_forward,
    batch_invariant_rmsnorm_fast,
    patch_hf_hybrid_modules,
    unpatch_hf_hybrid_modules,
)
from fleet_invariant_ops.moe import (
    _bucket_log2_steps,
    batch_invariant_grouped_moe_swiglu,
    patch_hf_moe_modules,
    unpatch_hf_moe_modules,
)
from fleet_invariant_ops.verify import (
    check_schedule_equivalence,
    eval_schedule_on_witness,
    extract_reduce_schedules_from_ttgir,
    parse_ttgir_text,
    synthesize_divergence_witness,
)
from tests._helpers import bit_equal as _bit_equal
from tests._helpers import get_test_device as _device


class _MockExpertMLP(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        inter_dim: int,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_dim, inter_dim, bias=False, dtype=dtype, device=device)
        self.up_proj = nn.Linear(hidden_dim, inter_dim, bias=False, dtype=dtype, device=device)
        self.down_proj = nn.Linear(inter_dim, hidden_dim, bias=False, dtype=dtype, device=device)


class _MockCausalAttn(nn.Module):
    def __init__(self, num_key_value_groups: int = 4, is_causal: bool = True) -> None:
        super().__init__()
        self.num_key_value_groups = num_key_value_groups
        self.is_causal = is_causal


# ==============================================================================
# 1. Fused Grouped Coset MoE Tests (Co-Passenger, Slot-Order, Patcher)
# ==============================================================================


@pytest.mark.parametrize(
    ("gate_softcap", "up_softcap"),
    [
        (None, None),
        (4.0, 25.0),
    ],
)
def test_moe_copassenger_slot_order_invariance_and_accuracy(
    gate_softcap: float | None, up_softcap: float | None
) -> None:
    """MoE output for token 0 must be 0-bit identical across co-passenger M_e shifts and router slot permutations."""
    dev = _device()
    torch.manual_seed(20261129)
    E, k, D, I_dim = 16, 4, 128, 64
    T_large = 29  # Forces per-expert M_e > BLOCK_M (16) on shared experts!

    x_all = torch.randn((T_large, D), dtype=torch.bfloat16, device=dev) * 0.25
    gu_w = torch.randn((E, 2 * I_dim, D), dtype=torch.bfloat16, device=dev) * 0.1
    dn_w = torch.randn((E, D, I_dim), dtype=torch.bfloat16, device=dev) * 0.1

    # Construct routing where expert 3 gets heavy co-traffic (> 16 tokens) in the large batch
    logits = torch.randn((T_large, E), dtype=torch.float32, device=dev)
    logits[:, 3] += 5.0  # Force expert 3 into nearly every token so M_3 crosses BLOCK_M=16
    top_vals, top_idx = torch.topk(logits, k, dim=-1, sorted=False)
    top_wts = F.softmax(top_vals, dim=-1)

    # 1. Solo execution for token 0
    y_solo = batch_invariant_grouped_moe_swiglu(
        x_all[:1], top_idx[:1], top_wts[:1], gu_w, dn_w,
        gate_softcap=gate_softcap, up_softcap=up_softcap,
    )

    # 2. Batched execution across T=5, T=17, T=29 (heavy co-passenger M_e shifts!)
    for t_sz in (5, 17, T_large):
        y_bat = batch_invariant_grouped_moe_swiglu(
            x_all[:t_sz], top_idx[:t_sz], top_wts[:t_sz], gu_w, dn_w,
            gate_softcap=gate_softcap, up_softcap=up_softcap,
        )
        assert _bit_equal(y_bat[:1], y_solo), f"Bit flip for token 0 at T={t_sz}"

    # 3. Different co-passenger tokens routed to the exact same experts as token 0
    x_alt = torch.randn_like(x_all) * 1.5
    x_alt[0].copy_(x_all[0])
    idx_alt = top_idx.clone()
    idx_alt[1:] = top_idx[0:1].expand(T_large - 1, k)  # All 29 tokens hit token 0's exact 4 experts!
    y_alt = batch_invariant_grouped_moe_swiglu(
        x_alt, idx_alt, top_wts, gu_w, dn_w,
        gate_softcap=gate_softcap, up_softcap=up_softcap,
    )
    assert _bit_equal(y_alt[:1], y_solo), "Co-passenger shift flipped bits on token 0"

    # 4. Router slot permutation invariance (reverse / random permutation of k slots)
    perm_slots = torch.tensor([2, 0, 3, 1], device=dev)
    y_perm = batch_invariant_grouped_moe_swiglu(
        x_all[:1], top_idx[:1, perm_slots], top_wts[:1, perm_slots], gu_w, dn_w,
        gate_softcap=gate_softcap, up_softcap=up_softcap,
    )
    assert _bit_equal(y_perm, y_solo), "Router slot permutation flipped bits"

    # 5. Numerical reference check on token 0
    ref = torch.zeros((D,), dtype=torch.float32, device=dev)
    x0 = x_all[0].float()
    for slot in range(k):
        e = int(top_idx[0, slot].item())
        w = float(top_wts[0, slot].item())
        gu = x0 @ gu_w[e].float().t()
        g, u = gu[:I_dim], gu[I_dim:]
        g_lin = torch.tanh(g / gate_softcap) * gate_softcap if gate_softcap is not None else g
        u_lin = torch.tanh(u / up_softcap) * up_softcap if up_softcap is not None else u
        act = g_lin * torch.sigmoid(g) * u_lin
        ref = ref + w * (act @ dn_w[e].float().t())
    assert torch.allclose(y_solo[0].float(), ref, atol=3e-2, rtol=3e-2)


def test_patch_hf_moe_modules_3d_and_modulelist() -> None:
    """`patch_hf_moe_modules` patches both 3D-weight Inkling-style Experts and ModuleList MoE blocks idempotently."""
    dev = _device()
    torch.manual_seed(77)
    E, k, D, I_dim = 8, 2, 64, 32

    class _MockSoftcap(nn.Module):
        def __init__(self, sc: float) -> None:
            super().__init__()
            self.softcap = sc

    class _MockSoftcappedSwiGLU(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_softcap = _MockSoftcap(4.0)
            self.up_softcap = _MockSoftcap(25.0)

    class _MockInklingExperts(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_up_proj = nn.Parameter(torch.randn(E, 2 * I_dim, D, dtype=torch.bfloat16, device=dev) * 0.1)
            self.down_proj = nn.Parameter(torch.randn(E, D, I_dim, dtype=torch.bfloat16, device=dev) * 0.1)
            self.act_fn = _MockSoftcappedSwiGLU()

        def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
            raise AssertionError("Unpatched forward should not be called")

    class _MockRouter(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.top_k = k
            self.num_experts = E
            self.hidden_dim = D
            self.weight = nn.Parameter(torch.randn(E, D, dtype=torch.float32, device=dev) * 0.1)
            self.score_fn = torch.sigmoid
            self.routed_scaling_factor = 2.0
            self.register_buffer("e_score_correction_bias", torch.zeros(E, dtype=torch.float32, device=dev))

        def forward(self, hidden_states: torch.Tensor):
            raise AssertionError("Unpatched router forward should not be called")

    class _MockSparseMoeBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.top_k = k
            self.norm_topk_prob = True
            self.gate = nn.Linear(D, E, bias=False, dtype=torch.bfloat16, device=dev)
            self.experts = nn.ModuleList([_MockExpertMLP(D, I_dim, dev) for _ in range(E)])

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            raise AssertionError("Unpatched MoE forward should not be called")

    class _WrapModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.router = _MockRouter()
            self.inkling_experts = _MockInklingExperts()
            self.ml_moe = _MockSparseMoeBlock()

    model = _WrapModel()
    info1 = patch_hf_moe_modules(model)
    assert info1["patched_experts"] == 1
    assert info1["patched_routers"] == 1
    assert info1["patched_modulelist_blocks"] == 1

    # Idempotency check
    info2 = patch_hf_moe_modules(model)
    assert info2 == {"patched_experts": 0, "patched_routers": 0, "patched_modulelist_blocks": 0}

    x = torch.randn((9, D), dtype=torch.bfloat16, device=dev) * 0.2
    with fio.set_batch_invariant_mode(True):
        _, w_full, idx_full = model.router(x)
        _, w_solo, idx_solo = model.router(x[:1])
        assert torch.equal(idx_full[:1], idx_solo)
        assert _bit_equal(w_full[:1], w_solo)
        # Canonical ascending order guaranteed by patched router
        assert torch.all(idx_full[:, 0] <= idx_full[:, 1])

        y_ink_full = model.inkling_experts(x, idx_full, w_full)
        y_ink_solo = model.inkling_experts(x[:1], idx_solo, w_solo)
        assert _bit_equal(y_ink_full[:1], y_ink_solo)

        y_ml_full = model.ml_moe(x.unsqueeze(1))
        y_ml_solo = model.ml_moe(x[:1].unsqueeze(1))
        assert _bit_equal(y_ml_full[:1], y_ml_solo)


# ==============================================================================
# 2. Causal Conv1d & GatedDeltaNet `T=1` Decode vs `T=L` Prefill Parity
# ==============================================================================


@pytest.mark.parametrize("activation", [None, "silu"])
@pytest.mark.parametrize("kernel_size", [4, 7])
def test_causal_conv1d_t1_decode_equals_tl_prefill_and_batch_invariant(
    activation: str | None, kernel_size: int
) -> None:
    """`batch_invariant_causal_conv1d` must match T=1 step-by-step decode == T=L prefill and B=1 == B=6 to 0 bits."""
    dev = _device()
    torch.manual_seed(101)
    B, C, L = 6, 96, 13

    x = torch.randn((B, C, L), dtype=torch.bfloat16, device=dev) * 0.3
    w = torch.randn((C, kernel_size), dtype=torch.bfloat16, device=dev) * 0.2
    bias = torch.randn((C,), dtype=torch.bfloat16, device=dev) * 0.05

    # Full T=L prefill
    y_prefill, st_prefill = batch_invariant_causal_conv1d(
        x, w, bias, initial_state=None, output_final_state=True, activation=activation,
    )
    # Batch invariance: B=1 solo vs B=6
    y_b1 = batch_invariant_causal_conv1d(x[:1], w, bias, activation=activation)
    assert _bit_equal(y_b1, y_prefill[:1])

    # Step-by-step T=1 cached decode (testing state_len == kernel_size, matching HF conv cache!)
    state = torch.zeros((B, C, kernel_size), dtype=torch.bfloat16, device=dev)
    step_outs: list[torch.Tensor] = []
    for t in range(L):
        y_t, state = batch_invariant_causal_conv1d(
            x[:, :, t : t + 1].contiguous(),
            w,
            bias,
            initial_state=state,
            output_final_state=True,
            activation=activation,
        )
        step_outs.append(y_t)
    y_decode = torch.cat(step_outs, dim=-1)
    assert _bit_equal(y_decode, y_prefill), "T=1 decode vs T=L prefill bit flip in causal_conv1d"
    assert _bit_equal(state[:, :, -(kernel_size - 1) :], st_prefill)

    # Independent PyTorch F.conv1d reference check
    ref = F.conv1d(x.float(), w.float().unsqueeze(1), bias.float(), padding=kernel_size - 1, groups=C)[:, :, :L]
    if activation == "silu":
        ref = F.silu(ref)
    assert torch.allclose(y_prefill.float(), ref, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("use_qk_l2norm", [True, False])
def test_gated_deltanet_t1_decode_equals_tl_prefill_and_batch_invariant(use_qk_l2norm: bool) -> None:
    """`batch_invariant_gated_deltanet` must match T=1 cached decode == T=L prefill (use_cache=False) to 0 bits."""
    dev = _device()
    torch.manual_seed(202)
    B, L, H_k, H_v, K, V = 4, 11, 2, 4, 128, 64

    q = torch.randn((B, L, H_k, K), dtype=torch.bfloat16, device=dev) * 0.25
    k = torch.randn((B, L, H_k, K), dtype=torch.bfloat16, device=dev) * 0.25
    v = torch.randn((B, L, H_v, V), dtype=torch.bfloat16, device=dev) * 0.25
    g = -F.softplus(torch.randn((B, L, H_v), dtype=torch.float32, device=dev) * 0.5)
    beta = torch.sigmoid(torch.randn((B, L, H_v), dtype=torch.bfloat16, device=dev))

    # 1. Prefill with use_cache=False (`initial_state=None, output_final_state=False`)
    out_prefill_nocache, s_none = batch_invariant_gated_deltanet(
        q, k, v, g, beta,
        initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=use_qk_l2norm,
    )
    assert s_none is None

    # 2. Prefill with use_cache=True (`output_final_state=True`)
    out_prefill_cache, s_prefill = batch_invariant_gated_deltanet(
        q, k, v, g, beta,
        initial_state=None, output_final_state=True, use_qk_l2norm_in_kernel=use_qk_l2norm,
    )
    assert s_prefill is not None
    assert _bit_equal(out_prefill_nocache, out_prefill_cache), "use_cache=False vs True flipped prefill bits"

    # 3. B=1 solo vs B=4 batch invariance
    out_b1, _ = batch_invariant_gated_deltanet(
        q[:1], k[:1], v[:1], g[:1], beta[:1],
        initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=use_qk_l2norm,
    )
    assert _bit_equal(out_b1, out_prefill_nocache[:1]), "B=1 vs B=4 flipped GatedDeltaNet bits"

    # 4. Step-by-step T=1 cached decode (`has_init=1, save_final=1`)
    state = torch.zeros((B, H_v, K, V), dtype=torch.float32, device=dev)
    step_outs: list[torch.Tensor] = []
    for t in range(L):
        o_t, state = batch_invariant_gated_deltanet(
            q[:, t : t + 1].contiguous(),
            k[:, t : t + 1].contiguous(),
            v[:, t : t + 1].contiguous(),
            g[:, t : t + 1].contiguous(),
            beta[:, t : t + 1].contiguous(),
            initial_state=state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=use_qk_l2norm,
        )
        assert state is not None
        step_outs.append(o_t)
    out_decode = torch.cat(step_outs, dim=1)
    assert _bit_equal(out_decode, out_prefill_nocache), "T=1 decode vs T=L prefill flipped GatedDeltaNet bits"
    assert _bit_equal(state, s_prefill), "Final recurrent state diverged between T=1 decode and T=L prefill"

    # 5. Numerical reference check against independent FP32 recurrence
    qf = q.float().repeat_interleave(H_v // H_k, dim=2)
    kf = k.float().repeat_interleave(H_v // H_k, dim=2)
    vf = v.float()
    if use_qk_l2norm:
        qf = qf * torch.rsqrt((qf * qf).sum(dim=-1, keepdim=True) + 1e-6)
        kf = kf * torch.rsqrt((kf * kf).sum(dim=-1, keepdim=True) + 1e-6)
    qf = qf * (K**-0.5)
    S_ref = torch.zeros((B, H_v, K, V), dtype=torch.float32, device=dev)
    ref_steps: list[torch.Tensor] = []
    for t in range(L):
        S_ref = S_ref * g[:, t].exp()[:, :, None, None]
        kv_mem = (S_ref * kf[:, t, :, :, None]).sum(dim=-2)
        delta = (vf[:, t] - kv_mem) * beta[:, t].float()[:, :, None]
        S_ref = S_ref + kf[:, t, :, :, None] * delta[:, :, None, :]
        ref_steps.append((S_ref * qf[:, t, :, :, None]).sum(dim=-2))
    ref_out = torch.stack(ref_steps, dim=1)
    assert torch.allclose(out_prefill_nocache.float(), ref_out, atol=2e-2, rtol=2e-2)


# ==============================================================================
# 3. Automatic `.ttgir` / F2 Layout Coset Proof (Decode == Prefill)
# ==============================================================================


def test_f2_ttgir_layout_coset_proof_decode_vs_prefill() -> None:
    """
    Verify via `verify/f2_flag_algebra.py` & `verify/ir_extractor.py`:
      1. Identical `#ttg.blocked` `[128, 32]` layouts (runtime `has_init`/`save_final` flags)
         prove exact F2 reduction-flag coset equivalence between `decode` and `prefill`.
      2. Negative control: a compile-time `constexpr` layout shift between `use_cache=True`
         and `use_cache=False` is caught (`check_schedule_equivalence == False`) with a
         verified 1-shot IEEE divergence witness.
      3. On CUDA+Triton: extracts live compiled `.ttgir` from `batch_invariant_gated_deltanet`
         for `T=1, use_cache=True` vs `T=12, use_cache=False` and proves all extracted
         `tt.reduce` schedules are F2 coset-equivalent!
    """
    # 1. Static TTGIR F2 coset proof + negative control (always runs on CPU & GPU)
    ttgir_decode_shared = """
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
%kv = "tt.reduce"(%prod) <{axis = 0 : i32}> ({
^bb0(%arg0: f32, %arg1: f32):
  %s = arith.addf %arg0, %arg1 : f32
  tt.reduce.return %s : f32
}) : (tensor<128x32xf32, #blocked>) -> tensor<32xf32>
"""
    ttgir_prefill_shifted = """
#blocked = #ttg.blocked<{sizePerThread = [4, 1], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [0, 1]}>
%kv = "tt.reduce"(%prod) <{axis = 0 : i32}> ({
^bb0(%arg0: f32, %arg1: f32):
  %s = arith.addf %arg0, %arg1 : f32
  tt.reduce.return %s : f32
}) : (tensor<128x32xf32, #blocked>) -> tensor<32xf32>
"""
    s_dec = extract_reduce_schedules_from_ttgir(parse_ttgir_text(ttgir_decode_shared, "decode.ttgir"))[0][1]
    s_pref_same = extract_reduce_schedules_from_ttgir(parse_ttgir_text(ttgir_decode_shared, "prefill_unified.ttgir"))[0][1]
    s_pref_bad = extract_reduce_schedules_from_ttgir(parse_ttgir_text(ttgir_prefill_shifted, "prefill_shifted.ttgir"))[0][1]

    assert check_schedule_equivalence(s_dec, s_pref_same) is True
    assert check_schedule_equivalence(s_dec, s_pref_bad) is False
    witness = synthesize_divergence_witness(s_dec, s_pref_bad)
    assert witness is not None
    assert eval_schedule_on_witness(s_dec, witness) != eval_schedule_on_witness(s_pref_bad, witness)

    # 2. Live Triton `.ttgir` verification when CUDA is available
    if torch.cuda.is_available() and HAS_TRITON:
        dev = _device()
        B, H_k, H_v, K, V = 2, 2, 4, 128, 32
        q1 = torch.randn((B, 1, H_k, K), dtype=torch.bfloat16, device=dev)
        k1 = torch.randn((B, 1, H_k, K), dtype=torch.bfloat16, device=dev)
        v1 = torch.randn((B, 1, H_v, V), dtype=torch.bfloat16, device=dev)
        g1 = -torch.ones((B, 1, H_v), dtype=torch.float32, device=dev) * 0.1
        b1 = torch.ones((B, 1, H_v), dtype=torch.bfloat16, device=dev) * 0.5
        s0 = torch.zeros((B, H_v, K, V), dtype=torch.float32, device=dev)

        _, _, ck_decode = batch_invariant_gated_deltanet(
            q1, k1, v1, g1, b1,
            initial_state=s0, output_final_state=True,
            use_qk_l2norm_in_kernel=True, return_compiled_kernel=True,
        )

        qL = torch.randn((B, 12, H_k, K), dtype=torch.bfloat16, device=dev)
        kL = torch.randn((B, 12, H_k, K), dtype=torch.bfloat16, device=dev)
        vL = torch.randn((B, 12, H_v, V), dtype=torch.bfloat16, device=dev)
        gL = -torch.ones((B, 12, H_v), dtype=torch.float32, device=dev) * 0.1
        bL = torch.ones((B, 12, H_v), dtype=torch.bfloat16, device=dev) * 0.5

        _, _, ck_prefill = batch_invariant_gated_deltanet(
            qL, kL, vL, gL, bL,
            initial_state=None, output_final_state=False,
            use_qk_l2norm_in_kernel=True, return_compiled_kernel=True,
        )

        assert ck_decode is not None and ck_prefill is not None
        ttgir_dec = ck_decode.asm.get("ttgir", "")
        ttgir_pre = ck_prefill.asm.get("ttgir", "")
        assert ttgir_dec and ttgir_pre, "Expected Triton to emit .ttgir assembly"
        assert ttgir_dec == ttgir_pre, "Decode (use_cache=True) and Prefill (use_cache=False) compiled divergent TTGIR!"

        mod_dec = parse_ttgir_text(ttgir_dec, "gdn_decode.ttgir")
        mod_pre = parse_ttgir_text(ttgir_pre, "gdn_prefill.ttgir")
        scheds_dec = extract_reduce_schedules_from_ttgir(mod_dec)
        scheds_pre = extract_reduce_schedules_from_ttgir(mod_pre)
        assert len(scheds_dec) >= 1 and len(scheds_dec) == len(scheds_pre)
        for (_, sd), (_, sp) in zip(scheds_dec, scheds_pre, strict=True):
            assert check_schedule_equivalence(sd, sp) is True


# ==============================================================================
# 4. Hybrid Patcher & Attention Interface Tests
# ==============================================================================


def test_patch_hf_hybrid_modules_and_attention_interface() -> None:
    """`patch_hf_hybrid_modules` patches mock Inkling sconv & Qwen3.5 GatedDeltaNet + BI attention cleanly."""
    dev = _device()
    torch.manual_seed(303)

    class _DummyCache:
        def __init__(self) -> None:
            self.conv_states: dict[tuple[int, int], torch.Tensor] = {}
            self.rec_states: dict[tuple[int, int], torch.Tensor] = {}

        def get_conv_state(self, layer_idx: int, state_idx: int = 0):
            return self.conv_states.get((layer_idx, state_idx))

        def is_recording_past(self, layer_idx: int) -> bool:
            return False

        def update_conv_state(self, x: torch.Tensor, layer_idx: int, state_idx: int = 0, conv_kernel_size: int = 4):
            B, C, T = x.shape
            if T >= conv_kernel_size:
                st = x[:, :, -conv_kernel_size:].clone()
            else:
                pad = torch.zeros((B, C, conv_kernel_size - T), dtype=x.dtype, device=x.device)
                st = torch.cat([pad, x], dim=-1)
            self.conv_states[(layer_idx, state_idx)] = st
            return x

        def get_recurrent_state(self, layer_idx: int, state_idx: int = 0):
            return self.rec_states.get((layer_idx, state_idx))

        def update_recurrent_state(self, state: torch.Tensor, layer_idx: int, state_idx: int = 0):
            self.rec_states[(layer_idx, state_idx)] = state

    class Inkling2LoopShortConvolution(nn.Module):
        def __init__(self, hidden_size: int = 64, conv_kernel_size: int = 4) -> None:
            super().__init__()
            self.layer_idx = 0
            self.conv_idx = 0
            self.conv_kernel_size = conv_kernel_size
            self.conv1d = nn.Conv1d(
                hidden_size, hidden_size, kernel_size=conv_kernel_size,
                groups=hidden_size, padding=conv_kernel_size - 1, bias=False,
                dtype=torch.bfloat16, device=dev,
            )

        def forward(self, *args, **kwargs):
            raise AssertionError("Unpatched sconv should not be called")

    class _MockModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.sconv = Inkling2LoopShortConvolution(64, 4)

    model = _MockModel()
    res1 = patch_hf_hybrid_modules(model)
    assert res1["patched_short_conv"] == 1
    res2 = patch_hf_hybrid_modules(model)
    assert res2["patched_short_conv"] == 0

    x = torch.randn((2, 9, 64), dtype=torch.bfloat16, device=dev) * 0.3
    y_full = model.sconv(x, cache=None)
    cache = _DummyCache()
    y_pref = model.sconv(x[:, :5], cache=cache)
    step_ys = [y_pref, *(model.sconv(x[:, t : t + 1], cache=cache) for t in range(5, 9))]
    y_dec = torch.cat(step_ys, dim=1)
    assert _bit_equal(y_dec, y_full), "Patched Inkling2LoopShortConvolution T=1 decode != T=L prefill"

    # Also test `batch_invariant_hf_attention_forward` for standard causal GQA (BI-FlashDecode on CUDA)
    attn_mod = _MockCausalAttn(num_key_value_groups=4)
    q = torch.randn((2, 8, 5, 64), dtype=torch.bfloat16, device=dev) * 0.2
    k_t = torch.randn((2, 2, 16, 64), dtype=torch.bfloat16, device=dev) * 0.2
    v_t = torch.randn((2, 2, 16, 64), dtype=torch.bfloat16, device=dev) * 0.2
    with fio.set_batch_invariant_mode(True):
        o_b2, _ = batch_invariant_hf_attention_forward(attn_mod, q, k_t, v_t, None, scaling=1.0 / math.sqrt(64))
        o_b1, _ = batch_invariant_hf_attention_forward(attn_mod, q[:1], k_t[:1], v_t[:1], None, scaling=1.0 / math.sqrt(64))
        assert _bit_equal(o_b2[:1], o_b1)

        # Multi-page `T_kv = 145 > 64` (3 KV pages): `S = 1` growing-KV decode == `S = 145` single-pass prefill
        q_long = (torch.randn((2, 8, 145, 64), dtype=torch.bfloat16, device=dev) * 0.2).contiguous()
        k_long = (torch.randn((2, 2, 145, 64), dtype=torch.bfloat16, device=dev) * 0.2).contiguous()
        v_long = (torch.randn((2, 2, 145, 64), dtype=torch.bfloat16, device=dev) * 0.2).contiguous()
        o_prefill, _ = batch_invariant_hf_attention_forward(
            attn_mod, q_long, k_long, v_long, None, scaling=1.0 / math.sqrt(64)
        )
        for step_t in (0, 63, 64, 95, 128, 144):
            o_dec_t, _ = batch_invariant_hf_attention_forward(
                attn_mod,
                q_long[:1, :, step_t : step_t + 1, :],
                k_long[:1, :, : step_t + 1, :],
                v_long[:1, :, : step_t + 1, :],
                None,
                scaling=1.0 / math.sqrt(64),
            )
            assert _bit_equal(o_dec_t[:, 0], o_prefill[:1, step_t]), f"Multi-page prefill != decode at t={step_t}"

        # Also test position_bias + sinks + causal mask (Inkling2LoopAttention path)
        pb = torch.randn((1, 8, 5, 16), dtype=torch.float32, device=dev) * 0.1
        sk = torch.randn((2, 8, 5, 1), dtype=torch.float32, device=dev) * 0.1
        cmask = torch.zeros((1, 1, 5, 16), dtype=torch.float32, device=dev)
        for qi in range(5):
            cmask[:, :, qi, 12 + qi :] = -1e38
        o_s2, _ = batch_invariant_hf_attention_forward(
            attn_mod, q, k_t, v_t, cmask, scaling=1.0 / math.sqrt(64), position_bias=pb, sinks=sk,
        )
        o_s1, _ = batch_invariant_hf_attention_forward(
            attn_mod, q[:1], k_t[:1], v_t[:1], cmask, scaling=1.0 / math.sqrt(64), position_bias=pb, sinks=sk[:1],
        )
        assert _bit_equal(o_s2[:1], o_s1), "Sinks+position_bias GQA flipped across B"
        # Reference check against FP32 eager attention
        k_rep = k_t[:1].float().repeat_interleave(4, dim=1)
        v_rep = v_t[:1].float().repeat_interleave(4, dim=1)
        logits = torch.matmul(q[:1].float(), k_rep.transpose(2, 3)) * (1.0 / math.sqrt(64)) + pb + cmask
        probs = F.softmax(torch.cat([logits, sk[:1]], dim=-1), dim=-1)[..., :-1]
        ref_s = torch.matmul(probs, v_rep).transpose(1, 2)
        assert torch.allclose(o_s1.float(), ref_s, atol=2e-2, rtol=2e-2)


# ==============================================================================
# 5. GEMM CUDAGraph Autotuned Config Retention Test
# ==============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for CUDAGraph autotune retention test")
def test_gemm_cudagraph_uses_warmed_autotuned_config() -> None:
    """After warmup populates `_FAST_TUNER_BEST`, `CUDAGraph` capture must reuse it and stay 0-bit identical."""
    dev = _device()
    torch.manual_seed(404)
    x = torch.randn((1, 2304), dtype=torch.bfloat16, device=dev)
    w = torch.randn((2304, 2304), dtype=torch.bfloat16, device=dev)

    with fio.set_batch_invariant_mode(True):
        # Warmup populates `_FAST_TUNER_BEST`
        y_ref = F.linear(x, w)
        torch.cuda.synchronize(dev)
        assert len(_FAST_TUNER_BEST) >= 1

        # Capture in CUDAGraph and verify exact bit parity
        cap_stream = torch.cuda.Stream(device=dev)
        cap_stream.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(cap_stream):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                y_cg = F.linear(x, w)
            g.replay()
        torch.cuda.current_stream(dev).wait_stream(cap_stream)
        torch.cuda.synchronize(dev)
        assert _bit_equal(y_cg, y_ref)


def test_rmsnorm_fast_and_attn_res_invariance_and_accuracy() -> None:
    """Fused RMSNorm & Attention Residual kernels: 0-bit B/S invariance + exact FP32 accuracy."""
    dev = _device()
    torch.manual_seed(505)
    B, S, D = 8, 7, 2304

    # 1. Weighted & Unweighted RMSNorm
    x = (torch.randn((B, S, D), dtype=torch.float32) * 0.5).to(torch.bfloat16).to(dev)
    w = (torch.randn((D,), dtype=torch.float32) * 0.2 + 1.0).to(torch.bfloat16).to(dev)

    y_w_full = batch_invariant_rmsnorm_fast(x, w, 1e-6)
    y_w_b1 = batch_invariant_rmsnorm_fast(x[:1, :1], w, 1e-6)
    assert _bit_equal(y_w_full[:1, :1], y_w_b1), "Weighted RMSNorm flipped across (B, S)"
    xf = x[:1, :1].float()
    ref_w = (xf * torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + 1e-6) * w.float()).to(torch.bfloat16)
    assert torch.allclose(y_w_b1.float(), ref_w.float(), atol=2e-2, rtol=1e-2)

    y_u_full = batch_invariant_rmsnorm_fast(x, None, 1e-6)
    y_u_b1 = batch_invariant_rmsnorm_fast(x[:1, :1], None, 1e-6)
    assert _bit_equal(y_u_full[:1, :1], y_u_b1), "Unweighted RMSNorm flipped across (B, S)"

    # 2. Fused Attention Residual (N_b=0 edge case + N_b=5 general case, M_q=1 and M_q=4)
    for N_b, M_q in ((0, 1), (5, 4)):
        blk = (torch.randn((B, S, N_b, D), dtype=torch.float32) * 0.4).to(torch.bfloat16).to(dev)
        part = (torch.randn((B, S, D), dtype=torch.float32) * 0.4).to(torch.bfloat16).to(dev)
        q = (torch.randn((M_q, D), dtype=torch.float32) * 0.3).to(dev)

        o_full = batch_invariant_attn_res(blk, part, q, eps=1e-6)
        o_b1 = batch_invariant_attn_res(blk[:1, :1], part[:1, :1], q, eps=1e-6)
        assert o_full.shape == (B, S, M_q, D) and o_full.dtype == torch.float32
        assert _bit_equal(o_full[:1, :1], o_b1), f"AttnRes (N_b={N_b}, M_q={M_q}) flipped across (B, S)"

        # Independent FP32 reference check
        stacked = torch.cat([blk[:1, :1], part[:1, :1].unsqueeze(-2)], dim=-2).float()
        stacked = stacked * torch.rsqrt((stacked * stacked).mean(dim=-1, keepdim=True) + 1e-6)
        scores = torch.matmul(q.view(1, 1, M_q, D), stacked.transpose(-2, -1)) * (D**-0.5)
        probs = F.softmax(scores, dim=-1, dtype=torch.float32)
        ref = torch.matmul(probs, stacked)
        assert torch.allclose(o_b1, ref, atol=1e-5, rtol=1e-5)

    # 3. Module patching idempotency for Inkling2Loop RMSNorm & AttnRes
    class Inkling2LoopRMSNorm(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(w.clone())
            self.variance_epsilon = 1e-6

    class Inkling2LoopUnweightedRMSNorm(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.eps = 1e-6

    class Inkling2LoopBlockAttentionResidual(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.query = nn.Parameter(torch.randn((2, D), dtype=torch.float32, device=dev))
            self.norm = Inkling2LoopUnweightedRMSNorm()

    class Inkling2LoopMessageAttentionResidual(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.query = nn.Parameter(torch.randn((3, 4, D), dtype=torch.float32, device=dev))
            self.norm = Inkling2LoopUnweightedRMSNorm()

    class _Container(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.rn = Inkling2LoopRMSNorm()
            self.blk = Inkling2LoopBlockAttentionResidual()
            self.msg = Inkling2LoopMessageAttentionResidual()

    c = _Container()
    p1 = patch_hf_hybrid_modules(c)
    assert p1["patched_rmsnorm"] == 3 and p1["patched_attn_res"] == 2
    p2 = patch_hf_hybrid_modules(c)
    assert p2["patched_rmsnorm"] == 0 and p2["patched_attn_res"] == 0

    blk = torch.randn((2, 3, 4, D), dtype=torch.bfloat16, device=dev)
    part = torch.randn((2, 3, D), dtype=torch.bfloat16, device=dev)
    tup = c.blk(blk, part)
    assert isinstance(tup, tuple) and len(tup) == 2 and tup[0].shape == (2, 3, D)
    m_out = c.msg(blk, part, 1)
    assert m_out.shape == (2, 3, 4, D)


# ==============================================================================
# 6. Stage-2 Validity Fixes (Tie-Breaking, Unaligned Slices, Strides, Masks, Autograd)
# ==============================================================================


def test_moe_router_tied_bf16_scores_and_standalone_outside_mode() -> None:
    """
    `CRITICAL-3` + self-contained router ops:
    Tied BF16 router scores (`B=1` vs `B=16`) must break ties deterministically toward
    lowest `expert_id` even WITHOUT an outer `set_batch_invariant_mode(True)` context,
    and `_bucket_log2_steps` must scale safely past `T * k > 1,048,576`.
    """
    dev = _device()
    torch.manual_seed(202612)
    E, k, D, I_dim = 8, 2, 64, 32

    assert _bucket_log2_steps(32768) == 16
    assert _bucket_log2_steps(524288) == 20
    assert _bucket_log2_steps(1_048_576) == 21
    assert _bucket_log2_steps(1_048_577) == 22
    assert _bucket_log2_steps(4_194_305) == 24

    class _TiedRouter(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.top_k = k
            self.num_experts = E
            self.hidden_dim = D
            w = torch.full((E, D), -1.0, dtype=torch.float32, device=dev)
            shared_hi = torch.ones((D,), dtype=torch.float32, device=dev) * 0.25
            # Experts {1, 4, 6, 7} have bit-identical top scores -> must pick [1, 4]!
            for eid in (1, 4, 6, 7):
                w[eid].copy_(shared_hi)
            self.weight = nn.Parameter(w)
            self.score_fn = F.softmax
            self.routed_scaling_factor = 1.5
            self.register_buffer("e_score_correction_bias", torch.zeros(E, dtype=torch.float32, device=dev))

        def forward(self, hidden_states: torch.Tensor):
            raise AssertionError("Unpatched router should not run")

    class _TiedSparseMoeBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.top_k = k
            self.norm_topk_prob = True
            self.gate = nn.Linear(D, E, bias=False, dtype=torch.bfloat16, device=dev)
            with torch.no_grad():
                self.gate.weight.fill_(-0.5)
                hi = torch.ones((D,), dtype=torch.bfloat16, device=dev) * 0.125
                # Experts {2, 5, 6, 7} have bit-identical BF16 router logits -> must pick [2, 5]!
                for eid in (2, 5, 6, 7):
                    self.gate.weight[eid].copy_(hi)
            self.experts = nn.ModuleList([_MockExpertMLP(D, I_dim, dev) for _ in range(E)])

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            raise AssertionError("Unpatched MoE should not run")

    class _Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.router = _TiedRouter()
            self.moe = _TiedSparseMoeBlock()

    m = _Model()
    patch_hf_moe_modules(m)

    # Deliberately run OUTSIDE `set_batch_invariant_mode(True)`!
    assert not fio.is_batch_invariant_mode_enabled()
    x16 = torch.abs(torch.randn((16, D), dtype=torch.bfloat16, device=dev)) + 0.1

    _, w16, idx16 = m.router(x16)
    _, w1, idx1 = m.router(x16[:1])
    expected_r = torch.tensor([[1, 4]], dtype=idx1.dtype, device=dev)
    assert torch.equal(idx1, expected_r)
    assert torch.equal(idx16, expected_r.expand(16, k))
    assert _bit_equal(w16[:1], w1)

    y16 = m.moe(x16.unsqueeze(1))
    y1 = m.moe(x16[:1].unsqueeze(1))
    assert _bit_equal(y16[:1], y1)


def test_moe_unaligned_sliced_indices_and_conv1d_transposed_stride() -> None:
    """
    `CRITICAL-4`:
      1. Sliced unaligned `top_k_indices[1:2]` (`k=2`, `+8B` offset on `int32`/`float32`)
         must not crash `c_direct` after aligned warmup and must match `.clone()` to 0 bits.
      2. `(B, 1, C).transpose(1, 2)` (`is_contiguous() == True`, `stride(2) == C != 1`)
         after `(B, C, 16)` warmup in `batch_invariant_causal_conv1d` must not crash or flip bits.
    """
    dev = _device()
    torch.manual_seed(909)
    E, D, I_dim = 8, 64, 32
    x = torch.randn((4, D), dtype=torch.bfloat16, device=dev) * 0.2
    gu_w = torch.randn((E, 2 * I_dim, D), dtype=torch.bfloat16, device=dev) * 0.1
    dn_w = torch.randn((E, D, I_dim), dtype=torch.bfloat16, device=dev) * 0.1

    # Contiguous [4, 2] int32/float32 -> row [1:2] is at +8 bytes (not 16B aligned!)
    idx_all = torch.tensor([[0, 3], [1, 5], [2, 4], [0, 7]], dtype=torch.int32, device=dev)
    wts_all = torch.tensor([[0.6, 0.4], [0.7, 0.3], [0.5, 0.5], [0.8, 0.2]], dtype=torch.float32, device=dev)

    for presorted in (False, True):
        # Warmup c_direct cache on 16B-aligned row [0:1]
        _ = batch_invariant_grouped_moe_swiglu(
            x[0:1], idx_all[0:1], wts_all[0:1], gu_w, dn_w, slots_presorted=presorted
        )
        # Execute on +8B unaligned slices idx_all[1:2], wts_all[1:2]
        y_slice = batch_invariant_grouped_moe_swiglu(
            x[1:2], idx_all[1:2], wts_all[1:2], gu_w, dn_w, slots_presorted=presorted
        )
        y_clone = batch_invariant_grouped_moe_swiglu(
            x[1:2].clone(), idx_all[1:2].clone(), wts_all[1:2].clone(), gu_w, dn_w, slots_presorted=presorted
        )
        assert _bit_equal(y_slice, y_clone)

    # Causal conv1d: warmup on (B, C, 16) with stride(2) == 1, then run on (B, 1, C).transpose(1, 2)
    B, C = 3, 64
    w_conv = torch.randn((C, 4), dtype=torch.bfloat16, device=dev) * 0.2
    b_conv = torch.randn((C,), dtype=torch.bfloat16, device=dev) * 0.05
    x_warm = torch.randn((B, C, 16), dtype=torch.bfloat16, device=dev) * 0.3
    _ = batch_invariant_causal_conv1d(x_warm, w_conv, b_conv, activation="silu")

    x_b1c = torch.randn((B, 1, C), dtype=torch.bfloat16, device=dev) * 0.3
    x_trans = x_b1c.transpose(1, 2)  # shape (B, C, 1), is_contiguous() == True, stride(2) == C != 1!
    assert x_trans.is_contiguous() and x_trans.stride(2) == C
    st_trans = torch.randn((B, 1, C), dtype=torch.bfloat16, device=dev).transpose(1, 2)
    y_tr = batch_invariant_causal_conv1d(x_trans, w_conv, b_conv, initial_state=st_trans, activation="silu")
    y_ref = batch_invariant_causal_conv1d(
        x_trans.clone(memory_format=torch.contiguous_format),
        w_conv,
        b_conv,
        initial_state=st_trans.clone(memory_format=torch.contiguous_format),
        activation="silu",
    )
    assert _bit_equal(y_tr, y_ref)

    # AttnRes: warmup M_q=4, then transposed M_q=1 query (stride_qm != D when D=1 or sliced)
    blk = torch.randn((2, 3, 2, 64), dtype=torch.bfloat16, device=dev) * 0.2
    part = torch.randn((2, 3, 64), dtype=torch.bfloat16, device=dev) * 0.2
    q4 = torch.randn((4, 64), dtype=torch.float32, device=dev)
    _ = batch_invariant_attn_res(blk, part, q4)
    q1_t = q4[:1]
    o_q1 = batch_invariant_attn_res(blk, part, q1_t)
    assert _bit_equal(o_q1, batch_invariant_attn_res(blk, part, q1_t.clone()))


def test_hf_attention_b1_vs_b4_mask_causal_and_neg_inf_sinks() -> None:
    """
    `CRITICAL-2`:
      1. `B=1` vs `B=4` with 4D `attention_mask` must NOT ignore the mask at `B=1` and must match `B=4` to 0 bits.
      2. `attention_mask=None, is_causal=True, S > 1` must apply causal masking (`t <= (T_kv - S) + s_idx`)
         both with & without `sinks` (4D and 1D `[H_q]`), including `sinks = -inf` (0 NaNs!).
    """
    dev = _device()
    torch.manual_seed(1234)
    B, H_q, H_kv, S, T_kv, D_h = 4, 8, 2, 6, 14, 64
    scale = 1.0 / math.sqrt(D_h)

    attn_mod = _MockCausalAttn(num_key_value_groups=H_q // H_kv).eval()
    q = torch.randn((B, H_q, S, D_h), dtype=torch.bfloat16, device=dev) * 0.3
    k = torch.randn((B, H_kv, T_kv, D_h), dtype=torch.bfloat16, device=dev) * 0.3
    v = torch.randn((B, H_kv, T_kv, D_h), dtype=torch.bfloat16, device=dev) * 0.3

    # 1. 4D left-padding + causal mask at B=1 vs B=4 (masks first 3 keys for sample 0!)
    mask_4d = torch.zeros((B, 1, S, T_kv), dtype=torch.float32, device=dev)
    for si in range(S):
        mask_4d[:, :, si, (T_kv - S) + si + 1 :] = -1e38
    mask_4d[0, :, :, :3] = -1e38  # Left-pad first 3 tokens of batch item 0!

    with fio.set_batch_invariant_mode(True):
        out_b4, _ = batch_invariant_hf_attention_forward(attn_mod, q, k, v, mask_4d, scaling=scale)
        out_b1, _ = batch_invariant_hf_attention_forward(
            attn_mod, q[:1], k[:1], v[:1], mask_4d[:1], scaling=scale
        )
        assert _bit_equal(out_b4[:1], out_b1), "B=1 vs B=4 diverged with 4D attention_mask!"

        # Verify mask_4d[:1] was genuinely applied at B=1 (differs from unmasked causal output)
        out_unmasked_b1, _ = batch_invariant_hf_attention_forward(
            attn_mod, q[:1], k[:1], v[:1], None, scaling=scale
        )
        assert not _bit_equal(out_b1, out_unmasked_b1), "B=1 silently ignored 4D attention_mask!"

        k_rep = k[:1].float().repeat_interleave(H_q // H_kv, dim=1)
        v_rep = v[:1].float().repeat_interleave(H_q // H_kv, dim=1)
        logits_m = torch.matmul(q[:1].float(), k_rep.transpose(2, 3)) * scale + mask_4d[:1]
        ref_m = torch.matmul(F.softmax(logits_m, dim=-1), v_rep).transpose(1, 2)
        assert torch.allclose(out_b1.float(), ref_m, atol=2e-2, rtol=2e-2)

        # 2. `attention_mask=None, is_causal=True, S > 1` with 1D sinks, 4D sinks, and `sinks = -inf`!
        sinks_1d = torch.linspace(-0.5, 0.5, H_q, dtype=torch.float32, device=dev)
        out_sk4, _ = batch_invariant_hf_attention_forward(
            attn_mod, q, k, v, None, scaling=scale, sinks=sinks_1d
        )
        out_sk1, _ = batch_invariant_hf_attention_forward(
            attn_mod, q[:1], k[:1], v[:1], None, scaling=scale, sinks=sinks_1d
        )
        assert _bit_equal(out_sk4[:1], out_sk1)

        # Exact causal + 1D sink FP32 reference check (proving S > 1 causal mask was applied!)
        q_idx = torch.arange(T_kv - S, T_kv, device=dev)[:, None]
        k_idx = torch.arange(T_kv, device=dev)[None, :]
        c_bool = k_idx <= q_idx
        logits_c = (torch.matmul(q[:1].float(), k_rep.transpose(2, 3)) * scale).masked_fill(
            ~c_bool[None, None, :, :], float("-inf")
        )
        sk_exp = sinks_1d.view(1, H_q, 1, 1).expand(1, H_q, S, 1)
        probs_c = F.softmax(torch.cat([logits_c, sk_exp], dim=-1), dim=-1)[..., :-1]
        ref_c = torch.matmul(probs_c, v_rep).transpose(1, 2)
        assert torch.allclose(out_sk1.float(), ref_c, atol=2e-2, rtol=2e-2)

        # `sinks = -inf` (both 1D and 4D): must produce ZERO NaNs and match causal no-sink attention!
        sinks_neginf = torch.full((H_q,), float("-inf"), dtype=torch.float32, device=dev)
        out_neginf_b4, _ = batch_invariant_hf_attention_forward(
            attn_mod, q, k, v, None, scaling=scale, sinks=sinks_neginf
        )
        out_neginf_b1, _ = batch_invariant_hf_attention_forward(
            attn_mod, q[:1], k[:1], v[:1], None, scaling=scale, sinks=sinks_neginf
        )
        assert not torch.isnan(out_neginf_b4).any(), "sinks=-inf produced NaN!"
        assert _bit_equal(out_neginf_b4[:1], out_neginf_b1)
        ref_nosink = torch.matmul(F.softmax(logits_c, dim=-1), v_rep).transpose(1, 2)
        assert torch.allclose(out_neginf_b1.float(), ref_nosink, atol=2e-2, rtol=2e-2)

        # Also verify eager/CPU causal path when `attention_mask=None, is_causal=True, S > 1` without sinks
        q_f32 = q[:2].float()
        k_f32 = k[:2].float()
        v_f32 = v[:2].float()
        out_eager_b2, _ = batch_invariant_hf_attention_forward(attn_mod, q_f32, k_f32, v_f32, None, scaling=scale)
        out_eager_b1, _ = batch_invariant_hf_attention_forward(
            attn_mod, q_f32[:1], k_f32[:1], v_f32[:1], None, scaling=scale
        )
        assert _bit_equal(out_eager_b2[:1], out_eager_b1)
        assert torch.allclose(out_eager_b1, ref_nosink, atol=1e-5, rtol=1e-5)


def test_autograd_backward_across_moe_and_hybrid_ops() -> None:
    """
    `loss.backward()` must compute finite, non-zero gradients through:
      - `batch_invariant_grouped_moe_swiglu`
      - `batch_invariant_causal_conv1d`
      - `batch_invariant_rmsnorm_fast`
      - `batch_invariant_hf_attention_forward` (even when `module.eval()`!)
      - `batch_invariant_gated_deltanet` & `batch_invariant_attn_res`
    """
    dev = _device()
    torch.manual_seed(4242)

    # 1. Grouped MoE SwiGLU autograd
    x_moe = (torch.randn((6, 32), dtype=torch.bfloat16, device=dev) * 0.3).detach().requires_grad_(True)
    gu_w = (torch.randn((4, 32, 32), dtype=torch.bfloat16, device=dev) * 0.2).detach().requires_grad_(True)
    dn_w = (torch.randn((4, 32, 16), dtype=torch.bfloat16, device=dev) * 0.2).detach().requires_grad_(True)
    top_idx = torch.tensor([[2, 0], [1, 3], [0, 2], [3, 1], [2, 1], [0, 3]], dtype=torch.int64, device=dev)
    top_wts = (torch.full((6, 2), 0.5, dtype=torch.float32, device=dev)).detach().requires_grad_(True)

    y_moe = batch_invariant_grouped_moe_swiglu(
        x_moe, top_idx, top_wts, gu_w, dn_w, gate_softcap=4.0, up_softcap=25.0
    )
    (y_moe.float() ** 2).sum().backward()
    for name, param in (("x_moe", x_moe), ("gu_w", gu_w), ("dn_w", dn_w), ("top_wts", top_wts)):
        assert param.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(param.grad).all() and param.grad.abs().sum().item() > 0.0, f"Zero/NaN grad for {name}"

    # 2. Causal Conv1d autograd
    x_cv = (torch.randn((2, 16, 7), dtype=torch.bfloat16, device=dev) * 0.3).detach().requires_grad_(True)
    w_cv = (torch.randn((16, 4), dtype=torch.bfloat16, device=dev) * 0.2).detach().requires_grad_(True)
    b_cv = (torch.randn((16,), dtype=torch.bfloat16, device=dev) * 0.1).detach().requires_grad_(True)
    st_cv = (torch.randn((2, 16, 3), dtype=torch.bfloat16, device=dev) * 0.2).detach().requires_grad_(True)
    y_cv, fn_cv = batch_invariant_causal_conv1d(
        x_cv, w_cv, b_cv, initial_state=st_cv, output_final_state=True, activation="silu"
    )
    ((y_cv.float() ** 2).sum() + (fn_cv.float() ** 2).sum()).backward()
    for name, param in (("x_cv", x_cv), ("w_cv", w_cv), ("b_cv", b_cv), ("st_cv", st_cv)):
        assert param.grad is not None and torch.isfinite(param.grad).all() and param.grad.abs().sum().item() > 0.0, name

    # 3. RMSNorm fast autograd
    x_rn = (torch.randn((3, 5, 128), dtype=torch.bfloat16, device=dev) * 0.4).detach().requires_grad_(True)
    w_rn = (torch.ones((128,), dtype=torch.bfloat16, device=dev) * 1.1).detach().requires_grad_(True)
    y_rn = batch_invariant_rmsnorm_fast(x_rn, w_rn, eps=1e-6)
    (y_rn.float() ** 2).mean().backward()
    assert x_rn.grad is not None and x_rn.grad.abs().sum().item() > 0.0
    assert w_rn.grad is not None and w_rn.grad.abs().sum().item() > 0.0

    # 4. HF Attention autograd (standard causal AND eval-mode sinks+position_bias!)
    eval_mod = _MockCausalAttn(num_key_value_groups=2).eval()  # Explicitly .eval() to verify `requires_grad` check!
    for use_sinks in (False, True):
        qa = (torch.randn((2, 4, 5, 32), dtype=torch.bfloat16, device=dev) * 0.3).detach().requires_grad_(True)
        ka = (torch.randn((2, 2, 8, 32), dtype=torch.bfloat16, device=dev) * 0.3).detach().requires_grad_(True)
        va = (torch.randn((2, 2, 8, 32), dtype=torch.bfloat16, device=dev) * 0.3).detach().requires_grad_(True)
        sk_a = (
            (torch.zeros((4,), dtype=torch.float32, device=dev)).detach().requires_grad_(True)
            if use_sinks
            else None
        )
        oa, _ = batch_invariant_hf_attention_forward(
            eval_mod, qa, ka, va, None, scaling=1.0 / math.sqrt(32), sinks=sk_a
        )
        (oa.float() ** 2).sum().backward()
        assert qa.grad is not None and qa.grad.abs().sum().item() > 0.0
        assert ka.grad is not None and ka.grad.abs().sum().item() > 0.0
        assert va.grad is not None and va.grad.abs().sum().item() > 0.0
        if sk_a is not None:
            assert sk_a.grad is not None and sk_a.grad.abs().sum().item() > 0.0

    # 5. GatedDeltaNet & AttnRes autograd
    qg = (torch.randn((2, 4, 2, 32), dtype=torch.bfloat16, device=dev) * 0.3).detach().requires_grad_(True)
    kg = (torch.randn((2, 4, 2, 32), dtype=torch.bfloat16, device=dev) * 0.3).detach().requires_grad_(True)
    vg = (torch.randn((2, 4, 4, 16), dtype=torch.bfloat16, device=dev) * 0.3).detach().requires_grad_(True)
    gg = (-torch.ones((2, 4, 4), dtype=torch.float32, device=dev) * 0.2).detach().requires_grad_(True)
    bg = (torch.full((2, 4, 4), 0.5, dtype=torch.bfloat16, device=dev)).detach().requires_grad_(True)
    og, _ = batch_invariant_gated_deltanet(qg, kg, vg, gg, bg, use_qk_l2norm_in_kernel=True)
    (og.float() ** 2).sum().backward()
    for p in (qg, kg, vg, gg, bg):
        assert p.grad is not None and p.grad.abs().sum().item() > 0.0

    blk_ar = (torch.randn((2, 3, 2, 64), dtype=torch.bfloat16, device=dev) * 0.3).detach().requires_grad_(True)
    part_ar = (torch.randn((2, 3, 64), dtype=torch.bfloat16, device=dev) * 0.3).detach().requires_grad_(True)
    q_ar = (torch.randn((2, 64), dtype=torch.float32, device=dev) * 0.3).detach().requires_grad_(True)
    o_ar = batch_invariant_attn_res(blk_ar, part_ar, q_ar)
    (o_ar**2).sum().backward()
    for p in (blk_ar, part_ar, q_ar):
        assert p.grad is not None and p.grad.abs().sum().item() > 0.0


def test_unpatch_hf_moe_and_hybrid_restores_original_forward() -> None:
    """
    Verify `patch_hf_moe_modules` -> `unpatch_hf_moe_modules` and
    `patch_hf_hybrid_modules` -> `unpatch_hf_hybrid_modules` round-trips restore
    every original `forward` method, are idempotent on repeat unpatch, and allow clean re-patching.
    """
    assert fio.unpatch_hf_moe_modules is unpatch_hf_moe_modules
    assert fio.unpatch_hf_hybrid_modules is unpatch_hf_hybrid_modules

    dev = _device()
    torch.manual_seed(202616)
    E, k, D, I_dim = 4, 2, 32, 16

    class _OrigInklingExperts(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.orig_calls = 0
            self.gate_up_proj = nn.Parameter(torch.randn(E, 2 * I_dim, D, dtype=torch.bfloat16, device=dev) * 0.1)
            self.down_proj = nn.Parameter(torch.randn(E, D, I_dim, dtype=torch.bfloat16, device=dev) * 0.1)

        def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
            self.orig_calls += 1
            return hidden_states * 2.0

    class _OrigRouter(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.orig_calls = 0
            self.top_k = k
            self.num_experts = E
            self.hidden_dim = D
            self.weight = nn.Parameter(torch.randn(E, D, dtype=torch.float32, device=dev) * 0.1)
            self.score_fn = F.softmax
            self.routed_scaling_factor = 1.0
            self.register_buffer("e_score_correction_bias", torch.zeros(E, dtype=torch.float32, device=dev))

        def forward(self, hidden_states: torch.Tensor):
            self.orig_calls += 1
            n = hidden_states.shape[0]
            idx = torch.zeros((n, k), dtype=torch.long, device=hidden_states.device)
            wts = torch.full((n, k), 0.5, dtype=torch.float32, device=hidden_states.device)
            return None, wts, idx

    class _OrigSparseMoeBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.orig_calls = 0
            self.top_k = k
            self.norm_topk_prob = True
            self.gate = nn.Linear(D, E, bias=False, dtype=torch.bfloat16, device=dev)
            self.experts = nn.ModuleList([_MockExpertMLP(D, I_dim, dev) for _ in range(E)])

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            self.orig_calls += 1
            return hidden_states * -1.0

    class Inkling2LoopRMSNorm(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.orig_calls = 0
            self.weight = nn.Parameter(torch.ones(D, dtype=torch.bfloat16, device=dev))
            self.variance_epsilon = 1e-6

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            self.orig_calls += 1
            return hidden_states * 3.0

    class Inkling2LoopShortConvolution(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.orig_calls = 0
            self.layer_idx = 0
            self.conv_idx = 0
            self.conv_kernel_size = 4
            self.conv1d = nn.Conv1d(
                D, D, kernel_size=4, groups=D, padding=3, bias=False, dtype=torch.bfloat16, device=dev
            )

        def forward(self, hidden_states: torch.Tensor, cache=None) -> torch.Tensor:
            self.orig_calls += 1
            return hidden_states * 0.5

    class _CombinedModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.router = _OrigRouter()
            self.experts = _OrigInklingExperts()
            self.ml_moe = _OrigSparseMoeBlock()
            self.rn = Inkling2LoopRMSNorm()
            self.sconv = Inkling2LoopShortConvolution()

    model = _CombinedModel()
    x2 = torch.randn((4, D), dtype=torch.bfloat16, device=dev) * 0.25
    x3 = x2.unsqueeze(1)

    # Pre-patch baseline
    _, w_pre, i_pre = model.router(x2)
    y_exp_pre = model.experts(x2, i_pre, w_pre)
    y_ml_pre = model.ml_moe(x3)
    y_rn_pre = model.rn(x3)
    y_sc_pre = model.sconv(x3)
    assert (model.router.orig_calls, model.experts.orig_calls, model.ml_moe.orig_calls) == (1, 1, 1)
    assert (model.rn.orig_calls, model.sconv.orig_calls) == (1, 1)

    # Patch MoE & Hybrid
    moe_info = patch_hf_moe_modules(model)
    hyb_info = patch_hf_hybrid_modules(model)
    assert sum(moe_info.values()) == 3
    assert sum(hyb_info.values()) == 2

    # Patched forwards bypass original methods
    _, w_pat, i_pat = model.router(x2)
    _ = model.experts(x2, i_pat, w_pat)
    _ = model.ml_moe(x3)
    _ = model.rn(x3)
    _ = model.sconv(x3, cache=None)
    assert (model.router.orig_calls, model.experts.orig_calls, model.ml_moe.orig_calls) == (1, 1, 1)
    assert (model.rn.orig_calls, model.sconv.orig_calls) == (1, 1)

    # Unpatch MoE & Hybrid -> exact counts, idempotent second unpatch, and restored original forwards
    assert unpatch_hf_moe_modules(model) == 3
    assert unpatch_hf_moe_modules(model) == 0
    assert unpatch_hf_hybrid_modules(model) == 2
    assert unpatch_hf_hybrid_modules(model) == 0

    _, w_post, i_post = model.router(x2)
    assert torch.equal(i_post, i_pre) and _bit_equal(w_post, w_pre)
    assert _bit_equal(model.experts(x2, i_post, w_post), y_exp_pre)
    assert _bit_equal(model.ml_moe(x3), y_ml_pre)
    assert _bit_equal(model.rn(x3), y_rn_pre)
    assert _bit_equal(model.sconv(x3), y_sc_pre)
    assert (model.router.orig_calls, model.experts.orig_calls, model.ml_moe.orig_calls) == (2, 2, 2)
    assert (model.rn.orig_calls, model.sconv.orig_calls) == (2, 2)

    # Re-patching works cleanly after unpatching
    assert sum(patch_hf_moe_modules(model).values()) == 3
    assert sum(patch_hf_hybrid_modules(model).values()) == 2


