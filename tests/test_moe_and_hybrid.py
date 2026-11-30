"""Behavioral E2E tests for fused grouped coset MoE (`moe.py`) and hybrid sequence modules (`hybrid.py`)."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from fleet_invariant_ops import (
    batch_invariant_attn_res,
    batch_invariant_causal_conv1d,
    batch_invariant_gated_deltanet,
    batch_invariant_grouped_moe_swiglu,
    batch_invariant_hf_attention_forward,
    batch_invariant_rmsnorm,
    is_batch_invariant_mode_enabled,
    patch_hf_hybrid_modules,
    patch_hf_moe_modules,
    set_batch_invariant_mode,
    unpatch_hf_hybrid_modules,
    unpatch_hf_moe_modules,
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
# 1. Fused Grouped Coset MoE Tests (Co-Passenger, Slot-Order, Slice Alignment, Patcher)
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
    """MoE output must be 0-bit identical across co-passenger shifts, slot permutations, and unaligned slices."""
    dev = _device()
    torch.manual_seed(20261129)
    E, k, D, I_dim = 16, 4, 128, 64
    T_large = 29  # Forces per-expert M_e > BLOCK_M (16) on shared experts

    x_all = torch.randn((T_large, D), dtype=torch.bfloat16, device=dev) * 0.25
    gu_w = torch.randn((E, 2 * I_dim, D), dtype=torch.bfloat16, device=dev) * 0.1
    dn_w = torch.randn((E, D, I_dim), dtype=torch.bfloat16, device=dev) * 0.1

    logits = torch.randn((T_large, E), dtype=torch.float32, device=dev)
    logits[:, 3] += 5.0  # Force expert 3 into nearly every token so M_3 crosses BLOCK_M=16
    top_vals, top_idx = torch.topk(logits, k, dim=-1, sorted=False)
    top_wts = F.softmax(top_vals, dim=-1)

    # 1. Solo execution vs batched execution across T=5, T=17, T=29
    y_solo = batch_invariant_grouped_moe_swiglu(
        x_all[:1], top_idx[:1], top_wts[:1], gu_w, dn_w,
        gate_softcap=gate_softcap, up_softcap=up_softcap,
    )
    for t_sz in (5, 17, T_large):
        y_bat = batch_invariant_grouped_moe_swiglu(
            x_all[:t_sz], top_idx[:t_sz], top_wts[:t_sz], gu_w, dn_w,
            gate_softcap=gate_softcap, up_softcap=up_softcap,
        )
        assert _bit_equal(y_bat[:1], y_solo), f"Bit flip for token 0 at T={t_sz}"

    # 2. Different co-passenger tokens routed to the exact same experts as token 0
    x_alt = torch.randn_like(x_all) * 1.5
    x_alt[0].copy_(x_all[0])
    idx_alt = top_idx.clone()
    idx_alt[1:] = top_idx[0:1].expand(T_large - 1, k)
    y_alt = batch_invariant_grouped_moe_swiglu(
        x_alt, idx_alt, top_wts, gu_w, dn_w,
        gate_softcap=gate_softcap, up_softcap=up_softcap,
    )
    assert _bit_equal(y_alt[:1], y_solo), "Co-passenger shift flipped bits on token 0"

    # 3. Router slot permutation invariance
    perm_slots = torch.tensor([2, 0, 3, 1], device=dev)
    y_perm = batch_invariant_grouped_moe_swiglu(
        x_all[:1], top_idx[:1, perm_slots], top_wts[:1, perm_slots], gu_w, dn_w,
        gate_softcap=gate_softcap, up_softcap=up_softcap,
    )
    assert _bit_equal(y_perm, y_solo), "Router slot permutation flipped bits"

    # 4. Numerical reference check on token 0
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

    # 5. Unaligned +8B sliced `int32`/`float32` k=2 routing views after 16B-aligned warmup
    idx_k2 = torch.tensor([[0, 3], [1, 5], [2, 4], [0, 7]], dtype=torch.int32, device=dev)
    wts_k2 = torch.tensor([[0.6, 0.4], [0.7, 0.3], [0.5, 0.5], [0.8, 0.2]], dtype=torch.float32, device=dev)
    for presorted in (False, True):
        _ = batch_invariant_grouped_moe_swiglu(
            x_all[0:1], idx_k2[0:1], wts_k2[0:1], gu_w, dn_w,
            gate_softcap=gate_softcap, up_softcap=up_softcap, slots_presorted=presorted,
        )
        y_slice = batch_invariant_grouped_moe_swiglu(
            x_all[1:2], idx_k2[1:2], wts_k2[1:2], gu_w, dn_w,
            gate_softcap=gate_softcap, up_softcap=up_softcap, slots_presorted=presorted,
        )
        y_clone = batch_invariant_grouped_moe_swiglu(
            x_all[1:2].clone(), idx_k2[1:2].clone(), wts_k2[1:2].clone(), gu_w, dn_w,
            gate_softcap=gate_softcap, up_softcap=up_softcap, slots_presorted=presorted,
        )
        assert _bit_equal(y_slice, y_clone)


def test_patch_hf_moe_modules_3d_and_modulelist() -> None:
    """`patch_hf_moe_modules` patches 3D-weight Experts, Routers, and ModuleList MoE blocks (including `B > E` and tied standalone scores)."""
    dev = _device()
    torch.manual_seed(77)
    E, k, D, I_dim = 4, 2, 64, 32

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
    assert info1 == {"patched_experts": 1, "patched_routers": 1, "patched_modulelist_blocks": 1}
    assert patch_hf_moe_modules(model) == {"patched_experts": 0, "patched_routers": 0, "patched_modulelist_blocks": 0}

    # Test with B=6 > E=4 across both 2D token-flattened and 3D [B, S, D] inputs
    B, S = 6, 3
    x_3d = torch.randn((B, S, D), dtype=torch.bfloat16, device=dev) * 0.2
    x_flat = x_3d.view(B * S, D)
    with set_batch_invariant_mode(True):
        _, w_full, idx_full = model.router(x_flat)
        _, w_solo, idx_solo = model.router(x_flat[:1])
        assert torch.equal(idx_full[:1], idx_solo)
        assert _bit_equal(w_full[:1], w_solo)
        assert torch.all(idx_full[:, 0] <= idx_full[:, 1])

        y_ink_3d = model.inkling_experts(x_3d, idx_full, w_full)
        y_ink_solo = model.inkling_experts(x_3d[:1, :1], idx_solo, w_solo)
        assert y_ink_3d.shape == (B, S, D)
        assert _bit_equal(y_ink_3d[:1, :1], y_ink_solo)

        y_ml_full = model.ml_moe(x_3d)
        y_ml_solo = model.ml_moe(x_3d[:1])
        assert _bit_equal(y_ml_full[:1], y_ml_solo)

    # Standalone execution outside `set_batch_invariant_mode` with tied BF16 router scores (`B=1` vs `B=16`)
    E_tied = 8

    class _TiedRouter(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.top_k = k
            self.num_experts = E_tied
            self.hidden_dim = D
            w = torch.full((E_tied, D), -1.0, dtype=torch.float32, device=dev)
            shared_hi = torch.ones((D,), dtype=torch.float32, device=dev) * 0.25
            for eid in (1, 4, 6, 7):
                w[eid].copy_(shared_hi)
            self.weight = nn.Parameter(w)
            self.score_fn = F.softmax
            self.routed_scaling_factor = 1.5
            self.register_buffer("e_score_correction_bias", torch.zeros(E_tied, dtype=torch.float32, device=dev))

        def forward(self, hidden_states: torch.Tensor):
            raise AssertionError("Unpatched router should not run")

    class _TiedSparseMoeBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.top_k = k
            self.norm_topk_prob = True
            self.gate = nn.Linear(D, E_tied, bias=False, dtype=torch.bfloat16, device=dev)
            with torch.no_grad():
                self.gate.weight.fill_(-0.5)
                hi = torch.ones((D,), dtype=torch.bfloat16, device=dev) * 0.125
                for eid in (2, 5, 6, 7):
                    self.gate.weight[eid].copy_(hi)
            self.experts = nn.ModuleList([_MockExpertMLP(D, I_dim, dev) for _ in range(E_tied)])

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            raise AssertionError("Unpatched MoE should not run")

    class _TiedModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.router = _TiedRouter()
            self.moe = _TiedSparseMoeBlock()

    tied_model = _TiedModel()
    patch_hf_moe_modules(tied_model)
    assert not is_batch_invariant_mode_enabled()
    x16 = torch.abs(torch.randn((16, D), dtype=torch.bfloat16, device=dev)) + 0.1

    _, w16, idx16 = tied_model.router(x16)
    _, w1, idx1 = tied_model.router(x16[:1])
    expected_r = torch.tensor([[1, 4]], dtype=idx1.dtype, device=dev)
    assert torch.equal(idx1, expected_r)
    assert torch.equal(idx16, expected_r.expand(16, k))
    assert _bit_equal(w16[:1], w1)
    assert _bit_equal(tied_model.moe(x16.unsqueeze(1))[:1], tied_model.moe(x16[:1].unsqueeze(1)))


# ==============================================================================
# 2. Causal Conv1d & GatedDeltaNet `T=1` Decode vs `T=L` Prefill Parity
# ==============================================================================


@pytest.mark.parametrize("activation", [None, "silu"])
@pytest.mark.parametrize("kernel_size", [4, 7])
def test_causal_conv1d_batch_and_chunk_invariance_and_initial_state(
    activation: str | None, kernel_size: int
) -> None:
    """`batch_invariant_causal_conv1d` must match T=1 cached decode == T=L prefill, B=1 == B=6, and transposed views."""
    dev = _device()
    torch.manual_seed(101)
    B, C, L = 6, 96, 13

    x = torch.randn((B, C, L), dtype=torch.bfloat16, device=dev) * 0.3
    w = torch.randn((C, kernel_size), dtype=torch.bfloat16, device=dev) * 0.2
    bias = torch.randn((C,), dtype=torch.bfloat16, device=dev) * 0.05

    y_prefill, st_prefill = batch_invariant_causal_conv1d(
        x, w, bias, initial_state=None, output_final_state=True, activation=activation,
    )
    y_b1 = batch_invariant_causal_conv1d(x[:1], w, bias, activation=activation)
    assert _bit_equal(y_b1, y_prefill[:1])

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

    ref = F.conv1d(x.float(), w.float().unsqueeze(1), bias.float(), padding=kernel_size - 1, groups=C)[:, :, :L]
    if activation == "silu":
        ref = F.silu(ref)
    assert torch.allclose(y_prefill.float(), ref, atol=2e-2, rtol=2e-2)

    # Transposed `(B, 1, C).transpose(1, 2)` view (`is_contiguous() == True`, `stride(2) == C != 1`) after L=13 warmup
    x_trans = torch.randn((B, 1, C), dtype=torch.bfloat16, device=dev).mul_(0.3).transpose(1, 2)
    assert x_trans.is_contiguous() and x_trans.stride(2) == C
    st_trans = torch.randn((B, 1, C), dtype=torch.bfloat16, device=dev).transpose(1, 2)
    y_tr = batch_invariant_causal_conv1d(x_trans, w, bias, initial_state=st_trans, activation=activation)
    y_tr_ref = batch_invariant_causal_conv1d(
        x_trans.clone(memory_format=torch.contiguous_format),
        w,
        bias,
        initial_state=st_trans.clone(memory_format=torch.contiguous_format),
        activation=activation,
    )
    assert _bit_equal(y_tr, y_tr_ref)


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

    out_prefill_nocache, s_none = batch_invariant_gated_deltanet(
        q, k, v, g, beta,
        initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=use_qk_l2norm,
    )
    assert s_none is None

    out_prefill_cache, s_prefill = batch_invariant_gated_deltanet(
        q, k, v, g, beta,
        initial_state=None, output_final_state=True, use_qk_l2norm_in_kernel=use_qk_l2norm,
    )
    assert s_prefill is not None
    assert _bit_equal(out_prefill_nocache, out_prefill_cache), "use_cache=False vs True flipped prefill bits"

    out_b1, _ = batch_invariant_gated_deltanet(
        q[:1], k[:1], v[:1], g[:1], beta[:1],
        initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=use_qk_l2norm,
    )
    assert _bit_equal(out_b1, out_prefill_nocache[:1]), "B=1 vs B=4 flipped GatedDeltaNet bits"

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
# 3. Hybrid Patcher, Attention Interface & Attention Residual Tests
# ==============================================================================


def test_patch_hf_hybrid_modules_and_attention_interface() -> None:
    """`patch_hf_hybrid_modules` & `batch_invariant_hf_attention_forward` preserve 0-bit parity across prefill/decode, masks, and sinks."""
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
            B_c, C_c, T_c = x.shape
            if T_c >= conv_kernel_size:
                st = x[:, :, -conv_kernel_size:].clone()
            else:
                pad = torch.zeros((B_c, C_c, conv_kernel_size - T_c), dtype=x.dtype, device=x.device)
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

    class _MockRMSNormGated(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16, device=dev))
            self.eps = 1e-6

        def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
            normed = batch_invariant_rmsnorm(x, (x.shape[-1],), self.weight, self.eps)
            return (normed.float() * F.silu(z.float())).to(x.dtype)

    class Qwen3_5GatedDeltaNet(nn.Module):
        def __init__(self, hidden_size: int = 64) -> None:
            super().__init__()
            self.layer_idx = 1
            self.head_k_dim = 32
            self.head_v_dim = 16
            self.key_dim = 64
            self.value_dim = 64
            self.conv_kernel_size = 4
            self.activation = "silu"
            conv_dim = 2 * self.key_dim + self.value_dim
            self.in_proj_qkv = nn.Linear(hidden_size, conv_dim, bias=False, dtype=torch.bfloat16, device=dev)
            self.in_proj_z = nn.Linear(hidden_size, self.value_dim, bias=False, dtype=torch.bfloat16, device=dev)
            self.in_proj_b = nn.Linear(hidden_size, 4, bias=False, dtype=torch.bfloat16, device=dev)
            self.in_proj_a = nn.Linear(hidden_size, 4, bias=False, dtype=torch.bfloat16, device=dev)
            self.conv1d = nn.Conv1d(
                conv_dim, conv_dim, kernel_size=4, groups=conv_dim, padding=3,
                bias=False, dtype=torch.bfloat16, device=dev,
            )
            self.A_log = nn.Parameter(torch.zeros(4, dtype=torch.float32, device=dev))
            self.dt_bias = nn.Parameter(torch.zeros(4, dtype=torch.float32, device=dev))
            self.norm = _MockRMSNormGated(self.head_v_dim)
            self.out_proj = nn.Linear(self.value_dim, hidden_size, bias=False, dtype=torch.bfloat16, device=dev)

        def forward(self, *args, **kwargs):
            raise AssertionError("Unpatched Qwen3_5GatedDeltaNet should not be called")

    class _MockModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.sconv = Inkling2LoopShortConvolution(64, 4)
            self.gdn = Qwen3_5GatedDeltaNet(64)

    model = _MockModel()
    res1 = patch_hf_hybrid_modules(model)
    assert res1["patched_short_conv"] == 1 and res1["patched_gated_deltanet"] == 1
    res2 = patch_hf_hybrid_modules(model)
    assert res2["patched_short_conv"] == 0 and res2["patched_gated_deltanet"] == 0

    x = torch.randn((2, 9, 64), dtype=torch.bfloat16, device=dev) * 0.3
    with set_batch_invariant_mode(True):
        y_full = model.sconv(x, cache=None)
        cache = _DummyCache()
        y_pref = model.sconv(x[:, :5], cache=cache)
        step_ys = [y_pref, *(model.sconv(x[:, t : t + 1], cache=cache) for t in range(5, 9))]
        assert _bit_equal(torch.cat(step_ys, dim=1), y_full)

        gdn_full = model.gdn(x, cache=None)
        gdn_b1 = model.gdn(x[:1], cache=None)
        assert _bit_equal(gdn_full[:1], gdn_b1)
        gdn_pref = model.gdn(x[:, :5], cache=cache)
        gdn_steps = [gdn_pref, *(model.gdn(x[:, t : t + 1], cache=cache) for t in range(5, 9))]
        assert _bit_equal(torch.cat(gdn_steps, dim=1), gdn_full)

    # `batch_invariant_hf_attention_forward`: standard causal GQA, multi-page decode, 4D masks, and sinks
    attn_mod = _MockCausalAttn(num_key_value_groups=4).eval()
    q = torch.randn((4, 8, 6, 64), dtype=torch.bfloat16, device=dev) * 0.3
    k_t = torch.randn((4, 2, 16, 64), dtype=torch.bfloat16, device=dev) * 0.3
    v_t = torch.randn((4, 2, 16, 64), dtype=torch.bfloat16, device=dev) * 0.3
    scale = 1.0 / math.sqrt(64)

    with set_batch_invariant_mode(True):
        o_b4, _ = batch_invariant_hf_attention_forward(attn_mod, q, k_t, v_t, None, scaling=scale)
        o_b1, _ = batch_invariant_hf_attention_forward(attn_mod, q[:1], k_t[:1], v_t[:1], None, scaling=scale)
        assert _bit_equal(o_b4[:1], o_b1)

        # Multi-page `T_kv = 145 > 64`: `S = 1` growing-KV decode == `S = 145` single-pass prefill
        q_long = (torch.randn((2, 8, 145, 64), dtype=torch.bfloat16, device=dev) * 0.2).contiguous()
        k_long = (torch.randn((2, 2, 145, 64), dtype=torch.bfloat16, device=dev) * 0.2).contiguous()
        v_long = (torch.randn((2, 2, 145, 64), dtype=torch.bfloat16, device=dev) * 0.2).contiguous()
        o_prefill, _ = batch_invariant_hf_attention_forward(attn_mod, q_long, k_long, v_long, None, scaling=scale)
        for step_t in (0, 63, 64, 95, 128, 144):
            o_dec_t, _ = batch_invariant_hf_attention_forward(
                attn_mod,
                q_long[:1, :, step_t : step_t + 1, :],
                k_long[:1, :, : step_t + 1, :],
                v_long[:1, :, : step_t + 1, :],
                None,
                scaling=scale,
            )
            assert _bit_equal(o_dec_t[:, 0], o_prefill[:1, step_t]), f"Multi-page prefill != decode at t={step_t}"

        # 4D left-padding + causal mask at B=1 vs B=4
        S, T_kv = 6, 16
        mask_4d = torch.zeros((4, 1, S, T_kv), dtype=torch.float32, device=dev)
        for si in range(S):
            mask_4d[:, :, si, (T_kv - S) + si + 1 :] = -1e38
        mask_4d[0, :, :, :3] = -1e38
        out_m4, _ = batch_invariant_hf_attention_forward(attn_mod, q, k_t, v_t, mask_4d, scaling=scale)
        out_m1, _ = batch_invariant_hf_attention_forward(attn_mod, q[:1], k_t[:1], v_t[:1], mask_4d[:1], scaling=scale)
        assert _bit_equal(out_m4[:1], out_m1)
        assert not _bit_equal(out_m1, o_b1)

        k_rep = k_t[:1].float().repeat_interleave(4, dim=1)
        v_rep = v_t[:1].float().repeat_interleave(4, dim=1)
        ref_m = torch.matmul(
            F.softmax(torch.matmul(q[:1].float(), k_rep.transpose(2, 3)) * scale + mask_4d[:1], dim=-1),
            v_rep,
        ).transpose(1, 2)
        assert torch.allclose(out_m1.float(), ref_m, atol=2e-2, rtol=2e-2)

        # Position bias + 4D sinks + causal mask, 1D sinks, and `sinks = -inf` (0 NaNs)
        pb = torch.randn((1, 8, S, T_kv), dtype=torch.float32, device=dev) * 0.1
        sk_4d = torch.randn((4, 8, S, 1), dtype=torch.float32, device=dev) * 0.1
        cmask = torch.zeros((1, 1, S, T_kv), dtype=torch.float32, device=dev)
        for qi in range(S):
            cmask[:, :, qi, (T_kv - S) + qi + 1 :] = -1e38
        o_s4, _ = batch_invariant_hf_attention_forward(
            attn_mod, q, k_t, v_t, cmask, scaling=scale, position_bias=pb, sinks=sk_4d,
        )
        o_s1, _ = batch_invariant_hf_attention_forward(
            attn_mod, q[:1], k_t[:1], v_t[:1], cmask, scaling=scale, position_bias=pb, sinks=sk_4d[:1],
        )
        assert _bit_equal(o_s4[:1], o_s1)

        sinks_1d = torch.linspace(-0.5, 0.5, 8, dtype=torch.float32, device=dev)
        out_sk4, _ = batch_invariant_hf_attention_forward(attn_mod, q, k_t, v_t, None, scaling=scale, sinks=sinks_1d)
        out_sk1, _ = batch_invariant_hf_attention_forward(
            attn_mod, q[:1], k_t[:1], v_t[:1], None, scaling=scale, sinks=sinks_1d
        )
        assert _bit_equal(out_sk4[:1], out_sk1)

        q_idx = torch.arange(T_kv - S, T_kv, device=dev)[:, None]
        k_idx = torch.arange(T_kv, device=dev)[None, :]
        logits_c = (torch.matmul(q[:1].float(), k_rep.transpose(2, 3)) * scale).masked_fill(
            ~(k_idx <= q_idx)[None, None, :, :], float("-inf")
        )
        probs_c = F.softmax(torch.cat([logits_c, sinks_1d.view(1, 8, 1, 1).expand(1, 8, S, 1)], dim=-1), dim=-1)[..., :-1]
        assert torch.allclose(out_sk1.float(), torch.matmul(probs_c, v_rep).transpose(1, 2), atol=2e-2, rtol=2e-2)

        sinks_neginf = torch.full((8,), float("-inf"), dtype=torch.float32, device=dev)
        out_ni4, _ = batch_invariant_hf_attention_forward(
            attn_mod, q, k_t, v_t, None, scaling=scale, sinks=sinks_neginf
        )
        out_ni1, _ = batch_invariant_hf_attention_forward(
            attn_mod, q[:1], k_t[:1], v_t[:1], None, scaling=scale, sinks=sinks_neginf
        )
        assert not torch.isnan(out_ni4).any()
        assert _bit_equal(out_ni4[:1], out_ni1)
        ref_nosink = torch.matmul(F.softmax(logits_c, dim=-1), v_rep).transpose(1, 2)
        assert torch.allclose(out_ni1.float(), ref_nosink, atol=2e-2, rtol=2e-2)

        out_eager_b2, _ = batch_invariant_hf_attention_forward(
            attn_mod, q[:2].float(), k_t[:2].float(), v_t[:2].float(), None, scaling=scale
        )
        out_eager_b1, _ = batch_invariant_hf_attention_forward(
            attn_mod, q[:1].float(), k_t[:1].float(), v_t[:1].float(), None, scaling=scale
        )
        assert _bit_equal(out_eager_b2[:1], out_eager_b1)
        assert torch.allclose(out_eager_b1, ref_nosink, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="fused sinks/position-bias kernel is CUDA-only")
def test_sliding_window_sinks_attention_is_length_and_decode_invariant() -> None:
    """Sliding-window layers (`Inkling2LoopSlidingAttention`): outputs on shared positions do not depend on
    sequence length, and `S = 1` decode over the HF-trimmed last-`W` keys equals the prefill row, past `T > W`."""
    dev = _device()
    torch.manual_seed(404)
    attn_mod = _MockCausalAttn(num_key_value_groups=4).eval()
    H_q, H_kv, D, T, W = 8, 2, 64, 45, 16
    scale = 1.0 / math.sqrt(D)
    q = (torch.randn((1, H_q, T, D), dtype=torch.bfloat16, device=dev) * 0.4).contiguous()
    k = (torch.randn((1, H_kv, T, D), dtype=torch.bfloat16, device=dev) * 0.4).contiguous()
    v = (torch.randn((1, H_kv, T, D), dtype=torch.bfloat16, device=dev) * 0.4).contiguous()
    pb = torch.randn((1, H_q, T, T), dtype=torch.float32, device=dev) * 0.2
    sk = torch.randn((1, H_q, T, 1), dtype=torch.float32, device=dev) * 0.2

    def attn(lo: int, hi: int, q_lo: int) -> torch.Tensor:
        out, _ = batch_invariant_hf_attention_forward(
            attn_mod, q[:, :, q_lo:hi], k[:, :, lo:hi], v[:, :, lo:hi], None, scaling=scale,
            position_bias=pb[:, :, q_lo:hi, lo:hi], sinks=sk[:, :, q_lo:hi], sliding_window=W,
        )
        return out

    with set_batch_invariant_mode(True):
        full = attn(0, T, 0)
        for P in (3, W - 1, W, W + 1, 29, 31, 40):
            assert _bit_equal(attn(0, P, 0), full[:, :P]), f"prefill depends on length at P={P}"
        for t in (0, W - 2, W - 1, W, 30, T - 1):
            lo = max(0, t - W + 1)  # DynamicSlidingWindowLayer keeps the last W - 1 keys plus the new one
            assert _bit_equal(attn(lo, t + 1, t)[:, 0], full[:, t]), f"decode != prefill at t={t}"

    k_rep = k.float().repeat_interleave(H_q // H_kv, dim=1)
    v_rep = v.float().repeat_interleave(H_q // H_kv, dim=1)
    qi = torch.arange(T, device=dev)[:, None]
    ki = torch.arange(T, device=dev)[None, :]
    visible = (ki <= qi) & (ki > qi - W)
    logits = (torch.matmul(q.float(), k_rep.transpose(2, 3)) * scale + pb).masked_fill(~visible, float("-inf"))
    probs = F.softmax(torch.cat([logits, sk], dim=-1), dim=-1)[..., :-1]
    ref = torch.matmul(probs, v_rep).transpose(1, 2)
    assert torch.allclose(full.float(), ref, atol=2e-2, rtol=2e-2)


def test_inkling_l2clip_patch_is_row_count_invariant() -> None:
    """Patched `Inkling2LoopL2Clip` / `Inkling2LoopScaledL2Clip`: a head vector clips to the same bits whether it
    is normalized alone (1-token decode) or alongside 49 other tokens (prefill), and stays close to HF."""
    dev = _device()
    torch.manual_seed(505)

    class Inkling2LoopL2Clip(nn.Module):
        def __init__(self, threshold: float) -> None:
            super().__init__()
            self.threshold = threshold

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            h = hidden_states.float()
            norm = torch.linalg.vector_norm(h, dim=-1, keepdim=True)
            return (h * (self.threshold / (norm + 1e-6)).clamp(max=1.0)).to(hidden_states.dtype)

    class Inkling2LoopScaledL2Clip(Inkling2LoopL2Clip):
        def __init__(self, threshold: float, heads: int, dim: int) -> None:
            super().__init__(threshold)
            self.scale = nn.Parameter(torch.rand(heads, dim, device=dev) + 0.5)

        def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor | None = None) -> torch.Tensor:
            return super().forward(hidden_states.float() * self.scale.float())

    model = nn.ModuleDict({"clip": Inkling2LoopL2Clip(4.0), "scaled": Inkling2LoopScaledL2Clip(4.0, 8, 128)})
    x = torch.randn((1, 50, 8, 128), dtype=torch.bfloat16, device=dev) * 0.6
    refs = {k: m(x) for k, m in model.items()}
    assert patch_hf_hybrid_modules(model)["patched_l2_clip"] == 2
    for name, mod in model.items():
        full = mod(x)
        for t in (0, 17, 49):
            assert _bit_equal(mod(x[:, t : t + 1]), full[:, t : t + 1]), f"{name} depends on row count at t={t}"
        assert torch.allclose(full.float(), refs[name].float(), atol=1e-2, rtol=1e-2)


def test_attn_res_two_phase_and_block_interleave() -> None:
    """Fused Attention Residual kernel (`batch_invariant_attn_res`) & Inkling module patcher: 0-bit B/S invariance + FP32 accuracy."""
    dev = _device()
    torch.manual_seed(505)
    B, S, D = 8, 7, 2304

    # 1. Fused Attention Residual (N_b=0 edge case + N_b=5 general case, M_q=1 and M_q=4)
    for N_b, M_q in ((0, 1), (5, 4)):
        blk = (torch.randn((B, S, N_b, D), dtype=torch.float32) * 0.4).to(torch.bfloat16).to(dev)
        part = (torch.randn((B, S, D), dtype=torch.float32) * 0.4).to(torch.bfloat16).to(dev)
        q = (torch.randn((M_q, D), dtype=torch.float32) * 0.3).to(dev)

        o_full = batch_invariant_attn_res(blk, part, q, eps=1e-6)
        o_b1 = batch_invariant_attn_res(blk[:1, :1], part[:1, :1], q, eps=1e-6)
        assert o_full.shape == (B, S, M_q, D) and o_full.dtype == torch.float32
        assert _bit_equal(o_full[:1, :1], o_b1), f"AttnRes (N_b={N_b}, M_q={M_q}) flipped across (B, S)"

        stacked = torch.cat([blk[:1, :1], part[:1, :1].unsqueeze(-2)], dim=-2).float()
        stacked = stacked * torch.rsqrt((stacked * stacked).mean(dim=-1, keepdim=True) + 1e-6)
        scores = torch.matmul(q.view(1, 1, M_q, D), stacked.transpose(-2, -1)) * (D**-0.5)
        probs = F.softmax(scores, dim=-1, dtype=torch.float32)
        ref = torch.matmul(probs, stacked)
        assert torch.allclose(o_b1, ref, atol=1e-5, rtol=1e-5)

    # 2. Sliced query view `q4[:1]` after `M_q = 4` warmup preserves 0-bit parity
    blk_s = torch.randn((2, 3, 2, 64), dtype=torch.bfloat16, device=dev) * 0.2
    part_s = torch.randn((2, 3, 64), dtype=torch.bfloat16, device=dev) * 0.2
    q4 = torch.randn((4, 64), dtype=torch.float32, device=dev)
    _ = batch_invariant_attn_res(blk_s, part_s, q4)
    q1_slice = q4[:1]
    assert _bit_equal(
        batch_invariant_attn_res(blk_s, part_s, q1_slice),
        batch_invariant_attn_res(blk_s, part_s, q1_slice.clone()),
    )

    # 3. Module patching idempotency and execution for Inkling2Loop RMSNorm & AttentionResidual
    w = (torch.randn((D,), dtype=torch.float32) * 0.2 + 1.0).to(torch.bfloat16).to(dev)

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
    assert _bit_equal(c.rn(part)[:1, :1], c.rn(part[:1, :1]))
    tup = c.blk(blk, part)
    assert isinstance(tup, tuple) and len(tup) == 2 and tup[0].shape == (2, 3, D)
    m_out = c.msg(blk, part, 1)
    assert m_out.shape == (2, 3, 4, D)


def test_autograd_backward_across_moe_and_hybrid_ops() -> None:
    """
    `loss.backward()` must compute finite, non-zero gradients through:
      - `batch_invariant_grouped_moe_swiglu`
      - `batch_invariant_causal_conv1d`
      - `batch_invariant_hf_attention_forward` (including `module.eval()`)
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

    # 3. HF Attention autograd (standard causal AND eval-mode sinks+position_bias)
    eval_mod = _MockCausalAttn(num_key_value_groups=2).eval()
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

    # 4. GatedDeltaNet & AttnRes autograd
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

    _, w_pre, i_pre = model.router(x2)
    y_exp_pre = model.experts(x2, i_pre, w_pre)
    y_ml_pre = model.ml_moe(x3)
    y_rn_pre = model.rn(x3)
    y_sc_pre = model.sconv(x3)
    assert (model.router.orig_calls, model.experts.orig_calls, model.ml_moe.orig_calls) == (1, 1, 1)
    assert (model.rn.orig_calls, model.sconv.orig_calls) == (1, 1)

    moe_info = patch_hf_moe_modules(model)
    hyb_info = patch_hf_hybrid_modules(model)
    assert sum(moe_info.values()) == 3
    assert sum(hyb_info.values()) == 2

    _, w_pat, i_pat = model.router(x2)
    _ = model.experts(x2, i_pat, w_pat)
    _ = model.ml_moe(x3)
    _ = model.rn(x3)
    _ = model.sconv(x3, cache=None)
    assert (model.router.orig_calls, model.experts.orig_calls, model.ml_moe.orig_calls) == (1, 1, 1)
    assert (model.rn.orig_calls, model.sconv.orig_calls) == (1, 1)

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

    assert sum(patch_hf_moe_modules(model).values()) == 3
    assert sum(patch_hf_hybrid_modules(model).values()) == 2
