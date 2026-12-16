"""
End-to-end behavioral tests for Zero-Overhead `KL = 0` Multi-Head Latent Attention (`mla.py`).

Tests observable contracts end-to-end through the public API:
  1. Bitwise invariance across batch sizes, `1`-token KV-cached decode vs. full causal prefill,
     dynamic vs. static KV cache capacity across multiple `S_split` boundaries, and agreement
     with an independent FP64 uncompressed MLA oracle.
  2. `AsymmetricMLAFn` gradient cosine similarity `>= 0.9999` vs. exact FP64 differentiation
     across all 6 inputs (`q_nope, q_rope, c_kv, k_rope, w_uk, w_uv`) including asymmetric
     `d_qk != d_v`.
  3. Real `torch.utils.checkpoint(..., use_reentrant=False)` reproduction of `CheckpointError`
     on a 256-expert Top-8 MoE + MLA block without `MoETopKReplayTape` vs. 0 errors, exact
     `8 B/tok/layer` replay footprint, bitwise primal parity, and `>= 0.9999` gradient cosine
     with `MLAPrimalCacheTape` + `MoETopKReplayTape` + `AsymmetricMLAFn`.
  4. End-to-end autoregressive KV-cached decode sampler -> checkpointed asymmetric trainer
     GRPO step verifying `KL(sampler || trainer) == 0.0` bitwise (`0` FP32 logprob flips).
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import CheckpointError, checkpoint

from fleet_invariant_ops.mla import (
    AsymmetricMLAFn,
    MLAPrimalCacheTape,
    MoETopKReplayTape,
    asymmetric_linear,
    asymmetric_log_softmax,
    asymmetric_mla_attention,
    can_use_flash_mla_cuda,
    get_mla_dispatch_plan,
    mla_absorbed_forward,
)
from fleet_invariant_ops.ops import batch_invariant_linear
from fleet_invariant_ops.reductions import batch_invariant_log_softmax, batch_invariant_rmsnorm


def _fp64_uncompressed_mla_oracle(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    c_kv: torch.Tensor,
    k_rope: torch.Tensor,
    w_uk: torch.Tensor,
    w_uv: torch.Tensor,
    *,
    is_causal: bool = True,
    sm_scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent exact FP64 uncompressed MLA oracle (`F_2`)."""
    B, S_q, H, d_nope = q_nope.shape
    S_kv = c_kv.shape[1]
    d_rope = q_rope.shape[-1]
    scale = (1.0 / math.sqrt(d_nope + d_rope)) if sm_scale is None else sm_scale

    qn = q_nope.to(torch.float64)
    qr = q_rope.to(torch.float64)
    ck = c_kv.to(torch.float64)
    kr = k_rope.to(torch.float64)
    wuk = w_uk.to(torch.float64)
    wuv = w_uv.to(torch.float64)

    k_nope = torch.einsum("bsd,hnd->bshn", ck, wuk)
    v = torch.einsum("bsd,hvd->bshv", ck, wuv)
    q = torch.cat([qn, qr], dim=-1).transpose(1, 2)  # [B, H, S_q, d_qk]
    k = torch.cat([k_nope, kr.unsqueeze(2).expand(B, S_kv, H, d_rope)], dim=-1).transpose(1, 2)
    v_bhsd = v.transpose(1, 2)

    scores = torch.matmul(q, k.transpose(-1, -2)) * scale
    if is_causal:
        start_pos = S_kv - S_q
        qp = torch.arange(start_pos, start_pos + S_q, device=q.device)
        kp = torch.arange(S_kv, device=q.device)
        mask = kp[None, :] <= qp[:, None]
        scores = scores.masked_fill(~mask[None, None, :, :], float("-inf"))

    lse = torch.logsumexp(scores, dim=-1)  # [B, H, S_q]
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, v_bhsd).transpose(1, 2)  # [B, S_q, H, d_v]
    return out, lse


def _bf16_bit_flips(a: torch.Tensor, b: torch.Tensor) -> int:
    return int((a.contiguous().view(torch.uint16) != b.contiguous().view(torch.uint16)).sum().item())


def _fp32_bit_flips(a: torch.Tensor, b: torch.Tensor) -> int:
    return int((a.contiguous().view(torch.uint32) != b.contiguous().view(torch.uint32)).sum().item())


def _cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().to(torch.float64).reshape(-1)
    bf = b.detach().to(torch.float64).reshape(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


@pytest.mark.parametrize(
    ("S", "s_split"),
    [
        (192, 64),   # 3 splits (non-power-of-2 split count -> exercises binary tree + empty identity)
        (256, 128),  # 2 splits (exact power-of-2)
        (160, 64),   # 3 splits with partial tail page (160 % 64 == 32)
    ],
)
def test_mla_batch_and_decode_prefill_bitwise_invariance(S: int, s_split: int) -> None:
    """Batch invariance (B=1 vs B=4), 1-token dynamic & static cached decode == full prefill, and FP64 accuracy."""
    torch.manual_seed(42 + S)
    B, H, d_nope, d_rope, d_c, d_v = 4, 8, 32, 16, 64, 32
    scale_in = 0.25

    q_nope = (torch.randn(B, S, H, d_nope) * scale_in).to(torch.bfloat16)
    q_rope = (torch.randn(B, S, H, d_rope) * scale_in).to(torch.bfloat16)
    c_kv = (torch.randn(B, S, d_c) * scale_in).to(torch.bfloat16)
    k_rope = (torch.randn(B, S, d_rope) * scale_in).to(torch.bfloat16)
    w_uk = (torch.randn(H, d_nope, d_c) * (1.0 / math.sqrt(d_c))).to(torch.bfloat16)
    w_uv = (torch.randn(H, d_v, d_c) * (1.0 / math.sqrt(d_c))).to(torch.bfloat16)

    # Full batched causal prefill
    o_full, lse_full = mla_absorbed_forward(
        q_nope, q_rope, c_kv, k_rope, w_uk, w_uv, s_split=s_split, is_causal=True
    )

    # 1. Batch invariance: B=1 slices must match B=4 bit-for-bit
    for b_idx in (0, 2):
        o_b1, lse_b1 = mla_absorbed_forward(
            q_nope[b_idx : b_idx + 1],
            q_rope[b_idx : b_idx + 1],
            c_kv[b_idx : b_idx + 1],
            k_rope[b_idx : b_idx + 1],
            w_uk,
            w_uv,
            s_split=s_split,
            is_causal=True,
        )
        assert _bf16_bit_flips(o_b1, o_full[b_idx : b_idx + 1]) == 0
        assert _fp32_bit_flips(lse_b1, lse_full[b_idx : b_idx + 1]) == 0

    # 2. 1-token cached decode (both dynamic S_kv = t+1 and static T_cap = S) == full prefill bit-for-bit
    probe_positions = sorted({0, 31, 63, 64, s_split - 1, s_split, S - 1})
    for t in probe_positions:
        q_pos_t = torch.tensor([t], dtype=torch.int32)
        # Dynamic KV cache length (t + 1 tokens)
        o_dyn, lse_dyn = mla_absorbed_forward(
            q_nope[:1, t : t + 1],
            q_rope[:1, t : t + 1],
            c_kv[:1, : t + 1],
            k_rope[:1, : t + 1],
            w_uk,
            w_uv,
            q_pos=q_pos_t,
            s_split=s_split,
            is_causal=True,
        )
        assert _bf16_bit_flips(o_dyn, o_full[:1, t : t + 1]) == 0, f"dynamic decode flip at t={t}"
        assert _fp32_bit_flips(lse_dyn, lse_full[:1, :, t : t + 1]) == 0, f"dynamic lse flip at t={t}"

        # Static pre-allocated KV cache capacity (full S tokens with future slots masked by q_pos=t)
        o_stat, lse_stat = mla_absorbed_forward(
            q_nope[:1, t : t + 1],
            q_rope[:1, t : t + 1],
            c_kv[:1],
            k_rope[:1],
            w_uk,
            w_uv,
            q_pos=q_pos_t,
            s_split=s_split,
            is_causal=True,
        )
        assert _bf16_bit_flips(o_stat, o_full[:1, t : t + 1]) == 0, f"static decode flip at t={t}"
        assert _fp32_bit_flips(lse_stat, lse_full[:1, :, t : t + 1]) == 0, f"static lse flip at t={t}"

    # 3. Numerical agreement vs independent FP64 uncompressed MLA oracle
    o_ref, lse_ref = _fp64_uncompressed_mla_oracle(
        q_nope[:1], q_rope[:1], c_kv[:1], k_rope[:1], w_uk, w_uv, is_causal=True
    )
    assert _cosine_sim(o_full[:1], o_ref) >= 0.9999
    assert float((lse_full[:1].to(torch.float64) - lse_ref).abs().max().item()) < 5e-3


def test_asymmetric_mla_gradient_fidelity_vs_fp64_oracle() -> None:
    """AsymmetricMLAFn backward seeded by (O_abs, LSE_abs) achieves >= 0.9999 cosine vs FP64 exact gradients."""
    torch.manual_seed(123)
    B, S, H = 2, 192, 6
    d_nope, d_rope, d_c, d_v = 32, 16, 64, 24  # Intentionally asymmetric d_qk=48 != d_v=24
    s_split = 64  # 3 splits

    qn_base = (torch.randn(B, S, H, d_nope) * 0.3).to(torch.bfloat16)
    qr_base = (torch.randn(B, S, H, d_rope) * 0.3).to(torch.bfloat16)
    ck_base = (torch.randn(B, S, d_c) * 0.3).to(torch.bfloat16)
    kr_base = (torch.randn(B, S, d_rope) * 0.3).to(torch.bfloat16)
    wuk_base = (torch.randn(H, d_nope, d_c) * (1.0 / math.sqrt(d_c))).to(torch.bfloat16)
    wuv_base = (torch.randn(H, d_v, d_c) * (1.0 / math.sqrt(d_c))).to(torch.bfloat16)
    grad_target = torch.randn(B, S, H, d_v).to(torch.bfloat16)

    # Ours: AsymmetricMLAFn (absorbed primal forward + cached (O_abs, LSE_abs) uncompressed backward)
    qn = qn_base.clone().requires_grad_(True)
    qr = qr_base.clone().requires_grad_(True)
    ck = ck_base.clone().requires_grad_(True)
    kr = kr_base.clone().requires_grad_(True)
    wuk = wuk_base.clone().requires_grad_(True)
    wuv = wuv_base.clone().requires_grad_(True)

    o_asym = asymmetric_mla_attention(qn, qr, ck, kr, wuk, wuv, s_split=s_split, is_causal=True)
    o_primal, _ = mla_absorbed_forward(qn_base, qr_base, ck_base, kr_base, wuk_base, wuv_base, s_split=s_split)
    assert _bf16_bit_flips(o_asym, o_primal) == 0

    loss_asym = (o_asym.float() * grad_target.float()).sum()
    loss_asym.backward()

    # Exact FP64 uncompressed oracle
    qn64 = qn_base.to(torch.float64).requires_grad_(True)
    qr64 = qr_base.to(torch.float64).requires_grad_(True)
    ck64 = ck_base.to(torch.float64).requires_grad_(True)
    kr64 = kr_base.to(torch.float64).requires_grad_(True)
    wuk64 = wuk_base.to(torch.float64).requires_grad_(True)
    wuv64 = wuv_base.to(torch.float64).requires_grad_(True)

    o64, _ = _fp64_uncompressed_mla_oracle(qn64, qr64, ck64, kr64, wuk64, wuv64, is_causal=True)
    (o64 * grad_target.to(torch.float64)).sum().backward()

    pairs = [
        ("dq_nope", qn.grad, qn64.grad),
        ("dq_rope", qr.grad, qr64.grad),
        ("dc_kv", ck.grad, ck64.grad),
        ("dk_rope", kr.grad, kr64.grad),
        ("dw_uk", wuk.grad, wuk64.grad),
        ("dw_uv", wuv.grad, wuv64.grad),
    ]
    for name, g_ours, g_ref in pairs:
        assert g_ours is not None and g_ref is not None, f"Missing grad for {name}"
        cos = _cosine_sim(g_ours, g_ref)
        assert cos >= 0.9999, f"{name} cosine={cos:.6f} < 0.9999"


class _MLAMoEBlock(nn.Module):
    """Minimal DeepSeek-V3-style MLA + Top-8-of-256 MoE transformer block."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_nope: int,
        d_rope: int,
        d_c: int,
        d_v: int,
        num_experts: int,
        top_k: int,
        d_ffn: int,
        layer_id: int = 0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_nope = d_nope
        self.d_rope = d_rope
        self.d_c = d_c
        self.d_v = d_v
        self.num_experts = num_experts
        self.top_k = top_k
        self.layer_id = layer_id

        s_in = 1.0 / math.sqrt(d_model)
        self.w_q_nope = nn.Parameter(torch.randn(num_heads * d_nope, d_model) * s_in)
        self.w_q_rope = nn.Parameter(torch.randn(num_heads * d_rope, d_model) * s_in)
        self.w_dkv = nn.Parameter(torch.randn(d_c, d_model) * s_in)
        self.w_kr = nn.Parameter(torch.randn(d_rope, d_model) * s_in)
        self.w_uk = nn.Parameter(torch.randn(num_heads, d_nope, d_c) * (1.0 / math.sqrt(d_c)))
        self.w_uv = nn.Parameter(torch.randn(num_heads, d_v, d_c) * (1.0 / math.sqrt(d_c)))
        self.w_o = nn.Parameter(torch.randn(d_model, num_heads * d_v) * (1.0 / math.sqrt(num_heads * d_v)))
        self.norm1 = nn.Parameter(torch.ones(d_model))
        self.norm2 = nn.Parameter(torch.ones(d_model))

        self.router = nn.Parameter(torch.randn(num_experts, d_model) * s_in)
        self.exp_w1 = nn.Parameter(torch.randn(num_experts, d_ffn, d_model) * s_in)
        self.exp_w2 = nn.Parameter(torch.randn(num_experts, d_model, d_ffn) * (1.0 / math.sqrt(d_ffn)))

    def _run_moe_sparse_dispatch(self, h: torch.Tensor, topk_idx: torch.Tensor, topk_w: torch.Tensor) -> torch.Tensor:
        """Per-expert dynamic-shape dispatch (`[N_e, d_model]`) matching real MoE kernels."""
        B, S, D = h.shape
        h_flat = h.reshape(B * S, D)
        idx_flat = topk_idx.reshape(B * S, self.top_k)
        w_flat = topk_w.reshape(B * S, self.top_k)
        out_flat = torch.zeros_like(h_flat)
        for e in range(self.num_experts):
            tok_mask = idx_flat == e
            if tok_mask.any():
                tok_ids, slot_ids = tok_mask.nonzero(as_tuple=True)
                x_e = h_flat.index_select(0, tok_ids)  # shape [N_e, D] depends on routing!
                y_e = F.linear(F.silu(F.linear(x_e, self.exp_w1[e])), self.exp_w2[e])
                w_e = w_flat[tok_ids, slot_ids].to(y_e.dtype).unsqueeze(-1)
                out_flat = out_flat.index_add(0, tok_ids, y_e * w_e)
        return out_flat.view(B, S, D)

    def forward(
        self,
        x: torch.Tensor,
        *,
        s_split: int = 64,
        cache_tape: MLAPrimalCacheTape | None = None,
        moe_tape: MoETopKReplayTape | None = None,
        simulate_broken_uncomp_recompute: dict[str, int] | None = None,
    ) -> torch.Tensor:
        B, S, _ = x.shape
        h1 = batch_invariant_rmsnorm(x, self.norm1)
        is_recompute = moe_tape.is_replaying(self.layer_id) if moe_tape is not None else False

        q_nope = asymmetric_linear(h1, self.w_q_nope, use_invariant_fwd=not is_recompute).view(
            B, S, self.num_heads, self.d_nope
        )
        q_rope = asymmetric_linear(h1, self.w_q_rope, use_invariant_fwd=not is_recompute).view(
            B, S, self.num_heads, self.d_rope
        )
        c_kv = asymmetric_linear(h1, self.w_dkv, use_invariant_fwd=not is_recompute)
        k_rope = asymmetric_linear(h1, self.w_kr, use_invariant_fwd=not is_recompute)

        if simulate_broken_uncomp_recompute is not None:
            call_idx = simulate_broken_uncomp_recompute["calls"]
            simulate_broken_uncomp_recompute["calls"] = call_idx + 1
            if call_idx == 0:
                # Primal pass: absorbed MLA
                o_attn = AsymmetricMLAFn.apply(
                    q_nope, q_rope, c_kv, k_rope, self.w_uk, self.w_uv,
                    None, s_split, True, None, False, None, self.layer_id,
                )
            else:
                # Broken recompute without cache/replay: uncompressed MLA alters BF16 ULPs -> routing flips!
                k_nope = torch.einsum("bsd,hnd->bshn", c_kv, self.w_uk)
                v = torch.einsum("bsd,hvd->bshv", c_kv, self.w_uv)
                q_f = torch.cat([q_nope, q_rope], dim=-1).transpose(1, 2)
                k_f = torch.cat([k_nope, k_rope.unsqueeze(2).expand(B, S, self.num_heads, self.d_rope)], dim=-1).transpose(1, 2)
                o_attn = F.scaled_dot_product_attention(q_f, k_f, v.transpose(1, 2), is_causal=True).transpose(1, 2)
        else:
            o_attn = asymmetric_mla_attention(
                q_nope, q_rope, c_kv, k_rope, self.w_uk, self.w_uv,
                s_split=s_split, is_causal=True, cache_tape=cache_tape, layer_id=self.layer_id,
            )

        o_proj = asymmetric_linear(
            o_attn.reshape(B, S, self.num_heads * self.d_v), self.w_o, use_invariant_fwd=not is_recompute
        )
        x_mid = x + o_proj

        h2 = batch_invariant_rmsnorm(x_mid, self.norm2)
        router_logits = asymmetric_linear(h2, self.router, use_invariant_fwd=not is_recompute)
        router_probs = F.softmax(router_logits.float(), dim=-1)

        if moe_tape is not None:
            topk_idx = moe_tape.record_or_replay(self.layer_id, router_logits, self.top_k)
        else:
            _, topk_idx = torch.topk(router_logits.detach(), k=self.top_k, dim=-1, sorted=True)

        topk_w = torch.gather(router_probs, dim=-1, index=topk_idx)
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)
        moe_out = self._run_moe_sparse_dispatch(h2, topk_idx, topk_w)
        return x_mid + moe_out


def test_checkpoint_moe_256_checkpoint_error_without_replay_vs_zero_errors_with_replay() -> None:
    """Reproduce CheckpointError on 256-expert Top-8 MoE without replay vs 0 errors + 8 B/tok/layer with replay."""
    torch.manual_seed(7)
    B, S, D = 1, 96, 64
    E, top_k = 256, 8

    block = _MLAMoEBlock(
        d_model=D, num_heads=4, d_nope=16, d_rope=8, d_c=32, d_v=16,
        num_experts=E, top_k=top_k, d_ffn=16, layer_id=0,
    ).to(torch.bfloat16)
    x = (torch.randn(B, S, D) * 0.5).to(torch.bfloat16).requires_grad_(True)

    # (a) Without MoETopKReplayTape: asymmetric primal vs uncompressed recompute trips CheckpointError
    state_calls = {"calls": 0}
    with pytest.raises(CheckpointError):
        y_broken = checkpoint(
            lambda inp: block(inp, s_split=64, simulate_broken_uncomp_recompute=state_calls),
            x,
            use_reentrant=False,
        )
        y_broken.float().sum().backward()

    # Clear any partial grads before testing the fixed path
    block.zero_grad(set_to_none=True)
    x_fixed = x.detach().clone().requires_grad_(True)

    # (b) With MLAPrimalCacheTape + MoETopKReplayTape: 0 CheckpointErrors, exact 8 B/tok/layer, bitwise primal parity
    cache_tape = MLAPrimalCacheTape(offload_to_host=False)
    moe_tape = MoETopKReplayTape(num_experts=E)

    y_ckpt = checkpoint(
        lambda inp: block(inp, s_split=64, cache_tape=cache_tape, moe_tape=moe_tape),
        x_fixed,
        use_reentrant=False,
    )
    # Compact uint8 storage: exactly 8 bytes/token/layer for E=256, top_k=8!
    assert moe_tape.nbytes() == B * S * top_k * 1

    # Bitwise identical to uncheckpointed primal forward
    with torch.no_grad():
        y_primal = block(x_fixed.detach(), s_split=64)
    assert _bf16_bit_flips(y_ckpt, y_primal) == 0

    grad_out = torch.randn_like(y_ckpt)
    (y_ckpt.float() * grad_out.float()).sum().backward()
    assert x_fixed.grad is not None and torch.isfinite(x_fixed.grad).all()
    for p_name, param in block.named_parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all(), f"Non-finite grad for {p_name}"

    # Verify optimizer step cleanly updates weights
    opt = torch.optim.SGD(block.parameters(), lr=1e-2)
    w_uk_before = block.w_uk.detach().clone()
    opt.step()
    assert not torch.equal(block.w_uk.detach(), w_uk_before)
    cache_tape.clear()
    moe_tape.clear()


def test_mla_multi_layer_rl_decode_to_trainer_kl_zero() -> None:
    """End-to-end 1-token KV-cached decode sampler -> checkpointed AsymmetricMLAFn trainer yields KL == 0.0."""
    torch.manual_seed(99)
    B, L_prompt, N_gen = 2, 16, 12
    S_tot = L_prompt + N_gen
    D, V_vocab = 64, 128
    H, d_nope, d_rope, d_c, d_v = 4, 16, 8, 32, 16
    s_split = 64

    embed = nn.Embedding(V_vocab, D).to(torch.bfloat16)
    lm_head = nn.Parameter((torch.randn(V_vocab, D) * (1.0 / math.sqrt(D))).to(torch.bfloat16))
    final_norm = nn.Parameter(torch.ones(D, dtype=torch.bfloat16))
    blocks = nn.ModuleList([
        _MLAMoEBlock(
            d_model=D, num_heads=H, d_nope=d_nope, d_rope=d_rope, d_c=d_c, d_v=d_v,
            num_experts=64, top_k=8, d_ffn=16, layer_id=i,
        ).to(torch.bfloat16)
        for i in range(2)
    ])

    prompt_ids = torch.randint(0, V_vocab, (B, L_prompt))

    # --- Sampler: prefill prompt + 1-token autoregressive KV-cached absorbed decode ---
    with torch.no_grad():
        c_caches = [torch.zeros(B, S_tot, d_c, dtype=torch.bfloat16) for _ in blocks]
        kr_caches = [torch.zeros(B, S_tot, d_rope, dtype=torch.bfloat16) for _ in blocks]

        def sampler_step(tok_ids: torch.Tensor, start_pos: int) -> torch.Tensor:
            cur_s = tok_ids.shape[1]
            h = embed(tok_ids)
            q_pos = torch.arange(start_pos, start_pos + cur_s, dtype=torch.int32)
            for li, blk in enumerate(blocks):
                h1 = batch_invariant_rmsnorm(h, blk.norm1)
                qn = batch_invariant_linear(h1, blk.w_q_nope).view(B, cur_s, H, d_nope)
                qr = batch_invariant_linear(h1, blk.w_q_rope).view(B, cur_s, H, d_rope)
                ck = batch_invariant_linear(h1, blk.w_dkv)
                kr = batch_invariant_linear(h1, blk.w_kr)
                c_caches[li][:, start_pos : start_pos + cur_s] = ck
                kr_caches[li][:, start_pos : start_pos + cur_s] = kr

                o_attn, _ = mla_absorbed_forward(
                    qn, qr,
                    c_caches[li][:, : start_pos + cur_s],
                    kr_caches[li][:, : start_pos + cur_s],
                    blk.w_uk, blk.w_uv,
                    q_pos=q_pos, s_split=s_split, is_causal=True,
                )
                x_mid = h + batch_invariant_linear(o_attn.reshape(B, cur_s, H * d_v), blk.w_o)
                h2 = batch_invariant_rmsnorm(x_mid, blk.norm2)
                r_logits = batch_invariant_linear(h2, blk.router)
                r_probs = F.softmax(r_logits.float(), dim=-1)
                _, topk_idx = torch.topk(r_logits, k=blk.top_k, dim=-1, sorted=True)
                topk_w = torch.gather(r_probs, dim=-1, index=topk_idx)
                topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)
                h = x_mid + blk._run_moe_sparse_dispatch(h2, topk_idx, topk_w)
            h_f = batch_invariant_rmsnorm(h, final_norm)
            logits = batch_invariant_linear(h_f, lm_head)
            return batch_invariant_log_softmax(logits.float(), dim=-1)

        lp_pref = sampler_step(prompt_ids, 0)
        next_tok = lp_pref[:, -1, :].argmax(dim=-1, keepdim=True)
        gen_toks = [next_tok]
        sampler_chosen_lps = [lp_pref[:, -1, :].gather(-1, next_tok)]
        for step in range(N_gen - 1):
            lp_dec = sampler_step(next_tok, L_prompt + step)
            next_tok = lp_dec[:, 0, :].argmax(dim=-1, keepdim=True)
            gen_toks.append(next_tok)
            sampler_chosen_lps.append(lp_dec[:, 0, :].gather(-1, next_tok))

    seq_ids = torch.cat([prompt_ids, *gen_toks], dim=1)  # [B, S_tot]
    sampler_lp_mat = torch.cat(sampler_chosen_lps, dim=1)  # [B, N_gen] FP32

    # --- Trainer: full-sequence checkpointed AsymmetricMLAFn + MoETopKReplayTape ---
    cache_tape = MLAPrimalCacheTape()
    moe_tape = MoETopKReplayTape(num_experts=64)
    h_tr = embed(seq_ids[:, :-1])
    for blk in blocks:
        h_tr = checkpoint(
            lambda inp, b=blk: b(inp, s_split=s_split, cache_tape=cache_tape, moe_tape=moe_tape),
            h_tr,
            use_reentrant=False,
        )
    h_tr_f = batch_invariant_rmsnorm(h_tr, final_norm)
    logits_tr = asymmetric_linear(h_tr_f, lm_head, use_invariant_fwd=True)
    lp_tr = asymmetric_log_softmax(logits_tr.float(), dim=-1)

    target_gen = seq_ids[:, L_prompt:]  # [B, N_gen]
    trainer_lp_mat = lp_tr[:, L_prompt - 1 :, :].gather(-1, target_gen.unsqueeze(-1)).squeeze(-1)

    # Strict bitwise KL == 0.0 verification (0 FP32 bit flips across all generated tokens!)
    assert _fp32_bit_flips(sampler_lp_mat, trainer_lp_mat) == 0
    kl_val = float((sampler_lp_mat - trainer_lp_mat).abs().max().item())
    assert kl_val == 0.0

    # Complete GRPO backward step cleanly with 0 CheckpointErrors
    advantages = torch.tensor([1.0, -1.0], dtype=torch.float32)[:, None]
    grpo_loss = -(advantages * trainer_lp_mat).mean()
    grpo_loss.backward()
    assert lm_head.grad is not None and torch.isfinite(lm_head.grad).all()
    assert blocks[0].w_uk.grad is not None and torch.isfinite(blocks[0].w_uk.grad).all()


def test_mla_public_input_validation() -> None:
    """Public error contracts on invalid split size, mismatched projection shapes, and invalid expert count."""
    qn = torch.randn(1, 8, 4, 16, dtype=torch.bfloat16)
    qr = torch.randn(1, 8, 4, 8, dtype=torch.bfloat16)
    ck = torch.randn(1, 8, 32, dtype=torch.bfloat16)
    kr = torch.randn(1, 8, 8, dtype=torch.bfloat16)
    wuk = torch.randn(4, 16, 32, dtype=torch.bfloat16)
    wuv = torch.randn(4, 16, 32, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="s_split"):
        mla_absorbed_forward(qn, qr, ck, kr, wuk, wuv, s_split=100)

    with pytest.raises(ValueError, match="w_uk"):
        mla_absorbed_forward(qn, qr, ck, kr, torch.randn(2, 16, 32, dtype=torch.bfloat16), wuv)

    with pytest.raises(ValueError, match="num_experts"):
        MoETopKReplayTape(num_experts=0)

    with pytest.raises(ValueError, match="backend"):
        mla_absorbed_forward(qn, qr, ck, kr, wuk, wuv, backend="unknown")

    with pytest.raises(ValueError, match="force_path"):
        mla_absorbed_forward(qn, qr, ck, kr, wuk, wuv, force_path="invalid")

    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="unavailable"):
            mla_absorbed_forward(qn, qr, ck, kr, wuk, wuv, backend="cuda")


def test_mla_occupancy_threshold_and_backend_fallback() -> None:
    """Verify occupancy-aware Split-KV threshold eliminates B=16 under-occupancy and cleanly routes backends."""
    # DeepSeek-V3 geometry on both H100 (sm_90, 132 SMs) and B200 (sm_100, 148 SMs)
    for sm_num, num_sms in ((90, 132), (100, 148)):
        for backend in ("auto", "cuda", "triton"):
            # B=1, 4, 8, 16 decode at S_kv=16384..32768 must stay on Path A Split-KV (eliminating B=16 dip)
            for b_dec in (1, 4, 8, 16):
                for s_kv in (16384, 32768):
                    plan = get_mla_dispatch_plan(
                        b_dec, 1, s_kv, 128, 512, 64,
                        s_split=2048, sm_num=sm_num, num_sms=num_sms, backend=backend,
                    )
                    assert plan["path"] == "splitkv", f"Expected splitkv for B={b_dec}, sm={sm_num}, {backend}: {plan}"
                    assert plan["backend"] == ("triton" if backend == "triton" else "cuda")

            # Causal prefill S=1024..16384 fills >= 2*num_sms -> Path B persistent in-kernel fold
            for s_pref in (1024, 4096, 16384):
                plan = get_mla_dispatch_plan(
                    1, s_pref, s_pref, 128, 512, 64,
                    s_split=2048, sm_num=sm_num, num_sms=num_sms, backend=backend,
                )
                assert plan["path"] == "inkernel", f"Expected inkernel for S={s_pref}, sm={sm_num}, {backend}: {plan}"

            # Single-split S_kv <= 2048 always executes direct in-kernel path
            plan_1sp = get_mla_dispatch_plan(
                1, 1, 2048, 128, 512, 64, s_split=2048, sm_num=sm_num, num_sms=num_sms, backend=backend
            )
            assert plan_1sp["path"] == "inkernel" and plan_1sp["n_splits"] == 1

    # Unsupported shapes or older SM architectures fall back to Triton cleanly under backend="auto"
    assert get_mla_dispatch_plan(1, 16, 4096, 8, 64, 32, sm_num=90, num_sms=132, backend="auto")["backend"] == "triton"
    assert get_mla_dispatch_plan(1, 16, 4096, 128, 512, 64, sm_num=80, num_sms=108, backend="auto")["backend"] == "triton"

    # End-to-end bitwise parity across auto / triton / splitkv / inkernel overrides
    torch.manual_seed(2026)
    qn = (torch.randn(2, 160, 4, 16) * 0.2).to(torch.bfloat16)
    qr = (torch.randn(2, 160, 4, 8) * 0.2).to(torch.bfloat16)
    ck = (torch.randn(2, 160, 32) * 0.2).to(torch.bfloat16)
    kr = (torch.randn(2, 160, 8) * 0.2).to(torch.bfloat16)
    wuk = (torch.randn(4, 16, 32) * 0.15).to(torch.bfloat16)
    wuv = (torch.randn(4, 16, 32) * 0.15).to(torch.bfloat16)

    o_auto, lse_auto = mla_absorbed_forward(qn, qr, ck, kr, wuk, wuv, s_split=64, backend="auto")
    o_tri, lse_tri = mla_absorbed_forward(qn, qr, ck, kr, wuk, wuv, s_split=64, backend="triton")
    o_sp, lse_sp = mla_absorbed_forward(qn, qr, ck, kr, wuk, wuv, s_split=64, force_path="splitkv")
    o_ik, lse_ik = mla_absorbed_forward(qn, qr, ck, kr, wuk, wuv, s_split=64, force_path="inkernel")
    for o_cmp, lse_cmp in ((o_tri, lse_tri), (o_sp, lse_sp), (o_ik, lse_ik)):
        assert _bf16_bit_flips(o_auto, o_cmp) == 0
        assert _fp32_bit_flips(lse_auto, lse_cmp) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for C++ vs Triton 0-ULP parity test")
def test_mla_cuda_cpp_vs_triton_zero_ulp_parity() -> None:
    """Verify C++ wgmma/tcgen05 backend matches Triton .rn backend bit-for-bit across shapes and paths."""
    dev = torch.device("cuda:0")
    torch.manual_seed(314)
    for H, d_nope, d_c, d_v, S, s_split in (
        (128, 128, 512, 128, 256, 128),  # DeepSeek-V3 head/latent dims across 2 splits
        (8, 64, 128, 64, 192, 64),       # Multi-Q packed H < BM across 3 splits
    ):
        qn = (torch.randn(1, S, H, d_nope, device=dev) * 0.2).to(torch.bfloat16)
        qr = (torch.randn(1, S, H, 64, device=dev) * 0.2).to(torch.bfloat16)
        ck = (torch.randn(1, S, d_c, device=dev) * 0.2).to(torch.bfloat16)
        kr = (torch.randn(1, S, 64, device=dev) * 0.2).to(torch.bfloat16)
        wuk = (torch.randn(H, d_nope, d_c, device=dev) * (1.0 / math.sqrt(d_c))).to(torch.bfloat16)
        wuv = (torch.randn(H, d_v, d_c, device=dev) * (1.0 / math.sqrt(d_c))).to(torch.bfloat16)

        if not can_use_flash_mla_cuda(torch.empty(1, S, H, d_c, dtype=torch.bfloat16, device=dev), qr, ck, kr, s_split):
            pytest.skip("C++ FlashMLA requires sm_90a or sm_100a with nvcc")

        for force_path in (None, "splitkv", "inkernel"):
            o_cu, lse_cu = mla_absorbed_forward(
                qn, qr, ck, kr, wuk, wuv, s_split=s_split, is_causal=True, force_path=force_path, backend="cuda"
            )
            o_tr, lse_tr = mla_absorbed_forward(
                qn, qr, ck, kr, wuk, wuv, s_split=s_split, is_causal=True, force_path=force_path, backend="triton"
            )
            assert _bf16_bit_flips(o_cu, o_tr) == 0
            assert _fp32_bit_flips(lse_cu, lse_tr) == 0

        # 1-token cached decode parity (C++ decode == Triton prefill)
        t_pos = S - 1
        qp = torch.tensor([t_pos], dtype=torch.int32, device=dev)
        o_dec_cu, lse_dec_cu = mla_absorbed_forward(
            qn[:, t_pos : t_pos + 1], qr[:, t_pos : t_pos + 1], ck, kr, wuk, wuv,
            q_pos=qp, s_split=s_split, is_causal=True, backend="cuda",
        )
        o_pref_tr, lse_pref_tr = mla_absorbed_forward(
            qn, qr, ck, kr, wuk, wuv, s_split=s_split, is_causal=True, backend="triton"
        )
        assert _bf16_bit_flips(o_dec_cu, o_pref_tr[:, t_pos : t_pos + 1]) == 0
        assert _fp32_bit_flips(lse_dec_cu, lse_pref_tr[:, :, t_pos : t_pos + 1]) == 0
