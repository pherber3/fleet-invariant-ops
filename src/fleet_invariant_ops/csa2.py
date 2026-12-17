"""
Deterministic CSA2 (DeepSeek-V4.1-Flash, arXiv:2609.19969) (`csa2.py`).

Implements exact bit-invariant (`KL = 0.0`, `H100 == B200`, `B=1 == B=4`) serving and
Class IV asymmetric taped RL training for DeepSeek-V4.1-Flash's 40-layer Compressed Sparse
Attention 2 (CSA2) + Causal Encoder-Decoder (CED) architecture:

1. **Exact 40-Layer V4.1-Flash Topology & 890 B/tok Global KV Budget:**
   - Layers `0..1`: Pure local SWA-128 (+ per-head learned attention sinks; 0 global KV, 0 tape).
   - Causal Encoder `2..19`: Three 6-layer blocks (`2..7`, `8..13`, `14..19`), each
     `1 Full + 5 Reuse` at sequence compression ratio `r = 2` (non-overlapping 2-token linear
     compressor, zero overlapping windows, zero absolute positional embeddings).
   - Causal Encoder-Decoder (CED) `20..39`: Layer `20` (`Full`, `r = 1`) projects the single
     shared Decoder global main KV + Indexer K from the Encoder's final hidden state `H_enc`
     (layer 19 output), followed by `21..23` (`3 Reuse`), and four `1 Reindex + 3 Reuse` blocks
     (`24..27`, `28..31`, `32..35`, `36..39`, all `r = 1`).
   - Shared-KV MQA (`k = v = c`, `d_c = 512 = 448 NoPE + 64 RoPE`, zero `W^{UK}/W^{UV}` split):
     eliminates MLA's 3.4x absorbed-vs-uncompressed forward FLOP gap because serving and
     training execute the exact same latent dimension `d_c`.
   - Software-exact IEEE bit-level Post-RoPE FP4 (`E2M1` + per-16 `E4M3` = 288 B/entry),
     MXFP4 (`E2M1` + per-32 `UE8M0` = 68 B/entry; 356 B/entry total -> `3*(356/2) + 356 = 890 B/tok`),
     and per-layer FP8 (`E4M3`) SWA KV quantization with strictly per-token row-strip scales
     (`pi_batch(S) = pi_seq(S) = {0}`, Proposition 1).

2. **Canonical Lexicographic Tie-Broken Top-K & Hierarchical Sparse Indexer (HSI):**
   - `canonical_topk_indices`: maps finite IEEE `float32` scores monotonically to signed `int64`
     order keys and packs `(score_key << 22) | ((max_pos - pos_idx) & 0x3FFFFF)` so every key
     is strictly unique (lexicographic `(score, -pos_idx)`), returning ascending valid indices
     invariant to batch size, sequence length, and GPU architecture.
   - `build_hsi_candidate_pool`: pads causal scores to multiples of `block_size=8` with `-inf`,
     takes per-block `amax`, forces the latest visible block to `+inf`, runs canonical Top-K
     over blocks, and expands to candidate pool `P_t` for Decoder `Reindex` layers.

3. **Combined Disjoint Global Top-K + Fresh Local SWA-W + Attention Sink Readout:**
   - Strictly disjoint boundary (zero double-counting): local SWA covers `[max(swa_min_pos, t - W + 1) .. t]`,
     while global main-KV covers strictly older causal entries (`2*m + 1 < t - W + 1` for `r = 2`
     Encoder blocks; `j < t - W + 1` for `r = 1` Decoder blocks).
   - Single fused `.rn`-sealed Triton kernel (`BLOCK_H <= 32, BLOCK_N = 64, BLOCK_DC <= 128`,
     warp-level `mma.sync.m16n8k16` on both H100 `sm_90` and B200 `sm_100a`, zero register
     spills) for canonical forward, paired with a Fused Stock Flash-CSA2 forward (`BLOCK_H=64`
     WGMMA/UMMA + `ex2.approx`) and a single fused Triton Flash-CSA2 backward seeded directly
     from `(O, LSE)` (zero `[S, K+W, D_c]` HBM gather materialization, zero second attention
     forward pass) under `asymmetric_checkpoint` + `DeterministicControlTape` (0 tape bytes on
     all 30 Reuse + 2 SWA layers).

4. **CED Prefill + Autoregressive Decode & Matched-Cut RL Learner (`KL = 0.0`):**
   - Prefix tokens `< t_cut = max(0, N_prompt - keep_tokens)` exit after Encoder layer 19
     (after projecting Decoder layer-20 global main KV + Indexer K from `H_enc`); only tail
     tokens `[t_cut .. N_prompt - 1]` warm Decoder per-layer SWA caches.
   - `forward_rl_rollout` records/replays the identical `t_cut` via `DeterministicControlTape`
     so batched single-pass RL training matches `ced_prefill` + 1-token `decode_step` bit-for-bit
     (`0` raw integer flips, `KL = 0.0`) across `B=1`, `B=4`, H100, and B200.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from ._prim_rn import HAS_TRITON, _next_pow2
from ._runtime_cache import get_dummy_f32 as _get_dummy_f32
from ._runtime_cache import get_q_pos_int32_slice as _get_q_pos_int32_slice
from ._runtime_cache import resolve_cuda_dev_idx
from ._runtime_cache import select_dc_chunking as _select_csa2_dc_chunking
from .asymmetric_general import (
    DeterministicControlTape,
    _pack_canonical_topk_keys,
    asymmetric_checkpoint,
    asymmetric_linear,
    asymmetric_log_softmax,
)
from .gemm import _is_stream_capturing
from .ops import (
    batch_invariant_linear,
    batch_invariant_log_softmax,
    batch_invariant_rmsnorm,
    batch_invariant_swiglu,
    is_batch_invariant_mode_enabled,
    set_batch_invariant_mode,
)
from .strahler_gemm import load_strahler_extension, strahler_butterfly_linear

if HAS_TRITON:
    import triton
    import triton.language as tl

    from ._prim_rn import (
        _exp_f32,
        _fadd_rn,
        _fdiv_rn,
        _fmul_rn,
        _fsub_rn,
        _log_f32,
        _reduce_sum_axis1_rn,
    )


LayerRole = Literal["pure_swa", "enc_full", "enc_reuse", "dec_full", "dec_reindex", "dec_reuse"]
ScaleScope = Literal["per_token", "per_batch"]
ExecutionMode = Literal["asymmetric", "symmetric_bi", "stock"]

_E2M1_LUT_F32: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_MAX_POS_MASK: int = 0x3FFFFF
_INVALID_SCORE_KEY: int = -(1 << 31)
_IDX_BIAS_SCALE: float = 0.125


# ==============================================================================
# 1. Topology Configuration & Exact 890 B/tok KV Byte-Budget Verification
# ==============================================================================


@dataclass(frozen=True)
class CSA2LayerSpec:
    """Topology specification for a single layer in DeepSeek-V4.1-Flash CSA2."""

    layer_idx: int
    role: LayerRole
    stage: Literal["encoder", "decoder"]
    compression_ratio: int
    kv_source_layer: int | None
    index_source_layer: int | None

    @property
    def is_kv_source(self) -> bool:
        return self.role in ("enc_full", "dec_full")

    @property
    def is_index_source(self) -> bool:
        return self.role in ("enc_full", "dec_full", "dec_reindex")

    @property
    def is_reuse(self) -> bool:
        return self.role in ("enc_reuse", "dec_reuse")

    @property
    def has_global_attention(self) -> bool:
        return self.role != "pure_swa"


@dataclass(frozen=True)
class CSA2Config:
    """
    Configuration for DeepSeek-V4.1-Flash CSA2 + CED.

    Default parameters encode the exact 40-layer production V4.1-Flash architecture:
      - `num_pure_swa_layers = 2` (`0..1`)
      - `num_enc_blocks = 3`, `enc_block_size = 6` (`2..19`: `1 Full + 5 Reuse` at `r = 2`)
      - `dec_full_block_size = 4` (`20..23`: CED `Full` + `3 Reuse` at `r = 1`)
      - `num_dec_reindex_blocks = 4`, `dec_reindex_block_size = 4` (`24..39`: `1 Reindex + 3 Reuse` at `r = 1`)
      - `d_c = 512 = 448 NoPE + 64 RoPE`, `d_idx = 128`, `window_size = 128`, `top_k = 512`
    """

    vocab_size: int = 1024
    d_model: int = 5120
    num_heads: int = 64
    d_nope: int = 448
    d_rope: int = 64
    d_idx: int = 128
    num_idx_heads: int = 4
    ffn_dim: int = 2048
    window_size: int = 128
    top_k: int = 512
    hsi_block_size: int = 8
    hsi_top_blocks: int = 2048
    enc_compression_ratio: int = 2
    num_pure_swa_layers: int = 2
    num_enc_blocks: int = 3
    enc_block_size: int = 6
    dec_full_block_size: int = 4
    num_dec_reindex_blocks: int = 4
    dec_reindex_block_size: int = 4
    fp4_group_size: int = 16
    mxfp4_group_size: int = 32
    fp8_group_size: int = 16
    rope_theta: float = 10000.0
    max_seq_len: int = 16384
    idx_bias_scale: float = _IDX_BIAS_SCALE
    cross_tp_slabs: int | None = None

    def __post_init__(self) -> None:
        assert self.d_nope >= 0 and self.d_rope >= 0 and self.d_rope % 2 == 0
        assert self.d_c > 0 and self.d_c <= 512 and self.d_c % self.fp4_group_size == 0
        assert self.d_c % self.fp8_group_size == 0
        assert self.d_idx > 0 and self.d_idx % self.mxfp4_group_size == 0
        assert self.d_idx >= self.idx_rope_dim and self.idx_rope_dim % 2 == 0
        assert self.enc_compression_ratio == 2, "V4.1-Flash CSA2 encoder uses r=2 non-overlapping pair compression"
        assert self.num_heads >= 1 and self.num_idx_heads >= 1 and self.num_idx_heads <= 16
        assert self.window_size >= 1 and self.top_k >= 1 and self.hsi_block_size >= 1

    @property
    def d_c(self) -> int:
        return self.d_nope + self.d_rope

    @property
    def idx_rope_dim(self) -> int:
        return min(self.d_rope, self.d_idx)

    @property
    def num_encoder_layers(self) -> int:
        return self.num_pure_swa_layers + self.num_enc_blocks * self.enc_block_size

    @property
    def num_decoder_layers(self) -> int:
        return self.dec_full_block_size + self.num_dec_reindex_blocks * self.dec_reindex_block_size

    @property
    def num_layers(self) -> int:
        return self.num_encoder_layers + self.num_decoder_layers

    def layer_specs(self) -> tuple[CSA2LayerSpec, ...]:
        specs: list[CSA2LayerSpec] = []
        idx = 0
        for _ in range(self.num_pure_swa_layers):
            specs.append(
                CSA2LayerSpec(
                    layer_idx=idx,
                    role="pure_swa",
                    stage="encoder",
                    compression_ratio=1,
                    kv_source_layer=None,
                    index_source_layer=None,
                )
            )
            idx += 1

        for _ in range(self.num_enc_blocks):
            src = idx
            specs.append(
                CSA2LayerSpec(
                    layer_idx=idx,
                    role="enc_full",
                    stage="encoder",
                    compression_ratio=self.enc_compression_ratio,
                    kv_source_layer=src,
                    index_source_layer=src,
                )
            )
            idx += 1
            for _ in range(self.enc_block_size - 1):
                specs.append(
                    CSA2LayerSpec(
                        layer_idx=idx,
                        role="enc_reuse",
                        stage="encoder",
                        compression_ratio=self.enc_compression_ratio,
                        kv_source_layer=src,
                        index_source_layer=src,
                    )
                )
                idx += 1

        dec_kv_src = idx
        specs.append(
            CSA2LayerSpec(
                layer_idx=idx,
                role="dec_full",
                stage="decoder",
                compression_ratio=1,
                kv_source_layer=dec_kv_src,
                index_source_layer=dec_kv_src,
            )
        )
        idx += 1
        for _ in range(self.dec_full_block_size - 1):
            specs.append(
                CSA2LayerSpec(
                    layer_idx=idx,
                    role="dec_reuse",
                    stage="decoder",
                    compression_ratio=1,
                    kv_source_layer=dec_kv_src,
                    index_source_layer=dec_kv_src,
                )
            )
            idx += 1

        for _ in range(self.num_dec_reindex_blocks):
            reidx_src = idx
            specs.append(
                CSA2LayerSpec(
                    layer_idx=idx,
                    role="dec_reindex",
                    stage="decoder",
                    compression_ratio=1,
                    kv_source_layer=dec_kv_src,
                    index_source_layer=reidx_src,
                )
            )
            idx += 1
            for _ in range(self.dec_reindex_block_size - 1):
                specs.append(
                    CSA2LayerSpec(
                        layer_idx=idx,
                        role="dec_reuse",
                        stage="decoder",
                        compression_ratio=1,
                        kv_source_layer=dec_kv_src,
                        index_source_layer=reidx_src,
                    )
                )
                idx += 1

        return tuple(specs)

    @property
    def kv_source_layers(self) -> tuple[int, ...]:
        return tuple(s.layer_idx for s in self.layer_specs() if s.is_kv_source)

    @property
    def index_source_layers(self) -> tuple[int, ...]:
        return tuple(s.layer_idx for s in self.layer_specs() if s.is_index_source)

    @property
    def reuse_layers(self) -> tuple[int, ...]:
        return tuple(s.layer_idx for s in self.layer_specs() if s.is_reuse)

    @property
    def pure_swa_layers(self) -> tuple[int, ...]:
        return tuple(s.layer_idx for s in self.layer_specs() if s.role == "pure_swa")

    @classmethod
    def v41_flash_full(cls, **overrides: Any) -> CSA2Config:
        """Exact DeepSeek-V4.1-Flash 40-layer full specification (890 B/tok global KV)."""
        return cls(**overrides)

    @classmethod
    def v41_flash_40l_scaled(
        cls,
        *,
        vocab_size: int = 512,
        d_model: int = 256,
        num_heads: int = 8,
        d_nope: int = 48,
        d_rope: int = 16,
        d_idx: int = 32,
        num_idx_heads: int = 4,
        ffn_dim: int = 512,
        window_size: int = 128,
        top_k: int = 64,
        hsi_block_size: int = 8,
        hsi_top_blocks: int = 32,
        max_seq_len: int = 8192,
    ) -> CSA2Config:
        """Exact 40-layer V4.1-Flash topology (`[0..39]`) scaled proportionally for multi-layer sweeps."""
        return cls(
            vocab_size=vocab_size,
            d_model=d_model,
            num_heads=num_heads,
            d_nope=d_nope,
            d_rope=d_rope,
            d_idx=d_idx,
            num_idx_heads=num_idx_heads,
            ffn_dim=ffn_dim,
            window_size=window_size,
            top_k=top_k,
            hsi_block_size=hsi_block_size,
            hsi_top_blocks=hsi_top_blocks,
            max_seq_len=max_seq_len,
        )

    @classmethod
    def compact(
        cls,
        *,
        vocab_size: int = 128,
        d_model: int = 64,
        num_heads: int = 4,
        d_nope: int = 24,
        d_rope: int = 8,
        d_idx: int = 32,
        num_idx_heads: int = 2,
        ffn_dim: int = 128,
        window_size: int = 16,
        top_k: int = 8,
        hsi_block_size: int = 8,
        hsi_top_blocks: int = 4,
        max_seq_len: int = 512,
    ) -> CSA2Config:
        """Compact 10-layer topology exercising every CSA2 role (`pure_swa`, `enc_full/reuse`, `dec_full/reindex/reuse`)."""
        return cls(
            vocab_size=vocab_size,
            d_model=d_model,
            num_heads=num_heads,
            d_nope=d_nope,
            d_rope=d_rope,
            d_idx=d_idx,
            num_idx_heads=num_idx_heads,
            ffn_dim=ffn_dim,
            window_size=window_size,
            top_k=top_k,
            hsi_block_size=hsi_block_size,
            hsi_top_blocks=hsi_top_blocks,
            num_pure_swa_layers=1,
            num_enc_blocks=2,
            enc_block_size=2,
            dec_full_block_size=2,
            num_dec_reindex_blocks=1,
            dec_reindex_block_size=3,
            max_seq_len=max_seq_len,
        )


def verify_v41_flash_kv_byte_budget(config: CSA2Config | None = None) -> dict[str, Any]:
    """
    Compute and verify the exact global KV cache and control-tape byte budgets for CSA2.

    For the default production 40-layer DeepSeek-V4.1-Flash specification (`d_c=512, d_idx=128, K=512`):
      - Main KV entry: `512 / 2` B (`E2M1`) + `512 / 16` B (`E4M3` scales) = `288 B/entry`
      - Indexer K entry: `128 / 2` B (`E2M1`) + `128 / 32` B (`UE8M0` scales) = `68 B/entry`
      - Combined entry: `288 + 68 = 356 B/entry`
      - Global KV across 40 layers: `3 * (356 / 2) + 1 * 356 = 534 + 356 = 890 B/tok`
      - Control tape (`uint16` indices on 8 index-source layers, 0 B on 30 Reuse + 2 SWA layers):
        `8 * 512 * 2 / 40 = 204.8 B/tok/layer` (upper bound before CED prompt truncation).
    """
    cfg = config if config is not None else CSA2Config.v41_flash_full()
    specs = cfg.layer_specs()

    main_kv_payload_b = cfg.d_c // 2
    main_kv_scale_b = cfg.d_c // cfg.fp4_group_size
    main_kv_entry_b = main_kv_payload_b + main_kv_scale_b

    idx_k_payload_b = cfg.d_idx // 2
    idx_k_scale_b = cfg.d_idx // cfg.mxfp4_group_size
    idx_k_entry_b = idx_k_payload_b + idx_k_scale_b

    entry_total_b = main_kv_entry_b + idx_k_entry_b

    enc_kv_layers = [s.layer_idx for s in specs if s.role == "enc_full"]
    dec_kv_layers = [s.layer_idx for s in specs if s.role == "dec_full"]
    idx_src_layers = [s.layer_idx for s in specs if s.is_index_source]
    reuse_layers = [s.layer_idx for s in specs if s.is_reuse]
    pure_swa_layers = [s.layer_idx for s in specs if s.role == "pure_swa"]

    enc_global_b_per_tok = len(enc_kv_layers) * (entry_total_b / cfg.enc_compression_ratio)
    dec_global_b_per_tok = len(dec_kv_layers) * float(entry_total_b)
    total_global_b_per_tok = enc_global_b_per_tok + dec_global_b_per_tok

    # Verify with live bit-packed quantization tensors of a 1-token entry
    probe_c = torch.zeros((1, 1, cfg.d_c), dtype=torch.bfloat16)
    probe_k = torch.zeros((1, 1, cfg.d_idx), dtype=torch.bfloat16)
    c_packed, c_scales = quantize_fp4_e2m1_e4m3(probe_c, group_size=cfg.fp4_group_size)
    k_packed, k_scales = quantize_mxfp4_e2m1_ue8m0(probe_k, group_size=cfg.mxfp4_group_size)
    measured_main_b = c_packed.numel() * c_packed.element_size() + c_scales.numel() * c_scales.element_size()
    measured_idx_b = k_packed.numel() * k_packed.element_size() + k_scales.numel() * k_scales.element_size()
    assert measured_main_b == main_kv_entry_b, f"Main KV packed bytes {measured_main_b} != {main_kv_entry_b}"
    assert measured_idx_b == idx_k_entry_b, f"Indexer K packed bytes {measured_idx_b} != {idx_k_entry_b}"

    # uint16 (2 B/index) supports sequence lengths up to 65536
    idx_elem_bytes = 2 if cfg.max_seq_len <= 65536 else 4
    tape_total_b_per_tok = len(idx_src_layers) * cfg.top_k * idx_elem_bytes
    tape_amortized_b_per_tok_layer = tape_total_b_per_tok / cfg.num_layers

    return {
        "num_layers": cfg.num_layers,
        "num_encoder_layers": cfg.num_encoder_layers,
        "num_decoder_layers": cfg.num_decoder_layers,
        "pure_swa_layers": pure_swa_layers,
        "kv_source_layers": enc_kv_layers + dec_kv_layers,
        "index_source_layers": idx_src_layers,
        "reuse_layers": reuse_layers,
        "zero_tape_layer_count": len(reuse_layers) + len(pure_swa_layers),
        "main_kv_payload_bytes": main_kv_payload_b,
        "main_kv_scale_bytes": main_kv_scale_b,
        "main_kv_entry_bytes": main_kv_entry_b,
        "idx_k_payload_bytes": idx_k_payload_b,
        "idx_k_scale_bytes": idx_k_scale_b,
        "idx_k_entry_bytes": idx_k_entry_b,
        "combined_entry_bytes": entry_total_b,
        "encoder_global_bytes_per_token": enc_global_b_per_tok,
        "decoder_global_bytes_per_token": dec_global_b_per_tok,
        "total_global_bytes_per_token": total_global_b_per_tok,
        "tape_total_bytes_per_token_full_seq": tape_total_b_per_tok,
        "tape_amortized_bytes_per_token_layer": tape_amortized_b_per_tok_layer,
    }


# ==============================================================================
# 2. Software-Exact IEEE Bit-Level FP4 (E2M1), FP8 (E4M3), MXFP4 (UE8M0), & RoPE
# ==============================================================================


def _fp32_to_e4m3_u8_pt(x_f32: torch.Tensor) -> torch.Tensor:
    """Pure integer/dyadic IEEE round-to-nearest-even FP32 -> OCP E4M3FN (`uint8`, max 448.0)."""
    x_c = torch.nan_to_num(x_f32, nan=0.0, posinf=448.0, neginf=-448.0).clamp(-448.0, 448.0).contiguous()
    u = x_c.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    sign = (u >> 31) & 1
    abs_u = u & 0x7FFFFFFF
    abs_x = x_c.abs()

    # Normal E4M3: |x| >= 2^-6 (0x3C800000)
    exp32 = (abs_u >> 23) & 0xFF
    mant32 = abs_u & 0x7FFFFF
    mant3 = mant32 >> 20
    rem = mant32 & 0xFFFFF
    round_up_n = ((rem > 0x80000) | ((rem == 0x80000) & ((mant3 & 1) == 1))).to(torch.int64)
    norm_code = (((exp32 - 120) << 3) | mant3) + round_up_n
    norm_code = norm_code.clamp(0, 0x7E)

    # Subnormal E4M3: |x| < 2^-6 -> scale by 2^9 = 512.0 (exact exponent shift)
    scaled = abs_x * 512.0
    flo_i = scaled.to(torch.int64)
    frac = scaled - flo_i.to(torch.float32)
    round_up_s = ((frac > 0.5) | ((frac == 0.5) & ((flo_i & 1) == 1))).to(torch.int64)
    sub_code = flo_i + round_up_s

    mag_code = torch.where(abs_u >= 0x3C800000, norm_code, sub_code)
    out = torch.where(mag_code == 0, torch.zeros_like(mag_code), (sign << 7) | mag_code)
    return out.to(torch.uint8)


def _e4m3_u8_to_fp32_pt(code_u8: torch.Tensor) -> torch.Tensor:
    """Exact bit-level OCP E4M3FN (`uint8`) -> `float32`."""
    code = code_u8.to(torch.int64)
    sign = (code >> 7) & 1
    exp8 = (code >> 3) & 0xF
    mant3 = code & 0x7
    sub_val = mant3.to(torch.float32) * (2.0**-9)
    norm_bits = (((exp8 + 120) << 23) | (mant3 << 20)).to(torch.int32).contiguous()
    norm_val = norm_bits.view(torch.float32)
    mag = torch.where(exp8 == 0, sub_val, norm_val)
    return torch.where(sign != 0, -mag, mag)


def _fp32_to_e2m1_u4_pt(x_f32: torch.Tensor) -> torch.Tensor:
    """Exact dyadic round-to-nearest-even FP32 -> 4-bit E2M1 code (`uint8` in `0..15`)."""
    a = x_f32.abs()
    sign_bit = torch.where(x_f32 < 0.0, 8, 0).to(torch.uint8)
    mag = torch.full_like(sign_bit, 7)
    mag = torch.where(a <= 5.0, 6, mag)
    mag = torch.where(a < 3.5, 5, mag)
    mag = torch.where(a <= 2.5, 4, mag)
    mag = torch.where(a < 1.75, 3, mag)
    mag = torch.where(a <= 1.25, 2, mag)
    mag = torch.where(a < 0.75, 1, mag)
    mag = torch.where(a <= 0.25, 0, mag)
    return torch.where(mag == 0, torch.zeros_like(mag), sign_bit | mag)


def _e2m1_u4_to_fp32_pt(code_u4: torch.Tensor) -> torch.Tensor:
    """Exact 4-bit E2M1 (`uint8` in `0..15`) -> `float32`."""
    mag = (code_u4 & 7).to(torch.int64)
    lut = torch.tensor(_E2M1_LUT_F32, dtype=torch.float32, device=code_u4.device)
    val = lut[mag]
    return torch.where((code_u4 & 8) != 0, -val, val)


def _fp32_to_ue8m0_u8_pt(amax_f32: torch.Tensor) -> torch.Tensor:
    """Exact ceiling power-of-two `UE8M0` scale code (`uint8`) for E2M1 max magnitude `6.0`."""
    s_raw = (amax_f32 / 6.0).contiguous()
    u = s_raw.view(torch.int32).to(torch.int64) & 0x7FFFFFFF
    exp32 = (u >> 23) & 0xFF
    mant32 = u & 0x7FFFFF
    e_ceil = exp32 + (mant32 != 0).to(torch.int64)
    e_clamped = e_ceil.clamp(1, 254)
    return torch.where(amax_f32 <= 0.0, torch.full_like(e_clamped, 127), e_clamped).to(torch.uint8)


def _ue8m0_u8_to_fp32_pt(scale_u8: torch.Tensor) -> torch.Tensor:
    """Exact `UE8M0` (`uint8`) -> `float32` power-of-two scale (`2^(e - 127)`)."""
    e = scale_u8.to(torch.int32)
    bits = torch.where(e == 0, torch.full_like(e, 0x00400000), e << 23).contiguous()
    return bits.view(torch.float32)


if HAS_TRITON:

    @triton.jit
    def _tl_fp32_to_e4m3_u8(x_f32):
        x_c = tl.minimum(tl.maximum(x_f32, -448.0), 448.0)
        u = x_c.to(tl.uint32, bitcast=True)
        sign = (u >> 31) & 1
        abs_u = u & 0x7FFFFFFF
        abs_x = abs_u.to(tl.float32, bitcast=True)

        exp32 = (abs_u >> 23) & 0xFF
        mant32 = abs_u & 0x7FFFFF
        mant3 = mant32 >> 20
        rem = mant32 & 0xFFFFF
        ru_n = ((rem > 0x80000) | ((rem == 0x80000) & ((mant3 & 1) == 1))).to(tl.uint32)
        norm_code = tl.minimum((((exp32 - 120) << 3) | mant3) + ru_n, 0x7E)

        scaled = _fmul_rn(abs_x, 512.0)
        flo_u = scaled.to(tl.uint32)
        frac = _fsub_rn(scaled, flo_u.to(tl.float32))
        ru_s = ((frac > 0.5) | ((frac == 0.5) & ((flo_u & 1) == 1))).to(tl.uint32)
        sub_code = flo_u + ru_s

        mag_code = tl.where(abs_u >= 0x3C800000, norm_code, sub_code)
        out = tl.where(mag_code == 0, tl.zeros_like(mag_code), (sign << 7) | mag_code)
        return out.to(tl.uint8)

    @triton.jit
    def _tl_e4m3_u8_to_fp32(code_u8):
        code = code_u8.to(tl.uint32)
        sign = (code >> 7) & 1
        exp8 = (code >> 3) & 0xF
        mant3 = code & 0x7
        sub_val = _fmul_rn(mant3.to(tl.float32), 0.001953125)
        norm_bits = ((exp8 + 120) << 23) | (mant3 << 20)
        norm_val = norm_bits.to(tl.float32, bitcast=True)
        mag = tl.where(exp8 == 0, sub_val, norm_val)
        return tl.where(sign != 0, -mag, mag)

    @triton.jit
    def _tl_fp32_to_e2m1_u4(x_f32):
        a = tl.abs(x_f32)
        sign_bit = tl.where(x_f32 < 0.0, 8, 0).to(tl.uint8)
        mag = tl.where(
            a <= 0.25,
            0,
            tl.where(
                a < 0.75,
                1,
                tl.where(
                    a <= 1.25,
                    2,
                    tl.where(
                        a < 1.75,
                        3,
                        tl.where(a <= 2.5, 4, tl.where(a < 3.5, 5, tl.where(a <= 5.0, 6, 7))),
                    ),
                ),
            ),
        ).to(tl.uint8)
        return tl.where(mag == 0, tl.zeros_like(mag), sign_bit | mag)

    @triton.jit
    def _tl_e2m1_u4_to_fp32(code_u4):
        mag = code_u4 & 7
        val = tl.where(
            mag == 0,
            0.0,
            tl.where(
                mag == 1,
                0.5,
                tl.where(
                    mag == 2,
                    1.0,
                    tl.where(
                        mag == 3,
                        1.5,
                        tl.where(
                            mag == 4,
                            2.0,
                            tl.where(mag == 5, 3.0, tl.where(mag == 6, 4.0, 6.0)),
                        ),
                    ),
                ),
            ),
        )
        return tl.where((code_u4 & 8) != 0, -val, val)

    @triton.jit
    def _tl_fp32_to_ue8m0_u8(amax_f32):
        s_raw = _fdiv_rn(amax_f32, 6.0)
        u = s_raw.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
        exp32 = (u >> 23) & 0xFF
        mant32 = u & 0x7FFFFF
        e_ceil = exp32 + tl.where(mant32 != 0, 1, 0).to(tl.uint32)
        e_clamped = tl.minimum(tl.maximum(e_ceil, 1), 254)
        return tl.where(amax_f32 <= 0.0, tl.full(e_clamped.shape, 127, dtype=tl.uint32), e_clamped).to(tl.uint8)

    @triton.jit
    def _tl_ue8m0_u8_to_fp32(scale_u8):
        e = scale_u8.to(tl.uint32)
        bits = tl.where(e == 0, tl.full(e.shape, 0x00400000, dtype=tl.uint32), e << 23)
        return bits.to(tl.float32, bitcast=True)

    @triton.jit(do_not_specialize=["n_rows"])
    def _quant_fp4_per_row_kernel(
        x_ptr,
        packed_ptr,
        scale_ptr,
        n_rows,
        D: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        N_GROUPS_ROW: tl.constexpr,
        N_G_PAD: tl.constexpr,
        USE_UE8M0: tl.constexpr,
    ):
        """Row-vectorized FP4 (`E2M1` + `E4M3` or `UE8M0`) quantizer (`0`-ULP `CPU==H100==B200`)."""
        row = tl.program_id(0).to(tl.int64)
        if row >= n_rows:
            return
        half: tl.constexpr = GROUP_SIZE // 2
        g_offs = tl.arange(0, N_G_PAD).to(tl.int64)
        g_mask = g_offs < N_GROUPS_ROW
        h_offs = tl.arange(0, half).to(tl.int64)
        base = row * D + g_offs[:, None] * GROUP_SIZE
        x_lo = tl.load(x_ptr + base + 2 * h_offs[None, :], mask=g_mask[:, None], other=0.0).to(tl.float32)
        x_hi = tl.load(x_ptr + base + 2 * h_offs[None, :] + 1, mask=g_mask[:, None], other=0.0).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(x_lo), axis=1), tl.max(tl.abs(x_hi), axis=1))

        if USE_UE8M0:
            s_u8 = _tl_fp32_to_ue8m0_u8(amax)
            s_f32 = _tl_ue8m0_u8_to_fp32(s_u8)
        else:
            s_raw = _fdiv_rn(amax, 6.0)
            s_clamped = tl.where(amax > 0.0, tl.minimum(tl.maximum(s_raw, 0.001953125), 448.0), 1.0)
            s_u8 = _tl_fp32_to_e4m3_u8(s_clamped)
            s_f32 = _tl_e4m3_u8_to_fp32(s_u8)

        s_mat = tl.zeros([N_G_PAD, half], dtype=tl.float32) + s_f32[:, None]
        q_lo = _tl_fp32_to_e2m1_u4(_fdiv_rn(x_lo, s_mat))
        q_hi = _tl_fp32_to_e2m1_u4(_fdiv_rn(x_hi, s_mat))
        packed = q_lo | (q_hi << 4)
        tl.store(
            packed_ptr + row * (D // 2) + g_offs[:, None] * half + h_offs[None, :],
            packed,
            mask=g_mask[:, None],
        )
        tl.store(scale_ptr + row * N_GROUPS_ROW + g_offs, s_u8, mask=g_mask)

    @triton.jit(do_not_specialize=["n_rows"])
    def _dequant_fp4_per_row_kernel(
        packed_ptr,
        scale_ptr,
        out_ptr,
        n_rows,
        D: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        N_GROUPS_ROW: tl.constexpr,
        N_G_PAD: tl.constexpr,
        USE_UE8M0: tl.constexpr,
    ):
        """Row-vectorized FP4 (`E2M1` + `E4M3` or `UE8M0`) -> BF16/FP32 dequantizer."""
        row = tl.program_id(0).to(tl.int64)
        if row >= n_rows:
            return
        half: tl.constexpr = GROUP_SIZE // 2
        g_offs = tl.arange(0, N_G_PAD).to(tl.int64)
        g_mask = g_offs < N_GROUPS_ROW
        h_offs = tl.arange(0, half).to(tl.int64)
        packed = tl.load(
            packed_ptr + row * (D // 2) + g_offs[:, None] * half + h_offs[None, :],
            mask=g_mask[:, None],
            other=0,
        )
        s_u8 = tl.load(scale_ptr + row * N_GROUPS_ROW + g_offs, mask=g_mask, other=0)
        s_f32 = _tl_ue8m0_u8_to_fp32(s_u8) if USE_UE8M0 else _tl_e4m3_u8_to_fp32(s_u8)
        s_mat = tl.zeros([N_G_PAD, half], dtype=tl.float32) + s_f32[:, None]
        v_lo = _fmul_rn(_tl_e2m1_u4_to_fp32(packed & 0x0F), s_mat)
        v_hi = _fmul_rn(_tl_e2m1_u4_to_fp32((packed >> 4) & 0x0F), s_mat)
        base = row * D + g_offs[:, None] * GROUP_SIZE
        tl.store(out_ptr + base + 2 * h_offs[None, :], v_lo.to(out_ptr.dtype.element_ty), mask=g_mask[:, None])
        tl.store(out_ptr + base + 2 * h_offs[None, :] + 1, v_hi.to(out_ptr.dtype.element_ty), mask=g_mask[:, None])

    @triton.jit(do_not_specialize=["n_rows"])
    def _quant_fp8_per_row_kernel(
        x_ptr,
        payload_ptr,
        scale_ptr,
        n_rows,
        D: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        N_GROUPS_ROW: tl.constexpr,
        N_G_PAD: tl.constexpr,
    ):
        """Row-vectorized FP8 (`E4M3` payload + `UE8M0` scale) quantizer (`0`-ULP `CPU==H100==B200`)."""
        row = tl.program_id(0).to(tl.int64)
        if row >= n_rows:
            return
        g_offs = tl.arange(0, N_G_PAD).to(tl.int64)
        g_mask = g_offs < N_GROUPS_ROW
        e_offs = tl.arange(0, GROUP_SIZE).to(tl.int64)
        base = row * D + g_offs[:, None] * GROUP_SIZE + e_offs[None, :]
        xv = tl.load(x_ptr + base, mask=g_mask[:, None], other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(xv), axis=1)
        s_raw = _fdiv_rn(amax, 448.0)
        u = s_raw.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
        exp32 = (u >> 23) & 0xFF
        mant32 = u & 0x7FFFFF
        e_ceil = exp32 + tl.where(mant32 != 0, 1, 0).to(tl.uint32)
        e_clamped = tl.minimum(tl.maximum(e_ceil, 1), 254)
        s_u8 = tl.where(amax <= 0.0, tl.full(e_clamped.shape, 127, dtype=tl.uint32), e_clamped).to(tl.uint8)
        s_f32 = _tl_ue8m0_u8_to_fp32(s_u8)
        s_mat = tl.zeros([N_G_PAD, GROUP_SIZE], dtype=tl.float32) + s_f32[:, None]
        q_u8 = _tl_fp32_to_e4m3_u8(_fdiv_rn(xv, s_mat))
        tl.store(payload_ptr + base, q_u8, mask=g_mask[:, None])
        tl.store(scale_ptr + row * N_GROUPS_ROW + g_offs, s_u8, mask=g_mask)

    @triton.jit(do_not_specialize=["n_rows"])
    def _dequant_fp8_per_row_kernel(
        payload_ptr,
        scale_ptr,
        out_ptr,
        n_rows,
        D: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        N_GROUPS_ROW: tl.constexpr,
        N_G_PAD: tl.constexpr,
    ):
        """Row-vectorized FP8 (`E4M3` + `UE8M0`) -> BF16/FP32 dequantizer."""
        row = tl.program_id(0).to(tl.int64)
        if row >= n_rows:
            return
        g_offs = tl.arange(0, N_G_PAD).to(tl.int64)
        g_mask = g_offs < N_GROUPS_ROW
        e_offs = tl.arange(0, GROUP_SIZE).to(tl.int64)
        base = row * D + g_offs[:, None] * GROUP_SIZE + e_offs[None, :]
        q_u8 = tl.load(payload_ptr + base, mask=g_mask[:, None], other=0)
        s_u8 = tl.load(scale_ptr + row * N_GROUPS_ROW + g_offs, mask=g_mask, other=0)
        s_f32 = _tl_ue8m0_u8_to_fp32(s_u8)
        s_mat = tl.zeros([N_G_PAD, GROUP_SIZE], dtype=tl.float32) + s_f32[:, None]
        val = _fmul_rn(_tl_e4m3_u8_to_fp32(q_u8), s_mat)
        tl.store(out_ptr + base, val.to(out_ptr.dtype.element_ty), mask=g_mask[:, None])

    @triton.jit(do_not_specialize=["n_rows", "S", "H_PER_TOK"])
    def _canonical_rope_kernel(
        x_ptr,
        pos_ptr,
        cos_ptr,
        sin_ptr,
        out_ptr,
        n_rows,
        S,
        H_PER_TOK,
        D: tl.constexpr,
        D_ROPE: tl.constexpr,
        HALF_R: tl.constexpr,
        IS_CANONICAL: tl.constexpr,
        INVERSE: tl.constexpr,
    ):
        """Fused RoPE (`IS_CANONICAL=True` `.rn`-sealed or `False` fast FFMA; `INVERSE=True` for backward)."""
        row = tl.program_id(0).to(tl.int64)
        if row >= n_rows:
            return
        tok_idx = (row // H_PER_TOK) % S
        pos = tl.load(pos_ptr + tok_idx).to(tl.int64)

        d_nope: tl.constexpr = D - D_ROPE
        base_in = x_ptr + row * D
        base_out = out_ptr + row * D

        # Copy NoPE prefix in 128-element contiguous strips
        if d_nope > 0:
            block_copy: tl.constexpr = 128
            c_offs = tl.arange(0, block_copy).to(tl.int64)
            for c0 in tl.static_range(0, d_nope, block_copy):
                idx = c0 + c_offs
                m = idx < d_nope
                v = tl.load(base_in + idx, mask=m, other=0.0)
                tl.store(base_out + idx, v, mask=m)

        r_offs = tl.arange(0, HALF_R).to(tl.int64)
        r_mask = r_offs < (D_ROPE // 2)
        c_val = tl.load(cos_ptr + pos * (D_ROPE // 2) + r_offs, mask=r_mask, other=1.0).to(tl.float32)
        s_val = tl.load(sin_ptr + pos * (D_ROPE // 2) + r_offs, mask=r_mask, other=0.0).to(tl.float32)
        x_even = tl.load(base_in + d_nope + 2 * r_offs, mask=r_mask, other=0.0).to(tl.float32)
        x_odd = tl.load(base_in + d_nope + 2 * r_offs + 1, mask=r_mask, other=0.0).to(tl.float32)
        if INVERSE:
            y_even = x_even * c_val + x_odd * s_val
            y_odd = -x_even * s_val + x_odd * c_val
        elif IS_CANONICAL:
            y_even = _fsub_rn(_fmul_rn(x_even, c_val), _fmul_rn(x_odd, s_val))
            y_odd = _fadd_rn(_fmul_rn(x_even, s_val), _fmul_rn(x_odd, c_val))
        else:
            y_even = x_even * c_val - x_odd * s_val
            y_odd = x_even * s_val + x_odd * c_val
        tl.store(base_out + d_nope + 2 * r_offs, y_even.to(out_ptr.dtype.element_ty), mask=r_mask)
        tl.store(base_out + d_nope + 2 * r_offs + 1, y_odd.to(out_ptr.dtype.element_ty), mask=r_mask)

    @triton.jit(do_not_specialize=["n_rows"])
    def _stock_swiglu_fwd_kernel(
        gu_ptr,
        out_ptr,
        n_rows,
        D_HALF: tl.constexpr,
        BLOCK_I: tl.constexpr,
    ):
        """Fused fast-exp Stock SwiGLU (`silu(gate) * up`) avoiding eager PyTorch launch overhead."""
        LOG2E: tl.constexpr = 1.4426950408889634
        row = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1).to(tl.int64)
        if row >= n_rows:
            return
        offs = blk * BLOCK_I + tl.arange(0, BLOCK_I).to(tl.int64)
        m = offs < D_HALF
        base_in = gu_ptr + row * (2 * D_HALF)
        g = tl.load(base_in + offs, mask=m, other=0.0).to(tl.float32)
        u = tl.load(base_in + D_HALF + offs, mask=m, other=0.0).to(tl.float32)
        sig = 1.0 / (1.0 + tl.math.exp2(-g * LOG2E))
        y = g * sig * u
        tl.store(out_ptr + row * D_HALF + offs, y.to(out_ptr.dtype.element_ty), mask=m)

    @triton.jit(do_not_specialize=["n_rows"])
    def _stock_swiglu_bwd_kernel(
        gu_ptr,
        dy_ptr,
        dgu_ptr,
        n_rows,
        D_HALF: tl.constexpr,
        BLOCK_I: tl.constexpr,
    ):
        """Fused Stock SwiGLU backward writing `[dg, du]` in one pass."""
        LOG2E: tl.constexpr = 1.4426950408889634
        row = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1).to(tl.int64)
        if row >= n_rows:
            return
        offs = blk * BLOCK_I + tl.arange(0, BLOCK_I).to(tl.int64)
        m = offs < D_HALF
        base_in = gu_ptr + row * (2 * D_HALF)
        g = tl.load(base_in + offs, mask=m, other=0.0).to(tl.float32)
        u = tl.load(base_in + D_HALF + offs, mask=m, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row * D_HALF + offs, mask=m, other=0.0).to(tl.float32)
        sig = 1.0 / (1.0 + tl.math.exp2(-g * LOG2E))
        du = dy * (g * sig)
        dg = dy * u * (sig * (1.0 + g * (1.0 - sig)))
        base_out = dgu_ptr + row * (2 * D_HALF)
        tl.store(base_out + offs, dg.to(dgu_ptr.dtype.element_ty), mask=m)
        tl.store(base_out + D_HALF + offs, du.to(dgu_ptr.dtype.element_ty), mask=m)


def quantize_fp4_e2m1_e4m3(
    x: torch.Tensor,
    *,
    group_size: int = 16,
    scale_scope: ScaleScope = "per_token",
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Software-exact IEEE bit-level Post-RoPE FP4 (`E2M1`) + per-`group_size` `E4M3` quantizer.

    For `d_c = 512, group_size = 16`: returns `(packed [..., 256] uint8, scales [..., 32] uint8)`
    = exact `288 B/entry` with zero global scale.
    `scale_scope="per_token"` enforces Proposition 1 (`pi_batch(S) = pi_seq(S) = {0}`);
    `scale_scope="per_batch"` is a control mode sharing scales across the batch/sequence.
    """
    assert x.shape[-1] % group_size == 0 and group_size % 2 == 0
    orig_prefix = x.shape[:-1]
    D = x.shape[-1]
    n_g_per_row = D // group_size

    if scale_scope == "per_token" and x.is_cuda and HAS_TRITON and x.numel() > 0 and n_g_per_row <= 128:
        x_c = x.detach().contiguous()
        n_rows = x_c.numel() // D
        n_g_pad = _next_pow2(n_g_per_row, min_val=1)
        nw = 4 if D >= 256 else (2 if D >= 128 else 1)
        packed = torch.empty((*orig_prefix, D // 2), dtype=torch.uint8, device=x.device)
        scales = torch.empty((*orig_prefix, n_g_per_row), dtype=torch.uint8, device=x.device)
        _quant_fp4_per_row_kernel[(n_rows,)](
            x_c,
            packed,
            scales,
            n_rows,
            D=D,
            GROUP_SIZE=group_size,
            N_GROUPS_ROW=n_g_per_row,
            N_G_PAD=n_g_pad,
            USE_UE8M0=False,
            num_warps=nw,
        )
        return packed, scales

    xf = x.detach().to(torch.float32).reshape(*orig_prefix, n_g_per_row, group_size)
    if scale_scope == "per_token":
        amax = xf.abs().amax(dim=-1)
    elif scale_scope == "per_batch":
        reduce_dims = (*tuple(range(xf.ndim - 2)), xf.ndim - 1)
        amax_shared = xf.abs().amax(dim=reduce_dims)
        amax = amax_shared.expand(*orig_prefix, n_g_per_row).contiguous()
    else:
        raise ValueError(f"Unknown scale_scope={scale_scope!r}")

    s_raw = amax / 6.0
    s_clamped = torch.where(amax > 0.0, s_raw.clamp(2.0**-9, 448.0), torch.ones_like(s_raw))
    scales = _fp32_to_e4m3_u8_pt(s_clamped)
    s_f32 = _e4m3_u8_to_fp32_pt(scales).unsqueeze(-1)
    q4 = _fp32_to_e2m1_u4_pt(xf / s_f32).reshape(*orig_prefix, D // 2, 2)
    packed = (q4[..., 0] | (q4[..., 1] << 4)).contiguous()
    return packed, scales.contiguous()


def dequantize_fp4_e2m1_e4m3(
    packed: torch.Tensor,
    scales: torch.Tensor,
    *,
    group_size: int = 16,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Software-exact bit-level FP4 (`E2M1` + per-group `E4M3`) -> `out_dtype` dequantizer."""
    orig_prefix = packed.shape[:-1]
    D = packed.shape[-1] * 2
    assert scales.shape == (*orig_prefix, D // group_size)

    n_g_per_row = D // group_size
    if packed.is_cuda and HAS_TRITON and packed.numel() > 0 and n_g_per_row <= 128:
        p_c = packed.contiguous()
        s_c = scales.contiguous()
        n_rows = p_c.numel() // (D // 2)
        n_g_pad = _next_pow2(n_g_per_row, min_val=1)
        nw = 4 if D >= 256 else (2 if D >= 128 else 1)
        out = torch.empty((*orig_prefix, D), dtype=out_dtype, device=packed.device)
        _dequant_fp4_per_row_kernel[(n_rows,)](
            p_c,
            s_c,
            out,
            n_rows,
            D=D,
            GROUP_SIZE=group_size,
            N_GROUPS_ROW=n_g_per_row,
            N_G_PAD=n_g_pad,
            USE_UE8M0=False,
            num_warps=nw,
        )
        return out

    lo = _e2m1_u4_to_fp32_pt(packed & 0x0F)
    hi = _e2m1_u4_to_fp32_pt((packed >> 4) & 0x0F)
    vals = torch.stack((lo, hi), dim=-1).reshape(*orig_prefix, D // group_size, group_size)
    s_f32 = _e4m3_u8_to_fp32_pt(scales).unsqueeze(-1)
    return (vals * s_f32).reshape(*orig_prefix, D).to(out_dtype)


def quantize_mxfp4_e2m1_ue8m0(
    x: torch.Tensor,
    *,
    group_size: int = 32,
    scale_scope: ScaleScope = "per_token",
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Software-exact IEEE bit-level Post-RoPE MXFP4 (`E2M1` + per-`group_size` `UE8M0`) quantizer.

    For `d_idx = 128, group_size = 32`: returns `(packed [..., 64] uint8, scales [..., 4] uint8)`
    = exact `68 B/entry`.
    """
    assert x.shape[-1] % group_size == 0 and group_size % 2 == 0
    orig_prefix = x.shape[:-1]
    D = x.shape[-1]
    n_g_per_row = D // group_size

    if scale_scope == "per_token" and x.is_cuda and HAS_TRITON and x.numel() > 0 and n_g_per_row <= 128:
        x_c = x.detach().contiguous()
        n_rows = x_c.numel() // D
        n_g_pad = _next_pow2(n_g_per_row, min_val=1)
        nw = 4 if D >= 256 else (2 if D >= 128 else 1)
        packed = torch.empty((*orig_prefix, D // 2), dtype=torch.uint8, device=x.device)
        scales = torch.empty((*orig_prefix, n_g_per_row), dtype=torch.uint8, device=x.device)
        _quant_fp4_per_row_kernel[(n_rows,)](
            x_c,
            packed,
            scales,
            n_rows,
            D=D,
            GROUP_SIZE=group_size,
            N_GROUPS_ROW=n_g_per_row,
            N_G_PAD=n_g_pad,
            USE_UE8M0=True,
            num_warps=nw,
        )
        return packed, scales

    xf = x.detach().to(torch.float32).reshape(*orig_prefix, n_g_per_row, group_size)
    if scale_scope == "per_token":
        amax = xf.abs().amax(dim=-1)
    elif scale_scope == "per_batch":
        reduce_dims = (*tuple(range(xf.ndim - 2)), xf.ndim - 1)
        amax_shared = xf.abs().amax(dim=reduce_dims)
        amax = amax_shared.expand(*orig_prefix, n_g_per_row).contiguous()
    else:
        raise ValueError(f"Unknown scale_scope={scale_scope!r}")

    scales = _fp32_to_ue8m0_u8_pt(amax)
    s_f32 = _ue8m0_u8_to_fp32_pt(scales).unsqueeze(-1)
    q4 = _fp32_to_e2m1_u4_pt(xf / s_f32).reshape(*orig_prefix, D // 2, 2)
    packed = (q4[..., 0] | (q4[..., 1] << 4)).contiguous()
    return packed, scales.contiguous()


def dequantize_mxfp4_e2m1_ue8m0(
    packed: torch.Tensor,
    scales: torch.Tensor,
    *,
    group_size: int = 32,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Software-exact bit-level MXFP4 (`E2M1` + per-group `UE8M0`) -> `out_dtype` dequantizer."""
    orig_prefix = packed.shape[:-1]
    D = packed.shape[-1] * 2
    assert scales.shape == (*orig_prefix, D // group_size)

    n_g_per_row = D // group_size
    if packed.is_cuda and HAS_TRITON and packed.numel() > 0 and n_g_per_row <= 128:
        p_c = packed.contiguous()
        s_c = scales.contiguous()
        n_rows = p_c.numel() // (D // 2)
        n_g_pad = _next_pow2(n_g_per_row, min_val=1)
        nw = 4 if D >= 256 else (2 if D >= 128 else 1)
        out = torch.empty((*orig_prefix, D), dtype=out_dtype, device=packed.device)
        _dequant_fp4_per_row_kernel[(n_rows,)](
            p_c,
            s_c,
            out,
            n_rows,
            D=D,
            GROUP_SIZE=group_size,
            N_GROUPS_ROW=n_g_per_row,
            N_G_PAD=n_g_pad,
            USE_UE8M0=True,
            num_warps=nw,
        )
        return out

    lo = _e2m1_u4_to_fp32_pt(packed & 0x0F)
    hi = _e2m1_u4_to_fp32_pt((packed >> 4) & 0x0F)
    vals = torch.stack((lo, hi), dim=-1).reshape(*orig_prefix, D // group_size, group_size)
    s_f32 = _ue8m0_u8_to_fp32_pt(scales).unsqueeze(-1)
    return (vals * s_f32).reshape(*orig_prefix, D).to(out_dtype)


def quantize_fp8_e4m3(
    x: torch.Tensor,
    *,
    group_size: int = 16,
    scale_scope: ScaleScope = "per_token",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Software-exact bit-level FP8 (`E4M3FN` + per-group `UE8M0` scale) quantizer for local SWA KV."""
    assert x.shape[-1] % group_size == 0
    orig_prefix = x.shape[:-1]
    D = x.shape[-1]
    n_g_per_row = D // group_size

    if scale_scope == "per_token" and x.is_cuda and HAS_TRITON and x.numel() > 0 and n_g_per_row <= 128:
        x_c = x.detach().contiguous()
        n_rows = x_c.numel() // D
        n_g_pad = _next_pow2(n_g_per_row, min_val=1)
        nw = 4 if D >= 256 else (2 if D >= 128 else 1)
        payload = torch.empty((*orig_prefix, D), dtype=torch.uint8, device=x.device)
        scales = torch.empty((*orig_prefix, n_g_per_row), dtype=torch.uint8, device=x.device)
        _quant_fp8_per_row_kernel[(n_rows,)](
            x_c,
            payload,
            scales,
            n_rows,
            D=D,
            GROUP_SIZE=group_size,
            N_GROUPS_ROW=n_g_per_row,
            N_G_PAD=n_g_pad,
            num_warps=nw,
        )
        return payload, scales

    xf = x.detach().to(torch.float32).reshape(*orig_prefix, n_g_per_row, group_size)
    if scale_scope == "per_token":
        amax = xf.abs().amax(dim=-1)
    elif scale_scope == "per_batch":
        reduce_dims = (*tuple(range(xf.ndim - 2)), xf.ndim - 1)
        amax_shared = xf.abs().amax(dim=reduce_dims)
        amax = amax_shared.expand(*orig_prefix, n_g_per_row).contiguous()
    else:
        raise ValueError(f"Unknown scale_scope={scale_scope!r}")

    s_raw = (amax / 448.0).contiguous()
    u = s_raw.view(torch.int32).to(torch.int64) & 0x7FFFFFFF
    exp32 = (u >> 23) & 0xFF
    mant32 = u & 0x7FFFFF
    e_clamped = (exp32 + (mant32 != 0).to(torch.int64)).clamp(1, 254)
    scales = torch.where(amax <= 0.0, torch.full_like(e_clamped, 127), e_clamped).to(torch.uint8)
    s_f32 = _ue8m0_u8_to_fp32_pt(scales).unsqueeze(-1)
    payload = _fp32_to_e4m3_u8_pt(xf / s_f32).reshape(*orig_prefix, D).contiguous()
    return payload, scales.contiguous()


def dequantize_fp8_e4m3(
    payload: torch.Tensor,
    scales: torch.Tensor,
    *,
    group_size: int = 16,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Software-exact bit-level FP8 (`E4M3FN` + per-group `UE8M0`) -> `out_dtype` dequantizer."""
    orig_prefix = payload.shape[:-1]
    D = payload.shape[-1]
    assert scales.shape == (*orig_prefix, D // group_size)

    n_g_per_row = D // group_size
    if payload.is_cuda and HAS_TRITON and payload.numel() > 0 and n_g_per_row <= 128:
        p_c = payload.contiguous()
        s_c = scales.contiguous()
        n_rows = p_c.numel() // D
        n_g_pad = _next_pow2(n_g_per_row, min_val=1)
        nw = 4 if D >= 256 else (2 if D >= 128 else 1)
        out = torch.empty((*orig_prefix, D), dtype=out_dtype, device=payload.device)
        _dequant_fp8_per_row_kernel[(n_rows,)](
            p_c,
            s_c,
            out,
            n_rows,
            D=D,
            GROUP_SIZE=group_size,
            N_GROUPS_ROW=n_g_per_row,
            N_G_PAD=n_g_pad,
            num_warps=nw,
        )
        return out

    vals = _e4m3_u8_to_fp32_pt(payload).reshape(*orig_prefix, D // group_size, group_size)
    s_f32 = _ue8m0_u8_to_fp32_pt(scales).unsqueeze(-1)
    return (vals * s_f32).reshape(*orig_prefix, D).to(out_dtype)


class _StraightThroughFn(torch.autograd.Function):
    """Zero-copy straight-through gradient estimator returning `deq` bit-identically on forward."""

    @staticmethod
    def forward(ctx: Any, _x: torch.Tensor, deq: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        del ctx
        return deq

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):  # type: ignore[override]
        del ctx
        return grad_out, None


def _attach_ste(x: torch.Tensor, deq: torch.Tensor) -> torch.Tensor:
    if torch.is_grad_enabled() and x.requires_grad:
        return _StraightThroughFn.apply(x, deq)
    return deq


def _ste_fp4_main_kv(
    x: torch.Tensor, *, group_size: int = 16, scale_scope: ScaleScope = "per_token"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize+dequantize Main KV (`E2M1` + `E4M3`) with straight-through gradient estimator."""
    packed, scales = quantize_fp4_e2m1_e4m3(x, group_size=group_size, scale_scope=scale_scope)
    deq = dequantize_fp4_e2m1_e4m3(packed, scales, group_size=group_size, out_dtype=x.dtype)
    return _attach_ste(x, deq), packed, scales


def _ste_mxfp4_idx_k(
    x: torch.Tensor, *, group_size: int = 32, scale_scope: ScaleScope = "per_token"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize+dequantize Indexer K (`E2M1` + `UE8M0`) with straight-through gradient estimator."""
    packed, scales = quantize_mxfp4_e2m1_ue8m0(x, group_size=group_size, scale_scope=scale_scope)
    deq = dequantize_mxfp4_e2m1_ue8m0(packed, scales, group_size=group_size, out_dtype=x.dtype)
    return _attach_ste(x, deq), packed, scales


def _ste_fp8_swa_kv(
    x: torch.Tensor, *, group_size: int = 16, scale_scope: ScaleScope = "per_token"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize+dequantize Local SWA KV (`E4M3` + `UE8M0`) with straight-through gradient estimator."""
    payload, scales = quantize_fp8_e4m3(x, group_size=group_size, scale_scope=scale_scope)
    deq = dequantize_fp8_e4m3(payload, scales, group_size=group_size, out_dtype=x.dtype)
    return _attach_ste(x, deq), payload, scales


def build_rope_tables(
    max_seq_len: int,
    d_rope: int,
    *,
    theta: float = 10000.0,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build hardware-independent `float32` `(cos, sin)` RoPE tables from exact `float64` CPU trig."""
    half = d_rope // 2
    if half == 0:
        empty = torch.empty((max_seq_len, 0), dtype=torch.float32, device=device)
        return empty, empty
    inv_freq = 1.0 / (theta ** (np.arange(0, half, dtype=np.float64) * (2.0 / d_rope)))
    pos = np.arange(max_seq_len, dtype=np.float64)
    angles = np.outer(pos, inv_freq)
    cos_t = torch.from_numpy(np.cos(angles).astype(np.float32)).to(device=device)
    sin_t = torch.from_numpy(np.sin(angles).astype(np.float32)).to(device=device)
    return cos_t, sin_t


def _apply_rope_pt(
    x: torch.Tensor,
    positions: torch.Tensor,
    cos_table: torch.Tensor,
    sin_table: torch.Tensor,
    *,
    d_rope: int,
    inverse: bool = False,
) -> torch.Tensor:
    pos_i64 = positions.to(device=x.device, dtype=torch.int64)
    c = cos_table.index_select(0, pos_i64)
    s = sin_table.index_select(0, pos_i64)
    c = c[None, :, None, :] if x.ndim == 4 else c[None, :, :]
    s = s[None, :, None, :] if x.ndim == 4 else s[None, :, :]

    d_nope = x.shape[-1] - d_rope
    x_rot = x[..., d_nope:].float()
    x_even = x_rot[..., 0::2]
    x_odd = x_rot[..., 1::2]
    if inverse:
        y_even = x_even * c + x_odd * s
        y_odd = -x_even * s + x_odd * c
    else:
        y_even = x_even * c - x_odd * s
        y_odd = x_even * s + x_odd * c
    y_rot = torch.stack((y_even, y_odd), dim=-1).reshape(*x.shape[:-1], d_rope).to(x.dtype)
    return y_rot if d_nope == 0 else torch.cat((x[..., :d_nope], y_rot), dim=-1)


def _launch_rope_triton(
    x: torch.Tensor,
    positions: torch.Tensor,
    cos_table: torch.Tensor,
    sin_table: torch.Tensor,
    *,
    d_rope: int,
    is_canonical: bool,
    inverse: bool,
) -> torch.Tensor:
    B, S = x.shape[0], x.shape[1]
    H_per_tok = x.shape[2] if x.ndim == 4 else 1
    D = x.shape[-1]
    x_c = x.detach().contiguous()
    if positions.device == x.device and positions.dtype in (torch.int32, torch.int64):
        pos_c = positions.detach().contiguous()
    else:
        pos_c = positions.detach().to(device=x.device, dtype=torch.int32).contiguous()
    out = torch.empty_like(x_c)
    n_rows = B * S * H_per_tok
    half_r = _next_pow2(d_rope // 2, min_val=1)
    _canonical_rope_kernel[(n_rows,)](
        x_c,
        pos_c,
        cos_table,
        sin_table,
        out,
        n_rows,
        S,
        H_per_tok,
        D=D,
        D_ROPE=d_rope,
        HALF_R=half_r,
        IS_CANONICAL=is_canonical,
        INVERSE=inverse,
        num_warps=2 if D <= 128 else 4,
    )
    return out


class _FusedRoPEFn(torch.autograd.Function):
    """Differentiable fused RoPE supporting `.rn`-sealed (`is_canonical=True`) and fast FFMA (`False`)."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: torch.Tensor,
        positions: torch.Tensor,
        cos_table: torch.Tensor,
        sin_table: torch.Tensor,
        d_rope: int,
        is_canonical: bool,
    ) -> torch.Tensor:
        with torch.no_grad():
            if x.is_cuda and HAS_TRITON:
                out = _launch_rope_triton(
                    x, positions, cos_table, sin_table, d_rope=d_rope, is_canonical=is_canonical, inverse=False
                )
            else:
                out = _apply_rope_pt(x, positions, cos_table, sin_table, d_rope=d_rope, inverse=False)
        ctx.d_rope = d_rope
        ctx.save_for_backward(positions, cos_table, sin_table)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):  # type: ignore[override]
        positions, cos_table, sin_table = ctx.saved_tensors
        d_rope = ctx.d_rope
        if grad_out.is_cuda and HAS_TRITON:
            dx = _launch_rope_triton(
                grad_out, positions, cos_table, sin_table, d_rope=d_rope, is_canonical=False, inverse=True
            )
            return dx, None, None, None, None, None
        dx = _apply_rope_pt(grad_out, positions, cos_table, sin_table, d_rope=d_rope, inverse=True)
        return dx, None, None, None, None, None


def apply_canonical_rope(
    x: torch.Tensor,
    positions: torch.Tensor,
    cos_table: torch.Tensor,
    sin_table: torch.Tensor,
    *,
    d_rope: int,
    canonical: bool = True,
) -> torch.Tensor:
    """
    Apply rotary positional embeddings to the trailing `d_rope` channels of `[B, S, ..., D]`.

    On CUDA with Triton, both `canonical=True` (Layer-2 `.rn`-sealed, `CPU == H100 == B200` to
    0 ULP) and `canonical=False` (fast FFMA Stock baseline) execute in a single fused Triton kernel
    with fused inverse-rotation backward.
    """
    if d_rope == 0 or x.numel() == 0:
        return x
    assert x.ndim in (3, 4), f"Expected 3D [B, S, D] or 4D [B, S, H, D], got {tuple(x.shape)}"
    S = x.shape[1]
    assert positions.shape == (S,), f"Expected positions shape ({S},), got {tuple(positions.shape)}"

    if torch.is_grad_enabled() and x.requires_grad and (canonical or (x.is_cuda and HAS_TRITON)):
        return _FusedRoPEFn.apply(x, positions, cos_table, sin_table, d_rope, canonical)

    if x.is_cuda and HAS_TRITON:
        return _launch_rope_triton(
            x, positions, cos_table, sin_table, d_rope=d_rope, is_canonical=canonical, inverse=False
        )

    return _apply_rope_pt(x, positions, cos_table, sin_table, d_rope=d_rope, inverse=False)


# ==============================================================================
# 3. Canonical Lexicographic Tie-Broken Top-K & Hierarchical Sparse Indexer (HSI)
# ==============================================================================


def canonical_topk_indices(
    scores_f32: torch.Tensor,
    k: int,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Canonical lexicographic `(score, -pos_idx)` tie-broken Top-K returning ascending valid indices.

    Maps every finite IEEE-754 `float32` score monotonically to a signed 32-bit order key
    (canonicalizing `-0.0` to `+0.0`), packs `(score_key << 22) | ((max_pos - pos_idx) & 0x3FFFFF)`
    into strictly unique `int64` keys, selects Top-K, and orders all valid selected indices
    strictly ascending BEFORE any invalid filler slots.

    Returns:
      - `sel_indices`: `[..., k_eff]` `int64` (`k_eff = min(k, N)`), valid indices strictly ascending
        first, invalid filler positions set to `0`.
      - `sel_valid`: `[..., k_eff]` `bool`, True iff the corresponding slot is a valid candidate.
    """
    assert scores_f32.dtype == torch.float32, f"Expected float32 scores, got {scores_f32.dtype}"
    N = scores_f32.shape[-1]
    k_eff = min(max(int(k), 0), N)
    prefix = scores_f32.shape[:-1]
    dev = scores_f32.device

    if k_eff == 0:
        return (
            torch.empty((*prefix, 0), dtype=torch.int64, device=dev),
            torch.empty((*prefix, 0), dtype=torch.bool, device=dev),
        )
    assert N <= _MAX_POS_MASK + 1, f"Sequence/candidate length {N} exceeds 22-bit tie-breaker capacity"

    vmask = (
        torch.ones_like(scores_f32, dtype=torch.bool)
        if valid_mask is None
        else valid_mask.to(device=dev, dtype=torch.bool).expand_as(scores_f32)
    )
    packed_key = _pack_canonical_topk_keys(scores_f32, valid_mask)
    _, raw_idx = torch.topk(packed_key, k_eff, dim=-1, largest=True, sorted=True)
    raw_valid = torch.gather(vmask, -1, raw_idx)

    # Sort valid entries ascending FIRST, followed by invalid filler slots (sentinel > N)
    sort_key = torch.where(raw_valid, raw_idx, torch.full_like(raw_idx, N + 1))
    sorted_key, order = torch.sort(sort_key, dim=-1)
    sel_valid = torch.gather(raw_valid, -1, order)
    sel_indices = torch.where(sel_valid, sorted_key, torch.zeros_like(sorted_key))
    return sel_indices, sel_valid


def build_hsi_candidate_pool(
    scores_f32: torch.Tensor,
    query_pos: torch.Tensor,
    *,
    block_size: int = 8,
    top_blocks: int = 2048,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Build the Decoder Hierarchical Sparse Indexer (HSI) candidate pool `P_t` at Layer 20.

    Steps:
      1. Pad causal score rows to a multiple of `block_size` (default 8) with `-inf`.
      2. Compute per-block `amax` over `block_size` positions.
      3. Force the latest visible block (`query_pos // block_size` when `valid_mask` is standard
         causal, or the highest valid block under disjoint SWA masking) to `+inf` so it always survives.
      4. Select canonical tie-broken `Top-K_blocks` (`<= top_blocks`) via `canonical_topk_indices`.
      5. Expand selected blocks to ascending candidate token positions `P_t` (`<= block_size * top_blocks`).
    """
    assert scores_f32.ndim == 3 and scores_f32.dtype == torch.float32
    B, S_q, N_kv = scores_f32.shape
    dev = scores_f32.device

    if N_kv == 0 or S_q == 0:
        return (
            torch.empty((B, S_q, 0), dtype=torch.int64, device=dev),
            torch.empty((B, S_q, 0), dtype=torch.bool, device=dev),
        )

    q_pos_1d = query_pos.to(device=dev, dtype=torch.int64)
    assert q_pos_1d.shape == (S_q,)

    if valid_mask is None:
        k_pos = torch.arange(N_kv, device=dev, dtype=torch.int64)
        vmask = (k_pos[None, :] <= q_pos_1d[:, None])[None, :, :].expand(B, S_q, N_kv)
    else:
        vmask = valid_mask.to(device=dev, dtype=torch.bool).expand(B, S_q, N_kv)

    masked_scores = torch.where(vmask, scores_f32, torch.full_like(scores_f32, float("-inf")))
    n_blocks = (N_kv + block_size - 1) // block_size
    n_pad = n_blocks * block_size
    pad = n_pad - N_kv
    if pad > 0:
        neg_inf = torch.full((B, S_q, pad), float("-inf"), dtype=torch.float32, device=dev)
        false_pad = torch.zeros((B, S_q, pad), dtype=torch.bool, device=dev)
        s_pad = torch.cat((masked_scores, neg_inf), dim=-1)
        v_pad = torch.cat((vmask, false_pad), dim=-1)
    else:
        s_pad = masked_scores
        v_pad = vmask

    blk_scores = s_pad.view(B, S_q, n_blocks, block_size).amax(dim=-1)
    blk_valid = v_pad.view(B, S_q, n_blocks, block_size).any(dim=-1)

    # Identify latest visible block per query row and force it to +inf so it always survives
    if valid_mask is None:
        latest_blk = (q_pos_1d // block_size).clamp(0, n_blocks - 1)[None, :, None].expand(B, S_q, 1)
    else:
        blk_ids = torch.arange(n_blocks, device=dev, dtype=torch.int64)[None, None, :]
        latest_blk = torch.where(blk_valid, blk_ids, torch.zeros_like(blk_ids)).amax(dim=-1, keepdim=True)
    has_any_valid = blk_valid.any(dim=-1, keepdim=True)
    latest_val = torch.where(has_any_valid, torch.full_like(latest_blk, float("inf"), dtype=torch.float32), blk_scores.gather(-1, latest_blk))
    blk_scores = blk_scores.scatter(-1, latest_blk, latest_val)

    k_blk = min(top_blocks, n_blocks)
    sel_blks, sel_blks_valid = canonical_topk_indices(blk_scores, k_blk, blk_valid)

    offsets = torch.arange(block_size, device=dev, dtype=torch.int64)
    pool_pos_raw = (sel_blks.unsqueeze(-1) * block_size + offsets).reshape(B, S_q, k_blk * block_size)
    in_bounds = pool_pos_raw < N_kv
    safe_pos = torch.where(in_bounds, pool_pos_raw, torch.zeros_like(pool_pos_raw))
    sel_blk_exp = sel_blks_valid.unsqueeze(-1).expand(B, S_q, k_blk, block_size).reshape(B, S_q, k_blk * block_size)
    pool_valid = sel_blk_exp & in_bounds & torch.gather(vmask, -1, safe_pos)
    pool_pos = torch.where(pool_valid, safe_pos, torch.zeros_like(safe_pos))
    return pool_pos, pool_valid


# ==============================================================================
# 4. Canonical Indexer Scoring & Combined Disjoint Global + SWA + Sink Attention
# ==============================================================================


if HAS_TRITON:

    @triton.jit
    def _sum_16x64_axis0_rn(x):
        """Exact contiguous pairwise `.rn` binary-butterfly reduction of `[16, 64]` -> `[64]`."""
        x_t = tl.trans(x)  # [64, 16]
        return _reduce_sum_axis1_rn(x_t, 64, 16)

    @triton.jit(do_not_specialize=["B", "S_q", "N_kv"])
    def _csa2_indexer_full_score_kernel(
        q_ptr,      # [B, S_q, H_idx, D_idx] contiguous bf16
        k_ptr,      # [B, N_kv, D_idx] contiguous bf16
        w_ptr,      # [B, S_q, H_idx] contiguous fp32
        out_ptr,    # [B, S_q, N_kv] contiguous fp32
        B,
        S_q,
        N_kv,
        inv_sqrt_d,
        H_IDX: tl.constexpr,
        H_PAD: tl.constexpr,
        Q_PACK: tl.constexpr,
        Q_STEPS: tl.constexpr,
        D_IDX: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """
        Tiled 0-ULP Canonical Lightning Indexer scoring
        `I_{b,t,j} = sum_h w_{t,h} * ReLU((q_{t,h} . k_j) / sqrt(D_idx))`.

        Packs `Q_PACK = 16 // H_PAD` queries into the exact `BLOCK_M = 16, BLOCK_N = 64`
        `mma.sync.m16n8k16` atom (0 dead Tensor Core lanes for `H_IDX=4`, zero WGMMA/UMMA
        promotion) and reuses a register-resident `K_tile` across `Q_STEPS` query packs
        (32 queries/CTA at `H_IDX=4`), reducing CTAs and K HBM reads by 32x while staying
        0-ULP bit-identical across `S_q=1` decode, `S_q=L` prefill, `B=1..N`, and `H100 == B200`.
        """
        tl.static_assert(Q_PACK * H_PAD == 16)
        pid_bq = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        q_per_cta: tl.constexpr = Q_PACK * Q_STEPS
        q_tiles = (S_q + q_per_cta - 1) // q_per_cta
        b_idx = pid_bq // q_tiles
        q_blk_start = (pid_bq % q_tiles) * q_per_cta

        d_offs = tl.arange(0, D_IDX)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        n_mask = n_offs < N_kv

        # Load K_tile [BLOCK_N, D_IDX] ONCE with 128-bit contiguous loads (compile-time D_IDX stride)
        k_base = k_ptr + (b_idx * N_kv) * D_IDX
        k_tile = tl.load(k_base + n_offs[:, None] * D_IDX + d_offs[None, :], mask=n_mask[:, None], other=0.0)
        k_tile_t = tl.trans(k_tile)

        row_id = tl.arange(0, 16)
        q_rel = row_id // H_PAD
        h_id = row_id % H_PAD
        q_base = q_ptr + (b_idx * S_q * H_IDX) * D_IDX
        w_base = w_ptr + (b_idx * S_q * H_IDX)
        out_base = out_ptr + (b_idx * S_q) * N_kv

        for qi in range(Q_STEPS):
            q_step = q_blk_start + qi * Q_PACK
            if q_step < S_q:
                sq = q_step + q_rel
                row_mask = (sq < S_q) & (h_id < H_IDX)
                q_row = tl.where(row_mask, sq.to(tl.int64) * H_IDX + h_id.to(tl.int64), 0)
                q_tile = tl.load(q_base + q_row[:, None] * D_IDX + d_offs[None, :], mask=row_mask[:, None], other=0.0)
                w_vec = tl.load(w_base + q_row, mask=row_mask, other=0.0).to(tl.float32)

                dots = _fmul_rn(tl.dot(q_tile, k_tile_t), inv_sqrt_d)
                act = tl.maximum(dots, 0.0)
                weighted = _fmul_rn(act, w_vec[:, None])
                weighted = tl.where(row_mask[:, None], weighted, 0.0)

                wt = tl.trans(weighted)  # [BLOCK_N, 16]
                if H_PAD == 1:
                    s = tl.reshape(wt, [BLOCK_N * Q_PACK])
                elif H_PAD == 2:
                    a1, b1 = tl.split(tl.reshape(wt, [BLOCK_N * Q_PACK, 2]))
                    s = _fadd_rn(a1, b1)
                elif H_PAD == 4:
                    a2, b2 = tl.split(tl.reshape(wt, [BLOCK_N * Q_PACK, 2, 2]))
                    s2 = _fadd_rn(a2, b2)
                    a1, b1 = tl.split(s2)
                    s = _fadd_rn(a1, b1)
                else:
                    s = _reduce_sum_axis1_rn(tl.reshape(wt, [BLOCK_N * Q_PACK, H_PAD]), BLOCK_N * Q_PACK, H_PAD)
                s = _fadd_rn(s, 0.0)

                if Q_PACK == 1:
                    tl.store(out_base + q_step * N_kv + n_offs, s, mask=n_mask)
                else:
                    out_tile = tl.trans(tl.reshape(s, [BLOCK_N, Q_PACK]))
                    sq_out = q_step + tl.arange(0, Q_PACK).to(tl.int64)
                    tl.store(
                        out_base + sq_out[:, None] * N_kv + n_offs[None, :],
                        out_tile,
                        mask=(sq_out[:, None] < S_q) & n_mask[None, :],
                    )

    @triton.jit(do_not_specialize=["B", "S_q", "N_kv", "P_len"])
    def _csa2_indexer_pool_score_kernel(
        q_ptr,      # [B, S_q, H_idx, D_idx] contiguous bf16
        k_ptr,      # [B, N_kv, D_idx] contiguous bf16
        w_ptr,      # [B, S_q, H_idx] contiguous fp32
        pool_ptr,   # [B, S_q, P_len] contiguous int64
        pvalid_ptr, # [B, S_q, P_len] contiguous uint8/bool
        out_ptr,    # [B, S_q, P_len] contiguous fp32
        B,
        S_q,
        N_kv,
        P_len,
        inv_sqrt_d,
        H_IDX: tl.constexpr,
        D_IDX: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Canonical Lightning Indexer scoring restricted strictly to HSI pool positions `P_t`."""
        pid_bs = tl.program_id(0).to(tl.int64)
        pid_p = tl.program_id(1).to(tl.int64)
        b_idx = pid_bs // S_q

        h_offs = tl.arange(0, 16)
        h_mask = h_offs < H_IDX
        d_offs = tl.arange(0, D_IDX)
        p_offs = pid_p * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        p_in = p_offs < P_len

        pv = tl.load(pvalid_ptr + pid_bs * P_len + p_offs, mask=p_in, other=0) != 0
        p_mask = p_in & pv
        k_pos = tl.load(pool_ptr + pid_bs * P_len + p_offs, mask=p_mask, other=0).to(tl.int64)

        q_base = q_ptr + (pid_bs * H_IDX) * D_IDX
        q_tile = tl.load(q_base + h_offs[:, None].to(tl.int64) * D_IDX + d_offs[None, :], mask=h_mask[:, None], other=0.0)

        k_base = k_ptr + (b_idx * N_kv) * D_IDX
        k_tile = tl.load(k_base + k_pos[:, None] * D_IDX + d_offs[None, :], mask=p_mask[:, None], other=0.0)

        w_vec = tl.load(w_ptr + pid_bs * H_IDX + h_offs.to(tl.int64), mask=h_mask, other=0.0).to(tl.float32)

        dots = _fmul_rn(tl.dot(q_tile, tl.trans(k_tile)), inv_sqrt_d)
        act = tl.maximum(dots, 0.0)
        weighted = _fmul_rn(act, w_vec[:, None])
        weighted = tl.where(h_mask[:, None], weighted, 0.0)
        scores = _sum_16x64_axis0_rn(weighted)
        scores = tl.where(p_mask, scores, -1.0e30)
        tl.store(out_ptr + pid_bs * P_len + p_offs, scores, mask=p_in)

    @triton.jit
    def _csa2_dot(a, b, IS_FP32: tl.constexpr):
        if IS_FP32:
            return tl.dot(a, b, input_precision="ieee")
        return tl.dot(a, b)

    @triton.jit
    def _load_dc_tile(base_ptr, row_idx_64, d_offs, row_mask, d_mask, D_C: tl.constexpr, EVEN_DC: tl.constexpr):
        ptrs = base_ptr + row_idx_64[:, None] * D_C + d_offs[None, :]
        if EVEN_DC:
            return tl.load(ptrs, mask=row_mask[:, None], other=0.0)
        return tl.load(ptrs, mask=row_mask[:, None] & d_mask[None, :], other=0.0)

    @triton.jit
    def _store_dc_tile(base_ptr, row_idx_64, d_offs, val, row_mask, d_mask, D_C: tl.constexpr, EVEN_DC: tl.constexpr):
        ptrs = base_ptr + row_idx_64[:, None] * D_C + d_offs[None, :]
        if EVEN_DC:
            tl.store(ptrs, val, mask=row_mask[:, None])
        else:
            tl.store(ptrs, val, mask=row_mask[:, None] & d_mask[None, :])

    @triton.jit
    def _atomic_add_dc_tile(
        base_ptr, row_idx_64, d_offs, val, row_mask, d_mask, D_C: tl.constexpr, EVEN_DC: tl.constexpr
    ):
        ptrs = base_ptr + row_idx_64[:, None] * D_C + d_offs[None, :]
        if EVEN_DC:
            tl.atomic_add(ptrs, val, mask=tl.broadcast_to(row_mask[:, None], val.shape), sem="relaxed")
        else:
            tl.atomic_add(ptrs, val, mask=row_mask[:, None] & d_mask[None, :], sem="relaxed")

    @triton.jit(
        do_not_specialize=[
            "B", "S_q", "S_swa", "S_glb", "K_sel", "WINDOW", "SWA_MIN_POS", "SWA_BASE_POS",
        ]
    )
    def _csa2_combined_attn_fwd_kernel(
        Q_ptr,          # [B, S_q, H, D_C] contiguous bf16/fp32
        C_swa_ptr,      # [B, S_swa, D_C] contiguous bf16/fp32
        C_glb_ptr,      # [B, S_glb, D_C] contiguous bf16/fp32 (dummy if not HAS_GLOBAL)
        G_idx_ptr,      # [B, S_q, K_sel] contiguous int64
        G_val_ptr,      # [B, S_q, K_sel] contiguous uint8
        G_scr_ptr,      # [B, S_q, K_sel] contiguous fp32
        Q_pos_ptr,      # [S_q] contiguous int32
        Sinks_ptr,      # [H] contiguous fp32
        Out_ptr,        # [B, S_q, H, D_C] contiguous bf16/fp32
        LSE_ptr,        # [B, S_q, H] contiguous fp32 (dummy if not RETURN_LSE)
        B,
        S_q,
        S_swa,
        S_glb,
        K_sel,
        WINDOW,
        SWA_MIN_POS,
        SWA_BASE_POS,
        sm_scale,
        idx_bias_scale,
        H_LEN: tl.constexpr,
        D_C: tl.constexpr,
        N_CHUNKS: tl.constexpr,
        BLOCK_DC: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_N: tl.constexpr,
        EVEN_DC: tl.constexpr,
        HAS_GLOBAL: tl.constexpr,
        HAS_IDX_BIAS: tl.constexpr,
        IS_CANONICAL: tl.constexpr,
        RETURN_LSE: tl.constexpr,
        IS_FP32: tl.constexpr,
        KEEP_Q_IN_REGS: tl.constexpr,
    ):
        """
        128-bit vectorized, zero-spill fused Shared-KV MQA (`k = v = c`) forward combining:
          1. Selected ascending Global Top-K entries (with optional differentiable indexer bias),
          2. Fresh per-layer Local SWA-W entries `[max(SWA_MIN_POS, t - W + 1) .. t]`,
          3. Learned per-head attention sink `exp(z'_h)`,
          4. Optional FP32 `LSE` emission for zero-recompute fused Flash-CSA2 backward.

        Uses compile-time `D_C` row stride and literal `1` inner stride for full `LDG.128`/`STG.128`
        vectorization, keeps `q0..q3` register-resident, and streams one `[BLOCK_N, BLOCK_DC]` KV
        chunk at a time (`BLOCK_H <= 32` at `D_C=512` for 0 spills on H100 and 0 TMEM overflow on B200).
        """
        LOG2E: tl.constexpr = 1.4426950408889634
        pid_bs = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        b_idx = pid_bs // S_q
        sq_idx = pid_bs % S_q

        h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H_LEN
        h_offs_64 = h_offs.to(tl.int64)

        n_offs = tl.arange(0, BLOCK_N)
        d0_offs = tl.arange(0, BLOCK_DC)
        d0_mask = d0_offs < D_C

        q_base = Q_ptr + pid_bs * (H_LEN * D_C)
        acc0 = tl.zeros([BLOCK_H, BLOCK_DC], dtype=tl.float32)
        if KEEP_Q_IN_REGS:
            q0 = _load_dc_tile(q_base, h_offs_64, d0_offs, h_mask, d0_mask, D_C, EVEN_DC)

        if N_CHUNKS >= 2:
            d1_offs = BLOCK_DC + d0_offs
            d1_mask = d1_offs < D_C
            acc1 = tl.zeros([BLOCK_H, BLOCK_DC], dtype=tl.float32)
            if KEEP_Q_IN_REGS:
                q1 = _load_dc_tile(q_base, h_offs_64, d1_offs, h_mask, d1_mask, D_C, EVEN_DC)
        if N_CHUNKS >= 4:
            d2_offs = 2 * BLOCK_DC + d0_offs
            d2_mask = d2_offs < D_C
            acc2 = tl.zeros([BLOCK_H, BLOCK_DC], dtype=tl.float32)

            d3_offs = 3 * BLOCK_DC + d0_offs
            d3_mask = d3_offs < D_C
            acc3 = tl.zeros([BLOCK_H, BLOCK_DC], dtype=tl.float32)
            if KEEP_Q_IN_REGS:
                q2 = _load_dc_tile(q_base, h_offs_64, d2_offs, h_mask, d2_mask, D_C, EVEN_DC)
                q3 = _load_dc_tile(q_base, h_offs_64, d3_offs, h_mask, d3_mask, D_C, EVEN_DC)

        m_i = tl.full([BLOCK_H], -1.0e30, dtype=tl.float32)
        l_i = tl.zeros([BLOCK_H], dtype=tl.float32)

        # Phase A: Selected ascending Global Top-K entries (`k = v = c_global`)
        if HAS_GLOBAL:
            c_glb_base = C_glb_ptr + (b_idx * S_glb) * D_C
            gi_base = G_idx_ptr + pid_bs * K_sel
            gv_base = G_val_ptr + pid_bs * K_sel
            gs_base = G_scr_ptr + pid_bs * K_sel
            n_g_pages = (K_sel + BLOCK_N - 1) // BLOCK_N
            for gp in range(n_g_pages):
                g_offs = gp * BLOCK_N + n_offs
                g_in = g_offs < K_sel
                gv = tl.load(gv_base + g_offs, mask=g_in, other=0) != 0
                g_mask = g_in & gv
                if tl.sum(g_mask.to(tl.int32), axis=0) > 0:
                    g_pos = tl.load(gi_base + g_offs, mask=g_mask, other=0).to(tl.int64)

                    c0 = _load_dc_tile(c_glb_base, g_pos, d0_offs, g_mask, d0_mask, D_C, EVEN_DC)
                    q0_u = q0 if KEEP_Q_IN_REGS else _load_dc_tile(q_base, h_offs_64, d0_offs, h_mask, d0_mask, D_C, EVEN_DC)
                    qk = _csa2_dot(q0_u, tl.trans(c0), IS_FP32)

                    if N_CHUNKS >= 2:
                        c1 = _load_dc_tile(c_glb_base, g_pos, d1_offs, g_mask, d1_mask, D_C, EVEN_DC)
                        q1_u = q1 if KEEP_Q_IN_REGS else _load_dc_tile(q_base, h_offs_64, d1_offs, h_mask, d1_mask, D_C, EVEN_DC)
                        d1_qk = _csa2_dot(q1_u, tl.trans(c1), IS_FP32)
                        qk = _fadd_rn(qk, d1_qk) if IS_CANONICAL else (qk + d1_qk)

                    if N_CHUNKS >= 4:
                        c2 = _load_dc_tile(c_glb_base, g_pos, d2_offs, g_mask, d2_mask, D_C, EVEN_DC)
                        q2_u = q2 if KEEP_Q_IN_REGS else _load_dc_tile(q_base, h_offs_64, d2_offs, h_mask, d2_mask, D_C, EVEN_DC)
                        d2_qk = _csa2_dot(q2_u, tl.trans(c2), IS_FP32)
                        qk = _fadd_rn(qk, d2_qk) if IS_CANONICAL else (qk + d2_qk)

                        c3 = _load_dc_tile(c_glb_base, g_pos, d3_offs, g_mask, d3_mask, D_C, EVEN_DC)
                        q3_u = q3 if KEEP_Q_IN_REGS else _load_dc_tile(q_base, h_offs_64, d3_offs, h_mask, d3_mask, D_C, EVEN_DC)
                        d3_qk = _csa2_dot(q3_u, tl.trans(c3), IS_FP32)
                        qk = _fadd_rn(qk, d3_qk) if IS_CANONICAL else (qk + d3_qk)

                    qk = _fmul_rn(qk, sm_scale) if IS_CANONICAL else (qk * sm_scale)
                    if HAS_IDX_BIAS:
                        sc = tl.load(gs_base + g_offs, mask=g_mask, other=0.0).to(tl.float32)
                        if IS_CANONICAL:
                            qk = _fadd_rn(qk, _fmul_rn(sc[None, :], idx_bias_scale))
                        else:
                            qk = qk + sc[None, :] * idx_bias_scale

                    valid = g_mask[None, :] & h_mask[:, None]
                    qk = tl.where(valid, qk, -1.0e30)
                    m_p = tl.max(qk, axis=1)
                    p_valid = m_p > -1.0e20
                    m_p_safe = tl.where(p_valid, m_p, 0.0)
                    if IS_CANONICAL:
                        p_exp = tl.where(valid, _exp_f32(_fsub_rn(qk, m_p_safe[:, None])), 0.0)
                        l_p = _reduce_sum_axis1_rn(p_exp, BLOCK_H, BLOCK_N)
                    else:
                        p_exp = tl.where(valid, tl.math.exp2((qk - m_p_safe[:, None]) * LOG2E), 0.0)
                        l_p = tl.sum(p_exp, axis=1)

                    m_new = tl.maximum(m_i, m_p)
                    has_prev = m_i > -1.0e20
                    m_new_valid = m_new > -1.0e20
                    m_i_safe = tl.where(has_prev, m_i, 0.0)
                    m_new_safe = tl.where(m_new_valid, m_new, 0.0)
                    if IS_CANONICAL:
                        alpha = tl.where(has_prev & m_new_valid, _exp_f32(_fsub_rn(m_i_safe, m_new_safe)), 0.0)
                        beta = tl.where(p_valid, _exp_f32(_fsub_rn(m_p_safe, m_new_safe)), 0.0)
                        l_upd = _fadd_rn(_fmul_rn(l_i, alpha), _fmul_rn(l_p, beta))
                        p_scaled = _fmul_rn(p_exp, beta[:, None]).to(Q_ptr.dtype.element_ty)
                    else:
                        alpha = tl.where(has_prev & m_new_valid, tl.math.exp2((m_i_safe - m_new_safe) * LOG2E), 0.0)
                        beta = tl.where(p_valid, tl.math.exp2((m_p_safe - m_new_safe) * LOG2E), 0.0)
                        l_upd = l_i * alpha + l_p * beta
                        p_scaled = (p_exp * beta[:, None]).to(Q_ptr.dtype.element_ty)

                    if N_CHUNKS == 1:
                        pv0 = _csa2_dot(p_scaled, c0, IS_FP32)
                        acc0_upd = _fadd_rn(_fmul_rn(acc0, alpha[:, None]), pv0) if IS_CANONICAL else (acc0 * alpha[:, None] + pv0)
                        acc0 = tl.where(p_valid[:, None], acc0_upd, acc0)
                    elif N_CHUNKS == 2:
                        pv1 = _csa2_dot(p_scaled, c1, IS_FP32)
                        acc1_upd = _fadd_rn(_fmul_rn(acc1, alpha[:, None]), pv1) if IS_CANONICAL else (acc1 * alpha[:, None] + pv1)
                        acc1 = tl.where(p_valid[:, None], acc1_upd, acc1)
                        c0_v = _load_dc_tile(c_glb_base, g_pos, d0_offs, g_mask, d0_mask, D_C, EVEN_DC)
                        pv0 = _csa2_dot(p_scaled, c0_v, IS_FP32)
                        acc0_upd = _fadd_rn(_fmul_rn(acc0, alpha[:, None]), pv0) if IS_CANONICAL else (acc0 * alpha[:, None] + pv0)
                        acc0 = tl.where(p_valid[:, None], acc0_upd, acc0)
                    else:
                        pv3 = _csa2_dot(p_scaled, c3, IS_FP32)
                        acc3_upd = _fadd_rn(_fmul_rn(acc3, alpha[:, None]), pv3) if IS_CANONICAL else (acc3 * alpha[:, None] + pv3)
                        acc3 = tl.where(p_valid[:, None], acc3_upd, acc3)

                        c0_v = _load_dc_tile(c_glb_base, g_pos, d0_offs, g_mask, d0_mask, D_C, EVEN_DC)
                        pv0 = _csa2_dot(p_scaled, c0_v, IS_FP32)
                        acc0_upd = _fadd_rn(_fmul_rn(acc0, alpha[:, None]), pv0) if IS_CANONICAL else (acc0 * alpha[:, None] + pv0)
                        acc0 = tl.where(p_valid[:, None], acc0_upd, acc0)

                        c1_v = _load_dc_tile(c_glb_base, g_pos, d1_offs, g_mask, d1_mask, D_C, EVEN_DC)
                        pv1 = _csa2_dot(p_scaled, c1_v, IS_FP32)
                        acc1_upd = _fadd_rn(_fmul_rn(acc1, alpha[:, None]), pv1) if IS_CANONICAL else (acc1 * alpha[:, None] + pv1)
                        acc1 = tl.where(p_valid[:, None], acc1_upd, acc1)

                        c2_v = _load_dc_tile(c_glb_base, g_pos, d2_offs, g_mask, d2_mask, D_C, EVEN_DC)
                        pv2 = _csa2_dot(p_scaled, c2_v, IS_FP32)
                        acc2_upd = _fadd_rn(_fmul_rn(acc2, alpha[:, None]), pv2) if IS_CANONICAL else (acc2 * alpha[:, None] + pv2)
                        acc2 = tl.where(p_valid[:, None], acc2_upd, acc2)

                    m_i = tl.where(p_valid, m_new, m_i)
                    l_i = tl.where(p_valid, l_upd, l_i)

        # Phase B: Fresh per-layer Local SWA-W entries `[max(SWA_MIN_POS, t - W + 1) .. t]`
        q_pos = tl.load(Q_pos_ptr + sq_idx).to(tl.int32)
        win_start = tl.maximum(SWA_MIN_POS, q_pos - WINDOW + 1)
        win_len = tl.maximum(q_pos - win_start + 1, 0)
        n_s_pages = (win_len + BLOCK_N - 1) // BLOCK_N
        c_swa_base = C_swa_ptr + (b_idx * S_swa) * D_C
        for sp in range(n_s_pages):
            s_rel = sp * BLOCK_N + n_offs
            k_pos = win_start + s_rel
            s_mask = (s_rel < win_len) & (k_pos >= SWA_BASE_POS) & (k_pos < (SWA_BASE_POS + S_swa))
            if tl.sum(s_mask.to(tl.int32), axis=0) > 0:
                phys_idx = tl.where(s_mask, (k_pos - SWA_BASE_POS).to(tl.int64), 0)

                s0 = _load_dc_tile(c_swa_base, phys_idx, d0_offs, s_mask, d0_mask, D_C, EVEN_DC)
                q0_u = q0 if KEEP_Q_IN_REGS else _load_dc_tile(q_base, h_offs_64, d0_offs, h_mask, d0_mask, D_C, EVEN_DC)
                qk = _csa2_dot(q0_u, tl.trans(s0), IS_FP32)

                if N_CHUNKS >= 2:
                    s1 = _load_dc_tile(c_swa_base, phys_idx, d1_offs, s_mask, d1_mask, D_C, EVEN_DC)
                    q1_u = q1 if KEEP_Q_IN_REGS else _load_dc_tile(q_base, h_offs_64, d1_offs, h_mask, d1_mask, D_C, EVEN_DC)
                    d1_qk = _csa2_dot(q1_u, tl.trans(s1), IS_FP32)
                    qk = _fadd_rn(qk, d1_qk) if IS_CANONICAL else (qk + d1_qk)

                if N_CHUNKS >= 4:
                    s2 = _load_dc_tile(c_swa_base, phys_idx, d2_offs, s_mask, d2_mask, D_C, EVEN_DC)
                    q2_u = q2 if KEEP_Q_IN_REGS else _load_dc_tile(q_base, h_offs_64, d2_offs, h_mask, d2_mask, D_C, EVEN_DC)
                    d2_qk = _csa2_dot(q2_u, tl.trans(s2), IS_FP32)
                    qk = _fadd_rn(qk, d2_qk) if IS_CANONICAL else (qk + d2_qk)

                    s3 = _load_dc_tile(c_swa_base, phys_idx, d3_offs, s_mask, d3_mask, D_C, EVEN_DC)
                    q3_u = q3 if KEEP_Q_IN_REGS else _load_dc_tile(q_base, h_offs_64, d3_offs, h_mask, d3_mask, D_C, EVEN_DC)
                    d3_qk = _csa2_dot(q3_u, tl.trans(s3), IS_FP32)
                    qk = _fadd_rn(qk, d3_qk) if IS_CANONICAL else (qk + d3_qk)

                qk = _fmul_rn(qk, sm_scale) if IS_CANONICAL else (qk * sm_scale)
                valid = s_mask[None, :] & h_mask[:, None]
                qk = tl.where(valid, qk, -1.0e30)
                m_p = tl.max(qk, axis=1)
                p_valid = m_p > -1.0e20
                m_p_safe = tl.where(p_valid, m_p, 0.0)
                if IS_CANONICAL:
                    p_exp = tl.where(valid, _exp_f32(_fsub_rn(qk, m_p_safe[:, None])), 0.0)
                    l_p = _reduce_sum_axis1_rn(p_exp, BLOCK_H, BLOCK_N)
                else:
                    p_exp = tl.where(valid, tl.math.exp2((qk - m_p_safe[:, None]) * LOG2E), 0.0)
                    l_p = tl.sum(p_exp, axis=1)

                m_new = tl.maximum(m_i, m_p)
                has_prev = m_i > -1.0e20
                m_new_valid = m_new > -1.0e20
                m_i_safe = tl.where(has_prev, m_i, 0.0)
                m_new_safe = tl.where(m_new_valid, m_new, 0.0)
                if IS_CANONICAL:
                    alpha = tl.where(has_prev & m_new_valid, _exp_f32(_fsub_rn(m_i_safe, m_new_safe)), 0.0)
                    beta = tl.where(p_valid, _exp_f32(_fsub_rn(m_p_safe, m_new_safe)), 0.0)
                    l_upd = _fadd_rn(_fmul_rn(l_i, alpha), _fmul_rn(l_p, beta))
                    p_scaled = _fmul_rn(p_exp, beta[:, None]).to(Q_ptr.dtype.element_ty)
                else:
                    alpha = tl.where(has_prev & m_new_valid, tl.math.exp2((m_i_safe - m_new_safe) * LOG2E), 0.0)
                    beta = tl.where(p_valid, tl.math.exp2((m_p_safe - m_new_safe) * LOG2E), 0.0)
                    l_upd = l_i * alpha + l_p * beta
                    p_scaled = (p_exp * beta[:, None]).to(Q_ptr.dtype.element_ty)

                if N_CHUNKS == 1:
                    pv0 = _csa2_dot(p_scaled, s0, IS_FP32)
                    acc0_upd = _fadd_rn(_fmul_rn(acc0, alpha[:, None]), pv0) if IS_CANONICAL else (acc0 * alpha[:, None] + pv0)
                    acc0 = tl.where(p_valid[:, None], acc0_upd, acc0)
                elif N_CHUNKS == 2:
                    pv1 = _csa2_dot(p_scaled, s1, IS_FP32)
                    acc1_upd = _fadd_rn(_fmul_rn(acc1, alpha[:, None]), pv1) if IS_CANONICAL else (acc1 * alpha[:, None] + pv1)
                    acc1 = tl.where(p_valid[:, None], acc1_upd, acc1)
                    s0_v = _load_dc_tile(c_swa_base, phys_idx, d0_offs, s_mask, d0_mask, D_C, EVEN_DC)
                    pv0 = _csa2_dot(p_scaled, s0_v, IS_FP32)
                    acc0_upd = _fadd_rn(_fmul_rn(acc0, alpha[:, None]), pv0) if IS_CANONICAL else (acc0 * alpha[:, None] + pv0)
                    acc0 = tl.where(p_valid[:, None], acc0_upd, acc0)
                else:
                    pv3 = _csa2_dot(p_scaled, s3, IS_FP32)
                    acc3_upd = _fadd_rn(_fmul_rn(acc3, alpha[:, None]), pv3) if IS_CANONICAL else (acc3 * alpha[:, None] + pv3)
                    acc3 = tl.where(p_valid[:, None], acc3_upd, acc3)

                    s0_v = _load_dc_tile(c_swa_base, phys_idx, d0_offs, s_mask, d0_mask, D_C, EVEN_DC)
                    pv0 = _csa2_dot(p_scaled, s0_v, IS_FP32)
                    acc0_upd = _fadd_rn(_fmul_rn(acc0, alpha[:, None]), pv0) if IS_CANONICAL else (acc0 * alpha[:, None] + pv0)
                    acc0 = tl.where(p_valid[:, None], acc0_upd, acc0)

                    s1_v = _load_dc_tile(c_swa_base, phys_idx, d1_offs, s_mask, d1_mask, D_C, EVEN_DC)
                    pv1 = _csa2_dot(p_scaled, s1_v, IS_FP32)
                    acc1_upd = _fadd_rn(_fmul_rn(acc1, alpha[:, None]), pv1) if IS_CANONICAL else (acc1 * alpha[:, None] + pv1)
                    acc1 = tl.where(p_valid[:, None], acc1_upd, acc1)

                    s2_v = _load_dc_tile(c_swa_base, phys_idx, d2_offs, s_mask, d2_mask, D_C, EVEN_DC)
                    pv2 = _csa2_dot(p_scaled, s2_v, IS_FP32)
                    acc2_upd = _fadd_rn(_fmul_rn(acc2, alpha[:, None]), pv2) if IS_CANONICAL else (acc2 * alpha[:, None] + pv2)
                    acc2 = tl.where(p_valid[:, None], acc2_upd, acc2)

                m_i = tl.where(p_valid, m_new, m_i)
                l_i = tl.where(p_valid, l_upd, l_i)

        # Phase C: Per-head learned attention sink `exp(z'_h)` fold, normalization, & optional LSE
        sk_val = tl.load(Sinks_ptr + h_offs_64, mask=h_mask, other=-1.0e30).to(tl.float32)
        sk_valid = sk_val > -1.0e20
        has_prev = m_i > -1.0e20
        m_tot = tl.where(sk_valid, tl.maximum(m_i, sk_val), m_i)
        m_tot_valid = m_tot > -1.0e20
        m_i_safe = tl.where(has_prev, m_i, 0.0)
        m_tot_safe = tl.where(m_tot_valid, m_tot, 0.0)
        sk_safe = tl.where(sk_valid, sk_val, 0.0)
        if IS_CANONICAL:
            alpha_sk = tl.where(has_prev & m_tot_valid, _exp_f32(_fsub_rn(m_i_safe, m_tot_safe)), 0.0)
            beta_sk = tl.where(sk_valid & m_tot_valid, _exp_f32(_fsub_rn(sk_safe, m_tot_safe)), 0.0)
            l_i = _fadd_rn(_fmul_rn(l_i, alpha_sk), beta_sk)
            acc0 = _fmul_rn(acc0, alpha_sk[:, None])
            if N_CHUNKS >= 2:
                acc1 = _fmul_rn(acc1, alpha_sk[:, None])
            if N_CHUNKS >= 4:
                acc2 = _fmul_rn(acc2, alpha_sk[:, None])
                acc3 = _fmul_rn(acc3, alpha_sk[:, None])
            has_any = l_i > 0.0
            inv_l = tl.where(has_any, _fdiv_rn(1.0, tl.maximum(l_i, 1.0e-30)), 0.0)
            out0 = _fmul_rn(acc0, inv_l[:, None])
            if N_CHUNKS >= 2:
                out1 = _fmul_rn(acc1, inv_l[:, None])
            if N_CHUNKS >= 4:
                out2 = _fmul_rn(acc2, inv_l[:, None])
                out3 = _fmul_rn(acc3, inv_l[:, None])
            if RETURN_LSE:
                lse = tl.where(has_any & m_tot_valid, _fadd_rn(m_tot_safe, _log_f32(tl.maximum(l_i, 1.0e-30))), -1.0e30)
        else:
            alpha_sk = tl.where(has_prev & m_tot_valid, tl.math.exp2((m_i_safe - m_tot_safe) * LOG2E), 0.0)
            beta_sk = tl.where(sk_valid & m_tot_valid, tl.math.exp2((sk_safe - m_tot_safe) * LOG2E), 0.0)
            l_i = l_i * alpha_sk + beta_sk
            acc0 = acc0 * alpha_sk[:, None]
            if N_CHUNKS >= 2:
                acc1 = acc1 * alpha_sk[:, None]
            if N_CHUNKS >= 4:
                acc2 = acc2 * alpha_sk[:, None]
                acc3 = acc3 * alpha_sk[:, None]
            has_any = l_i > 0.0
            inv_l = tl.where(has_any, 1.0 / tl.maximum(l_i, 1.0e-30), 0.0)
            out0 = acc0 * inv_l[:, None]
            if N_CHUNKS >= 2:
                out1 = acc1 * inv_l[:, None]
            if N_CHUNKS >= 4:
                out2 = acc2 * inv_l[:, None]
                out3 = acc3 * inv_l[:, None]
            if RETURN_LSE:
                lse = tl.where(has_any & m_tot_valid, m_tot_safe + tl.math.log(tl.maximum(l_i, 1.0e-30)), -1.0e30)

        out_base = Out_ptr + pid_bs * (H_LEN * D_C)
        _store_dc_tile(out_base, h_offs_64, d0_offs, out0.to(Out_ptr.dtype.element_ty), h_mask, d0_mask, D_C, EVEN_DC)
        if N_CHUNKS >= 2:
            _store_dc_tile(out_base, h_offs_64, d1_offs, out1.to(Out_ptr.dtype.element_ty), h_mask, d1_mask, D_C, EVEN_DC)
        if N_CHUNKS >= 4:
            _store_dc_tile(out_base, h_offs_64, d2_offs, out2.to(Out_ptr.dtype.element_ty), h_mask, d2_mask, D_C, EVEN_DC)
            _store_dc_tile(out_base, h_offs_64, d3_offs, out3.to(Out_ptr.dtype.element_ty), h_mask, d3_mask, D_C, EVEN_DC)
        if RETURN_LSE:
            tl.store(LSE_ptr + pid_bs * H_LEN + h_offs_64, lse, mask=h_mask)

    @triton.jit
    def _csa2_bwd_preprocess_kernel(
        O_ptr,
        dO_ptr,
        D_ptr,
        H_LEN: tl.constexpr,
        D_C: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
        EVEN_D: tl.constexpr,
    ):
        """Compute FlashAttention-2/3 scalar inner-product `D[b, sq, h] = sum_d dO * O` in FP32."""
        pid_bs = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H_LEN
        h_offs_64 = h_offs.to(tl.int64)
        o_base = O_ptr + pid_bs * (H_LEN * D_C)
        do_base = dO_ptr + pid_bs * (H_LEN * D_C)
        acc = tl.zeros([BLOCK_H], dtype=tl.float32)
        d_offs = tl.arange(0, BLOCK_D)
        for d0 in tl.static_range(0, D_C, BLOCK_D):
            di = d0 + d_offs
            dm = di < D_C
            o_v = _load_dc_tile(o_base, h_offs_64, di, h_mask, dm, D_C, EVEN_D).to(tl.float32)
            do_v = _load_dc_tile(do_base, h_offs_64, di, h_mask, dm, D_C, EVEN_D).to(tl.float32)
            acc += tl.sum(o_v * do_v, axis=1)
        tl.store(D_ptr + pid_bs * H_LEN + h_offs_64, acc, mask=h_mask)

    @triton.jit(
        do_not_specialize=[
            "B", "S_q", "S_swa", "S_glb", "K_sel", "WINDOW", "SWA_MIN_POS", "SWA_BASE_POS",
        ]
    )
    def _csa2_bwd_kernel(
        Q_ptr,          # [B, S_q, H, D_C] contiguous
        dO_ptr,         # [B, S_q, H, D_C] contiguous
        LSE_ptr,        # [B, S_q, H] contiguous fp32
        D_ptr,          # [B, S_q, H] contiguous fp32
        C_swa_ptr,      # [B, S_swa, D_C] contiguous
        C_glb_ptr,      # [B, S_glb, D_C] contiguous
        G_idx_ptr,      # [B, S_q, K_sel] contiguous int64
        G_val_ptr,      # [B, S_q, K_sel] contiguous uint8
        G_scr_ptr,      # [B, S_q, K_sel] contiguous fp32
        Q_pos_ptr,      # [S_q] contiguous int32
        Sinks_ptr,      # [H] contiguous fp32
        dQ_ptr,         # [B, S_q, H, D_C] contiguous
        dC_swa_ptr,     # [B, S_swa, D_C] contiguous fp32 (atomic_add)
        dC_glb_ptr,     # [B, S_glb, D_C] contiguous fp32 (atomic_add)
        dG_scr_ptr,     # [B, S_q, K_sel] contiguous fp32
        dSinks_ptr,     # [H] contiguous fp32 (atomic_add)
        B,
        S_q,
        S_swa,
        S_glb,
        K_sel,
        WINDOW,
        SWA_MIN_POS,
        SWA_BASE_POS,
        sm_scale,
        idx_bias_scale,
        H_LEN: tl.constexpr,
        D_C: tl.constexpr,
        N_CHUNKS: tl.constexpr,
        BLOCK_DC: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_N: tl.constexpr,
        EVEN_DC: tl.constexpr,
        HAS_GLOBAL: tl.constexpr,
        HAS_IDX_BIAS: tl.constexpr,
        COMPUTE_DC_GLB: tl.constexpr,
        COMPUTE_DC_SWA: tl.constexpr,
        COMPUTE_DSCR: tl.constexpr,
        COMPUTE_DSINKS: tl.constexpr,
        GRID_H_SINGLE: tl.constexpr,
        IS_FP32: tl.constexpr,
        KEEP_Q_DO_IN_REGS: tl.constexpr,
    ):
        """
        128-bit vectorized, zero-spill fused Triton Flash-CSA2 backward for Shared-KV MQA (`k = v = c`)
        seeded directly from `(O, LSE, D)` in full FP32 softmax precision (zero BF16 `S` truncation even
        on sharp BOS attention sinks). Keeps `q0..q3` and `do0..do3` register-resident (`BLOCK_H <= 32`
        at `D_C=512` -> 0 H100 register spills & 0 B200 TMEM overflow).
        """
        LOG2E: tl.constexpr = 1.4426950408889634
        pid_bs = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        b_idx = pid_bs // S_q
        sq_idx = pid_bs % S_q

        h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H_LEN
        h_offs_64 = h_offs.to(tl.int64)

        n_offs = tl.arange(0, BLOCK_N)
        d0_offs = tl.arange(0, BLOCK_DC)
        d0_mask = d0_offs < D_C

        q_base = Q_ptr + pid_bs * (H_LEN * D_C)
        do_base = dO_ptr + pid_bs * (H_LEN * D_C)
        lse_vec = tl.load(LSE_ptr + pid_bs * H_LEN + h_offs_64, mask=h_mask, other=-1.0e30).to(tl.float32)
        d_vec = tl.load(D_ptr + pid_bs * H_LEN + h_offs_64, mask=h_mask, other=0.0).to(tl.float32)
        lse_ok = lse_vec > -1.0e20

        dq0 = tl.zeros([BLOCK_H, BLOCK_DC], dtype=tl.float32)
        if KEEP_Q_DO_IN_REGS:
            q0_r = _load_dc_tile(q_base, h_offs_64, d0_offs, h_mask, d0_mask, D_C, EVEN_DC)
            do0_r = _load_dc_tile(do_base, h_offs_64, d0_offs, h_mask, d0_mask, D_C, EVEN_DC)
        if N_CHUNKS >= 2:
            d1_offs = BLOCK_DC + d0_offs
            d1_mask = d1_offs < D_C
            dq1 = tl.zeros([BLOCK_H, BLOCK_DC], dtype=tl.float32)
            if KEEP_Q_DO_IN_REGS:
                q1_r = _load_dc_tile(q_base, h_offs_64, d1_offs, h_mask, d1_mask, D_C, EVEN_DC)
                do1_r = _load_dc_tile(do_base, h_offs_64, d1_offs, h_mask, d1_mask, D_C, EVEN_DC)
        if N_CHUNKS >= 4:
            d2_offs = 2 * BLOCK_DC + d0_offs
            d2_mask = d2_offs < D_C
            dq2 = tl.zeros([BLOCK_H, BLOCK_DC], dtype=tl.float32)

            d3_offs = 3 * BLOCK_DC + d0_offs
            d3_mask = d3_offs < D_C
            dq3 = tl.zeros([BLOCK_H, BLOCK_DC], dtype=tl.float32)
            if KEEP_Q_DO_IN_REGS:
                q2_r = _load_dc_tile(q_base, h_offs_64, d2_offs, h_mask, d2_mask, D_C, EVEN_DC)
                do2_r = _load_dc_tile(do_base, h_offs_64, d2_offs, h_mask, d2_mask, D_C, EVEN_DC)
                q3_r = _load_dc_tile(q_base, h_offs_64, d3_offs, h_mask, d3_mask, D_C, EVEN_DC)
                do3_r = _load_dc_tile(do_base, h_offs_64, d3_offs, h_mask, d3_mask, D_C, EVEN_DC)

        # Phase A: Selected Global Top-K backward
        if HAS_GLOBAL:
            c_glb_base = C_glb_ptr + (b_idx * S_glb) * D_C
            dc_glb_base = dC_glb_ptr + (b_idx * S_glb) * D_C
            gi_base = G_idx_ptr + pid_bs * K_sel
            gv_base = G_val_ptr + pid_bs * K_sel
            gs_base = G_scr_ptr + pid_bs * K_sel
            dgs_base = dG_scr_ptr + pid_bs * K_sel
            n_g_pages = (K_sel + BLOCK_N - 1) // BLOCK_N
            for gp in range(n_g_pages):
                g_offs = gp * BLOCK_N + n_offs
                g_in = g_offs < K_sel
                gv = tl.load(gv_base + g_offs, mask=g_in, other=0) != 0
                g_mask = g_in & gv
                if tl.sum(g_mask.to(tl.int32), axis=0) > 0:
                    g_pos = tl.load(gi_base + g_offs, mask=g_mask, other=0).to(tl.int64)

                    c0 = _load_dc_tile(c_glb_base, g_pos, d0_offs, g_mask, d0_mask, D_C, EVEN_DC)
                    q0_u = q0_r if KEEP_Q_DO_IN_REGS else _load_dc_tile(q_base, h_offs_64, d0_offs, h_mask, d0_mask, D_C, EVEN_DC)
                    s = _csa2_dot(q0_u, tl.trans(c0), IS_FP32)
                    do0_u = do0_r if KEEP_Q_DO_IN_REGS else _load_dc_tile(do_base, h_offs_64, d0_offs, h_mask, d0_mask, D_C, EVEN_DC)
                    dp = _csa2_dot(do0_u, tl.trans(c0), IS_FP32)

                    if N_CHUNKS >= 2:
                        c1 = _load_dc_tile(c_glb_base, g_pos, d1_offs, g_mask, d1_mask, D_C, EVEN_DC)
                        q1_u = q1_r if KEEP_Q_DO_IN_REGS else _load_dc_tile(q_base, h_offs_64, d1_offs, h_mask, d1_mask, D_C, EVEN_DC)
                        s = s + _csa2_dot(q1_u, tl.trans(c1), IS_FP32)
                        do1_u = do1_r if KEEP_Q_DO_IN_REGS else _load_dc_tile(do_base, h_offs_64, d1_offs, h_mask, d1_mask, D_C, EVEN_DC)
                        dp = dp + _csa2_dot(do1_u, tl.trans(c1), IS_FP32)

                    if N_CHUNKS >= 4:
                        c2 = _load_dc_tile(c_glb_base, g_pos, d2_offs, g_mask, d2_mask, D_C, EVEN_DC)
                        q2_u = q2_r if KEEP_Q_DO_IN_REGS else _load_dc_tile(q_base, h_offs_64, d2_offs, h_mask, d2_mask, D_C, EVEN_DC)
                        s = s + _csa2_dot(q2_u, tl.trans(c2), IS_FP32)
                        do2_u = do2_r if KEEP_Q_DO_IN_REGS else _load_dc_tile(do_base, h_offs_64, d2_offs, h_mask, d2_mask, D_C, EVEN_DC)
                        dp = dp + _csa2_dot(do2_u, tl.trans(c2), IS_FP32)

                        c3 = _load_dc_tile(c_glb_base, g_pos, d3_offs, g_mask, d3_mask, D_C, EVEN_DC)
                        q3_u = q3_r if KEEP_Q_DO_IN_REGS else _load_dc_tile(q_base, h_offs_64, d3_offs, h_mask, d3_mask, D_C, EVEN_DC)
                        s = s + _csa2_dot(q3_u, tl.trans(c3), IS_FP32)
                        do3_u = do3_r if KEEP_Q_DO_IN_REGS else _load_dc_tile(do_base, h_offs_64, d3_offs, h_mask, d3_mask, D_C, EVEN_DC)
                        dp = dp + _csa2_dot(do3_u, tl.trans(c3), IS_FP32)

                    s = s * sm_scale
                    if HAS_IDX_BIAS:
                        sc = tl.load(gs_base + g_offs, mask=g_mask, other=0.0).to(tl.float32)
                        s = s + sc[None, :] * idx_bias_scale

                    valid = g_mask[None, :] & h_mask[:, None]
                    p = tl.where(valid & lse_ok[:, None], tl.math.exp2((s - lse_vec[:, None]) * LOG2E), 0.0)
                    ds = tl.where(valid, p * (dp - d_vec[:, None]), 0.0)

                    if COMPUTE_DSCR:
                        d_scr_p = tl.sum(ds, axis=0) * idx_bias_scale
                        if GRID_H_SINGLE:
                            tl.store(dgs_base + g_offs, d_scr_p, mask=g_mask)
                        else:
                            tl.atomic_add(dgs_base + g_offs, d_scr_p, mask=g_mask, sem="relaxed")

                    p_c = p if IS_FP32 else p.to(Q_ptr.dtype.element_ty)
                    ds_c = ds if IS_FP32 else ds.to(Q_ptr.dtype.element_ty)

                    if N_CHUNKS == 1:
                        dq0 = dq0 + _csa2_dot(ds_c, c0, IS_FP32)
                        if COMPUTE_DC_GLB:
                            dc0 = _csa2_dot(tl.trans(p_c), do0_u, IS_FP32) + _csa2_dot(tl.trans(ds_c), q0_u, IS_FP32) * sm_scale
                            _atomic_add_dc_tile(dc_glb_base, g_pos, d0_offs, dc0, g_mask, d0_mask, D_C, EVEN_DC)
                    elif N_CHUNKS == 2:
                        dq1 = dq1 + _csa2_dot(ds_c, c1, IS_FP32)
                        if COMPUTE_DC_GLB:
                            dc1 = _csa2_dot(tl.trans(p_c), do1_u, IS_FP32) + _csa2_dot(tl.trans(ds_c), q1_u, IS_FP32) * sm_scale
                            _atomic_add_dc_tile(dc_glb_base, g_pos, d1_offs, dc1, g_mask, d1_mask, D_C, EVEN_DC)
                        c0_b = _load_dc_tile(c_glb_base, g_pos, d0_offs, g_mask, d0_mask, D_C, EVEN_DC)
                        dq0 = dq0 + _csa2_dot(ds_c, c0_b, IS_FP32)
                        if COMPUTE_DC_GLB:
                            do0_b = do0_r if KEEP_Q_DO_IN_REGS else _load_dc_tile(do_base, h_offs_64, d0_offs, h_mask, d0_mask, D_C, EVEN_DC)
                            q0_b = q0_r if KEEP_Q_DO_IN_REGS else _load_dc_tile(q_base, h_offs_64, d0_offs, h_mask, d0_mask, D_C, EVEN_DC)
                            dc0 = _csa2_dot(tl.trans(p_c), do0_b, IS_FP32) + _csa2_dot(tl.trans(ds_c), q0_b, IS_FP32) * sm_scale
                            _atomic_add_dc_tile(dc_glb_base, g_pos, d0_offs, dc0, g_mask, d0_mask, D_C, EVEN_DC)
                    else:
                        dq3 = dq3 + _csa2_dot(ds_c, c3, IS_FP32)
                        if COMPUTE_DC_GLB:
                            dc3 = _csa2_dot(tl.trans(p_c), do3_u, IS_FP32) + _csa2_dot(tl.trans(ds_c), q3_u, IS_FP32) * sm_scale
                            _atomic_add_dc_tile(dc_glb_base, g_pos, d3_offs, dc3, g_mask, d3_mask, D_C, EVEN_DC)

                        c0_b = _load_dc_tile(c_glb_base, g_pos, d0_offs, g_mask, d0_mask, D_C, EVEN_DC)
                        dq0 = dq0 + _csa2_dot(ds_c, c0_b, IS_FP32)
                        if COMPUTE_DC_GLB:
                            do0_b = do0_r if KEEP_Q_DO_IN_REGS else _load_dc_tile(do_base, h_offs_64, d0_offs, h_mask, d0_mask, D_C, EVEN_DC)
                            q0_b = q0_r if KEEP_Q_DO_IN_REGS else _load_dc_tile(q_base, h_offs_64, d0_offs, h_mask, d0_mask, D_C, EVEN_DC)
                            dc0 = _csa2_dot(tl.trans(p_c), do0_b, IS_FP32) + _csa2_dot(tl.trans(ds_c), q0_b, IS_FP32) * sm_scale
                            _atomic_add_dc_tile(dc_glb_base, g_pos, d0_offs, dc0, g_mask, d0_mask, D_C, EVEN_DC)

                        c1_b = _load_dc_tile(c_glb_base, g_pos, d1_offs, g_mask, d1_mask, D_C, EVEN_DC)
                        dq1 = dq1 + _csa2_dot(ds_c, c1_b, IS_FP32)
                        if COMPUTE_DC_GLB:
                            do1_b = do1_r if KEEP_Q_DO_IN_REGS else _load_dc_tile(do_base, h_offs_64, d1_offs, h_mask, d1_mask, D_C, EVEN_DC)
                            q1_b = q1_r if KEEP_Q_DO_IN_REGS else _load_dc_tile(q_base, h_offs_64, d1_offs, h_mask, d1_mask, D_C, EVEN_DC)
                            dc1 = _csa2_dot(tl.trans(p_c), do1_b, IS_FP32) + _csa2_dot(tl.trans(ds_c), q1_b, IS_FP32) * sm_scale
                            _atomic_add_dc_tile(dc_glb_base, g_pos, d1_offs, dc1, g_mask, d1_mask, D_C, EVEN_DC)

                        c2_b = _load_dc_tile(c_glb_base, g_pos, d2_offs, g_mask, d2_mask, D_C, EVEN_DC)
                        dq2 = dq2 + _csa2_dot(ds_c, c2_b, IS_FP32)
                        if COMPUTE_DC_GLB:
                            do2_b = do2_r if KEEP_Q_DO_IN_REGS else _load_dc_tile(do_base, h_offs_64, d2_offs, h_mask, d2_mask, D_C, EVEN_DC)
                            q2_b = q2_r if KEEP_Q_DO_IN_REGS else _load_dc_tile(q_base, h_offs_64, d2_offs, h_mask, d2_mask, D_C, EVEN_DC)
                            dc2 = _csa2_dot(tl.trans(p_c), do2_b, IS_FP32) + _csa2_dot(tl.trans(ds_c), q2_b, IS_FP32) * sm_scale
                            _atomic_add_dc_tile(dc_glb_base, g_pos, d2_offs, dc2, g_mask, d2_mask, D_C, EVEN_DC)

        # Phase B: Local SWA-W backward
        q_pos = tl.load(Q_pos_ptr + sq_idx).to(tl.int32)
        win_start = tl.maximum(SWA_MIN_POS, q_pos - WINDOW + 1)
        win_len = tl.maximum(q_pos - win_start + 1, 0)
        n_s_pages = (win_len + BLOCK_N - 1) // BLOCK_N
        c_swa_base = C_swa_ptr + (b_idx * S_swa) * D_C
        dc_swa_base = dC_swa_ptr + (b_idx * S_swa) * D_C
        for sp in range(n_s_pages):
            s_rel = sp * BLOCK_N + n_offs
            k_pos = win_start + s_rel
            s_mask = (s_rel < win_len) & (k_pos >= SWA_BASE_POS) & (k_pos < (SWA_BASE_POS + S_swa))
            if tl.sum(s_mask.to(tl.int32), axis=0) > 0:
                phys_idx = tl.where(s_mask, (k_pos - SWA_BASE_POS).to(tl.int64), 0)

                s0 = _load_dc_tile(c_swa_base, phys_idx, d0_offs, s_mask, d0_mask, D_C, EVEN_DC)
                q0_u = q0_r if KEEP_Q_DO_IN_REGS else _load_dc_tile(q_base, h_offs_64, d0_offs, h_mask, d0_mask, D_C, EVEN_DC)
                s = _csa2_dot(q0_u, tl.trans(s0), IS_FP32)
                do0_u = do0_r if KEEP_Q_DO_IN_REGS else _load_dc_tile(do_base, h_offs_64, d0_offs, h_mask, d0_mask, D_C, EVEN_DC)
                dp = _csa2_dot(do0_u, tl.trans(s0), IS_FP32)

                if N_CHUNKS >= 2:
                    s1 = _load_dc_tile(c_swa_base, phys_idx, d1_offs, s_mask, d1_mask, D_C, EVEN_DC)
                    q1_u = q1_r if KEEP_Q_DO_IN_REGS else _load_dc_tile(q_base, h_offs_64, d1_offs, h_mask, d1_mask, D_C, EVEN_DC)
                    s = s + _csa2_dot(q1_u, tl.trans(s1), IS_FP32)
                    do1_u = do1_r if KEEP_Q_DO_IN_REGS else _load_dc_tile(do_base, h_offs_64, d1_offs, h_mask, d1_mask, D_C, EVEN_DC)
                    dp = dp + _csa2_dot(do1_u, tl.trans(s1), IS_FP32)

                if N_CHUNKS >= 4:
                    s2 = _load_dc_tile(c_swa_base, phys_idx, d2_offs, s_mask, d2_mask, D_C, EVEN_DC)
                    q2_u = q2_r if KEEP_Q_DO_IN_REGS else _load_dc_tile(q_base, h_offs_64, d2_offs, h_mask, d2_mask, D_C, EVEN_DC)
                    s = s + _csa2_dot(q2_u, tl.trans(s2), IS_FP32)
                    do2_u = do2_r if KEEP_Q_DO_IN_REGS else _load_dc_tile(do_base, h_offs_64, d2_offs, h_mask, d2_mask, D_C, EVEN_DC)
                    dp = dp + _csa2_dot(do2_u, tl.trans(s2), IS_FP32)

                    s3 = _load_dc_tile(c_swa_base, phys_idx, d3_offs, s_mask, d3_mask, D_C, EVEN_DC)
                    q3_u = q3_r if KEEP_Q_DO_IN_REGS else _load_dc_tile(q_base, h_offs_64, d3_offs, h_mask, d3_mask, D_C, EVEN_DC)
                    s = s + _csa2_dot(q3_u, tl.trans(s3), IS_FP32)
                    do3_u = do3_r if KEEP_Q_DO_IN_REGS else _load_dc_tile(do_base, h_offs_64, d3_offs, h_mask, d3_mask, D_C, EVEN_DC)
                    dp = dp + _csa2_dot(do3_u, tl.trans(s3), IS_FP32)

                s = s * sm_scale
                valid = s_mask[None, :] & h_mask[:, None]
                p = tl.where(valid & lse_ok[:, None], tl.math.exp2((s - lse_vec[:, None]) * LOG2E), 0.0)
                ds = tl.where(valid, p * (dp - d_vec[:, None]), 0.0)
                p_c = p if IS_FP32 else p.to(Q_ptr.dtype.element_ty)
                ds_c = ds if IS_FP32 else ds.to(Q_ptr.dtype.element_ty)

                if N_CHUNKS == 1:
                    dq0 = dq0 + _csa2_dot(ds_c, s0, IS_FP32)
                    if COMPUTE_DC_SWA:
                        dc0 = _csa2_dot(tl.trans(p_c), do0_u, IS_FP32) + _csa2_dot(tl.trans(ds_c), q0_u, IS_FP32) * sm_scale
                        _atomic_add_dc_tile(dc_swa_base, phys_idx, d0_offs, dc0, s_mask, d0_mask, D_C, EVEN_DC)
                elif N_CHUNKS == 2:
                    dq1 = dq1 + _csa2_dot(ds_c, s1, IS_FP32)
                    if COMPUTE_DC_SWA:
                        dc1 = _csa2_dot(tl.trans(p_c), do1_u, IS_FP32) + _csa2_dot(tl.trans(ds_c), q1_u, IS_FP32) * sm_scale
                        _atomic_add_dc_tile(dc_swa_base, phys_idx, d1_offs, dc1, s_mask, d1_mask, D_C, EVEN_DC)
                    s0_b = _load_dc_tile(c_swa_base, phys_idx, d0_offs, s_mask, d0_mask, D_C, EVEN_DC)
                    dq0 = dq0 + _csa2_dot(ds_c, s0_b, IS_FP32)
                    if COMPUTE_DC_SWA:
                        do0_b = do0_r if KEEP_Q_DO_IN_REGS else _load_dc_tile(do_base, h_offs_64, d0_offs, h_mask, d0_mask, D_C, EVEN_DC)
                        q0_b = q0_r if KEEP_Q_DO_IN_REGS else _load_dc_tile(q_base, h_offs_64, d0_offs, h_mask, d0_mask, D_C, EVEN_DC)
                        dc0 = _csa2_dot(tl.trans(p_c), do0_b, IS_FP32) + _csa2_dot(tl.trans(ds_c), q0_b, IS_FP32) * sm_scale
                        _atomic_add_dc_tile(dc_swa_base, phys_idx, d0_offs, dc0, s_mask, d0_mask, D_C, EVEN_DC)
                else:
                    dq3 = dq3 + _csa2_dot(ds_c, s3, IS_FP32)
                    if COMPUTE_DC_SWA:
                        dc3 = _csa2_dot(tl.trans(p_c), do3_u, IS_FP32) + _csa2_dot(tl.trans(ds_c), q3_u, IS_FP32) * sm_scale
                        _atomic_add_dc_tile(dc_swa_base, phys_idx, d3_offs, dc3, s_mask, d3_mask, D_C, EVEN_DC)

                    s0_b = _load_dc_tile(c_swa_base, phys_idx, d0_offs, s_mask, d0_mask, D_C, EVEN_DC)
                    dq0 = dq0 + _csa2_dot(ds_c, s0_b, IS_FP32)
                    if COMPUTE_DC_SWA:
                        do0_b = do0_r if KEEP_Q_DO_IN_REGS else _load_dc_tile(do_base, h_offs_64, d0_offs, h_mask, d0_mask, D_C, EVEN_DC)
                        q0_b = q0_r if KEEP_Q_DO_IN_REGS else _load_dc_tile(q_base, h_offs_64, d0_offs, h_mask, d0_mask, D_C, EVEN_DC)
                        dc0 = _csa2_dot(tl.trans(p_c), do0_b, IS_FP32) + _csa2_dot(tl.trans(ds_c), q0_b, IS_FP32) * sm_scale
                        _atomic_add_dc_tile(dc_swa_base, phys_idx, d0_offs, dc0, s_mask, d0_mask, D_C, EVEN_DC)

                    s1_b = _load_dc_tile(c_swa_base, phys_idx, d1_offs, s_mask, d1_mask, D_C, EVEN_DC)
                    dq1 = dq1 + _csa2_dot(ds_c, s1_b, IS_FP32)
                    if COMPUTE_DC_SWA:
                        do1_b = do1_r if KEEP_Q_DO_IN_REGS else _load_dc_tile(do_base, h_offs_64, d1_offs, h_mask, d1_mask, D_C, EVEN_DC)
                        q1_b = q1_r if KEEP_Q_DO_IN_REGS else _load_dc_tile(q_base, h_offs_64, d1_offs, h_mask, d1_mask, D_C, EVEN_DC)
                        dc1 = _csa2_dot(tl.trans(p_c), do1_b, IS_FP32) + _csa2_dot(tl.trans(ds_c), q1_b, IS_FP32) * sm_scale
                        _atomic_add_dc_tile(dc_swa_base, phys_idx, d1_offs, dc1, s_mask, d1_mask, D_C, EVEN_DC)

                    s2_b = _load_dc_tile(c_swa_base, phys_idx, d2_offs, s_mask, d2_mask, D_C, EVEN_DC)
                    dq2 = dq2 + _csa2_dot(ds_c, s2_b, IS_FP32)
                    if COMPUTE_DC_SWA:
                        do2_b = do2_r if KEEP_Q_DO_IN_REGS else _load_dc_tile(do_base, h_offs_64, d2_offs, h_mask, d2_mask, D_C, EVEN_DC)
                        q2_b = q2_r if KEEP_Q_DO_IN_REGS else _load_dc_tile(q_base, h_offs_64, d2_offs, h_mask, d2_mask, D_C, EVEN_DC)
                        dc2 = _csa2_dot(tl.trans(p_c), do2_b, IS_FP32) + _csa2_dot(tl.trans(ds_c), q2_b, IS_FP32) * sm_scale
                        _atomic_add_dc_tile(dc_swa_base, phys_idx, d2_offs, dc2, s_mask, d2_mask, D_C, EVEN_DC)

        # Phase C: Store `dQ * sm_scale` and accumulate sink gradient `-p_sink * D`
        dq_base = dQ_ptr + pid_bs * (H_LEN * D_C)
        _store_dc_tile(dq_base, h_offs_64, d0_offs, (dq0 * sm_scale).to(dQ_ptr.dtype.element_ty), h_mask, d0_mask, D_C, EVEN_DC)
        if N_CHUNKS >= 2:
            _store_dc_tile(dq_base, h_offs_64, d1_offs, (dq1 * sm_scale).to(dQ_ptr.dtype.element_ty), h_mask, d1_mask, D_C, EVEN_DC)
        if N_CHUNKS >= 4:
            _store_dc_tile(dq_base, h_offs_64, d2_offs, (dq2 * sm_scale).to(dQ_ptr.dtype.element_ty), h_mask, d2_mask, D_C, EVEN_DC)
            _store_dc_tile(dq_base, h_offs_64, d3_offs, (dq3 * sm_scale).to(dQ_ptr.dtype.element_ty), h_mask, d3_mask, D_C, EVEN_DC)
        if COMPUTE_DSINKS:
            sk_val = tl.load(Sinks_ptr + h_offs_64, mask=h_mask, other=-1.0e30).to(tl.float32)
            sk_ok = (sk_val > -1.0e20) & lse_ok & h_mask
            p_sink = tl.where(sk_ok, tl.math.exp2((sk_val - lse_vec) * LOG2E), 0.0)
            d_sink = -p_sink * d_vec
            tl.atomic_add(dSinks_ptr + h_offs_64, d_sink, mask=h_mask, sem="relaxed")


    @triton.jit(do_not_specialize=["n_rows"])
    def _scatter_add_bf16_to_fp32_kernel(
        grad_ptr,   # [n_rows, D] bf16/fp16/fp32
        idx_ptr,    # [n_rows] int64 destination row in [0, total_dst)
        valid_ptr,  # [n_rows] uint8 (optional; unused if not HAS_VALID)
        out_ptr,    # [total_dst, D] fp32
        n_rows,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_VALID: tl.constexpr,
    ):
        """Hardware FP32 `atomic_add` scatter avoiding PyTorch BF16 `atomicCAS` livelock."""
        row = tl.program_id(0).to(tl.int64)
        if row >= n_rows:
            return
        if HAS_VALID:
            v = tl.load(valid_ptr + row)
            if v == 0:
                return
        dst = tl.load(idx_ptr + row).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        for d0 in tl.static_range(0, D, BLOCK_D):
            di = d0 + d_offs
            m = di < D
            g = tl.load(grad_ptr + row * D + di, mask=m, other=0.0).to(tl.float32)
            tl.atomic_add(out_ptr + dst * D + di, g, mask=m, sem="relaxed")


class _GatherRowsFP32ScatterFn(torch.autograd.Function):
    """
    Batched row gather `x[b, idx]` (`x: [B, S_kv, D]`, `idx: [B, ..., K]`) using native FP32
    hardware `atomic_add` in backward (eliminating PyTorch's BF16 `atomicCAS` contention stall).
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: torch.Tensor,
        idx: torch.Tensor,
        valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, S_kv, D = x.shape
        out_prefix = idx.shape[1:]
        b_offs = torch.arange(B, device=x.device, dtype=torch.int64).view(B, *([1] * (idx.ndim - 1))) * S_kv
        flat_idx = (idx.to(torch.int64) + b_offs).reshape(-1).contiguous()
        out = x.reshape(B * S_kv, D).index_select(0, flat_idx).view(B, *out_prefix, D)
        has_valid = valid is not None
        flat_valid = valid.reshape(-1).to(torch.uint8).contiguous() if valid is not None else torch.empty(0, device=x.device, dtype=torch.uint8)
        ctx.save_for_backward(flat_idx, flat_valid)
        ctx.x_shape = (B, S_kv, D)
        ctx.x_dtype = x.dtype
        ctx.has_valid = has_valid
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):  # type: ignore[override]
        flat_idx, flat_valid = ctx.saved_tensors
        B, S_kv, D = ctx.x_shape
        g2d = grad_out.reshape(-1, D).contiguous()
        n_rows = g2d.shape[0]
        out_f32 = torch.zeros((B * S_kv, D), dtype=torch.float32, device=grad_out.device)
        if n_rows > 0:
            if grad_out.is_cuda and HAS_TRITON:
                block_d = min(128, _next_pow2(D, min_val=16))
                _scatter_add_bf16_to_fp32_kernel[(n_rows,)](
                    g2d,
                    flat_idx,
                    flat_valid,
                    out_f32,
                    n_rows,
                    D=D,
                    BLOCK_D=block_d,
                    HAS_VALID=ctx.has_valid,
                    num_warps=4 if block_d >= 128 else 2,
                )
            elif ctx.has_valid:
                vm = flat_valid.to(torch.bool)
                out_f32.index_add_(0, flat_idx[vm], g2d[vm].float())
            else:
                out_f32.index_add_(0, flat_idx, g2d.float())
        return out_f32.view(B, S_kv, D).to(ctx.x_dtype), None, None


def _gather_rows_fast(x: torch.Tensor, idx: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
    """Fast batched row gather `x[b, idx]` with contention-free FP32 scatter-add backward."""
    if torch.is_grad_enabled() and x.requires_grad:
        return _GatherRowsFP32ScatterFn.apply(x, idx, valid)
    B, S_kv, D = x.shape
    b_offs = torch.arange(B, device=x.device, dtype=torch.int64).view(B, *([1] * (idx.ndim - 1))) * S_kv
    flat_idx = (idx.to(torch.int64) + b_offs).reshape(-1)
    return x.reshape(B * S_kv, D).index_select(0, flat_idx).view(B, *idx.shape[1:], D)


def _select_csa2_block_h(num_heads: int) -> int:
    return 32 if num_heads >= 32 else 16


def _cpu_bfly_sum_last(x: np.ndarray) -> np.ndarray:
    """Pairwise `.rn` FP32 binary-butterfly sum along the last axis (power-of-two width)."""
    cur = x
    while cur.shape[-1] > 1:
        cur = np.add(cur[..., 0::2], cur[..., 1::2], dtype=np.float32)
    return cur[..., 0]


class _CanonicalIndexerScoresFn(torch.autograd.Function):
    """Differentiable wrapper keeping canonical `.rn` indexer forward bits exact under autograd."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        q_idx: torch.Tensor,
        k_idx: torch.Tensor,
        w_idx: torch.Tensor,
        pool_pos: torch.Tensor | None,
        pool_valid: torch.Tensor | None,
    ) -> torch.Tensor:
        with torch.no_grad():
            out = canonical_indexer_scores(
                q_idx, k_idx, w_idx, canonical=True, pool_pos=pool_pos, pool_valid=pool_valid
            )
        ctx.has_pool = pool_pos is not None
        empty = torch.empty(0, device=q_idx.device)
        ctx.save_for_backward(
            q_idx,
            k_idx,
            w_idx,
            pool_pos if pool_pos is not None else empty,
            pool_valid if pool_valid is not None else empty,
        )
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):  # type: ignore[override]
        q_idx, k_idx, w_idx, p_pos, p_val = ctx.saved_tensors
        pool_pos = p_pos if ctx.has_pool else None
        pool_valid = p_val if ctx.has_pool else None

        q_d = q_idx.detach().requires_grad_(ctx.needs_input_grad[0])
        k_d = k_idx.detach().requires_grad_(ctx.needs_input_grad[1])
        w_d = w_idx.detach().requires_grad_(ctx.needs_input_grad[2])
        targets = [t for t in (q_d, k_d, w_d) if t.requires_grad]
        with torch.enable_grad():
            y = canonical_indexer_scores(
                q_d, k_d, w_d, canonical=False, pool_pos=pool_pos, pool_valid=pool_valid
            )
            grads = torch.autograd.grad(y, targets, grad_out, allow_unused=True) if targets else ()
        g_it = iter(grads)
        return (
            next(g_it) if q_d.requires_grad else None,
            next(g_it) if k_d.requires_grad else None,
            next(g_it) if w_d.requires_grad else None,
            None,
            None,
        )


def canonical_indexer_scores(
    q_idx: torch.Tensor,
    k_idx: torch.Tensor,
    w_idx: torch.Tensor,
    *,
    canonical: bool = True,
    pool_pos: torch.Tensor | None = None,
    pool_valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Compute Lightning Indexer scores `I_{b,t,j} = sum_h w_{t,h} * ReLU((q_{t,h} . k_j) / sqrt(d_idx))`.

    When `pool_pos` is provided (`[B, S_q, P]`), scores `k_idx` strictly on positions inside `P_t`.
    """
    B, S_q, H_idx, D_idx = q_idx.shape
    N_kv = k_idx.shape[1]
    inv_sqrt_d = D_idx**-0.5

    if S_q == 0 or N_kv == 0 or (pool_pos is not None and pool_pos.shape[-1] == 0):
        out_n = 0 if pool_pos is None else pool_pos.shape[-1]
        return torch.empty((B, S_q, out_n), dtype=torch.float32, device=q_idx.device)

    any_grad = torch.is_grad_enabled() and (q_idx.requires_grad or k_idx.requires_grad or w_idx.requires_grad)
    if canonical and any_grad:
        return _CanonicalIndexerScoresFn.apply(q_idx, k_idx, w_idx, pool_pos, pool_valid)

    if canonical:
        if q_idx.is_cuda and HAS_TRITON and D_idx in (16, 32, 64, 128):
            q_c = q_idx.contiguous()
            k_c = k_idx.contiguous()
            w_c = w_idx.to(torch.float32).contiguous()
            block_n = 64
            if pool_pos is None:
                out = torch.empty((B, S_q, N_kv), dtype=torch.float32, device=q_idx.device)
                h_pad = _next_pow2(H_idx, min_val=1)
                q_pack = 16 // h_pad
                q_steps = 8 if S_q >= q_pack * 2 else 1
                q_per_cta = q_pack * q_steps
                q_tiles = (S_q + q_per_cta - 1) // q_per_cta
                g1 = (N_kv + block_n - 1) // block_n
                _csa2_indexer_full_score_kernel[(B * q_tiles, g1)](
                    q_c, k_c, w_c, out,
                    B, S_q, N_kv, float(inv_sqrt_d),
                    H_IDX=H_idx, H_PAD=h_pad, Q_PACK=q_pack, Q_STEPS=q_steps,
                    D_IDX=D_idx, BLOCK_N=block_n, num_warps=4,
                )
                return out
            assert pool_valid is not None
            p_c = pool_pos.to(torch.int64).contiguous()
            pv_c = pool_valid.to(torch.uint8).contiguous()
            P_len = p_c.shape[-1]
            out = torch.empty((B, S_q, P_len), dtype=torch.float32, device=q_idx.device)
            g1 = (P_len + block_n - 1) // block_n
            _csa2_indexer_pool_score_kernel[(B * S_q, g1)](
                q_c, k_c, w_c, p_c, pv_c, out,
                B, S_q, N_kv, P_len, float(inv_sqrt_d),
                H_IDX=H_idx, D_IDX=D_idx, BLOCK_N=block_n, num_warps=4,
            )
            return out

        # Exact row- and batch-independent CPU canonical FP32 reference
        q_np = q_idx.detach().cpu().to(torch.float32).numpy()  # [B, S_q, H_idx, D_idx]
        k_np = k_idx.detach().cpu().to(torch.float32).numpy()  # [B, N_kv, D_idx]
        w_np = w_idx.detach().cpu().to(torch.float32).numpy()  # [B, S_q, H_idx]
        inv_s = np.float32(inv_sqrt_d)
        d_pad = _next_pow2(D_idx, min_val=1)
        h_pad = 16
        if pool_pos is None:
            out_np = np.empty((B, S_q, N_kv), dtype=np.float32)
            for b in range(B):
                for sq in range(S_q):
                    prod = np.multiply(q_np[b, sq, :, None, :], k_np[b, None, :, :], dtype=np.float32)
                    if d_pad > D_idx:
                        pad_p = np.zeros((H_idx, N_kv, d_pad), dtype=np.float32)
                        pad_p[:, :, :D_idx] = prod
                        prod = pad_p
                    dots = np.multiply(_cpu_bfly_sum_last(prod), inv_s, dtype=np.float32)  # [H_idx, N_kv]
                    act = np.maximum(dots, np.float32(0.0))
                    wt = np.multiply(act, w_np[b, sq, :, None], dtype=np.float32)
                    wt_pad = np.zeros((N_kv, h_pad), dtype=np.float32)
                    wt_pad[:, :H_idx] = wt.T
                    out_np[b, sq] = _cpu_bfly_sum_last(wt_pad)
            return torch.from_numpy(out_np).to(device=q_idx.device)
        assert pool_valid is not None
        p_np = pool_pos.detach().cpu().to(torch.int64).numpy()
        pv_np = pool_valid.detach().cpu().to(torch.bool).numpy()
        P_len = p_np.shape[-1]
        out_np = np.full((B, S_q, P_len), np.float32(-1.0e30), dtype=np.float32)
        for b in range(B):
            for sq in range(S_q):
                kv_sel = k_np[b, p_np[b, sq]]  # [P_len, D_idx]
                prod = np.multiply(q_np[b, sq, :, None, :], kv_sel[None, :, :], dtype=np.float32)
                if d_pad > D_idx:
                    pad_p = np.zeros((H_idx, P_len, d_pad), dtype=np.float32)
                    pad_p[:, :, :D_idx] = prod
                    prod = pad_p
                dots = np.multiply(_cpu_bfly_sum_last(prod), inv_s, dtype=np.float32)
                act = np.maximum(dots, np.float32(0.0))
                wt = np.multiply(act, w_np[b, sq, :, None], dtype=np.float32)
                wt_pad = np.zeros((P_len, h_pad), dtype=np.float32)
                wt_pad[:, :H_idx] = wt.T
                sc = _cpu_bfly_sum_last(wt_pad)
                out_np[b, sq] = np.where(pv_np[b, sq], sc, np.float32(-1.0e30))
        return torch.from_numpy(out_np).to(device=q_idx.device)

    # Fast differentiable unconstrained Tensor-Core path (used in recompute/backward & stock)
    if pool_pos is None:
        q_flat = q_idx.reshape(B, S_q * H_idx, D_idx)
        dots = torch.bmm(q_flat, k_idx.transpose(-1, -2)).float().view(B, S_q, H_idx, N_kv) * inv_sqrt_d
        return (F.relu(dots) * w_idx.float().unsqueeze(-1)).sum(dim=2)

    assert pool_valid is not None
    P_len = pool_pos.shape[-1]
    k_sel = _gather_rows_fast(k_idx, pool_pos, pool_valid)  # [B, S_q, P_len, D_idx]
    dots = torch.matmul(
        q_idx.reshape(B * S_q, H_idx, D_idx),
        k_sel.reshape(B * S_q, P_len, D_idx).transpose(-1, -2),
    ).float().view(B, S_q, H_idx, P_len) * inv_sqrt_d
    scores = (F.relu(dots) * w_idx.float().unsqueeze(-1)).sum(dim=2)
    return torch.where(pool_valid, scores, torch.full_like(scores, -1.0e30))


def _cpu_csa2_combined_attention(
    q: torch.Tensor,
    c_swa: torch.Tensor,
    sinks: torch.Tensor,
    q_pos: torch.Tensor,
    *,
    window_size: int,
    swa_min_pos: int,
    swa_base_pos: int,
    c_global: torch.Tensor | None,
    global_idx: torch.Tensor | None,
    global_valid: torch.Tensor | None,
    sel_idx_scores: torch.Tensor | None,
    idx_bias_scale: float,
) -> torch.Tensor:
    """Bit-exact row-independent CPU reference matching `_csa2_combined_attn_fwd_kernel`."""
    B, S_q, H, D_c = q.shape
    S_swa = c_swa.shape[1]
    orig_dtype = q.dtype
    orig_device = q.device
    sm_scale = np.float32(D_c**-0.5)
    bias_s = np.float32(idx_bias_scale)
    block_n = 64

    q_np = q.detach().cpu().to(torch.float32).numpy()
    cs_np = c_swa.detach().cpu().to(torch.float32).numpy()
    sk_np = sinks.detach().cpu().to(torch.float32).numpy()
    qp_np = q_pos.detach().cpu().to(torch.int64).numpy()

    has_global = c_global is not None and global_idx is not None and global_valid is not None and global_idx.shape[-1] > 0
    cg_np = c_global.detach().cpu().to(torch.float32).numpy() if has_global and c_global is not None else None
    gi_np = global_idx.detach().cpu().to(torch.int64).numpy() if has_global and global_idx is not None else None
    gv_np = global_valid.detach().cpu().to(torch.bool).numpy() if has_global and global_valid is not None else None
    gs_np = sel_idx_scores.detach().cpu().to(torch.float32).numpy() if (has_global and sel_idx_scores is not None) else None

    out_np = np.empty((B, S_q, H, D_c), dtype=np.float32)

    def _update_page(
        m_i: np.ndarray,
        l_i: np.ndarray,
        acc: np.ndarray,
        q_row: np.ndarray,  # [H, D_c]
        c_tile: np.ndarray,  # [64, D_c]
        valid_64: np.ndarray,  # [64] bool
        bias_64: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not bool(valid_64.any()):
            return m_i, l_i, acc
        qk = np.multiply(q_row @ c_tile.T, sm_scale, dtype=np.float32)  # [H, 64]
        if bias_64 is not None:
            qk = np.add(qk, np.multiply(bias_64[None, :], bias_s, dtype=np.float32), dtype=np.float32)
        qk = np.where(valid_64[None, :], qk, np.float32(-1.0e30))
        m_p = np.max(qk, axis=1)
        p_exp = np.where(valid_64[None, :], np.exp(np.subtract(qk, m_p[:, None], dtype=np.float32), dtype=np.float32), np.float32(0.0))
        l_p = _cpu_bfly_sum_last(p_exp)
        m_new = np.maximum(m_i, m_p)
        has_prev = m_i > np.float32(-1.0e20)
        alpha = np.where(has_prev, np.exp(np.subtract(np.where(has_prev, m_i, np.float32(0.0)), m_new, dtype=np.float32), dtype=np.float32), np.float32(0.0))
        beta = np.exp(np.subtract(m_p, m_new, dtype=np.float32), dtype=np.float32)
        l_i = np.add(np.multiply(l_i, alpha, dtype=np.float32), np.multiply(l_p, beta, dtype=np.float32), dtype=np.float32)
        p_scaled = np.multiply(p_exp, beta[:, None], dtype=np.float32)
        acc = np.add(np.multiply(acc, alpha[:, None], dtype=np.float32), p_scaled @ c_tile, dtype=np.float32)
        return m_new, l_i, acc

    for b in range(B):
        for sq in range(S_q):
            q_row = q_np[b, sq]
            m_i = np.full((H,), np.float32(-1.0e30), dtype=np.float32)
            l_i = np.zeros((H,), dtype=np.float32)
            acc = np.zeros((H, D_c), dtype=np.float32)

            if has_global and cg_np is not None and gi_np is not None and gv_np is not None:
                K_sel = gi_np.shape[-1]
                for g0 in range(0, K_sel, block_n):
                    g1 = min(g0 + block_n, K_sel)
                    cnt = g1 - g0
                    c_tile = np.zeros((block_n, D_c), dtype=np.float32)
                    v_tile = np.zeros((block_n,), dtype=bool)
                    b_tile = np.zeros((block_n,), dtype=np.float32) if gs_np is not None else None
                    v_sl = gv_np[b, sq, g0:g1]
                    idx_sl = gi_np[b, sq, g0:g1]
                    v_tile[:cnt] = v_sl
                    for j in range(cnt):
                        if v_sl[j]:
                            c_tile[j] = cg_np[b, idx_sl[j]]
                            if b_tile is not None and gs_np is not None:
                                b_tile[j] = gs_np[b, sq, g0 + j]
                    m_i, l_i, acc = _update_page(m_i, l_i, acc, q_row, c_tile, v_tile, b_tile)

            tp = int(qp_np[sq])
            win_start = max(swa_min_pos, tp - window_size + 1)
            win_len = max(tp - win_start + 1, 0)
            for s0 in range(0, win_len, block_n):
                s1 = min(s0 + block_n, win_len)
                c_tile = np.zeros((block_n, D_c), dtype=np.float32)
                v_tile = np.zeros((block_n,), dtype=bool)
                for j in range(s1 - s0):
                    kp = win_start + s0 + j
                    if swa_base_pos <= kp < swa_base_pos + S_swa:
                        c_tile[j] = cs_np[b, kp - swa_base_pos]
                        v_tile[j] = True
                m_i, l_i, acc = _update_page(m_i, l_i, acc, q_row, c_tile, v_tile, None)

            # Sink fold
            has_prev = m_i > np.float32(-1.0e20)
            m_tot = np.maximum(m_i, sk_np)
            alpha_sk = np.where(has_prev, np.exp(np.subtract(np.where(has_prev, m_i, np.float32(0.0)), m_tot, dtype=np.float32), dtype=np.float32), np.float32(0.0))
            beta_sk = np.exp(np.subtract(sk_np, m_tot, dtype=np.float32), dtype=np.float32)
            l_i = np.add(np.multiply(l_i, alpha_sk, dtype=np.float32), beta_sk, dtype=np.float32)
            acc = np.multiply(acc, alpha_sk[:, None], dtype=np.float32)
            inv_l = np.divide(np.float32(1.0), np.maximum(l_i, np.float32(1.0e-30)), dtype=np.float32)
            out_np[b, sq] = np.multiply(acc, inv_l[:, None], dtype=np.float32)

    return torch.from_numpy(out_np).to(dtype=orig_dtype, device=orig_device)


def _unconstrained_csa2_combined_attention(
    q: torch.Tensor,
    c_swa: torch.Tensor,
    sinks: torch.Tensor,
    q_pos: torch.Tensor,
    *,
    window_size: int,
    swa_min_pos: int,
    swa_base_pos: int,
    c_global: torch.Tensor | None,
    global_idx: torch.Tensor | None,
    global_valid: torch.Tensor | None,
    sel_idx_scores: torch.Tensor | None,
    idx_bias_scale: float,
) -> torch.Tensor:
    """
    Fast differentiable unconstrained cuBLAS Tensor-Core `bmm` path for `asymmetric_checkpoint`
    backward recompute and stock baseline. Chunks along `S_q` to bound peak HBM at full `d_c=512`.
    """
    B, S_q, H, D_c = q.shape
    S_swa = c_swa.shape[1]
    dev = q.device
    sm_scale = D_c**-0.5
    has_global = (
        c_global is not None
        and global_idx is not None
        and global_valid is not None
        and global_idx.shape[-1] > 0
    )
    K_sel = global_idx.shape[-1] if (has_global and global_idx is not None) else 0
    total_kv = K_sel + window_size
    # Keep intermediate gathered KV chunk <= ~256 MiB
    elems_per_q = max(total_kv * D_c, 1)
    q_chunk = max(1, min(S_q, (128 * 1024 * 1024) // max(B * elems_per_q * 2, 1)))

    q_pos_i64 = q_pos.to(device=dev, dtype=torch.int64)
    w_offs = torch.arange(window_size, device=dev, dtype=torch.int64)
    out_chunks: list[torch.Tensor] = []

    for q0 in range(0, S_q, q_chunk):
        q1 = min(q0 + q_chunk, S_q)
        qc = q1 - q0
        q_sl = q[:, q0:q1]  # [B, qc, H, D_c]
        qp_sl = q_pos_i64[q0:q1]  # [qc]

        # Build local SWA gather indices: [qc, W]
        win_start = torch.clamp(qp_sl - window_size + 1, min=swa_min_pos)  # [qc]
        k_pos = win_start[:, None] + w_offs[None, :]  # [qc, W]
        swa_valid = (k_pos <= qp_sl[:, None]) & (k_pos >= swa_base_pos) & (k_pos < swa_base_pos + S_swa)
        swa_phys = torch.where(swa_valid, k_pos - swa_base_pos, torch.zeros_like(k_pos))  # [qc, W]
        swa_valid_b = swa_valid[None, :, :].expand(B, qc, window_size)
        c_swa_sel = _gather_rows_fast(c_swa, swa_phys[None, :, :].expand(B, qc, window_size), swa_valid_b)  # [B, qc, W, D_c]

        if has_global and c_global is not None and global_idx is not None and global_valid is not None:
            gi_sl = global_idx[:, q0:q1]
            gv_sl = global_valid[:, q0:q1]
            c_glb_sel = _gather_rows_fast(c_global, gi_sl, gv_sl)  # [B, qc, K_sel, D_c]
            c_comb = torch.cat((c_glb_sel, c_swa_sel), dim=2)  # [B, qc, K_sel + W, D_c]
            valid_comb = torch.cat((gv_sl, swa_valid_b), dim=2)  # [B, qc, K_sel + W]
        else:
            c_comb = c_swa_sel
            valid_comb = swa_valid_b

        bq = B * qc
        q_bmm = q_sl.reshape(bq, H, D_c)
        c_bmm = c_comb.reshape(bq, total_kv, D_c)
        logits = torch.bmm(q_bmm, c_bmm.transpose(-1, -2)).float() * sm_scale  # [bq, H, total_kv]

        if has_global and sel_idx_scores is not None:
            sc_sl = sel_idx_scores[:, q0:q1].reshape(bq, 1, K_sel).float() * idx_bias_scale
            sc_pad = F.pad(sc_sl, (0, window_size)) if window_size > 0 else sc_sl
            logits = logits + sc_pad

        logits = logits.masked_fill(~valid_comb.reshape(bq, 1, total_kv), float("-inf"))
        sink_col = sinks.float().view(1, H, 1).expand(bq, H, 1)
        all_logits = torch.cat((logits, sink_col), dim=-1)  # [bq, H, total_kv + 1]
        probs = F.softmax(all_logits, dim=-1)[..., :total_kv]  # drop zero-value sink mass
        out_bmm = torch.bmm(probs.to(q.dtype), c_bmm).view(B, qc, H, D_c)
        out_chunks.append(out_bmm)

    return out_chunks[0] if len(out_chunks) == 1 else torch.cat(out_chunks, dim=1)


class _CanonicalCSA2AttnFn(torch.autograd.Function):
    """Differentiable wrapper keeping canonical `.rn` forward bits exact while allowing fast or BI backward."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        q: torch.Tensor,
        c_swa: torch.Tensor,
        sinks: torch.Tensor,
        q_pos: torch.Tensor,
        c_global: torch.Tensor | None,
        global_idx: torch.Tensor | None,
        global_valid: torch.Tensor | None,
        sel_idx_scores: torch.Tensor | None,
        window_size: int,
        swa_min_pos: int,
        swa_base_pos: int,
        idx_bias_scale: float,
        symmetric_bi_bwd: bool,
    ) -> torch.Tensor:
        with torch.no_grad():
            out = csa2_combined_attention(
                q,
                c_swa,
                sinks,
                q_pos,
                window_size=window_size,
                swa_min_pos=swa_min_pos,
                swa_base_pos=swa_base_pos,
                c_global=c_global,
                global_idx=global_idx,
                global_valid=global_valid,
                sel_idx_scores=sel_idx_scores,
                idx_bias_scale=idx_bias_scale,
                canonical=True,
            )
        ctx.window_size = window_size
        ctx.swa_min_pos = swa_min_pos
        ctx.swa_base_pos = swa_base_pos
        ctx.idx_bias_scale = idx_bias_scale
        ctx.symmetric_bi_bwd = symmetric_bi_bwd
        ctx.has_global = c_global is not None and global_idx is not None and global_valid is not None
        ctx.has_scores = sel_idx_scores is not None
        empty = torch.empty(0, device=q.device)
        ctx.save_for_backward(
            q,
            c_swa,
            sinks,
            q_pos,
            c_global if c_global is not None else empty,
            global_idx if global_idx is not None else empty,
            global_valid if global_valid is not None else empty,
            sel_idx_scores if sel_idx_scores is not None else empty,
        )
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):  # type: ignore[override]
        q, c_swa, sinks, q_pos, c_g, g_idx, g_val, g_scr = ctx.saved_tensors
        c_global = c_g if ctx.has_global else None
        global_idx = g_idx if ctx.has_global else None
        global_valid = g_val if ctx.has_global else None
        sel_idx_scores = g_scr if ctx.has_scores else None

        q_d = q.detach().requires_grad_(ctx.needs_input_grad[0])
        cs_d = c_swa.detach().requires_grad_(ctx.needs_input_grad[1])
        sk_d = sinks.detach().requires_grad_(ctx.needs_input_grad[2])
        cg_d = c_global.detach().requires_grad_(ctx.needs_input_grad[4]) if c_global is not None else None
        sc_d = sel_idx_scores.detach().requires_grad_(ctx.needs_input_grad[7]) if sel_idx_scores is not None else None

        targets = [t for t in (q_d, cs_d, sk_d, cg_d, sc_d) if t is not None and t.requires_grad]
        need_toggle = ctx.symmetric_bi_bwd != is_batch_invariant_mode_enabled()
        mode_ctx = set_batch_invariant_mode(ctx.symmetric_bi_bwd) if need_toggle else nullcontext()
        with torch.enable_grad(), mode_ctx:
            y = _unconstrained_csa2_combined_attention(
                q_d,
                cs_d,
                sk_d,
                q_pos,
                window_size=ctx.window_size,
                swa_min_pos=ctx.swa_min_pos,
                swa_base_pos=ctx.swa_base_pos,
                c_global=cg_d,
                global_idx=global_idx,
                global_valid=global_valid,
                sel_idx_scores=sc_d,
                idx_bias_scale=ctx.idx_bias_scale,
            )
            grads = torch.autograd.grad(y, targets, grad_out, allow_unused=True) if targets else ()

        g_it = iter(grads)
        gq = next(g_it) if q_d.requires_grad else None
        gcs = next(g_it) if cs_d.requires_grad else None
        gsk = next(g_it) if sk_d.requires_grad else None
        gcg = next(g_it) if (cg_d is not None and cg_d.requires_grad) else None
        gsc = next(g_it) if (sc_d is not None and sc_d.requires_grad) else None
        return gq, gcs, gsk, None, gcg, None, None, gsc, None, None, None, None, None


def _prepare_csa2_global_args(
    cs_c: torch.Tensor,
    c_global: torch.Tensor | None,
    global_idx: torch.Tensor | None,
    global_valid: torch.Tensor | None,
    sel_idx_scores: torch.Tensor | None,
    *,
    dev: torch.device,
    dev_idx: int,
    capturing: bool,
) -> tuple[bool, bool, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    has_global = (
        c_global is not None
        and global_idx is not None
        and global_valid is not None
        and global_idx.shape[-1] > 0
    )
    has_idx_bias = has_global and sel_idx_scores is not None
    if has_global and c_global is not None and global_idx is not None and global_valid is not None:
        cg_c = c_global.detach().to(cs_c.dtype).contiguous()
        gi_c = global_idx.detach().to(torch.int64).contiguous()
        gv_c = global_valid.detach().to(torch.uint8).contiguous()
        s_glb = cg_c.shape[1]
        k_sel = gi_c.shape[-1]
    else:
        cg_c = cs_c
        gi_c = torch.zeros((1, 1, 1), dtype=torch.int64, device=dev)
        gv_c = torch.zeros((1, 1, 1), dtype=torch.uint8, device=dev)
        s_glb = 0
        k_sel = 0
    if has_idx_bias and sel_idx_scores is not None:
        gs_c = sel_idx_scores.detach().to(torch.float32).contiguous()
    else:
        gs_c = _get_dummy_f32(dev_idx, dev, capturing)
    return has_global, has_idx_bias, cg_c, gi_c, gv_c, gs_c, s_glb, k_sel


def _launch_csa2_fwd(
    q: torch.Tensor,
    c_swa: torch.Tensor,
    sinks: torch.Tensor,
    q_pos: torch.Tensor,
    *,
    window_size: int,
    swa_min_pos: int,
    swa_base_pos: int,
    c_global: torch.Tensor | None,
    global_idx: torch.Tensor | None,
    global_valid: torch.Tensor | None,
    sel_idx_scores: torch.Tensor | None,
    idx_bias_scale: float,
    is_canonical: bool,
    return_lse: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Launch de-spilled fused Triton CSA2 forward (`IS_CANONICAL=True` or Fused Stock `False`)."""
    B, S_q, H, D_c = q.shape
    q_c = q.detach().contiguous()
    cs_c = c_swa.detach().to(q_c.dtype).contiguous()
    sk_c = sinks.detach().to(torch.float32).contiguous()
    qp_c = q_pos.detach().to(device=q.device, dtype=torch.int32).contiguous()
    dev = q.device
    dev_idx = resolve_cuda_dev_idx(dev)
    capturing = _is_stream_capturing()

    has_global, has_idx_bias, cg_c, gi_c, gv_c, gs_c, s_glb, k_sel = _prepare_csa2_global_args(
        cs_c, c_global, global_idx, global_valid, sel_idx_scores, dev=dev, dev_idx=dev_idx, capturing=capturing
    )

    if return_lse:
        lse = torch.empty((B, S_q, H), dtype=torch.float32, device=dev)
        lse_ptr = lse
    else:
        lse = None
        lse_ptr = _get_dummy_f32(dev_idx, dev, capturing)

    n_chunks, block_dc = _select_csa2_dc_chunking(D_c)
    if is_canonical:
        block_h = _select_csa2_block_h(H)
        nw = 8 if n_chunks >= 4 else 4
    else:
        # Cap BLOCK_H to 32 when N_CHUNKS >= 4 (`D_C=512`) on BOTH Hopper (prevents >255 reg spills)
        # and Blackwell (prevents 576 > 512 TMEM column overflow).
        allow_bh64 = H >= 64 and n_chunks < 4
        block_h = 64 if allow_bh64 else (32 if H >= 32 else 16)
        nw = 8 if (block_h >= 64 or n_chunks >= 4) else 4
    grid_h = (H + block_h - 1) // block_h
    out = torch.empty_like(q_c)
    is_fp32 = q_c.dtype == torch.float32
    even_dc = (D_c % block_dc) == 0
    keep_q = (not is_fp32) or (n_chunks <= 2)

    _csa2_combined_attn_fwd_kernel[(B * S_q, grid_h)](
        q_c, cs_c, cg_c, gi_c, gv_c, gs_c, qp_c, sk_c, out, lse_ptr,
        B, S_q, cs_c.shape[1], s_glb, k_sel, window_size, swa_min_pos, swa_base_pos,
        float(D_c**-0.5), float(idx_bias_scale),
        H_LEN=H,
        D_C=D_c,
        N_CHUNKS=n_chunks,
        BLOCK_DC=block_dc,
        BLOCK_H=block_h,
        BLOCK_N=64,
        EVEN_DC=even_dc,
        HAS_GLOBAL=has_global,
        HAS_IDX_BIAS=has_idx_bias,
        IS_CANONICAL=is_canonical,
        RETURN_LSE=return_lse,
        IS_FP32=is_fp32,
        KEEP_Q_IN_REGS=keep_q,
        num_warps=nw,
        num_stages=1,
    )
    return out, lse


def _launch_csa2_bwd(
    q: torch.Tensor,
    c_swa: torch.Tensor,
    sinks: torch.Tensor,
    q_pos: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    grad_out: torch.Tensor,
    *,
    c_global: torch.Tensor | None,
    global_idx: torch.Tensor | None,
    global_valid: torch.Tensor | None,
    sel_idx_scores: torch.Tensor | None,
    window_size: int,
    swa_min_pos: int,
    swa_base_pos: int,
    idx_bias_scale: float,
    need_q: bool,
    need_c_swa: bool,
    need_sinks: bool,
    need_c_glb: bool,
    need_scr: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Launch vectorized fused Triton Flash-CSA2 backward (`preprocess + single backward kernel`)."""
    B, S_q, H, D_c = q.shape
    dev = q.device
    dev_idx = resolve_cuda_dev_idx(dev)
    capturing = _is_stream_capturing()

    q_c = q.detach().contiguous()
    o_c = out.detach().to(q_c.dtype).contiguous()
    do_c = grad_out.detach().to(q_c.dtype).contiguous()
    cs_c = c_swa.detach().to(q_c.dtype).contiguous()
    sk_c = sinks.detach().to(torch.float32).contiguous()
    qp_c = q_pos.detach().to(device=dev, dtype=torch.int32).contiguous()
    lse_c = lse.detach().to(torch.float32).contiguous()

    # Step 1: D[b, sq, h] = sum_d dO * O
    d_buf = torch.empty((B, S_q, H), dtype=torch.float32, device=dev)
    prep_bh = 32 if H >= 32 else 16
    prep_bd = min(128, _next_pow2(D_c, min_val=16))
    _csa2_bwd_preprocess_kernel[(B * S_q, (H + prep_bh - 1) // prep_bh)](
        o_c, do_c, d_buf,
        H_LEN=H,
        D_C=D_c,
        BLOCK_H=prep_bh,
        BLOCK_D=prep_bd,
        EVEN_D=((D_c % prep_bd) == 0),
        num_warps=4,
    )

    has_global, has_idx_bias, cg_c, gi_c, gv_c, gs_c, s_glb, k_sel = _prepare_csa2_global_args(
        cs_c, c_global, global_idx, global_valid, sel_idx_scores, dev=dev, dev_idx=dev_idx, capturing=capturing
    )
    compute_dc_glb = has_global and need_c_glb
    compute_dscr = has_idx_bias and need_scr

    dq_out = torch.empty_like(q_c)
    if need_c_swa:
        dc_swa_f32 = torch.zeros((B, cs_c.shape[1], D_c), dtype=torch.float32, device=dev)
        dc_swa_ptr = dc_swa_f32
    else:
        dc_swa_f32 = None
        dc_swa_ptr = _get_dummy_f32(dev_idx, dev, capturing)

    if compute_dc_glb and c_global is not None:
        dc_glb_f32 = torch.zeros((B, cg_c.shape[1], D_c), dtype=torch.float32, device=dev)
        dc_glb_ptr = dc_glb_f32
    else:
        dc_glb_f32 = None
        dc_glb_ptr = _get_dummy_f32(dev_idx, dev, capturing)

    if compute_dscr and sel_idx_scores is not None:
        dgs_f32 = torch.zeros((B, S_q, k_sel), dtype=torch.float32, device=dev)
        dgs_ptr = dgs_f32
    else:
        dgs_f32 = None
        dgs_ptr = _get_dummy_f32(dev_idx, dev, capturing)

    if need_sinks:
        dsk_f32 = torch.zeros((H,), dtype=torch.float32, device=dev)
        dsk_ptr = dsk_f32
    else:
        dsk_f32 = None
        dsk_ptr = _get_dummy_f32(dev_idx, dev, capturing)

    n_chunks, block_dc = _select_csa2_dc_chunking(D_c)
    # Cap BLOCK_H to 32 whenever N_CHUNKS >= 2 on BOTH Hopper (prevents >255 reg spills)
    # and Blackwell (prevents >512 TMEM column overflow).
    allow_bh64 = H >= 64 and n_chunks == 1
    block_h = 64 if allow_bh64 else (32 if H >= 32 else 16)
    grid_h = (H + block_h - 1) // block_h
    nw = 8 if (block_h >= 64 or n_chunks >= 4) else 4
    is_fp32 = q_c.dtype == torch.float32
    even_dc = (D_c % block_dc) == 0
    keep_q_do = (not is_fp32) or (n_chunks <= 2)

    _csa2_bwd_kernel[(B * S_q, grid_h)](
        q_c, do_c, lse_c, d_buf, cs_c, cg_c, gi_c, gv_c, gs_c, qp_c, sk_c,
        dq_out, dc_swa_ptr, dc_glb_ptr, dgs_ptr, dsk_ptr,
        B, S_q, cs_c.shape[1], s_glb, k_sel, window_size, swa_min_pos, swa_base_pos,
        float(D_c**-0.5), float(idx_bias_scale),
        H_LEN=H,
        D_C=D_c,
        N_CHUNKS=n_chunks,
        BLOCK_DC=block_dc,
        BLOCK_H=block_h,
        BLOCK_N=64,
        EVEN_DC=even_dc,
        HAS_GLOBAL=has_global,
        HAS_IDX_BIAS=has_idx_bias,
        COMPUTE_DC_GLB=compute_dc_glb,
        COMPUTE_DC_SWA=need_c_swa,
        COMPUTE_DSCR=compute_dscr,
        COMPUTE_DSINKS=need_sinks,
        GRID_H_SINGLE=(grid_h == 1),
        IS_FP32=is_fp32,
        KEEP_Q_DO_IN_REGS=keep_q_do,
        num_warps=nw,
        num_stages=1,
    )

    return (
        dq_out.to(q.dtype) if need_q else None,
        dc_swa_f32.to(c_swa.dtype) if dc_swa_f32 is not None else None,
        dsk_f32.to(sinks.dtype) if dsk_f32 is not None else None,
        dc_glb_f32.to(c_global.dtype) if (dc_glb_f32 is not None and c_global is not None) else None,
        dgs_f32.to(sel_idx_scores.dtype) if (dgs_f32 is not None and sel_idx_scores is not None) else None,
    )


class _FusedCSA2AttnFn(torch.autograd.Function):
    """
    Fused Triton Flash-CSA2 autograd function (`is_canonical=True` for `.rn` primal + fast fused
    backward, or `is_canonical=False` for Fused Stock `ex2.approx` forward + fast fused backward).
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        q: torch.Tensor,
        c_swa: torch.Tensor,
        sinks: torch.Tensor,
        q_pos: torch.Tensor,
        c_global: torch.Tensor | None,
        global_idx: torch.Tensor | None,
        global_valid: torch.Tensor | None,
        sel_idx_scores: torch.Tensor | None,
        window_size: int,
        swa_min_pos: int,
        swa_base_pos: int,
        idx_bias_scale: float,
        is_canonical: bool,
    ) -> torch.Tensor:
        out, lse = _launch_csa2_fwd(
            q,
            c_swa,
            sinks,
            q_pos,
            window_size=window_size,
            swa_min_pos=swa_min_pos,
            swa_base_pos=swa_base_pos,
            c_global=c_global,
            global_idx=global_idx,
            global_valid=global_valid,
            sel_idx_scores=sel_idx_scores,
            idx_bias_scale=idx_bias_scale,
            is_canonical=is_canonical,
            return_lse=True,
        )
        assert lse is not None
        ctx.window_size = window_size
        ctx.swa_min_pos = swa_min_pos
        ctx.swa_base_pos = swa_base_pos
        ctx.idx_bias_scale = idx_bias_scale
        ctx.has_global = (
            c_global is not None
            and global_idx is not None
            and global_valid is not None
            and global_idx.shape[-1] > 0
        )
        ctx.has_scores = ctx.has_global and sel_idx_scores is not None
        empty = torch.empty(0, device=q.device)
        ctx.save_for_backward(
            q,
            c_swa,
            sinks,
            q_pos,
            c_global if ctx.has_global and c_global is not None else empty,
            global_idx if ctx.has_global and global_idx is not None else empty,
            global_valid if ctx.has_global and global_valid is not None else empty,
            sel_idx_scores if ctx.has_scores and sel_idx_scores is not None else empty,
            out,
            lse,
        )
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):  # type: ignore[override]
        q, c_swa, sinks, q_pos, c_g, g_idx, g_val, g_scr, out, lse = ctx.saved_tensors
        gq, gcs, gsk, gcg, gsc = _launch_csa2_bwd(
            q,
            c_swa,
            sinks,
            q_pos,
            out,
            lse,
            grad_out,
            c_global=c_g if ctx.has_global else None,
            global_idx=g_idx if ctx.has_global else None,
            global_valid=g_val if ctx.has_global else None,
            sel_idx_scores=g_scr if ctx.has_scores else None,
            window_size=ctx.window_size,
            swa_min_pos=ctx.swa_min_pos,
            swa_base_pos=ctx.swa_base_pos,
            idx_bias_scale=ctx.idx_bias_scale,
            need_q=bool(ctx.needs_input_grad[0]),
            need_c_swa=bool(ctx.needs_input_grad[1]),
            need_sinks=bool(ctx.needs_input_grad[2]),
            need_c_glb=bool(ctx.needs_input_grad[4]),
            need_scr=bool(ctx.needs_input_grad[7]),
        )
        return gq, gcs, gsk, None, gcg, None, None, gsc, None, None, None, None, None


def csa2_combined_attention(
    q: torch.Tensor,
    c_swa: torch.Tensor,
    sinks: torch.Tensor,
    q_pos: torch.Tensor,
    *,
    window_size: int,
    swa_min_pos: int = 0,
    swa_base_pos: int = 0,
    c_global: torch.Tensor | None = None,
    global_idx: torch.Tensor | None = None,
    global_valid: torch.Tensor | None = None,
    sel_idx_scores: torch.Tensor | None = None,
    idx_bias_scale: float = _IDX_BIAS_SCALE,
    canonical: bool = True,
    symmetric_bi_bwd: bool = False,
) -> torch.Tensor:
    """
    Combined Disjoint Global Top-K + Fresh Per-Layer Local SWA-W + Attention Sink Shared-KV MQA.

    On CUDA with Triton:
      - `canonical=True, symmetric_bi_bwd=False` (serving & Asymmetric CSA2): executes the
        de-spilled `.rn`-sealed Triton forward (`BLOCK_H<=32`, `H100 == B200` bit-exact), paired
        directly with the fused Triton Flash-CSA2 backward seeded from `(O, LSE)` (0 second fwd).
      - `canonical=False` (Fused Stock baseline & `asymmetric_checkpoint` recompute): executes
        the fused `BLOCK_H=64` WGMMA/UMMA + `ex2.approx` Flash-CSA2 forward + fused backward.
      - `canonical=True, symmetric_bi_bwd=True` (Naive Symmetric BI comparator): runs `.rn`
        primal forward with symmetric batch-invariant `bmm` + softmax backward.
    """
    _B, S_q, _H, _D_c = q.shape
    if S_q == 0:
        return torch.empty_like(q)

    any_grad = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (q, c_swa, sinks, c_global, sel_idx_scores)
    )
    use_cuda_fused = q.is_cuda and HAS_TRITON and not (canonical and symmetric_bi_bwd and any_grad)
    if use_cuda_fused:
        if any_grad:
            return _FusedCSA2AttnFn.apply(
                q,
                c_swa,
                sinks,
                q_pos,
                c_global,
                global_idx,
                global_valid,
                sel_idx_scores,
                window_size,
                swa_min_pos,
                swa_base_pos,
                idx_bias_scale,
                canonical,
            )
        out, _ = _launch_csa2_fwd(
            q,
            c_swa,
            sinks,
            q_pos,
            window_size=window_size,
            swa_min_pos=swa_min_pos,
            swa_base_pos=swa_base_pos,
            c_global=c_global,
            global_idx=global_idx,
            global_valid=global_valid,
            sel_idx_scores=sel_idx_scores,
            idx_bias_scale=idx_bias_scale,
            is_canonical=canonical,
            return_lse=False,
        )
        return out

    if not canonical:
        return _unconstrained_csa2_combined_attention(
            q,
            c_swa,
            sinks,
            q_pos,
            window_size=window_size,
            swa_min_pos=swa_min_pos,
            swa_base_pos=swa_base_pos,
            c_global=c_global,
            global_idx=global_idx,
            global_valid=global_valid,
            sel_idx_scores=sel_idx_scores,
            idx_bias_scale=idx_bias_scale,
        )
    if any_grad:
        return _CanonicalCSA2AttnFn.apply(
            q,
            c_swa,
            sinks,
            q_pos,
            c_global,
            global_idx,
            global_valid,
            sel_idx_scores,
            window_size,
            swa_min_pos,
            swa_base_pos,
            idx_bias_scale,
            symmetric_bi_bwd,
        )

    return _cpu_csa2_combined_attention(
        q,
        c_swa,
        sinks,
        q_pos,
        window_size=window_size,
        swa_min_pos=swa_min_pos,
        swa_base_pos=swa_base_pos,
        c_global=c_global,
        global_idx=global_idx,
        global_valid=global_valid,
        sel_idx_scores=sel_idx_scores,
        idx_bias_scale=idx_bias_scale,
    )


# ==============================================================================
# 5. Asymmetric RMSNorm Helper + CSA2 Layer, Cache, & 40-Layer CED Model
# ==============================================================================


def _stock_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if hasattr(F, "rms_norm") and not is_batch_invariant_mode_enabled():
        return F.rms_norm(x, (x.shape[-1],), weight, eps)
    xf = x.float()
    return (xf * torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps) * weight.float()).to(x.dtype)


class _StockSwiGLUFn(torch.autograd.Function):
    """Fused Triton Stock SwiGLU forward + backward (eliminates eager PyTorch launch overhead)."""

    @staticmethod
    def forward(ctx: Any, gate_up: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        gu_c = gate_up.detach().contiguous()
        d_half = gu_c.shape[-1] // 2
        n_rows = gu_c.numel() // (2 * d_half)
        out = torch.empty((*gu_c.shape[:-1], d_half), dtype=gu_c.dtype, device=gu_c.device)
        block_i = 1024 if d_half >= 1024 else _next_pow2(d_half, min_val=16)
        grid = (n_rows, (d_half + block_i - 1) // block_i)
        _stock_swiglu_fwd_kernel[grid](gu_c, out, n_rows, D_HALF=d_half, BLOCK_I=block_i, num_warps=4)
        ctx.save_for_backward(gu_c)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):  # type: ignore[override]
        (gu_c,) = ctx.saved_tensors
        dy_c = grad_out.detach().to(gu_c.dtype).contiguous()
        d_half = gu_c.shape[-1] // 2
        n_rows = gu_c.numel() // (2 * d_half)
        dgu = torch.empty_like(gu_c)
        block_i = 1024 if d_half >= 1024 else _next_pow2(d_half, min_val=16)
        grid = (n_rows, (d_half + block_i - 1) // block_i)
        _stock_swiglu_bwd_kernel[grid](gu_c, dy_c, dgu, n_rows, D_HALF=d_half, BLOCK_I=block_i, num_warps=4)
        return dgu


def _stock_swiglu(gate_up: torch.Tensor) -> torch.Tensor:
    if gate_up.is_cuda and HAS_TRITON and gate_up.numel() > 0:
        if torch.is_grad_enabled() and gate_up.requires_grad:
            return _StockSwiGLUFn.apply(gate_up)
        gu_c = gate_up.detach().contiguous()
        d_half = gu_c.shape[-1] // 2
        n_rows = gu_c.numel() // (2 * d_half)
        out = torch.empty((*gu_c.shape[:-1], d_half), dtype=gu_c.dtype, device=gu_c.device)
        block_i = 1024 if d_half >= 1024 else _next_pow2(d_half, min_val=16)
        grid = (n_rows, (d_half + block_i - 1) // block_i)
        _stock_swiglu_fwd_kernel[grid](gu_c, out, n_rows, D_HALF=d_half, BLOCK_I=block_i, num_warps=4)
        return out
    gate, up = gate_up.chunk(2, dim=-1)
    return (F.silu(gate.float()) * up.float()).to(gate_up.dtype)


class _AsymmetricRMSNormFn(torch.autograd.Function):
    """Canonical `batch_invariant_rmsnorm` primal forward + unconstrained PyTorch backward."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:  # type: ignore[override]
        with torch.no_grad():
            out = batch_invariant_rmsnorm(x, weight, eps=eps)
        ctx.save_for_backward(x, weight)
        ctx.eps = eps
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):  # type: ignore[override]
        x, weight = ctx.saved_tensors
        if x.is_cuda and hasattr(F, "rms_norm") and not is_batch_invariant_mode_enabled():
            with torch.enable_grad():
                x_d = x.detach().requires_grad_(ctx.needs_input_grad[0])
                w_d = weight.detach().requires_grad_(ctx.needs_input_grad[1])
                y = F.rms_norm(x_d, (x_d.shape[-1],), w_d, ctx.eps)
                targets = [t for t in (x_d, w_d) if t.requires_grad]
                grads = torch.autograd.grad(y, targets, grad_out) if targets else ()
            g_it = iter(grads)
            return (
                next(g_it) if x_d.requires_grad else None,
                next(g_it) if w_d.requires_grad else None,
                None,
            )
        xf = x.float()
        wf = weight.float()
        dy = grad_out.float()
        inv_rms = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + ctx.eps)
        x_norm = xf * inv_rms
        dy_w = dy * wf
        dx = inv_rms * (dy_w - x_norm * (dy_w * x_norm).mean(dim=-1, keepdim=True))
        reduce_dims = tuple(range(xf.ndim - 1))
        dw = (dy * x_norm).sum(dim=reduce_dims)
        return (
            dx.to(x.dtype) if ctx.needs_input_grad[0] else None,
            dw.to(weight.dtype) if ctx.needs_input_grad[1] else None,
            None,
        )


def _asymmetric_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if not torch.is_grad_enabled() or not (x.requires_grad or weight.requires_grad):
        return batch_invariant_rmsnorm(x, weight, eps=eps)
    return _AsymmetricRMSNormFn.apply(x, weight, eps)


def _csa2_canonical_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    symmetric_bi_bwd: bool = False,
    cross_tp_slabs: int | None = None,
) -> torch.Tensor:
    """
    Bit-exact canonical linear projection for CSA2 serving & Asymmetric RL primal:
      - `symmetric_bi_bwd=True` (Naive Symmetric BI comparator): `batch_invariant_linear`.
      - Default matched-TP (`cross_tp_slabs=None`): `asymmetric_linear` (`batch_invariant_linear`
        forward, 99.2% of cuBLAS on H100 `q_proj` + unconstrained cuBLAS backward).
      - Opt-in cross-TP (`cross_tp_slabs in {1, 2, 4, 8, 16}` on BF16 H100/B200 CUDA):
        `strahler_butterfly_linear` (0-ULP `TP=1..16` & `H100 == B200` + cuBLAS backward).
    """
    if symmetric_bi_bwd:
        return batch_invariant_linear(x, weight)
    if (
        cross_tp_slabs is not None
        and x.is_cuda
        and weight.is_cuda
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and bool(load_strahler_extension(x.device).get("available", False))
    ):
        orig_prefix = x.shape[:-1]
        x_2d = x.reshape(-1, x.shape[-1])
        out_2d = strahler_butterfly_linear(x_2d, weight, n_local_slabs=cross_tp_slabs, out_dtype=x.dtype)
        return out_2d.reshape(*orig_prefix, weight.shape[0])
    return asymmetric_linear(x, weight)


def _disjoint_global_valid_mask(
    q_pos: torch.Tensor,
    n_kv: int,
    *,
    window_size: int,
    compression_ratio: int,
    device: torch.device,
) -> torch.Tensor:
    """
    Build strict disjoint causal global mask `[S_q, n_kv]` excluding the local SWA window `[t - W + 1 .. t]`:
      - Encoder (`r = 2`): compressed block `m` covers `(2*m, 2*m + 1)` -> valid iff `2*m + 1 < t - W + 1`.
      - Decoder (`r = 1`): token `j` -> valid iff `j < t - W + 1`.
    """
    q_i64 = q_pos.to(device=device, dtype=torch.int64)
    k_i64 = torch.arange(n_kv, device=device, dtype=torch.int64)
    cutoff = q_i64[:, None] - window_size + 1  # [S_q, 1]
    if compression_ratio == 2:
        return (2 * k_i64[None, :] + 1) < cutoff
    return k_i64[None, :] < cutoff


def _stock_topk_indices(
    scores_f32: torch.Tensor,
    k: int,
    valid_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stock PyTorch `torch.topk` without canonical tie-breaking (control comparator)."""
    N = scores_f32.shape[-1]
    k_eff = min(max(int(k), 0), N)
    prefix = scores_f32.shape[:-1]
    dev = scores_f32.device
    if k_eff == 0:
        return (
            torch.empty((*prefix, 0), dtype=torch.int64, device=dev),
            torch.empty((*prefix, 0), dtype=torch.bool, device=dev),
        )
    masked = scores_f32.masked_fill(~valid_mask, float("-inf"))
    _, raw_idx = torch.topk(masked, k_eff, dim=-1, largest=True, sorted=True)
    raw_valid = torch.gather(valid_mask, -1, raw_idx)
    sel_idx = torch.where(raw_valid, raw_idx, torch.zeros_like(raw_idx))
    return sel_idx, raw_valid


@dataclass
class CSA2KVCache:
    """
    Runtime serving KV cache for `DeterministicCSA2Model` (`ced_prefill` + `decode_step`).

    Stores:
      - `global_kv_packed` / `global_kv_scales` (`288 B/entry` at `d_c=512`) and
        `global_idx_k_packed` / `global_idx_k_scales` (`68 B/entry` at `d_idx=128`) ONLY at the
        4 KV-source layers (`[2, 8, 14, 20]`).
      - Dequantized BF16 views `global_kv_deq` / `global_idx_k_deq` at those 4 KV-source layers.
      - Per-layer bounded FP8-quantized SWA caches `swa_kv_deq` (and `swa_base_pos` per layer).
      - `pending_even_h_norm` for `r = 2` Encoder layers when `seq_len` is odd.
    """

    seq_len: int = 0
    dec_swa_min_pos: int = 0
    global_kv_packed: dict[int, torch.Tensor] = field(default_factory=dict)
    global_kv_scales: dict[int, torch.Tensor] = field(default_factory=dict)
    global_kv_deq: dict[int, torch.Tensor] = field(default_factory=dict)
    global_idx_k_packed: dict[int, torch.Tensor] = field(default_factory=dict)
    global_idx_k_scales: dict[int, torch.Tensor] = field(default_factory=dict)
    global_idx_k_deq: dict[int, torch.Tensor] = field(default_factory=dict)
    pending_even_h_norm: dict[int, torch.Tensor | None] = field(default_factory=dict)
    swa_kv_deq: dict[int, torch.Tensor] = field(default_factory=dict)
    swa_base_pos: dict[int, int] = field(default_factory=dict)

    def global_kv_bytes_used(self) -> int:
        total = 0
        for d in (self.global_kv_packed, self.global_kv_scales, self.global_idx_k_packed, self.global_idx_k_scales):
            for t in d.values():
                total += t.numel() * t.element_size()
        return total

    def store_or_append_global_kv(
        self,
        layer_idx: int,
        kv_tuple: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        *,
        append: bool = False,
    ) -> None:
        c_deq, k_deq, c_pack, c_sc, k_pack, k_sc = kv_tuple
        if not append or layer_idx not in self.global_kv_deq or self.global_kv_deq[layer_idx].shape[1] == 0:
            self.global_kv_deq[layer_idx] = c_deq
            self.global_idx_k_deq[layer_idx] = k_deq
            self.global_kv_packed[layer_idx] = c_pack
            self.global_kv_scales[layer_idx] = c_sc
            self.global_idx_k_packed[layer_idx] = k_pack
            self.global_idx_k_scales[layer_idx] = k_sc
        else:
            self.global_kv_deq[layer_idx] = torch.cat((self.global_kv_deq[layer_idx], c_deq), dim=1)
            self.global_idx_k_deq[layer_idx] = torch.cat((self.global_idx_k_deq[layer_idx], k_deq), dim=1)
            self.global_kv_packed[layer_idx] = torch.cat((self.global_kv_packed[layer_idx], c_pack), dim=1)
            self.global_kv_scales[layer_idx] = torch.cat((self.global_kv_scales[layer_idx], c_sc), dim=1)
            self.global_idx_k_packed[layer_idx] = torch.cat((self.global_idx_k_packed[layer_idx], k_pack), dim=1)
            self.global_idx_k_scales[layer_idx] = torch.cat((self.global_idx_k_scales[layer_idx], k_sc), dim=1)

    def set_tail_swa(
        self, layer_idx: int, swa_deq: torch.Tensor, *, seq_end: int, window_size: int
    ) -> None:
        n_tok = swa_deq.shape[1]
        keep_w = min(n_tok, window_size)
        self.swa_kv_deq[layer_idx] = swa_deq[:, n_tok - keep_w :].contiguous()
        self.swa_base_pos[layer_idx] = seq_end - keep_w


class DeterministicCSA2Layer(nn.Module):
    """
    Single layer of DeepSeek-V4.1-Flash CSA2 supporting all 6 layer roles:
    `pure_swa`, `enc_full`, `enc_reuse`, `dec_full`, `dec_reindex`, `dec_reuse`.
    """

    def __init__(
        self,
        config: CSA2Config,
        spec: CSA2LayerSpec,
        *,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.config = config
        self.spec = spec
        d = config.d_model
        d_c = config.d_c
        h = config.num_heads

        self.attn_norm_w = nn.Parameter(torch.ones(d, dtype=dtype, device=device))
        self.q_proj = nn.Linear(d, h * d_c, bias=False, dtype=dtype, device=device)
        self.swa_kv_proj = nn.Linear(d, d_c, bias=False, dtype=dtype, device=device)
        self.o_proj = nn.Linear(h * d_c, d, bias=False, dtype=dtype, device=device)
        self.sink_logits = nn.Parameter(torch.full((h,), -0.5, dtype=torch.float32, device=device))

        # KV-source projections exist ONLY on `[2, 8, 14, 20]`
        self.kv_compress_proj: nn.Linear | None = None
        self.kv_proj: nn.Linear | None = None
        self.idx_k_proj: nn.Linear | None = None
        if spec.role == "enc_full":
            self.kv_compress_proj = nn.Linear(2 * d, d_c, bias=False, dtype=dtype, device=device)
            self.idx_k_proj = nn.Linear(d_c, config.d_idx, bias=False, dtype=dtype, device=device)
        elif spec.role == "dec_full":
            self.kv_proj = nn.Linear(d, d_c, bias=False, dtype=dtype, device=device)
            self.idx_k_proj = nn.Linear(d_c, config.d_idx, bias=False, dtype=dtype, device=device)

        # Index-source query projections exist ONLY on `[2, 8, 14, 20, 24, 28, 32, 36]`
        self.idx_q_proj: nn.Linear | None = None
        self.idx_w_proj: nn.Linear | None = None
        if spec.is_index_source:
            self.idx_q_proj = nn.Linear(d, config.num_idx_heads * config.d_idx, bias=False, dtype=dtype, device=device)
            self.idx_w_proj = nn.Linear(d, config.num_idx_heads, bias=False, dtype=dtype, device=device)

        # Compact SwiGLU FFN
        self.ffn_norm_w = nn.Parameter(torch.ones(d, dtype=dtype, device=device))
        self.ffn_gate_up = nn.Linear(d, 2 * config.ffn_dim, bias=False, dtype=dtype, device=device)
        self.ffn_down = nn.Linear(config.ffn_dim, d, bias=False, dtype=dtype, device=device)

        # Deterministic scaled initialization
        with torch.no_grad():
            for name, p in self.named_parameters():
                if p.ndim == 2:
                    fan_in = p.shape[1]
                    p.mul_((0.5 * (fan_in**-0.5)) / max(float(p.float().std().item()), 1e-6))
                elif name == "sink_logits":
                    p.copy_(torch.linspace(-0.75, -0.25, h, dtype=torch.float32, device=device))

    def _lin(
        self, x: torch.Tensor, weight: torch.Tensor, *, canonical: bool, symmetric_bi_bwd: bool = False
    ) -> torch.Tensor:
        if not canonical:
            return F.linear(x, weight)
        return _csa2_canonical_linear(
            x, weight, symmetric_bi_bwd=symmetric_bi_bwd, cross_tp_slabs=self.config.cross_tp_slabs
        )

    def _norm(
        self, x: torch.Tensor, weight: torch.Tensor, *, canonical: bool, symmetric_bi_bwd: bool = False
    ) -> torch.Tensor:
        if not canonical:
            return _stock_rmsnorm(x, weight, eps=1e-6)
        if symmetric_bi_bwd:
            return batch_invariant_rmsnorm(x, weight, eps=1e-6)
        return _asymmetric_rmsnorm(x, weight, eps=1e-6)

    def _swiglu(self, gate_up: torch.Tensor, *, canonical: bool) -> torch.Tensor:
        if canonical:
            return batch_invariant_swiglu(gate_up)
        return _stock_swiglu(gate_up)

    def _quantize_global_kv_and_idx_k(
        self,
        c_raw: torch.Tensor,
        positions: torch.Tensor,
        cos_main: torch.Tensor,
        sin_main: torch.Tensor,
        cos_idx: torch.Tensor,
        sin_idx: torch.Tensor,
        *,
        canonical: bool,
        scale_scope: ScaleScope,
        symmetric_bi_bwd: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.idx_k_proj is not None
        c_rot = apply_canonical_rope(
            c_raw, positions, cos_main, sin_main, d_rope=self.config.d_rope, canonical=canonical
        )
        c_deq, c_pack, c_sc = _ste_fp4_main_kv(
            c_rot, group_size=self.config.fp4_group_size, scale_scope=scale_scope
        )
        k_raw = self._lin(c_deq, self.idx_k_proj.weight, canonical=canonical, symmetric_bi_bwd=symmetric_bi_bwd)
        k_rot = apply_canonical_rope(
            k_raw, positions, cos_idx, sin_idx, d_rope=self.config.idx_rope_dim, canonical=canonical
        )
        k_deq, k_pack, k_sc = _ste_mxfp4_idx_k(
            k_rot, group_size=self.config.mxfp4_group_size, scale_scope=scale_scope
        )
        return c_deq, k_deq, c_pack, c_sc, k_pack, k_sc

    def project_swa_kv(
        self,
        h_norm: torch.Tensor,
        q_pos: torch.Tensor,
        cos_main: torch.Tensor,
        sin_main: torch.Tensor,
        *,
        canonical: bool,
        symmetric_bi_bwd: bool = False,
        scale_scope: ScaleScope = "per_token",
    ) -> torch.Tensor:
        """Project, RoPE-rotate, and FP8-quantize per-layer local SWA KV."""
        swa_raw = self._lin(h_norm, self.swa_kv_proj.weight, canonical=canonical, symmetric_bi_bwd=symmetric_bi_bwd)
        swa_rot = apply_canonical_rope(
            swa_raw, q_pos, cos_main, sin_main, d_rope=self.config.d_rope, canonical=canonical
        )
        swa_deq, _, _ = _ste_fp8_swa_kv(
            swa_rot, group_size=self.config.fp8_group_size, scale_scope=scale_scope
        )
        return swa_deq

    def project_enc_global_kv(
        self,
        h_norm: torch.Tensor,
        positions: torch.Tensor,
        cos_main: torch.Tensor,
        sin_main: torch.Tensor,
        cos_idx: torch.Tensor,
        sin_idx: torch.Tensor,
        *,
        canonical: bool,
        scale_scope: ScaleScope,
        symmetric_bi_bwd: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Non-overlapping `r = 2` linear compression + Post-RoPE FP4 Main KV + MXFP4 Indexer K."""
        assert self.kv_compress_proj is not None and self.idx_k_proj is not None
        B, S, D = h_norm.shape
        n_pairs = S // 2
        if n_pairs == 0:
            empty_c = torch.empty((B, 0, self.config.d_c), dtype=h_norm.dtype, device=h_norm.device)
            empty_k = torch.empty((B, 0, self.config.d_idx), dtype=h_norm.dtype, device=h_norm.device)
            empty_u8 = torch.empty((B, 0, 0), dtype=torch.uint8, device=h_norm.device)
            return empty_c, empty_k, empty_u8, empty_u8, empty_u8, empty_u8

        paired = h_norm[:, : 2 * n_pairs].reshape(B, n_pairs, 2 * D)
        pair_pos = positions[1 : 2 * n_pairs : 2]
        c_raw = self._lin(paired, self.kv_compress_proj.weight, canonical=canonical, symmetric_bi_bwd=symmetric_bi_bwd)
        return self._quantize_global_kv_and_idx_k(
            c_raw, pair_pos, cos_main, sin_main, cos_idx, sin_idx,
            canonical=canonical, scale_scope=scale_scope, symmetric_bi_bwd=symmetric_bi_bwd,
        )

    def project_dec_global_kv_from_h_enc(
        self,
        h_enc: torch.Tensor,
        positions: torch.Tensor,
        cos_main: torch.Tensor,
        sin_main: torch.Tensor,
        cos_idx: torch.Tensor,
        sin_idx: torch.Tensor,
        *,
        canonical: bool,
        asymmetric_proj: bool,
        scale_scope: ScaleScope,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project single shared Decoder global Main KV (`r = 1`) + Indexer K from Encoder final state `H_enc`."""
        assert self.kv_proj is not None and self.idx_k_proj is not None
        sym_bwd = canonical and (not asymmetric_proj)
        h_norm = self._norm(h_enc, self.attn_norm_w, canonical=canonical, symmetric_bi_bwd=sym_bwd)
        c_raw = self._lin(h_norm, self.kv_proj.weight, canonical=canonical, symmetric_bi_bwd=sym_bwd)
        return self._quantize_global_kv_and_idx_k(
            c_raw, positions, cos_main, sin_main, cos_idx, sin_idx,
            canonical=canonical, scale_scope=scale_scope, symmetric_bi_bwd=sym_bwd,
        )

    def compute_indexer_selection(
        self,
        h_norm: torch.Tensor,
        q_pos: torch.Tensor,
        k_idx_deq: torch.Tensor,
        cos_idx: torch.Tensor,
        sin_idx: torch.Tensor,
        *,
        canonical: bool,
        use_canonical_topk: bool,
        tape: DeterministicControlTape | None,
        pool_pos: torch.Tensor | None = None,
        pool_valid: torch.Tensor | None = None,
        build_hsi: bool = False,
        symmetric_bi_bwd: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """
        Compute Lightning Indexer Top-K selection (and optional HSI pool `P_t` at Layer 20).

        During `tape.mode == "replay"`, skips full-sequence scoring / Top-K / HSI completely and
        scores ONLY the taped `K` positions so `idx_q_proj`, `idx_w_proj`, and `idx_k_proj` receive
        clean continuous gradients without O(S^2) recompute!
        """
        assert self.idx_q_proj is not None and self.idx_w_proj is not None
        B, S_q, _ = h_norm.shape
        N_kv = k_idx_deq.shape[1]
        cfg = self.config
        idx_key = f"L{self.spec.layer_idx}_csa2_topk_idx"

        q_idx = self._lin(h_norm, self.idx_q_proj.weight, canonical=canonical, symmetric_bi_bwd=symmetric_bi_bwd).view(
            B, S_q, cfg.num_idx_heads, cfg.d_idx
        )
        q_idx = apply_canonical_rope(
            q_idx, q_pos, cos_idx, sin_idx, d_rope=cfg.idx_rope_dim, canonical=canonical
        )
        w_idx = self._lin(h_norm, self.idx_w_proj.weight, canonical=canonical, symmetric_bi_bwd=symmetric_bi_bwd).float()

        # Fast taped replay path: O(S * K) differentiable score gather ONLY on taped Top-K!
        # Sentinel `N_kv` encodes invalid slots with 0 extra mask bytes (`2 * K B/tok` exact!).
        if tape is not None and tape.mode == "replay" and tape.has_key(idx_key):
            raw_taped = tape.replay_int_tensor(idx_key, device=h_norm.device, dtype=torch.int64)
            if raw_taped.shape[-1] == 0 or N_kv == 0:
                empty_i = torch.empty((B, S_q, 0), dtype=torch.int64, device=h_norm.device)
                empty_b = torch.empty((B, S_q, 0), dtype=torch.bool, device=h_norm.device)
                empty_f = torch.empty((B, S_q, 0), dtype=torch.float32, device=h_norm.device)
                return empty_i, empty_b, empty_f, None, None
            sel_valid = raw_taped < N_kv
            sel_idx = torch.where(sel_valid, raw_taped, torch.zeros_like(raw_taped))
            sel_scores = canonical_indexer_scores(
                q_idx, k_idx_deq, w_idx, canonical=False, pool_pos=sel_idx, pool_valid=sel_valid
            )
            sel_scores = torch.where(sel_valid, sel_scores, torch.zeros_like(sel_scores))
            return sel_idx, sel_valid, sel_scores, None, None

        if N_kv == 0:
            empty_i = torch.empty((B, S_q, 0), dtype=torch.int64, device=h_norm.device)
            empty_b = torch.empty((B, S_q, 0), dtype=torch.bool, device=h_norm.device)
            empty_f = torch.empty((B, S_q, 0), dtype=torch.float32, device=h_norm.device)
            if tape is not None and tape.mode == "record":
                tape.record_or_replay_indices(empty_i, max_value=1, key=idx_key)
            return empty_i, empty_b, empty_f, (empty_i if build_hsi else None), (empty_b if build_hsi else None)

        if pool_pos is not None:
            assert pool_valid is not None
            pool_scores = canonical_indexer_scores(
                q_idx, k_idx_deq, w_idx, canonical=canonical, pool_pos=pool_pos, pool_valid=pool_valid
            )
            if use_canonical_topk:
                local_sel, sel_valid = canonical_topk_indices(pool_scores, cfg.top_k, pool_valid)
            else:
                local_sel, sel_valid = _stock_topk_indices(pool_scores, cfg.top_k, pool_valid)
            sel_idx = torch.where(sel_valid, torch.gather(pool_pos, -1, local_sel), torch.zeros_like(local_sel))
            sel_scores = torch.where(sel_valid, torch.gather(pool_scores, -1, local_sel), torch.zeros_like(local_sel, dtype=torch.float32))
            hsi_pos_out, hsi_val_out = None, None
        else:
            full_scores = canonical_indexer_scores(q_idx, k_idx_deq, w_idx, canonical=canonical)
            disjoint_valid = _disjoint_global_valid_mask(
                q_pos,
                N_kv,
                window_size=cfg.window_size,
                compression_ratio=self.spec.compression_ratio,
                device=h_norm.device,
            )[None, :, :].expand(B, S_q, N_kv)
            if use_canonical_topk:
                sel_idx, sel_valid = canonical_topk_indices(full_scores, cfg.top_k, disjoint_valid)
            else:
                sel_idx, sel_valid = _stock_topk_indices(full_scores, cfg.top_k, disjoint_valid)
            sel_scores = torch.where(
                sel_valid, torch.gather(full_scores, -1, sel_idx), torch.zeros_like(sel_idx, dtype=torch.float32)
            )
            if build_hsi:
                hsi_pos_out, hsi_val_out = build_hsi_candidate_pool(
                    full_scores,
                    q_pos,
                    block_size=cfg.hsi_block_size,
                    top_blocks=cfg.hsi_top_blocks,
                    valid_mask=disjoint_valid,
                )
            else:
                hsi_pos_out, hsi_val_out = None, None

        if tape is not None and tape.mode == "record":
            packed_sentinel = torch.where(sel_valid, sel_idx, torch.full_like(sel_idx, N_kv))
            tape.record_or_replay_indices(packed_sentinel, max_value=max(N_kv, 1), key=idx_key)

        return sel_idx, sel_valid, sel_scores, hsi_pos_out, hsi_val_out

    def forward_layer(
        self,
        h: torch.Tensor,
        q_pos: torch.Tensor,
        cos_main: torch.Tensor,
        sin_main: torch.Tensor,
        *,
        c_swa_all: torch.Tensor | None = None,
        swa_min_pos: int = 0,
        swa_base_pos: int = 0,
        c_global_deq: torch.Tensor | None = None,
        sel_global_idx: torch.Tensor | None = None,
        sel_global_valid: torch.Tensor | None = None,
        sel_idx_scores: torch.Tensor | None = None,
        canonical: bool = True,
        symmetric_bi_bwd: bool = False,
        scale_scope: ScaleScope = "per_token",
        h_norm_precomputed: torch.Tensor | None = None,
        return_swa_kv: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run attention + residual + SwiGLU FFN for this layer."""
        B, S_q, _ = h.shape
        cfg = self.config
        h_norm = (
            h_norm_precomputed
            if h_norm_precomputed is not None
            else self._norm(h, self.attn_norm_w, canonical=canonical, symmetric_bi_bwd=symmetric_bi_bwd)
        )

        q = self._lin(h_norm, self.q_proj.weight, canonical=canonical, symmetric_bi_bwd=symmetric_bi_bwd).view(
            B, S_q, cfg.num_heads, cfg.d_c
        )
        q = apply_canonical_rope(q, q_pos, cos_main, sin_main, d_rope=cfg.d_rope, canonical=canonical)

        if c_swa_all is None or return_swa_kv:
            swa_new_deq = self.project_swa_kv(
                h_norm,
                q_pos,
                cos_main,
                sin_main,
                canonical=canonical,
                symmetric_bi_bwd=symmetric_bi_bwd,
                scale_scope=scale_scope,
            )
        else:
            swa_new_deq = c_swa_all
        c_swa_use = swa_new_deq if c_swa_all is None else c_swa_all

        attn_out = csa2_combined_attention(
            q,
            c_swa_use,
            self.sink_logits,
            q_pos,
            window_size=cfg.window_size,
            swa_min_pos=swa_min_pos,
            swa_base_pos=swa_base_pos,
            c_global=c_global_deq if self.spec.has_global_attention else None,
            global_idx=sel_global_idx if self.spec.has_global_attention else None,
            global_valid=sel_global_valid if self.spec.has_global_attention else None,
            sel_idx_scores=sel_idx_scores if self.spec.is_index_source else None,
            idx_bias_scale=cfg.idx_bias_scale,
            canonical=canonical,
            symmetric_bi_bwd=symmetric_bi_bwd,
        )
        attn_proj = self._lin(
            attn_out.reshape(B, S_q, cfg.num_heads * cfg.d_c),
            self.o_proj.weight,
            canonical=canonical,
            symmetric_bi_bwd=symmetric_bi_bwd,
        )
        h_mid = (h.float() + attn_proj.float()).to(h.dtype)

        h_ffn_norm = self._norm(h_mid, self.ffn_norm_w, canonical=canonical, symmetric_bi_bwd=symmetric_bi_bwd)
        gu = self._lin(h_ffn_norm, self.ffn_gate_up.weight, canonical=canonical, symmetric_bi_bwd=symmetric_bi_bwd)
        ffn_out = self._lin(
            self._swiglu(gu, canonical=canonical),
            self.ffn_down.weight,
            canonical=canonical,
            symmetric_bi_bwd=symmetric_bi_bwd,
        )
        h_out = (h_mid.float() + ffn_out.float()).to(h.dtype)
        if return_swa_kv:
            return h_out, swa_new_deq
        return h_out


class DeterministicCSA2Model(nn.Module):
    """
    End-to-end DeepSeek-V4.1-Flash Deterministic CSA2 + CED Transformer.

    Supports:
      - `ced_prefill(prompt_ids, keep_tokens=...)` + `decode_step(token_ids, cache)` serving
      - `generate_rollout_logprobs(prompt_ids, gen_ids, keep_tokens=...)` rollout sampler
      - `forward_rl_rollout(full_ids, prompt_len=..., keep_tokens=..., use_asymmetric_ckpt=True)`
        matched-cut single-pass RL learner (`0` raw integer flips, `KL == 0.0` vs serving)
      - Control modes: `ignore_ced_replay_cut=True`, `scale_scope="per_batch"`, and
        `execution_mode in {"asymmetric", "symmetric_bi", "stock"}`.
    """

    def __init__(
        self,
        config: CSA2Config,
        *,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
        seed: int = 20260919,
    ) -> None:
        super().__init__()
        self.config = config
        self.specs = config.layer_specs()
        self.model_dtype = dtype

        gen_state = torch.random.get_rng_state()
        torch.manual_seed(seed)
        try:
            self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model, dtype=dtype, device=device)
            with torch.no_grad():
                self.embed_tokens.weight.mul_(0.5)
            self.layers = nn.ModuleList(
                [DeterministicCSA2Layer(config, spec, dtype=dtype, device=device) for spec in self.specs]
            )
            self.final_norm_w = nn.Parameter(torch.ones(config.d_model, dtype=dtype, device=device))
            self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False, dtype=dtype, device=device)
            with torch.no_grad():
                self.lm_head.weight.mul_((0.5 * (config.d_model**-0.5)) / max(float(self.lm_head.weight.float().std().item()), 1e-6))
        finally:
            torch.random.set_rng_state(gen_state)

        cos_m, sin_m = build_rope_tables(config.max_seq_len, config.d_rope, theta=config.rope_theta, device=device)
        cos_i, sin_i = build_rope_tables(config.max_seq_len, config.idx_rope_dim, theta=config.rope_theta, device=device)
        self.register_buffer("cos_main", cos_m, persistent=False)
        self.register_buffer("sin_main", sin_m, persistent=False)
        self.register_buffer("cos_idx", cos_i, persistent=False)
        self.register_buffer("sin_idx", sin_i, persistent=False)

        # Group layer indices into architectural blocks for per-block Class IV checkpointing
        self._pure_swa_idxs = [s.layer_idx for s in self.specs if s.role == "pure_swa"]
        self._enc_blocks: list[list[int]] = []
        self._dec_full_block: list[int] = []
        self._dec_reindex_blocks: list[list[int]] = []
        cur_enc: list[int] = []
        cur_dec: list[int] = []
        in_dec_full = False
        for s in self.specs:
            if s.role == "enc_full":
                if cur_enc:
                    self._enc_blocks.append(cur_enc)
                cur_enc = [s.layer_idx]
            elif s.role == "enc_reuse":
                cur_enc.append(s.layer_idx)
            elif s.role == "dec_full":
                if cur_enc:
                    self._enc_blocks.append(cur_enc)
                    cur_enc = []
                in_dec_full = True
                self._dec_full_block = [s.layer_idx]
            elif s.role == "dec_reindex":
                in_dec_full = False
                if cur_dec:
                    self._dec_reindex_blocks.append(cur_dec)
                cur_dec = [s.layer_idx]
            elif s.role == "dec_reuse":
                if in_dec_full:
                    self._dec_full_block.append(s.layer_idx)
                else:
                    cur_dec.append(s.layer_idx)
        if cur_enc:
            self._enc_blocks.append(cur_enc)
        if cur_dec:
            self._dec_reindex_blocks.append(cur_dec)

    def _positions(self, device: torch.device, start: int, end: int) -> torch.Tensor:
        capturing = _is_stream_capturing() if device.type == "cuda" else False
        return _get_q_pos_int32_slice(device, start, end, capturing=capturing)

    def _lm_head_logprobs(self, h_in: torch.Tensor, *, execution_mode: ExecutionMode) -> torch.Tensor:
        if execution_mode == "stock":
            h_fin = _stock_rmsnorm(h_in, self.final_norm_w, eps=1e-6)
            logits = F.linear(h_fin, self.lm_head.weight)
            return F.log_softmax(logits.float(), dim=-1)
        if not torch.is_grad_enabled():
            use_sym = execution_mode == "symmetric_bi"
            h_fin = batch_invariant_rmsnorm(h_in, self.final_norm_w, eps=1e-6)
            logits = _csa2_canonical_linear(
                h_fin, self.lm_head.weight, symmetric_bi_bwd=use_sym, cross_tp_slabs=self.config.cross_tp_slabs
            )
            return batch_invariant_log_softmax(logits.float(), dim=-1)
        if execution_mode == "asymmetric":
            h_fin = _asymmetric_rmsnorm(h_in, self.final_norm_w, eps=1e-6)
            logits = _csa2_canonical_linear(
                h_fin, self.lm_head.weight, symmetric_bi_bwd=False, cross_tp_slabs=self.config.cross_tp_slabs
            )
            return asymmetric_log_softmax(logits.float(), dim=-1)
        h_fin = batch_invariant_rmsnorm(h_in, self.final_norm_w, eps=1e-6)
        logits = batch_invariant_linear(h_fin, self.lm_head.weight)
        if is_batch_invariant_mode_enabled():
            return F.log_softmax(logits.float(), dim=-1)
        return asymmetric_log_softmax(logits.float(), dim=-1)

    def _run_pure_swa_block(
        self,
        h: torch.Tensor,
        pos: torch.Tensor,
        *,
        canonical: bool,
        symmetric_bi_bwd: bool = False,
        scale_scope: ScaleScope,
    ) -> torch.Tensor:
        for l_idx in self._pure_swa_idxs:
            layer: DeterministicCSA2Layer = self.layers[l_idx]  # type: ignore[assignment]
            h = layer.forward_layer(
                h, pos, self.cos_main, self.sin_main,
                swa_min_pos=0, swa_base_pos=0,
                canonical=canonical, symmetric_bi_bwd=symmetric_bi_bwd, scale_scope=scale_scope,
            )  # type: ignore[assignment]
        return h

    def _run_enc_block(
        self,
        block_idxs: list[int],
        h: torch.Tensor,
        pos: torch.Tensor,
        *,
        canonical: bool,
        use_canonical_topk: bool,
        tape: DeterministicControlTape | None,
        scale_scope: ScaleScope,
        symmetric_bi_bwd: bool = False,
    ) -> torch.Tensor:
        full_layer: DeterministicCSA2Layer = self.layers[block_idxs[0]]  # type: ignore[assignment]
        h_norm = full_layer._norm(h, full_layer.attn_norm_w, canonical=canonical, symmetric_bi_bwd=symmetric_bi_bwd)
        c_deq, k_deq, _, _, _, _ = full_layer.project_enc_global_kv(
            h_norm, pos, self.cos_main, self.sin_main, self.cos_idx, self.sin_idx,
            canonical=canonical, scale_scope=scale_scope, symmetric_bi_bwd=symmetric_bi_bwd,
        )
        sel_idx, sel_valid, sel_scores, _, _ = full_layer.compute_indexer_selection(
            h_norm, pos, k_deq, self.cos_idx, self.sin_idx,
            canonical=canonical, use_canonical_topk=use_canonical_topk, tape=tape,
            symmetric_bi_bwd=symmetric_bi_bwd,
        )
        h = full_layer.forward_layer(
            h, pos, self.cos_main, self.sin_main,
            swa_min_pos=0, swa_base_pos=0,
            c_global_deq=c_deq, sel_global_idx=sel_idx, sel_global_valid=sel_valid, sel_idx_scores=sel_scores,
            canonical=canonical, symmetric_bi_bwd=symmetric_bi_bwd, scale_scope=scale_scope, h_norm_precomputed=h_norm,
        )  # type: ignore[assignment]
        for l_idx in block_idxs[1:]:
            reuse_layer: DeterministicCSA2Layer = self.layers[l_idx]  # type: ignore[assignment]
            h = reuse_layer.forward_layer(
                h, pos, self.cos_main, self.sin_main,
                swa_min_pos=0, swa_base_pos=0,
                c_global_deq=c_deq, sel_global_idx=sel_idx, sel_global_valid=sel_valid, sel_idx_scores=None,
                canonical=canonical, symmetric_bi_bwd=symmetric_bi_bwd, scale_scope=scale_scope,
            )  # type: ignore[assignment]
        return h

    def _run_dec_full_block(
        self,
        h_dec: torch.Tensor,
        c_dec_deq: torch.Tensor,
        k_dec_deq: torch.Tensor,
        dec_pos: torch.Tensor,
        t_cut: int,
        *,
        canonical: bool,
        use_canonical_topk: bool,
        tape: DeterministicControlTape | None,
        scale_scope: ScaleScope,
        hsi_out: dict[str, torch.Tensor] | None = None,
        symmetric_bi_bwd: bool = False,
    ) -> torch.Tensor:
        full_layer: DeterministicCSA2Layer = self.layers[self._dec_full_block[0]]  # type: ignore[assignment]
        h_norm = full_layer._norm(h_dec, full_layer.attn_norm_w, canonical=canonical, symmetric_bi_bwd=symmetric_bi_bwd)
        sel_idx, sel_valid, sel_scores, hsi_pos, hsi_val = full_layer.compute_indexer_selection(
            h_norm, dec_pos, k_dec_deq, self.cos_idx, self.sin_idx,
            canonical=canonical, use_canonical_topk=use_canonical_topk, tape=tape,
            build_hsi=(hsi_out is not None), symmetric_bi_bwd=symmetric_bi_bwd,
        )
        if hsi_out is not None and hsi_pos is not None and hsi_val is not None:
            hsi_out["pool_pos"] = hsi_pos.detach()
            hsi_out["pool_valid"] = hsi_val.detach()

        h_dec = full_layer.forward_layer(
            h_dec, dec_pos, self.cos_main, self.sin_main,
            swa_min_pos=t_cut, swa_base_pos=t_cut,
            c_global_deq=c_dec_deq, sel_global_idx=sel_idx, sel_global_valid=sel_valid, sel_idx_scores=sel_scores,
            canonical=canonical, symmetric_bi_bwd=symmetric_bi_bwd, scale_scope=scale_scope, h_norm_precomputed=h_norm,
        )  # type: ignore[assignment]
        for l_idx in self._dec_full_block[1:]:
            reuse_layer: DeterministicCSA2Layer = self.layers[l_idx]  # type: ignore[assignment]
            h_dec = reuse_layer.forward_layer(
                h_dec, dec_pos, self.cos_main, self.sin_main,
                swa_min_pos=t_cut, swa_base_pos=t_cut,
                c_global_deq=c_dec_deq, sel_global_idx=sel_idx, sel_global_valid=sel_valid, sel_idx_scores=None,
                canonical=canonical, symmetric_bi_bwd=symmetric_bi_bwd, scale_scope=scale_scope,
            )  # type: ignore[assignment]
        return h_dec

    def _run_dec_reindex_block(
        self,
        block_idxs: list[int],
        h_dec: torch.Tensor,
        c_dec_deq: torch.Tensor,
        k_dec_deq: torch.Tensor,
        dec_pos: torch.Tensor,
        t_cut: int,
        pool_pos: torch.Tensor | None,
        pool_valid: torch.Tensor | None,
        *,
        canonical: bool,
        use_canonical_topk: bool,
        tape: DeterministicControlTape | None,
        scale_scope: ScaleScope,
        symmetric_bi_bwd: bool = False,
    ) -> torch.Tensor:
        reidx_layer: DeterministicCSA2Layer = self.layers[block_idxs[0]]  # type: ignore[assignment]
        h_norm = reidx_layer._norm(h_dec, reidx_layer.attn_norm_w, canonical=canonical, symmetric_bi_bwd=symmetric_bi_bwd)
        sel_idx, sel_valid, sel_scores, _, _ = reidx_layer.compute_indexer_selection(
            h_norm, dec_pos, k_dec_deq, self.cos_idx, self.sin_idx,
            canonical=canonical, use_canonical_topk=use_canonical_topk, tape=tape,
            pool_pos=pool_pos, pool_valid=pool_valid, symmetric_bi_bwd=symmetric_bi_bwd,
        )
        h_dec = reidx_layer.forward_layer(
            h_dec, dec_pos, self.cos_main, self.sin_main,
            swa_min_pos=t_cut, swa_base_pos=t_cut,
            c_global_deq=c_dec_deq, sel_global_idx=sel_idx, sel_global_valid=sel_valid, sel_idx_scores=sel_scores,
            canonical=canonical, symmetric_bi_bwd=symmetric_bi_bwd, scale_scope=scale_scope, h_norm_precomputed=h_norm,
        )  # type: ignore[assignment]
        for l_idx in block_idxs[1:]:
            reuse_layer: DeterministicCSA2Layer = self.layers[l_idx]  # type: ignore[assignment]
            h_dec = reuse_layer.forward_layer(
                h_dec, dec_pos, self.cos_main, self.sin_main,
                swa_min_pos=t_cut, swa_base_pos=t_cut,
                c_global_deq=c_dec_deq, sel_global_idx=sel_idx, sel_global_valid=sel_valid, sel_idx_scores=None,
                canonical=canonical, symmetric_bi_bwd=symmetric_bi_bwd, scale_scope=scale_scope,
            )  # type: ignore[assignment]
        return h_dec

    @torch.no_grad()
    def ced_prefill(
        self,
        prompt_ids: torch.Tensor,
        *,
        keep_tokens: int = 128,
        scale_scope: ScaleScope = "per_token",
        execution_mode: ExecutionMode = "asymmetric",
    ) -> tuple[torch.Tensor, CSA2KVCache]:
        """
        Causal Encoder-Decoder (CED) prefill with bounded Decoder SWA replay.

        Prefix tokens `< t_cut = max(0, N_prompt - keep_tokens)` exit after Encoder layer 19
        (after projecting the single shared Decoder global main KV + Indexer K from `H_enc`).
        Only tail tokens `[t_cut .. N_prompt - 1]` execute Decoder layers `20..39` to warm
        per-layer Decoder SWA caches. Returns `(tail_logprobs [B, N_prompt - t_cut, V], cache)`.
        """
        canonical = execution_mode != "stock"
        use_canon_topk = execution_mode != "stock"
        use_sym = execution_mode == "symmetric_bi"
        _B, N_prompt = prompt_ids.shape
        dev = prompt_ids.device
        cfg = self.config
        t_cut = max(0, N_prompt - keep_tokens)
        cache = CSA2KVCache(seq_len=N_prompt, dec_swa_min_pos=t_cut)

        pos_all = self._positions(dev, 0, N_prompt)
        h = self.embed_tokens(prompt_ids)

        # 1. Pure SWA layers `0..1`
        for l_idx in self._pure_swa_idxs:
            layer: DeterministicCSA2Layer = self.layers[l_idx]  # type: ignore[assignment]
            h, swa_deq = layer.forward_layer(
                h, pos_all, self.cos_main, self.sin_main,
                swa_min_pos=0, swa_base_pos=0,
                canonical=canonical, symmetric_bi_bwd=use_sym, scale_scope=scale_scope, return_swa_kv=True,
            )  # type: ignore[misc]
            cache.set_tail_swa(l_idx, swa_deq, seq_end=N_prompt, window_size=cfg.window_size)

        # 2. Encoder CSA2 blocks (`r = 2`, 1 Full + 5 Reuse)
        for block_idxs in self._enc_blocks:
            src_idx = block_idxs[0]
            full_layer: DeterministicCSA2Layer = self.layers[src_idx]  # type: ignore[assignment]
            h_norm = full_layer._norm(h, full_layer.attn_norm_w, canonical=canonical, symmetric_bi_bwd=use_sym)
            kv_enc = full_layer.project_enc_global_kv(
                h_norm, pos_all, self.cos_main, self.sin_main, self.cos_idx, self.sin_idx,
                canonical=canonical, scale_scope=scale_scope, symmetric_bi_bwd=use_sym,
            )
            c_deq, k_deq = kv_enc[0], kv_enc[1]
            cache.store_or_append_global_kv(src_idx, kv_enc, append=False)
            cache.pending_even_h_norm[src_idx] = h_norm[:, -1:].contiguous() if (N_prompt % 2 == 1) else None

            sel_idx, sel_valid, sel_scores, _, _ = full_layer.compute_indexer_selection(
                h_norm, pos_all, k_deq, self.cos_idx, self.sin_idx,
                canonical=canonical, use_canonical_topk=use_canon_topk, tape=None, symmetric_bi_bwd=use_sym,
            )
            h, swa_deq = full_layer.forward_layer(
                h, pos_all, self.cos_main, self.sin_main,
                swa_min_pos=0, swa_base_pos=0,
                c_global_deq=c_deq, sel_global_idx=sel_idx, sel_global_valid=sel_valid, sel_idx_scores=sel_scores,
                canonical=canonical, symmetric_bi_bwd=use_sym, scale_scope=scale_scope,
                h_norm_precomputed=h_norm, return_swa_kv=True,
            )  # type: ignore[misc]
            cache.set_tail_swa(src_idx, swa_deq, seq_end=N_prompt, window_size=cfg.window_size)

            for l_idx in block_idxs[1:]:
                reuse_layer: DeterministicCSA2Layer = self.layers[l_idx]  # type: ignore[assignment]
                h, swa_deq = reuse_layer.forward_layer(
                    h, pos_all, self.cos_main, self.sin_main,
                    swa_min_pos=0, swa_base_pos=0,
                    c_global_deq=c_deq, sel_global_idx=sel_idx, sel_global_valid=sel_valid, sel_idx_scores=None,
                    canonical=canonical, symmetric_bi_bwd=use_sym, scale_scope=scale_scope, return_swa_kv=True,
                )  # type: ignore[misc]
                cache.set_tail_swa(l_idx, swa_deq, seq_end=N_prompt, window_size=cfg.window_size)

        # 3. CED Boundary: project shared Decoder global Main KV + Indexer K (`r = 1`) from `H_enc`
        h_enc = h
        dec_src_idx = self._dec_full_block[0]
        dec_full_layer: DeterministicCSA2Layer = self.layers[dec_src_idx]  # type: ignore[assignment]
        kv_dec = dec_full_layer.project_dec_global_kv_from_h_enc(
            h_enc, pos_all, self.cos_main, self.sin_main, self.cos_idx, self.sin_idx,
            canonical=canonical, asymmetric_proj=(execution_mode == "asymmetric"), scale_scope=scale_scope,
        )
        c_dec_deq, k_dec_deq = kv_dec[0], kv_dec[1]
        cache.store_or_append_global_kv(dec_src_idx, kv_dec, append=False)

        # Prefix tokens `< t_cut` EXIT here! Only tail `[t_cut .. N_prompt - 1]` runs through Decoder.
        h_dec = h_enc[:, t_cut:].contiguous()
        dec_pos = self._positions(dev, t_cut, N_prompt)

        # 4. Decoder Full block (`20..23`) + HSI pool
        h_dec_norm = dec_full_layer._norm(h_dec, dec_full_layer.attn_norm_w, canonical=canonical, symmetric_bi_bwd=use_sym)
        sel_idx, sel_valid, sel_scores, hsi_pos, hsi_val = dec_full_layer.compute_indexer_selection(
            h_dec_norm, dec_pos, k_dec_deq, self.cos_idx, self.sin_idx,
            canonical=canonical, use_canonical_topk=use_canon_topk, tape=None, build_hsi=True, symmetric_bi_bwd=use_sym,
        )
        h_dec, swa_deq = dec_full_layer.forward_layer(
            h_dec, dec_pos, self.cos_main, self.sin_main,
            swa_min_pos=t_cut, swa_base_pos=t_cut,
            c_global_deq=c_dec_deq, sel_global_idx=sel_idx, sel_global_valid=sel_valid, sel_idx_scores=sel_scores,
            canonical=canonical, symmetric_bi_bwd=use_sym, scale_scope=scale_scope,
            h_norm_precomputed=h_dec_norm, return_swa_kv=True,
        )  # type: ignore[misc]
        cache.set_tail_swa(dec_src_idx, swa_deq, seq_end=N_prompt, window_size=cfg.window_size)

        for l_idx in self._dec_full_block[1:]:
            reuse_layer = self.layers[l_idx]  # type: ignore[assignment]
            h_dec, swa_deq = reuse_layer.forward_layer(
                h_dec, dec_pos, self.cos_main, self.sin_main,
                swa_min_pos=t_cut, swa_base_pos=t_cut,
                c_global_deq=c_dec_deq, sel_global_idx=sel_idx, sel_global_valid=sel_valid, sel_idx_scores=None,
                canonical=canonical, symmetric_bi_bwd=use_sym, scale_scope=scale_scope, return_swa_kv=True,
            )  # type: ignore[misc]
            cache.set_tail_swa(l_idx, swa_deq, seq_end=N_prompt, window_size=cfg.window_size)

        # 5. Decoder Reindex blocks (`24..39`) scoring strictly inside HSI pool `P_t`
        for block_idxs in self._dec_reindex_blocks:
            r_src = block_idxs[0]
            reidx_layer: DeterministicCSA2Layer = self.layers[r_src]  # type: ignore[assignment]
            h_r_norm = reidx_layer._norm(h_dec, reidx_layer.attn_norm_w, canonical=canonical, symmetric_bi_bwd=use_sym)
            r_sel_idx, r_sel_valid, r_sel_scores, _, _ = reidx_layer.compute_indexer_selection(
                h_r_norm, dec_pos, k_dec_deq, self.cos_idx, self.sin_idx,
                canonical=canonical, use_canonical_topk=use_canon_topk, tape=None,
                pool_pos=hsi_pos, pool_valid=hsi_val, symmetric_bi_bwd=use_sym,
            )
            h_dec, swa_deq = reidx_layer.forward_layer(
                h_dec, dec_pos, self.cos_main, self.sin_main,
                swa_min_pos=t_cut, swa_base_pos=t_cut,
                c_global_deq=c_dec_deq, sel_global_idx=r_sel_idx, sel_global_valid=r_sel_valid, sel_idx_scores=r_sel_scores,
                canonical=canonical, symmetric_bi_bwd=use_sym, scale_scope=scale_scope,
                h_norm_precomputed=h_r_norm, return_swa_kv=True,
            )  # type: ignore[misc]
            cache.set_tail_swa(r_src, swa_deq, seq_end=N_prompt, window_size=cfg.window_size)

            for l_idx in block_idxs[1:]:
                reuse_layer = self.layers[l_idx]  # type: ignore[assignment]
                h_dec, swa_deq = reuse_layer.forward_layer(
                    h_dec, dec_pos, self.cos_main, self.sin_main,
                    swa_min_pos=t_cut, swa_base_pos=t_cut,
                    c_global_deq=c_dec_deq, sel_global_idx=r_sel_idx, sel_global_valid=r_sel_valid, sel_idx_scores=None,
                    canonical=canonical, symmetric_bi_bwd=use_sym, scale_scope=scale_scope, return_swa_kv=True,
                )  # type: ignore[misc]
                cache.set_tail_swa(l_idx, swa_deq, seq_end=N_prompt, window_size=cfg.window_size)

        # 6. LM head + log_softmax
        return self._lm_head_logprobs(h_dec, execution_mode=execution_mode), cache

    def _append_swa_cache(
        self, cache: CSA2KVCache, layer_idx: int, new_swa_deq: torch.Tensor
    ) -> tuple[torch.Tensor, int]:
        """Append 1 token to layer's bounded SWA cache with a single slice+cat (evicting older than `W`)."""
        prev = cache.swa_kv_deq[layer_idx]
        prev_base = cache.swa_base_pos[layer_idx]
        W = self.config.window_size
        drop = max(0, prev.shape[1] + new_swa_deq.shape[1] - W)
        kept = prev[:, drop:] if drop > 0 else prev
        combined = torch.cat((kept, new_swa_deq), dim=1)
        new_base = prev_base + drop
        cache.swa_kv_deq[layer_idx] = combined
        cache.swa_base_pos[layer_idx] = new_base
        return combined, new_base

    def _step_decode_layer_with_swa(
        self,
        layer_idx: int,
        h: torch.Tensor,
        pos_t: torch.Tensor,
        cache: CSA2KVCache,
        *,
        swa_min_pos: int,
        canonical: bool,
        use_sym: bool,
        scale_scope: ScaleScope,
        h_norm: torch.Tensor | None = None,
        c_global_deq: torch.Tensor | None = None,
        sel_global_idx: torch.Tensor | None = None,
        sel_global_valid: torch.Tensor | None = None,
        sel_idx_scores: torch.Tensor | None = None,
    ) -> torch.Tensor:
        layer: DeterministicCSA2Layer = self.layers[layer_idx]  # type: ignore[assignment]
        hn = (
            h_norm
            if h_norm is not None
            else layer._norm(h, layer.attn_norm_w, canonical=canonical, symmetric_bi_bwd=use_sym)
        )
        swa_new = layer.project_swa_kv(
            hn,
            pos_t,
            self.cos_main,
            self.sin_main,
            canonical=canonical,
            symmetric_bi_bwd=use_sym,
            scale_scope=scale_scope,
        )
        c_swa_all, base_p = self._append_swa_cache(cache, layer_idx, swa_new)
        return layer.forward_layer(
            h,
            pos_t,
            self.cos_main,
            self.sin_main,
            c_swa_all=c_swa_all,
            swa_min_pos=swa_min_pos,
            swa_base_pos=base_p,
            c_global_deq=c_global_deq,
            sel_global_idx=sel_global_idx,
            sel_global_valid=sel_global_valid,
            sel_idx_scores=sel_idx_scores,
            canonical=canonical,
            symmetric_bi_bwd=use_sym,
            scale_scope=scale_scope,
            h_norm_precomputed=hn,
        )  # type: ignore[return-value]

    @torch.no_grad()
    def decode_step(
        self,
        token_ids: torch.Tensor,
        cache: CSA2KVCache,
        *,
        scale_scope: ScaleScope = "per_token",
        execution_mode: ExecutionMode = "asymmetric",
    ) -> tuple[torch.Tensor, CSA2KVCache]:
        """Autoregressive 1-token decode across all 40 layers updating FP4/MXFP4/FP8 KV caches."""
        assert token_ids.ndim == 2 and token_ids.shape[1] == 1
        canonical = execution_mode != "stock"
        use_canon_topk = execution_mode != "stock"
        use_sym = execution_mode == "symmetric_bi"
        dev = token_ids.device
        t = cache.seq_len
        pos_t = self._positions(dev, t, t + 1)
        h = self.embed_tokens(token_ids)

        # 1. Pure SWA layers `0..1`
        for l_idx in self._pure_swa_idxs:
            h = self._step_decode_layer_with_swa(
                l_idx, h, pos_t, cache,
                swa_min_pos=0, canonical=canonical, use_sym=use_sym, scale_scope=scale_scope,
            )

        # 2. Encoder CSA2 blocks (`r = 2` non-overlapping pair compression on odd `t`)
        for block_idxs in self._enc_blocks:
            src_idx = block_idxs[0]
            full_layer: DeterministicCSA2Layer = self.layers[src_idx]  # type: ignore[assignment]
            h_norm = full_layer._norm(h, full_layer.attn_norm_w, canonical=canonical, symmetric_bi_bwd=use_sym)

            if t % 2 == 0:
                cache.pending_even_h_norm[src_idx] = h_norm.contiguous()
            else:
                prev_even = cache.pending_even_h_norm[src_idx]
                assert prev_even is not None, "Missing pending even token for r=2 Encoder compression"
                pair_h = torch.cat((prev_even, h_norm), dim=1)
                pair_pos = self._positions(dev, t - 1, t + 1)
                kv_new = full_layer.project_enc_global_kv(
                    pair_h, pair_pos, self.cos_main, self.sin_main, self.cos_idx, self.sin_idx,
                    canonical=canonical, scale_scope=scale_scope, symmetric_bi_bwd=use_sym,
                )
                cache.store_or_append_global_kv(src_idx, kv_new, append=True)
                cache.pending_even_h_norm[src_idx] = None

            c_deq = cache.global_kv_deq[src_idx]
            k_deq = cache.global_idx_k_deq[src_idx]
            sel_idx, sel_valid, sel_scores, _, _ = full_layer.compute_indexer_selection(
                h_norm, pos_t, k_deq, self.cos_idx, self.sin_idx,
                canonical=canonical, use_canonical_topk=use_canon_topk, tape=None, symmetric_bi_bwd=use_sym,
            )
            h = self._step_decode_layer_with_swa(
                src_idx, h, pos_t, cache,
                swa_min_pos=0, canonical=canonical, use_sym=use_sym, scale_scope=scale_scope,
                h_norm=h_norm,
                c_global_deq=c_deq, sel_global_idx=sel_idx, sel_global_valid=sel_valid, sel_idx_scores=sel_scores,
            )
            for l_idx in block_idxs[1:]:
                h = self._step_decode_layer_with_swa(
                    l_idx, h, pos_t, cache,
                    swa_min_pos=0, canonical=canonical, use_sym=use_sym, scale_scope=scale_scope,
                    c_global_deq=c_deq, sel_global_idx=sel_idx, sel_global_valid=sel_valid,
                )

        # 3. CED Boundary: project 1-token Decoder global KV + Indexer K (`r = 1`) from `h_enc`
        dec_src_idx = self._dec_full_block[0]
        dec_full_layer: DeterministicCSA2Layer = self.layers[dec_src_idx]  # type: ignore[assignment]
        kv_dec_new = dec_full_layer.project_dec_global_kv_from_h_enc(
            h, pos_t, self.cos_main, self.sin_main, self.cos_idx, self.sin_idx,
            canonical=canonical, asymmetric_proj=(execution_mode == "asymmetric"), scale_scope=scale_scope,
        )
        cache.store_or_append_global_kv(dec_src_idx, kv_dec_new, append=True)

        c_dec_deq = cache.global_kv_deq[dec_src_idx]
        k_dec_deq = cache.global_idx_k_deq[dec_src_idx]
        t_cut = cache.dec_swa_min_pos

        # 4. Decoder Full block (`20..23`) + HSI pool
        h_dec = h
        h_dec_norm = dec_full_layer._norm(h_dec, dec_full_layer.attn_norm_w, canonical=canonical, symmetric_bi_bwd=use_sym)
        sel_idx, sel_valid, sel_scores, hsi_pos, hsi_val = dec_full_layer.compute_indexer_selection(
            h_dec_norm, pos_t, k_dec_deq, self.cos_idx, self.sin_idx,
            canonical=canonical, use_canonical_topk=use_canon_topk, tape=None, build_hsi=True, symmetric_bi_bwd=use_sym,
        )
        h_dec = self._step_decode_layer_with_swa(
            dec_src_idx, h_dec, pos_t, cache,
            swa_min_pos=t_cut, canonical=canonical, use_sym=use_sym, scale_scope=scale_scope,
            h_norm=h_dec_norm,
            c_global_deq=c_dec_deq, sel_global_idx=sel_idx, sel_global_valid=sel_valid, sel_idx_scores=sel_scores,
        )
        for l_idx in self._dec_full_block[1:]:
            h_dec = self._step_decode_layer_with_swa(
                l_idx, h_dec, pos_t, cache,
                swa_min_pos=t_cut, canonical=canonical, use_sym=use_sym, scale_scope=scale_scope,
                c_global_deq=c_dec_deq, sel_global_idx=sel_idx, sel_global_valid=sel_valid,
            )

        # 5. Decoder Reindex blocks (`24..39`)
        for block_idxs in self._dec_reindex_blocks:
            r_src = block_idxs[0]
            reidx_layer: DeterministicCSA2Layer = self.layers[r_src]  # type: ignore[assignment]
            rn = reidx_layer._norm(h_dec, reidx_layer.attn_norm_w, canonical=canonical, symmetric_bi_bwd=use_sym)
            r_sel_idx, r_sel_valid, r_sel_scores, _, _ = reidx_layer.compute_indexer_selection(
                rn, pos_t, k_dec_deq, self.cos_idx, self.sin_idx,
                canonical=canonical, use_canonical_topk=use_canon_topk, tape=None,
                pool_pos=hsi_pos, pool_valid=hsi_val, symmetric_bi_bwd=use_sym,
            )
            h_dec = self._step_decode_layer_with_swa(
                r_src, h_dec, pos_t, cache,
                swa_min_pos=t_cut, canonical=canonical, use_sym=use_sym, scale_scope=scale_scope,
                h_norm=rn,
                c_global_deq=c_dec_deq, sel_global_idx=r_sel_idx, sel_global_valid=r_sel_valid, sel_idx_scores=r_sel_scores,
            )
            for l_idx in block_idxs[1:]:
                h_dec = self._step_decode_layer_with_swa(
                    l_idx, h_dec, pos_t, cache,
                    swa_min_pos=t_cut, canonical=canonical, use_sym=use_sym, scale_scope=scale_scope,
                    c_global_deq=c_dec_deq, sel_global_idx=r_sel_idx, sel_global_valid=r_sel_valid,
                )

        cache.seq_len += 1
        return self._lm_head_logprobs(h_dec, execution_mode=execution_mode), cache

    @torch.no_grad()
    def generate_rollout_logprobs(
        self,
        prompt_ids: torch.Tensor,
        gen_ids: torch.Tensor,
        *,
        keep_tokens: int = 128,
        scale_scope: ScaleScope = "per_token",
        execution_mode: ExecutionMode = "asymmetric",
    ) -> tuple[torch.Tensor, torch.Tensor, CSA2KVCache]:
        """
        Run CED prefill on `prompt_ids` (`[B, N_prompt]`) followed by 1-token autoregressive
        `decode_step` over `gen_ids` (`[B, G]`) and return `(rollout_logprobs [B, G, V], action_logprobs [B, G], cache)`.
        """
        G = gen_ids.shape[1]
        assert G >= 1
        tail_lp, cache = self.ced_prefill(
            prompt_ids, keep_tokens=keep_tokens, scale_scope=scale_scope, execution_mode=execution_mode
        )
        step_lps = [tail_lp[:, -1:]]
        for g in range(G - 1):
            lp_g, cache = self.decode_step(
                gen_ids[:, g : g + 1], cache, scale_scope=scale_scope, execution_mode=execution_mode
            )
            step_lps.append(lp_g)
        rollout_lp = torch.cat(step_lps, dim=1)  # [B, G, V]
        action_lp = torch.gather(rollout_lp, -1, gen_ids.unsqueeze(-1)).squeeze(-1)  # [B, G]
        return rollout_lp, action_lp, cache

    def forward_rl_rollout(
        self,
        full_ids: torch.Tensor,
        *,
        prompt_len: int,
        keep_tokens: int = 128,
        tape: DeterministicControlTape | None = None,
        use_asymmetric_ckpt: bool = True,
        ignore_ced_replay_cut: bool = False,
        scale_scope: ScaleScope = "per_token",
        execution_mode: ExecutionMode = "asymmetric",
    ) -> tuple[torch.Tensor, torch.Tensor, DeterministicControlTape]:
        """
        Single-pass batched RL learner forward over `full_ids` (`[B, N_prompt + G]`).

        Matches CED serving bit-for-bit (`0` raw integer flips, `KL == 0.0`) when
        `ignore_ced_replay_cut=False`, `scale_scope="per_token"`, and `execution_mode != "stock"`.
        Under `use_asymmetric_ckpt=True` and `execution_mode="asymmetric"`, primal forward executes
        canonical `.rn` operators recording ONLY Top-K indices at the 8 index-source layers + the
        scalar `t_cut` on `DeterministicControlTape`, while backward runs unconstrained cuBLAS
        Tensor-Core recompute & adjoint replaying those exact taped choices.
        """
        _B, S_total = full_ids.shape
        G = S_total - prompt_len
        assert prompt_len >= 1 and G >= 1, f"Need prompt_len >= 1 and G >= 1, got {prompt_len}, {G}"
        dev = full_ids.device

        active_tape = tape if tape is not None else DeterministicControlTape()
        active_tape.clear()
        pos_all = self._positions(dev, 0, S_total)
        raw_cut = 0 if ignore_ced_replay_cut else max(0, prompt_len - keep_tokens)
        with active_tape.recording():
            t_cut = active_tape.record_or_replay_cut_index(raw_cut, key="ced_replay_cut")

        h = self.embed_tokens(full_ids)
        use_asym = execution_mode == "asymmetric" and use_asymmetric_ckpt and torch.is_grad_enabled()
        use_sym = execution_mode == "symmetric_bi"
        use_stock = execution_mode == "stock"

        def _dispatch_rl_block(
            layer_idxs: list[int],
            inputs: tuple[torch.Tensor, ...],
            block_tape: DeterministicControlTape,
            runner: Callable[..., torch.Tensor],
        ) -> torch.Tensor:
            blk_params = tuple(p for i in layer_idxs for p in self.layers[i].parameters())
            if use_asym:
                return asymmetric_checkpoint(
                    lambda *xs: runner(*xs, canonical=True, use_topk=True, tp=block_tape, sym_bwd=False, recomp=False),
                    lambda *xs: runner(*xs, canonical=False, use_topk=True, tp=block_tape, sym_bwd=False, recomp=True),
                    *inputs,
                    tape=block_tape,
                    params=blk_params,
                )
            if use_stock and torch.is_grad_enabled():
                return torch_checkpoint(
                    lambda *xs: runner(*xs, canonical=False, use_topk=False, tp=None, sym_bwd=False, recomp=False),
                    *inputs,
                    use_reentrant=False,
                )  # type: ignore[return-value]
            if use_sym and torch.is_grad_enabled():
                return torch_checkpoint(
                    lambda *xs: runner(*xs, canonical=True, use_topk=True, tp=None, sym_bwd=True, recomp=False),
                    *inputs,
                    use_reentrant=False,
                )  # type: ignore[return-value]
            if use_stock:
                return runner(*inputs, canonical=False, use_topk=False, tp=None, sym_bwd=use_sym, recomp=False)
            with block_tape.recording():
                return runner(*inputs, canonical=True, use_topk=True, tp=block_tape, sym_bwd=use_sym, recomp=False)

        # 1. Pure SWA layers `0..1` (0 tape bytes)
        if self._pure_swa_idxs:
            h = _dispatch_rl_block(
                self._pure_swa_idxs,
                (h,),
                DeterministicControlTape(),
                lambda inp, *, canonical, use_topk, tp, sym_bwd, recomp: self._run_pure_swa_block(
                    inp, pos_all, canonical=canonical, symmetric_bi_bwd=sym_bwd, scale_scope=scale_scope
                ),
            )

        # 2. Encoder CSA2 blocks (`r = 2`, 3 blocks x 6 layers; 3 tape entries total)
        for block_idxs in self._enc_blocks:
            h = _dispatch_rl_block(
                block_idxs,
                (h,),
                active_tape,
                lambda inp, bi=block_idxs, *, canonical, use_topk, tp, sym_bwd, recomp: self._run_enc_block(
                    bi,
                    inp,
                    pos_all,
                    canonical=canonical,
                    use_canonical_topk=use_topk,
                    tape=tp,
                    scale_scope=scale_scope,
                    symmetric_bi_bwd=sym_bwd,
                ),
            )

        # 3. CED Boundary: project shared Decoder global Main KV + Indexer K (`r = 1`) from `H_enc`
        h_enc = h
        dec_src_idx = self._dec_full_block[0]
        dec_full_layer: DeterministicCSA2Layer = self.layers[dec_src_idx]  # type: ignore[assignment]
        c_dec_deq, k_dec_deq, _, _, _, _ = dec_full_layer.project_dec_global_kv_from_h_enc(
            h_enc,
            pos_all,
            self.cos_main,
            self.sin_main,
            self.cos_idx,
            self.sin_idx,
            canonical=(not use_stock),
            asymmetric_proj=(execution_mode == "asymmetric"),
            scale_scope=scale_scope,
        )

        # Prefix tokens `< t_cut` EXIT Decoder identically to CED serving!
        h_dec = h_enc[:, t_cut:].contiguous()
        dec_pos = self._positions(dev, t_cut, S_total)

        # 4. Decoder Full block (`20..23`) + HSI pool `P_t` (not saved on tape)
        hsi_box: dict[str, torch.Tensor] = {}
        h_dec = _dispatch_rl_block(
            self._dec_full_block,
            (h_dec, c_dec_deq, k_dec_deq),
            active_tape,
            lambda hd, cd, kd, *, canonical, use_topk, tp, sym_bwd, recomp: self._run_dec_full_block(
                hd,
                cd,
                kd,
                dec_pos,
                t_cut,
                canonical=canonical,
                use_canonical_topk=use_topk,
                tape=tp,
                scale_scope=scale_scope,
                hsi_out=(None if recomp else hsi_box),
                symmetric_bi_bwd=sym_bwd,
            ),
        )
        pool_pos = hsi_box.get("pool_pos")
        pool_valid = hsi_box.get("pool_valid")

        # 5. Decoder Reindex blocks (`24..39`): 4 tape entries, zero HSI stored on tape
        for block_idxs in self._dec_reindex_blocks:
            h_dec = _dispatch_rl_block(
                block_idxs,
                (h_dec, c_dec_deq, k_dec_deq),
                active_tape,
                lambda hd, cd, kd, bi=block_idxs, pp=pool_pos, pv=pool_valid, *, canonical, use_topk, tp, sym_bwd, recomp: (
                    self._run_dec_reindex_block(
                        bi,
                        hd,
                        cd,
                        kd,
                        dec_pos,
                        t_cut,
                        (None if recomp else pp),
                        (None if recomp else pv),
                        canonical=canonical,
                        use_canonical_topk=use_topk,
                        tape=tp,
                        scale_scope=scale_scope,
                        symmetric_bi_bwd=sym_bwd,
                    )
                ),
            )
        hsi_box.clear()

        # 6. Slice exact rollout positions `[prompt_len - 1 .. S_total - 2]` predicting `full_ids[:, prompt_len:]`
        rollout_start = (prompt_len - 1) - t_cut
        h_roll = h_dec[:, rollout_start : rollout_start + G]
        rollout_lp = self._lm_head_logprobs(h_roll, execution_mode=execution_mode)

        gen_targets = full_ids[:, prompt_len:]
        action_lp = torch.gather(rollout_lp, -1, gen_targets.unsqueeze(-1)).squeeze(-1)
        return rollout_lp, action_lp, active_tape


__all__ = [
    "CSA2Config",
    "CSA2KVCache",
    "CSA2LayerSpec",
    "DeterministicCSA2Layer",
    "DeterministicCSA2Model",
    "apply_canonical_rope",
    "build_hsi_candidate_pool",
    "build_rope_tables",
    "canonical_indexer_scores",
    "canonical_topk_indices",
    "csa2_combined_attention",
    "dequantize_fp4_e2m1_e4m3",
    "dequantize_fp8_e4m3",
    "dequantize_mxfp4_e2m1_ue8m0",
    "quantize_fp4_e2m1_e4m3",
    "quantize_fp8_e4m3",
    "quantize_mxfp4_e2m1_ue8m0",
    "verify_v41_flash_kv_byte_budget",
]
