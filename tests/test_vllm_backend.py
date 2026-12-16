"""Behavioral and bit-exactness tests for `fleet_invariant_ops.vllm_backend`."""

from __future__ import annotations

import enum
import math
import os
import sys
import types
from dataclasses import dataclass
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from fleet_invariant_ops import (
    CANONICAL_ATTENTION_BLOCK_SIZE,
    BatchInvariantFlashDecodeWorkspace,
    batch_invariant_fused_add_rmsnorm,
    disable_vllm_fleet_invariant_mode,
    enable_vllm_fleet_invariant_mode,
    flashdecode_gqa_bi_forward,
    fleet_packed_paged_attention_forward,
    is_batch_invariant_mode_enabled,
    set_batch_invariant_mode,
    vllm_fleet_invariant_mode,
    warmup_vllm_gemm_cache,
)
from fleet_invariant_ops.vllm_backend import (
    fleet_vllm_linear,
    is_vllm_fleet_invariant_mode_enabled,
)
from tests._helpers import bit_equal as _bit_equal
from tests._helpers import get_test_device as _device


def _scatter_kv_to_paged_cache(
    k_seq: torch.Tensor,  # [T, H_kv, D_h]
    v_seq: torch.Tensor,  # [T, H_kv, D_h]
    key_cache: torch.Tensor,  # [num_blocks, block_size, H_kv, D_h]
    value_cache: torch.Tensor,  # [num_blocks, block_size, H_kv, D_h]
    block_ids: list[int],
    start_pos: int = 0,
) -> None:
    block_size = key_cache.shape[1]
    T = k_seq.shape[0]
    for i in range(T):
        pos = start_pos + i
        pb = block_ids[pos // block_size]
        bo = pos % block_size
        key_cache[pb, bo] = k_seq[i]
        value_cache[pb, bo] = v_seq[i]


def test_vllm_mode_lifecycle_and_context_manager(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify enable/disable idempotency, exception recovery, outer `set_batch_invariant_mode` preservation, and env restore."""
    assert not is_vllm_fleet_invariant_mode_enabled()
    assert not is_batch_invariant_mode_enabled()

    info = enable_vllm_fleet_invariant_mode()
    assert not info["already_enabled"]
    assert is_vllm_fleet_invariant_mode_enabled()

    info2 = enable_vllm_fleet_invariant_mode()
    assert info2["already_enabled"]
    disable_vllm_fleet_invariant_mode()
    assert not is_vllm_fleet_invariant_mode_enabled()
    assert not is_batch_invariant_mode_enabled()

    with vllm_fleet_invariant_mode(True):
        assert is_vllm_fleet_invariant_mode_enabled()
        with vllm_fleet_invariant_mode(False):
            assert not is_vllm_fleet_invariant_mode_enabled()
        assert is_vllm_fleet_invariant_mode_enabled()
    assert not is_vllm_fleet_invariant_mode_enabled()

    with pytest.raises(RuntimeError), vllm_fleet_invariant_mode(True):
        assert is_vllm_fleet_invariant_mode_enabled()
        raise RuntimeError("recover")
    assert not is_vllm_fleet_invariant_mode_enabled()

    # Outer `set_batch_invariant_mode(True)` scope and pre-set environment variables must be preserved and restored
    monkeypatch.setenv("VLLM_ATTENTION_BACKEND", "FLASHINFER")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
    monkeypatch.setenv("VLLM_USE_FLASHINFER_SAMPLER", "1")
    monkeypatch.setenv("VLLM_USE_AOT_COMPILE", "1")

    with set_batch_invariant_mode(True):
        assert is_batch_invariant_mode_enabled()
        with vllm_fleet_invariant_mode(True):
            assert is_vllm_fleet_invariant_mode_enabled()
            assert is_batch_invariant_mode_enabled()
            assert os.environ.get("VLLM_ATTENTION_BACKEND") == "TRITON_ATTN"
            assert os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") == "0"
            assert os.environ.get("VLLM_USE_FLASHINFER_SAMPLER") == "0"
            assert os.environ.get("VLLM_USE_AOT_COMPILE") == "0"

            with vllm_fleet_invariant_mode(False):
                assert not is_vllm_fleet_invariant_mode_enabled()
                assert is_batch_invariant_mode_enabled()
                assert os.environ.get("VLLM_ATTENTION_BACKEND") == "FLASHINFER"

            assert is_vllm_fleet_invariant_mode_enabled()
            assert is_batch_invariant_mode_enabled()
            assert os.environ.get("VLLM_ATTENTION_BACKEND") == "TRITON_ATTN"

        assert not is_vllm_fleet_invariant_mode_enabled()
        assert is_batch_invariant_mode_enabled(), "Outer set_batch_invariant_mode(True) was clobbered"
        assert os.environ.get("VLLM_ATTENTION_BACKEND") == "FLASHINFER"
        assert os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") == "1"
        assert os.environ.get("VLLM_USE_FLASHINFER_SAMPLER") == "1"
        assert os.environ.get("VLLM_USE_AOT_COMPILE") == "1"

        with pytest.raises(ValueError, match="inner_err"), vllm_fleet_invariant_mode(True):
            raise ValueError("inner_err")
        assert is_batch_invariant_mode_enabled()

    assert not is_batch_invariant_mode_enabled()


@pytest.mark.parametrize("kv_block_size", [64, 16])
@pytest.mark.parametrize("gqa_cfg", [(32, 8, 128), (8, 4, 80)])
def test_packed_prefill_chunked_prefill_decode_and_bi_flashdecode_bit_exact(
    kv_block_size: int, gqa_cfg: tuple[int, int, int]
) -> None:
    """
    Packed full prefill, chunked prefill, S=1 paged decode, mixed prefill+decode batching,
    and `attention.py`'s `flashdecode_gqa_bi_forward(..., n_splits=1)` MUST have 0 bit flips.
    """
    dev = _device()
    torch.manual_seed(20261129)
    H_q, H_kv, D_h = gqa_cfg
    G = H_q // H_kv
    dtype = torch.bfloat16

    # Sequence length crossing 3 canonical BLOCK_N=64 pages (64 + 64 + 17 = 145)
    L = 145
    T_cap = ((L + CANONICAL_ATTENTION_BLOCK_SIZE - 1) // CANONICAL_ATTENTION_BLOCK_SIZE) * CANONICAL_ATTENTION_BLOCK_SIZE
    assert T_cap == 192

    q_seq = (torch.randn((L, H_q, D_h), dtype=dtype, device=dev) * 0.25).contiguous()
    k_seq = (torch.randn((L, H_kv, D_h), dtype=dtype, device=dev) * 0.25).contiguous()
    v_seq = (torch.randn((L, H_kv, D_h), dtype=dtype, device=dev) * 0.25).contiguous()

    # Allocate paged KV cache with NaN poison in unused slots to verify strict bounds masking
    blocks_per_seq = (T_cap + kv_block_size - 1) // kv_block_size
    num_total_blocks = blocks_per_seq * 5 + 7
    key_cache = torch.full((num_total_blocks, kv_block_size, H_kv, D_h), float("nan"), dtype=dtype, device=dev)
    value_cache = torch.full((num_total_blocks, kv_block_size, H_kv, D_h), float("nan"), dtype=dtype, device=dev)

    perm = torch.randperm(num_total_blocks, generator=torch.Generator().manual_seed(42)).tolist()
    target_blocks = perm[:blocks_per_seq]
    _scatter_kv_to_paged_cache(k_seq, v_seq, key_cache, value_cache, target_blocks, start_pos=0)

    # 1. Full packed prefill (all L tokens in one call)
    cu_full = torch.tensor([0, L], dtype=torch.int32, device=dev)
    sl_full = torch.tensor([L], dtype=torch.int32, device=dev)
    bt_full = torch.tensor([target_blocks], dtype=torch.int32, device=dev)
    out_full = fleet_packed_paged_attention_forward(
        q_seq, key_cache, value_cache, cu_full, sl_full, bt_full, max_query_len=L
    )
    assert not torch.isnan(out_full).any()

    # 2. Chunked prefill (splitting L=145 across arbitrary non-aligned chunks: 37, 50, 58)
    chunks = [37, 50, 58]
    assert sum(chunks) == L
    out_chunked_parts = []
    pos = 0
    for c in chunks:
        cu_c = torch.tensor([0, c], dtype=torch.int32, device=dev)
        sl_c = torch.tensor([pos + c], dtype=torch.int32, device=dev)
        out_c = fleet_packed_paged_attention_forward(
            q_seq[pos : pos + c], key_cache, value_cache, cu_c, sl_c, bt_full, max_query_len=c
        )
        out_chunked_parts.append(out_c)
        pos += c
    out_chunked = torch.cat(out_chunked_parts, dim=0)
    assert _bit_equal(out_chunked, out_full), (
        f"Chunked prefill != full prefill (kv_block_size={kv_block_size}, gqa={gqa_cfg})"
    )

    # 3. S=1 autoregressive decode for representative positions across all 3 pages
    probe_positions = [0, 1, 15, 36, 63, 64, 65, 127, 128, 144]
    for p in probe_positions:
        cu_d = torch.tensor([0, 1], dtype=torch.int32, device=dev)
        sl_d = torch.tensor([p + 1], dtype=torch.int32, device=dev)
        out_d = fleet_packed_paged_attention_forward(
            q_seq[p : p + 1], key_cache, value_cache, cu_d, sl_d, bt_full, max_query_len=1
        )
        assert _bit_equal(out_d[0], out_full[p]), (
            f"S=1 decode != full prefill at pos={p} (kv_block_size={kv_block_size}, gqa={gqa_cfg})"
        )

    # 4. Mixed batching (other prefill + decode + empty padded CUDA graph slot alongside target chunk)
    other_k1 = torch.randn((73, H_kv, D_h), dtype=dtype, device=dev) * 0.2
    other_v1 = torch.randn((73, H_kv, D_h), dtype=dtype, device=dev) * 0.2
    other_q1 = torch.randn((73, H_q, D_h), dtype=dtype, device=dev) * 0.2
    other_blocks1 = perm[blocks_per_seq : 2 * blocks_per_seq]
    _scatter_kv_to_paged_cache(other_k1, other_v1, key_cache, value_cache, other_blocks1, start_pos=0)

    other_k2 = torch.randn((90, H_kv, D_h), dtype=dtype, device=dev) * 0.2
    other_v2 = torch.randn((90, H_kv, D_h), dtype=dtype, device=dev) * 0.2
    other_q2 = torch.randn((1, H_q, D_h), dtype=dtype, device=dev) * 0.2
    other_blocks2 = perm[2 * blocks_per_seq : 3 * blocks_per_seq]
    _scatter_kv_to_paged_cache(other_k2, other_v2, key_cache, value_cache, other_blocks2, start_pos=0)

    target_slice = q_seq[37:87]
    q_mixed = torch.cat([other_q1, target_slice, other_q2], dim=0)
    cu_mixed = torch.tensor([0, 73, 73 + 50, 73 + 50 + 1, 73 + 50 + 1], dtype=torch.int32, device=dev)
    sl_mixed = torch.tensor([73, 87, 90, 0], dtype=torch.int32, device=dev)
    bt_mixed = torch.tensor(
        [other_blocks1, target_blocks, other_blocks2, [0] * blocks_per_seq],
        dtype=torch.int32,
        device=dev,
    )
    out_mixed = fleet_packed_paged_attention_forward(
        q_mixed, key_cache, value_cache, cu_mixed, sl_mixed, bt_mixed, max_query_len=73
    )
    assert _bit_equal(out_mixed[73 : 73 + 50], out_full[37:87]), (
        f"Mixed prefill+decode != full prefill (kv_block_size={kv_block_size}, gqa={gqa_cfg})"
    )

    # 5. Compare against `attention.py`'s `flashdecode_gqa_bi_forward(..., n_splits=1)`
    k_pad = torch.zeros((1, H_kv, T_cap, D_h), dtype=dtype, device=dev)
    v_pad = torch.zeros((1, H_kv, T_cap, D_h), dtype=dtype, device=dev)
    k_pad[0, :, :L, :] = k_seq.transpose(0, 1)
    v_pad[0, :, :L, :] = v_seq.transpose(0, 1)

    q_probe = q_seq[probe_positions]
    q_4d = q_probe.transpose(0, 1).unsqueeze(0).contiguous()
    q_pos_t = torch.tensor(probe_positions, dtype=torch.int64, device=dev)
    ws = BatchInvariantFlashDecodeWorkspace(
        H_kv=H_kv,
        G=G,
        S=len(probe_positions),
        D_h=D_h,
        n_splits=1,
        n_pages_pref=1,
        device=dev,
        alloc_page_lse=False,
    )
    out_bi_4d, _ = flashdecode_gqa_bi_forward(q_4d, k_pad, v_pad, q_pos_t, ws, export_pagelse=False)
    out_bi = out_bi_4d[0].transpose(0, 1).contiguous()
    u_bi = out_bi.contiguous().view(torch.uint16).to(torch.int32)
    u_full = out_full[probe_positions].contiguous().view(torch.uint16).to(torch.int32)
    max_ulp = int((u_bi - u_full).abs().max().item())
    assert max_ulp == 0, (
        f"vllm_backend attention diverged from BI-FlashDecode(n_splits=1) by {max_ulp} ULPs "
        f"(kv_block_size={kv_block_size}, gqa={gqa_cfg})"
    )


def test_vllm_linear_batch_invariance_and_optional_cuda_graph() -> None:
    """`fleet_vllm_linear` must be 0-bit batch-invariant and CUDA-Graph capture-safe."""
    dev = _device()
    torch.manual_seed(777)
    K, N = 256, 384
    dtype = torch.bfloat16
    x = torch.randn((32, K), dtype=dtype, device=dev) * 0.2
    w = torch.randn((N, K), dtype=dtype, device=dev) * 0.2
    b = torch.randn((N,), dtype=dtype, device=dev) * 0.05

    y_32 = fleet_vllm_linear(x, w, b)
    for m in (1, 5, 16):
        y_m = fleet_vllm_linear(x[:m], w, b)
        assert _bit_equal(y_m[:1], y_32[:1])

    if not torch.cuda.is_available():
        return

    warmup_vllm_gemm_cache([(K, N, dtype, True)], m_buckets=(1, 16, 32), device=dev)
    x_s = x[:16].clone()
    res_s = torch.randn_like(x_s) * 0.2
    rw = torch.ones((K,), dtype=dtype, device=dev)

    eager_norm, eager_res = batch_invariant_fused_add_rmsnorm(x_s, res_s, rw, eps=1e-6)
    eager_lin = fleet_vllm_linear(eager_norm, w, b)

    s = torch.cuda.Stream(device=dev)
    s.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(s):
        for _ in range(2):
            _n, _r = batch_invariant_fused_add_rmsnorm(x_s, res_s, rw, eps=1e-6)
            _ = fleet_vllm_linear(_n, w, b)
    torch.cuda.current_stream(dev).wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        cap_norm, cap_res = batch_invariant_fused_add_rmsnorm(x_s, res_s, rw, eps=1e-6)
        cap_lin = fleet_vllm_linear(cap_norm, w, b)
    g.replay()
    torch.cuda.synchronize(dev)

    assert _bit_equal(cap_res, eager_res)
    assert _bit_equal(cap_norm, eager_norm)
    assert _bit_equal(cap_lin, eager_lin)


def test_vllm_selector_rope_f64_and_capture_model_verification(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    End-to-end behavioral test on a fake-`vllm` module hierarchy:
      - `get_attn_backend` selects `TritonAttentionBackend` automatically for BF16/FP16 decoder attention
      - `AttentionConfig()` defaults `backend` to `TRITON_ATTN`
      - `RotaryEmbedding._compute_cos_sin_cache` evaluates `cos`/`sin` in `float64` on CPU and redirects `forward_native` -> `forward_cuda`
      - `GPUModelRunner.capture_model` verifies decoder layers use `TritonAttentionImpl`
      - 1-layer fake-`vllm` decoder block (`UnquantizedEmbeddingMethod`, `RMSNorm`, `UnquantizedLinearMethod`,
        `RotaryEmbedding`, `TritonAttentionImpl`, `SiluAndMul`) executes patched ops under `vllm_fleet_invariant_mode(True)`
        with 0-bit parity between `B=1` solo and `B=4` mixed prefill+decode, and cleanly restores all unpatched methods on exit.
    """
    dev = _device()
    torch.manual_seed(20261130)

    class _MockAttnType(enum.Enum):
        DECODER = "decoder"
        ENCODER = "encoder"

    @dataclass
    class _MockAttnMetadata:
        num_actual_tokens: int
        query_start_loc: torch.Tensor
        seq_lens: torch.Tensor
        block_table: torch.Tensor
        max_query_len: int
        causal: bool = True

    unpatched_counts = {
        "linear": 0,
        "emb_linear": 0,
        "rmsnorm": 0,
        "attn": 0,
        "kv_update": 0,
        "silu": 0,
        "rope_native": 0,
        "rope_cuda": 0,
    }

    class _MockUnquantizedLinearMethod:
        def apply(self, layer: nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
            unpatched_counts["linear"] += 1
            return F.linear(x, layer.weight, bias)

    class _MockUnquantizedEmbeddingMethod:
        def apply(self, layer: nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
            if x.is_floating_point():
                unpatched_counts["emb_linear"] += 1
                return F.linear(x, layer.weight, bias)
            return F.embedding(x, layer.weight)

    class _MockRMSNorm(nn.Module):
        def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.weight = nn.Parameter(
                torch.ones(hidden_size, dtype=torch.bfloat16, device=dev)
                + 0.05 * torch.randn(hidden_size, dtype=torch.bfloat16, device=dev)
            )
            self.variance_epsilon = eps
            self.has_weight = True
            self.variance_size_override = None

        def _stock_forward(
            self, x: torch.Tensor, residual: torch.Tensor | None = None
        ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
            unpatched_counts["rmsnorm"] += 1
            if residual is not None:
                residual = (x.float() + residual.float()).to(x.dtype)
                x = residual
            xf = x.float()
            out = (xf * torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + self.variance_epsilon) * self.weight.float()).to(x.dtype)
            return (out, residual) if residual is not None else out

        def forward_cuda(self, x: torch.Tensor, residual: torch.Tensor | None = None):
            return self._stock_forward(x, residual)

        def forward_native(self, x: torch.Tensor, residual: torch.Tensor | None = None):
            return self._stock_forward(x, residual)

        def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None):
            return self.forward_native(x, residual)

    class _MockSiluAndMul(nn.Module):
        def _stock_forward(self, x: torch.Tensor) -> torch.Tensor:
            unpatched_counts["silu"] += 1
            d = x.shape[-1] // 2
            return (F.silu(x[..., :d].float()) * x[..., d:].float()).to(x.dtype)

        def forward_cuda(self, x: torch.Tensor) -> torch.Tensor:
            return self._stock_forward(x)

        def forward_native(self, x: torch.Tensor) -> torch.Tensor:
            return self._stock_forward(x)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.forward_native(x)

    class _MockTritonAttentionImpl:
        def __init__(self, head_size: int = 64) -> None:
            self.attn_type = _MockAttnType.DECODER
            self.kv_cache_dtype = "auto"
            self.head_size = head_size
            self.scale = 1.0 / math.sqrt(head_size)

        def forward(
            self,
            layer: nn.Module,
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            kv_cache: torch.Tensor,
            attn_metadata: _MockAttnMetadata | None,
            output: torch.Tensor,
            output_scale: torch.Tensor | None = None,
            output_block_scale: torch.Tensor | None = None,
        ) -> torch.Tensor:
            unpatched_counts["attn"] += 1
            n_a = attn_metadata.num_actual_tokens if attn_metadata is not None else query.shape[0]
            output[:n_a].copy_(query[:n_a])
            return output

        def do_kv_cache_update(
            self,
            layer: nn.Module,
            key: torch.Tensor,
            value: torch.Tensor,
            kv_cache: torch.Tensor,
            slot_mapping: torch.Tensor,
        ) -> None:
            unpatched_counts["kv_update"] += 1
            blk_sz = kv_cache.shape[2]
            for ti, s_val in enumerate(slot_mapping.tolist()):
                if int(s_val) >= 0:
                    kv_cache[int(s_val) // blk_sz, :, int(s_val) % blk_sz, : self.head_size] = key[ti]
                    kv_cache[int(s_val) // blk_sz, :, int(s_val) % blk_sz, self.head_size :] = value[ti]

    class _MockFlashInferImpl:
        pass

    class _MockTritonAttentionBackend:
        @staticmethod
        def get_impl_cls():
            return _MockTritonAttentionImpl

    class _MockFlashInferBackend:
        @staticmethod
        def get_impl_cls():
            return _MockFlashInferImpl

    def _orig_get_attn_backend(
        head_size: int,
        dtype: torch.dtype,
        kv_cache_dtype: str | None,
        block_size: int,
        use_mla: bool = False,
        has_sink: bool = False,
        use_sparse: bool = False,
        attn_type: _MockAttnType | None = None,
    ):
        return _MockFlashInferBackend

    class _MockAttentionConfig:
        def __init__(self, backend: str | None = None) -> None:
            self.backend = backend

    class _MockRotaryEmbedding(nn.Module):
        def __init__(self, rotary_dim: int = 64, max_pos: int = 128, base: float = 500000.0) -> None:
            super().__init__()
            self.rotary_dim = rotary_dim
            self.max_position_embeddings = max_pos
            self.base = base
            self.register_buffer("cos_sin_cache", self._compute_cos_sin_cache(), persistent=False)

        def _compute_inv_freq(self, base: float) -> torch.Tensor:
            return 1.0 / (base ** (torch.arange(0, self.rotary_dim, 2, dtype=torch.float32) / self.rotary_dim))

        def _compute_cos_sin_cache(self) -> torch.Tensor:
            inv_freq = self._compute_inv_freq(self.base)
            t = torch.arange(self.max_position_embeddings, dtype=torch.float32)
            freqs = torch.outer(t, inv_freq)
            return torch.cat((freqs.cos(), freqs.sin()), dim=-1)

        def _apply_rotary(
            self, positions: torch.Tensor, query: torch.Tensor, key: torch.Tensor | None = None
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            cs = self.cos_sin_cache.to(device=query.device, dtype=torch.float32)[positions]
            half = self.rotary_dim // 2
            cos = cs[:, None, :half]
            sin = cs[:, None, half:]

            def _rot(t: torch.Tensor) -> torch.Tensor:
                tf = t.float()
                x1, x2 = tf[..., :half], tf[..., half : self.rotary_dim]
                r = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
                return r.to(t.dtype)

            return _rot(query), (_rot(key) if key is not None else None)

        def forward_cuda(self, positions: torch.Tensor, query: torch.Tensor, key: torch.Tensor | None = None):
            unpatched_counts["rope_cuda"] += 1
            return self._apply_rotary(positions, query, key)

        def forward_native(self, positions: torch.Tensor, query: torch.Tensor, key: torch.Tensor | None = None):
            unpatched_counts["rope_native"] += 1
            return self._apply_rotary(positions, query, key)

    class _MockGPUModelRunner:
        def __init__(self, model: nn.Module) -> None:
            self.model = model
            self.vllm_config = None
            self.captured = False

        def capture_model(self) -> str:
            self.captured = True
            return "ok"

    mod_names = [
        "vllm",
        "vllm.config",
        "vllm.config.attention",
        "vllm.v1",
        "vllm.v1.attention",
        "vllm.v1.attention.backend",
        "vllm.v1.attention.backends",
        "vllm.v1.attention.backends.triton_attn",
        "vllm.v1.attention.selector",
        "vllm.v1.worker",
        "vllm.v1.worker.gpu",
        "vllm.v1.worker.gpu.model_runner",
        "vllm.model_executor",
        "vllm.model_executor.layers",
        "vllm.model_executor.layers.activation",
        "vllm.model_executor.layers.layernorm",
        "vllm.model_executor.layers.linear",
        "vllm.model_executor.layers.rotary_embedding",
        "vllm.model_executor.layers.rotary_embedding.base",
        "vllm.model_executor.layers.vocab_parallel_embedding",
    ]
    mods: dict[str, types.ModuleType] = {}
    for name in mod_names:
        m = types.ModuleType(name)
        mods[name] = m
        monkeypatch.setitem(sys.modules, name, m)
    for name in mod_names[1:]:
        parent_name, child_attr = name.rsplit(".", 1)
        setattr(mods[parent_name], child_attr, mods[name])

    mods["vllm.v1.attention.backend"].AttentionType = _MockAttnType  # type: ignore[attr-defined]
    mods["vllm.v1.attention.backends.triton_attn"].TritonAttentionImpl = _MockTritonAttentionImpl  # type: ignore[attr-defined]
    mods["vllm.v1.attention.backends.triton_attn"].TritonAttentionBackend = _MockTritonAttentionBackend  # type: ignore[attr-defined]
    mods["vllm.v1.attention.selector"].get_attn_backend = _orig_get_attn_backend  # type: ignore[attr-defined]
    mods["vllm.config.attention"].AttentionConfig = _MockAttentionConfig  # type: ignore[attr-defined]
    mods["vllm.model_executor.layers.activation"].SiluAndMul = _MockSiluAndMul  # type: ignore[attr-defined]
    mods["vllm.model_executor.layers.layernorm"].RMSNorm = _MockRMSNorm  # type: ignore[attr-defined]
    mods["vllm.model_executor.layers.linear"].UnquantizedLinearMethod = _MockUnquantizedLinearMethod  # type: ignore[attr-defined]
    mods["vllm.model_executor.layers.vocab_parallel_embedding"].UnquantizedEmbeddingMethod = _MockUnquantizedEmbeddingMethod  # type: ignore[attr-defined]
    mods["vllm.model_executor.layers.rotary_embedding.base"].RotaryEmbedding = _MockRotaryEmbedding  # type: ignore[attr-defined]
    mods["vllm.v1.worker.gpu.model_runner"].GPUModelRunner = _MockGPUModelRunner  # type: ignore[attr-defined]

    class _MockVLLMLinear(nn.Module):
        def __init__(self, in_features: int, out_features: int, *, bias: bool = False) -> None:
            super().__init__()
            self.weight = nn.Parameter(
                torch.randn((out_features, in_features), dtype=torch.bfloat16, device=dev) * 0.1
            )
            self.bias = (
                nn.Parameter(torch.randn((out_features,), dtype=torch.bfloat16, device=dev) * 0.02)
                if bias
                else None
            )
            self.quant_method = _MockUnquantizedLinearMethod()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.quant_method.apply(self, x, self.bias)

    class _MockVocabEmbedding(nn.Module):
        def __init__(self, num_embeddings: int, embedding_dim: int) -> None:
            super().__init__()
            self.weight = nn.Parameter(
                torch.randn((num_embeddings, embedding_dim), dtype=torch.bfloat16, device=dev) * 0.1
            )
            self.quant_method = _MockUnquantizedEmbeddingMethod()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.quant_method.apply(self, x, None)

    class _MockAttnLayer(nn.Module):
        def __init__(self, impl: Any) -> None:
            super().__init__()
            self.attn_type = _MockAttnType.DECODER
            self.kv_cache_dtype = "auto"
            self.impl = impl

    class _FakeVLLMDecoderModel(nn.Module):
        def __init__(self, vocab_size: int = 96, hidden_size: int = 256, inter_size: int = 192, h_q: int = 4, h_kv: int = 2, d_h: int = 64) -> None:
            super().__init__()
            self.h_q = h_q
            self.h_kv = h_kv
            self.d_h = d_h
            self.embed_tokens = _MockVocabEmbedding(vocab_size, hidden_size)
            self.input_layernorm = _MockRMSNorm(hidden_size)
            self.qkv_proj = _MockVLLMLinear(hidden_size, (h_q + 2 * h_kv) * d_h, bias=True)
            self.q_norm = _MockRMSNorm(d_h)
            self.k_norm = _MockRMSNorm(d_h)
            self.rotary_emb = _MockRotaryEmbedding(rotary_dim=d_h, max_pos=128, base=500000.0)
            self.attn = _MockAttnLayer(_MockTritonAttentionImpl(head_size=d_h))
            self.o_proj = _MockVLLMLinear(h_q * d_h, hidden_size, bias=False)
            self.post_attention_layernorm = _MockRMSNorm(hidden_size)
            self.gate_up_proj = _MockVLLMLinear(hidden_size, 2 * inter_size, bias=False)
            self.act_fn = _MockSiluAndMul()
            self.down_proj = _MockVLLMLinear(inter_size, hidden_size, bias=False)
            self.norm = _MockRMSNorm(hidden_size)
            self.lm_head = _MockVocabEmbedding(vocab_size, hidden_size)

        def forward(
            self,
            token_ids: torch.Tensor,
            positions: torch.Tensor,
            kv_cache: torch.Tensor,
            attn_metadata: _MockAttnMetadata,
        ) -> torch.Tensor:
            n_tok = token_ids.shape[0]
            h = self.embed_tokens(token_ids)
            residual = h
            h = self.input_layernorm(h)

            qkv = self.qkv_proj(h)
            q_dim = self.h_q * self.d_h
            kv_dim = self.h_kv * self.d_h
            q_s, k_s, v_s = qkv.split([q_dim, kv_dim, kv_dim], dim=-1)
            # Exercise strided 3D QK-norm head views + `.view(n_tok, ...)` just like Qwen3Attention.forward
            q_normed = self.q_norm(q_s.view(n_tok, self.h_q, self.d_h)).view(n_tok, q_dim)
            k_normed = self.k_norm(k_s.view(n_tok, self.h_kv, self.d_h)).view(n_tok, kv_dim)
            q = q_normed.view(n_tok, self.h_q, self.d_h)
            k = k_normed.view(n_tok, self.h_kv, self.d_h)
            v = v_s.view(n_tok, self.h_kv, self.d_h)  # non-contiguous strided view into `qkv`!
            q, k = self.rotary_emb.forward_native(positions, q, k)
            assert k is not None

            # Build `slot_mapping` with 2 trailing `-1` CUDAGraph padding slots and scatter via `do_kv_cache_update`
            block_size = kv_cache.shape[2]
            cu = attn_metadata.query_start_loc.tolist()
            sl = attn_metadata.seq_lens.tolist()
            bt = attn_metadata.block_table.tolist()
            slots: list[int] = []
            for seq_idx in range(len(sl)):
                q_start_i, q_end_i = cu[seq_idx], cu[seq_idx + 1]
                q_len = q_end_i - q_start_i
                start_pos = sl[seq_idx] - q_len
                for ti in range(q_len):
                    p = start_pos + ti
                    slots.append(bt[seq_idx][p // block_size] * block_size + (p % block_size))
            slots.extend([-1, -1])
            slot_mapping = torch.tensor(slots, dtype=torch.int64, device=q.device)

            pad_k = torch.cat([k, torch.full((2, self.h_kv, self.d_h), float("nan"), dtype=k.dtype, device=k.device)], dim=0)
            pad_v = torch.cat([v, torch.full((2, self.h_kv, self.d_h), float("nan"), dtype=v.dtype, device=v.device)], dim=0)
            # When n_tok > 1 and pad_v was copied by cat, also verify strided v slice on the actual tokens first
            self.attn.impl.do_kv_cache_update(self.attn, k, v, kv_cache, slot_mapping[:n_tok])
            self.attn.impl.do_kv_cache_update(self.attn, pad_k[n_tok:], pad_v[n_tok:], kv_cache, slot_mapping[n_tok:])

            # Pass padded query & output buffers (`n_tok + 2` rows while `num_actual_tokens == n_tok`)
            q_pad = torch.cat([q, torch.zeros((2, self.h_q, self.d_h), dtype=q.dtype, device=q.device)], dim=0)
            attn_out_pad = torch.full_like(q_pad, -7.0)
            self.attn.impl.forward(self.attn, q_pad, pad_k, pad_v, kv_cache, attn_metadata, attn_out_pad)
            assert torch.all(attn_out_pad[n_tok:] == -7.0), "Padded output rows beyond num_actual_tokens were overwritten"
            h = self.o_proj(attn_out_pad[:n_tok].reshape(n_tok, q_dim))

            h, residual = self.post_attention_layernorm(h, residual)
            h = self.down_proj(self.act_fn(self.gate_up_proj(h)))
            h, _ = self.norm(h, residual)
            return self.lm_head(h)

    with vllm_fleet_invariant_mode(True, prewarm_before_cudagraph_capture=False):
        # 1. Selector automatically picks TritonAttentionBackend for BF16/FP16 decoder attention
        sel_cls = mods["vllm.v1.attention.selector"].get_attn_backend(
            128, torch.bfloat16, "auto", 16, use_mla=False, attn_type=_MockAttnType.DECODER
        )
        assert sel_cls is _MockTritonAttentionBackend
        mla_cls = mods["vllm.v1.attention.selector"].get_attn_backend(
            128, torch.bfloat16, "auto", 16, use_mla=True, attn_type=_MockAttnType.DECODER
        )
        assert mla_cls is _MockFlashInferBackend

        # 2. AttentionConfig() defaults backend to TRITON_ATTN when omitted
        default_b = _MockAttentionConfig().backend
        assert default_b == "TRITON_ATTN" or getattr(default_b, "name", None) == "TRITON_ATTN"
        assert _MockAttentionConfig(backend="CUSTOM").backend == "CUSTOM"

        # 3. RotaryEmbedding._compute_cos_sin_cache matches exact float64 CPU reference to 0 bits
        model = _FakeVLLMDecoderModel()
        inv_f64 = 1.0 / (500000.0 ** (torch.arange(0, 64, 2, dtype=torch.float64) / 64.0))
        freqs_f64 = torch.outer(torch.arange(128, dtype=torch.float64), inv_f64)
        expected_cache = torch.cat((freqs_f64.cos(), freqs_f64.sin()), dim=-1).to(torch.float32)
        assert _bit_equal(model.rotary_emb.cos_sin_cache.cpu(), expected_cache)

        # 4. GPUModelRunner.capture_model passes on the fake decoder model and rejects FlashInferImpl
        good_runner = _MockGPUModelRunner(model)
        assert good_runner.capture_model() == "ok" and good_runner.captured

        bad_runner = _MockGPUModelRunner(nn.Sequential(_MockAttnLayer(_MockFlashInferImpl())))
        with pytest.raises(RuntimeError, match="TritonAttentionImpl"):
            bad_runner.capture_model()

        # 5. E2E 1-layer fake-vLLM decoder block: B=4 mixed prefill+decode vs B=1 solo 0-bit parity
        block_size = 16
        num_blocks = 32
        kv_base = torch.full((num_blocks, 2, block_size, 128), float("nan"), dtype=torch.bfloat16, device=dev)

        # Requests:
        #   req 0: full prefill (start=0, q_len=19, seq_len=19)
        #   req 1: chunked prefill crossing page 64 (start=58, q_len=11, seq_len=69)
        #   req 2: 1-token decode in page 2 (start=72, q_len=1, seq_len=73)
        #   req 3: 1-token decode in page 1 (start=13, q_len=1, seq_len=14)
        req_specs = [
            (0, 19, [2, 11, 5, 19, 0, 7]),
            (58, 11, [14, 3, 22, 8, 17, 29]),
            (72, 1, [6, 25, 12, 30, 4, 21]),
            (13, 1, [9, 16, 1, 27, 13, 24]),
        ]
        # Pre-populate prior KV history for requests with start_pos > 0
        for start_p, _q_l, blks in req_specs:
            for p in range(start_p):
                kv_base[blks[p // block_size], :, p % block_size, :] = (
                    torch.randn((2, 128), dtype=torch.bfloat16, device=dev) * 0.2
                )

        req_tokens = [torch.randint(0, 96, (q_l,), dtype=torch.long, device=dev) for _s, q_l, _b in req_specs]
        req_positions = [
            torch.arange(s_p, s_p + q_l, dtype=torch.long, device=dev) for s_p, q_l, _b in req_specs
        ]

        # Run B=4 co-batched mixed prefill + decode
        for k_cnt in unpatched_counts:
            unpatched_counts[k_cnt] = 0
        kv_b4 = kv_base.clone()
        cu_list = [0]
        for _s, q_l, _b in req_specs:
            cu_list.append(cu_list[-1] + q_l)
        meta_b4 = _MockAttnMetadata(
            num_actual_tokens=cu_list[-1],
            query_start_loc=torch.tensor(cu_list, dtype=torch.int32, device=dev),
            seq_lens=torch.tensor([s_p + q_l for s_p, q_l, _b in req_specs], dtype=torch.int32, device=dev),
            block_table=torch.tensor([blks for _s, _q, blks in req_specs], dtype=torch.int32, device=dev),
            max_query_len=max(q_l for _s, q_l, _b in req_specs),
        )
        logits_b4 = model(
            torch.cat(req_tokens, dim=0),
            torch.cat(req_positions, dim=0),
            kv_b4,
            meta_b4,
        )
        assert not torch.isnan(logits_b4).any()

        # Verify zero-alloc `vllm_fused_add_rmsnorm_inplace` (`no_grad`) matches functional path bit-for-bit
        with torch.no_grad():
            logits_b4_nograd = model(
                torch.cat(req_tokens, dim=0),
                torch.cat(req_positions, dim=0),
                kv_base.clone(),
                meta_b4,
            )
        assert _bit_equal(logits_b4_nograd, logits_b4.detach())

        # Verify every patched hook intercepted execution (zero unpatched fallthroughs)
        assert unpatched_counts["linear"] == 0
        assert unpatched_counts["emb_linear"] == 0
        assert unpatched_counts["rmsnorm"] == 0
        assert unpatched_counts["attn"] == 0
        assert unpatched_counts["kv_update"] == 0
        assert unpatched_counts["silu"] == 0
        assert unpatched_counts["rope_native"] == 0
        assert unpatched_counts["rope_cuda"] == 2

        # Compare each request's B=1 solo execution against its slice in `logits_b4` (0-bit parity!)
        for idx, (s_p, q_l, blks) in enumerate(req_specs):
            kv_solo = kv_base.clone()
            meta_solo = _MockAttnMetadata(
                num_actual_tokens=q_l,
                query_start_loc=torch.tensor([0, q_l], dtype=torch.int32, device=dev),
                seq_lens=torch.tensor([s_p + q_l], dtype=torch.int32, device=dev),
                block_table=torch.tensor([blks], dtype=torch.int32, device=dev),
                max_query_len=q_l,
            )
            logits_solo = model(req_tokens[idx], req_positions[idx], kv_solo, meta_solo)
            assert _bit_equal(logits_solo, logits_b4[cu_list[idx] : cu_list[idx + 1]]), (
                f"Request {idx} (start={s_p}, q_len={q_l}) diverged between B=1 solo and B=4 mixed batch"
            )

    # 6. Verify clean restoration of all original unpatched methods after exiting `vllm_fleet_invariant_mode`
    assert mods["vllm.v1.attention.selector"].get_attn_backend(
        128, torch.bfloat16, "auto", 16, use_mla=False, attn_type=_MockAttnType.DECODER
    ) is _MockFlashInferBackend
    assert _MockAttentionConfig().backend is None

    for k_cnt in unpatched_counts:
        unpatched_counts[k_cnt] = 0
    kv_restored = kv_base.clone()
    meta_1 = _MockAttnMetadata(
        num_actual_tokens=1,
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32, device=dev),
        seq_lens=torch.tensor([14], dtype=torch.int32, device=dev),
        block_table=torch.tensor([req_specs[3][2]], dtype=torch.int32, device=dev),
        max_query_len=1,
    )
    _ = model(req_tokens[3], req_positions[3], kv_restored, meta_1)
    assert unpatched_counts["linear"] == 4
    assert unpatched_counts["emb_linear"] == 1
    assert unpatched_counts["rmsnorm"] == 5
    assert unpatched_counts["attn"] == 1
    assert unpatched_counts["kv_update"] == 2
    assert unpatched_counts["silu"] == 1
    assert unpatched_counts["rope_native"] == 1
    assert unpatched_counts["rope_cuda"] == 0


def test_fused_qk_rmsnorm_and_qwen3_attention_hook_bit_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Verify `batch_invariant_fused_qk_rmsnorm`, `vllm_fused_qk_rmsnorm` custom_op (`fullgraph=True`),
    in-place `batch_invariant_fused_add_rmsnorm` (`N_EXACT=True` and `N_EXACT=False`), and
    `Qwen3Attention.forward` hook + teardown match separate canonical calls to 0 bits.
    """
    from fleet_invariant_ops import batch_invariant_rmsnorm
    from fleet_invariant_ops.reductions import batch_invariant_fused_qk_rmsnorm

    dev = _device()
    torch.manual_seed(20261130)

    # 1. In-place vs out-of-place `batch_invariant_fused_add_rmsnorm` across exact (4096, 128) and non-exact (4000, 96) widths
    for D in (128, 96, 4096, 4000):
        x = (torch.randn((19, D), dtype=torch.bfloat16, device=dev) * 0.4).contiguous()
        r = (torch.randn((19, D), dtype=torch.bfloat16, device=dev) * 0.4).contiguous()
        w = (torch.randn((D,), dtype=torch.bfloat16, device=dev) * 0.5 + 1.0).contiguous()
        out_ref, res_ref = batch_invariant_fused_add_rmsnorm(x.clone(), r.clone(), w, 1e-6)
        x_ip = x.clone()
        r_ip = r.clone()
        batch_invariant_fused_add_rmsnorm(x_ip, r_ip, w, 1e-6, out=x_ip, residual_out=r_ip)
        assert _bit_equal(x_ip, out_ref), f"In-place fused_add_rmsnorm out mismatch at D={D}"
        assert _bit_equal(r_ip, res_ref), f"In-place fused_add_rmsnorm residual mismatch at D={D}"
        # Batch-invariance check (solo row 7 vs batched)
        s_out, s_res = batch_invariant_fused_add_rmsnorm(x[7:8].clone(), r[7:8].clone(), w, 1e-6)
        assert _bit_equal(s_out[0], x_ip[7]) and _bit_equal(s_res[0], r_ip[7])

    # 2. `batch_invariant_fused_qk_rmsnorm` 0-bit parity vs separate `batch_invariant_rmsnorm` across exact & non-exact head_dim
    for h_q, h_kv, head_dim in ((32, 8, 128), (8, 2, 80)):
        q_sz = h_q * head_dim
        kv_sz = h_kv * head_dim
        qkv = (torch.randn((23, q_sz + 2 * kv_sz), dtype=torch.bfloat16, device=dev) * 0.3).contiguous()
        qw = (torch.randn((head_dim,), dtype=torch.bfloat16, device=dev) * 0.2 + 1.0).contiguous()
        kw = (torch.randn((head_dim,), dtype=torch.bfloat16, device=dev) * 0.2 + 1.0).contiguous()

        q_fused, k_fused = batch_invariant_fused_qk_rmsnorm(qkv, qw, kw, q_sz, kv_sz, 1e-6)
        q_sep = batch_invariant_rmsnorm(qkv[:, :q_sz].reshape(23, h_q, head_dim), (head_dim,), qw, 1e-6).reshape(23, q_sz)
        k_sep = batch_invariant_rmsnorm(
            qkv[:, q_sz : q_sz + kv_sz].reshape(23, h_kv, head_dim), (head_dim,), kw, 1e-6
        ).reshape(23, kv_sz)
        assert _bit_equal(q_fused, q_sep), f"Fused Q mismatch for {(h_q, h_kv, head_dim)}"
        assert _bit_equal(k_fused, k_sep), f"Fused K mismatch for {(h_q, h_kv, head_dim)}"
        q_s1, k_s1 = batch_invariant_fused_qk_rmsnorm(qkv[11:12], qw, kw, q_sz, kv_sz, 1e-6)
        assert _bit_equal(q_s1[0], q_fused[11]) and _bit_equal(k_s1[0], k_fused[11])

    # 3. `Qwen3Attention.forward` AST-guarded hook + `torch.compile(fullgraph=True)` + teardown
    calls = {"separate_rms": 0}

    class _MockRMS(nn.Module):
        def __init__(self, d: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(d, dtype=torch.bfloat16, device=dev) * 1.1)
            self.variance_epsilon = eps
            self.variance_size_override = None
            self.has_weight = True

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            calls["separate_rms"] += 1
            return batch_invariant_rmsnorm(x, (x.shape[-1],), self.weight, self.variance_epsilon)

    class _MockProj(nn.Module):
        def __init__(self, in_f: int, out_f: int) -> None:
            super().__init__()
            self.lin = nn.Linear(in_f, out_f, bias=False, device=dev, dtype=torch.bfloat16)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
            return torch.ops.fleet_invariant_ops.vllm_linear(x, self.lin.weight, None), None

    class _MockQwen3Attention(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head_dim = 128
            self.num_heads = 4
            self.num_kv_heads = 2
            self.q_size = self.num_heads * self.head_dim
            self.kv_size = self.num_kv_heads * self.head_dim
            self.qkv_proj = _MockProj(256, self.q_size + 2 * self.kv_size)
            self.q_norm = _MockRMS(self.head_dim)
            self.k_norm = _MockRMS(self.head_dim)
            self.o_proj = _MockProj(self.q_size, 256)
            self.rotary_emb = lambda pos, q, k: (q + pos.unsqueeze(-1).to(q.dtype) * 0.0, k)
            self.attn = lambda q, k, v: q[:, : self.kv_size].repeat(1, 2) + (k.sum(dim=-1, keepdim=True) * 0.0) + (v.sum(dim=-1, keepdim=True) * 0.0)

        def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
            qkv, _ = self.qkv_proj(hidden_states)
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            q_by_head = q.view(*q.shape[:-1], q.shape[-1] // self.head_dim, self.head_dim)
            q_by_head = self.q_norm(q_by_head)
            q = q_by_head.view(q.shape)
            k_by_head = k.view(*k.shape[:-1], k.shape[-1] // self.head_dim, self.head_dim)
            k_by_head = self.k_norm(k_by_head)
            k = k_by_head.view(k.shape)
            q, k = self.rotary_emb(positions, q, k)
            attn_output = self.attn(q, k, v)
            output, _ = self.o_proj(attn_output)
            return output

    for mod_key in ("vllm", "vllm.model_executor", "vllm.model_executor.models"):
        if mod_key not in sys.modules:
            stub = types.ModuleType(mod_key)
            stub.__path__ = []  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, mod_key, stub)
    pkg_qwen3 = types.ModuleType("vllm.model_executor.models.qwen3")
    pkg_qwen3.Qwen3Attention = _MockQwen3Attention  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm.model_executor.models.qwen3", pkg_qwen3)

    from fleet_invariant_ops.vllm_backend import _ensure_custom_ops

    _ensure_custom_ops()

    attn_mod = _MockQwen3Attention().eval()
    pos = torch.arange(11, dtype=torch.long, device=dev)
    hs = (torch.randn((11, 256), dtype=torch.bfloat16, device=dev) * 0.3).contiguous()

    with torch.no_grad():
        ref_out = attn_mod(pos, hs)
    assert calls["separate_rms"] == 2

    calls["separate_rms"] = 0
    with vllm_fleet_invariant_mode(True, prewarm_before_cudagraph_capture=False), torch.no_grad():
        fused_out = attn_mod(pos, hs)
        assert calls["separate_rms"] == 0, "Patched Qwen3Attention should bypass separate q_norm/k_norm calls"
        assert _bit_equal(fused_out, ref_out), "Patched Qwen3Attention output diverged from separate QK-norm"

        compiled_fn = torch.compile(attn_mod, backend="eager", fullgraph=True)
        comp_out = compiled_fn(pos, hs)
        assert calls["separate_rms"] == 0
        assert _bit_equal(comp_out, ref_out)

    # Clean restoration after exiting context
    with torch.no_grad():
        restored_out = attn_mod(pos, hs)
    assert calls["separate_rms"] == 2
    assert _bit_equal(restored_out, ref_out)


@pytest.mark.parametrize("kv_block_size", [16, 64])
@pytest.mark.parametrize("use_sinks", [True, False])
def test_vllm_paged_swa_evicted_nan_blocks_and_sinks_match_swa_forward_bit_exact(
    kv_block_size: int, use_sinks: bool
) -> None:
    """
    Evicted-block NaN-poison parity test (Horace's 512-vs-513 W-1 convention + Ivan's paged SWA boundary):
      - Sequence length L = 1,152 with W = 512 (`window_left = 511`) and `KV_BLOCK_SIZE in (16, 64)`.
      - Physical block 0 is filled with IEEE NaNs; every expired physical block (`last_tok < ctx_len - 511`)
        has its `block_table` slot reset to `0` (exact vLLM V1 `SlidingWindowManager` eviction).
      - Verifies 0 NaNs and 0 raw `uint16` bit flips across 1-token decode, irregular chunked prefill,
        and multi-token speculative verification chunks against `swa_forward(..., window_size=512)`
        and `SWARingKVCache(..., window_size_left=511)`.
    """
    from fleet_invariant_ops.swa import SWARingKVCache, swa_forward

    dev = _device()
    gen = torch.Generator(device="cpu").manual_seed(20261222 + kv_block_size + int(use_sinks))
    H_q, H_kv, D_h = 8, 2, 64
    L = 1152
    W = 512
    w_left = W - 1  # 511 (FlashAttention / vLLM convention)
    dtype = torch.bfloat16

    q_seq = (torch.randn((L, H_q, D_h), generator=gen, dtype=dtype).to(dev) * 0.25).contiguous()
    k_seq = (torch.randn((L, H_kv, D_h), generator=gen, dtype=dtype).to(dev) * 0.25).contiguous()
    v_seq = (torch.randn((L, H_kv, D_h), generator=gen, dtype=dtype).to(dev) * 0.25).contiguous()
    sinks = (
        (torch.randn((H_q,), generator=gen, dtype=torch.float32).to(dev) * 0.6).contiguous()
        if use_sinks
        else None
    )

    # Reference 1: monolithic training `swa_forward(..., window_size=512, slab_pages=0)`
    q_4d = q_seq.transpose(0, 1).unsqueeze(0).contiguous()
    k_4d = k_seq.transpose(0, 1).unsqueeze(0).contiguous()
    v_4d = v_seq.transpose(0, 1).unsqueeze(0).contiguous()
    ref_swa = swa_forward(q_4d, k_4d, v_4d, window_size=W, sinks=sinks, slab_pages=0)[0].transpose(0, 1).contiguous()

    # Reference 2: 9-page (`512 // 64 + 1`) circular `SWARingKVCache(..., window_size_left=511)`
    ring = SWARingKVCache(1, H_kv, head_dim=D_h, window_size_left=w_left, dtype=dtype, device=dev)
    ref_ring = (
        ring.forward_chunk(q_4d, k_4d, v_4d, sinks=sinks, slab_pages=0)[0].transpose(0, 1).contiguous()
    )
    assert _bit_equal(ref_swa, ref_ring)

    # Build paged KV cache where physical block 0 is permanently poisoned with IEEE NaNs
    blocks_per_seq = (L + kv_block_size - 1) // kv_block_size
    num_phys_blocks = blocks_per_seq + 8
    key_cache = torch.full((num_phys_blocks, kv_block_size, H_kv, D_h), float("nan"), dtype=dtype, device=dev)
    value_cache = torch.full((num_phys_blocks, kv_block_size, H_kv, D_h), float("nan"), dtype=dtype, device=dev)
    # Non-zero physical block IDs in shuffled order; block 0 stays all-NaN null block!
    non_null_perm = (torch.randperm(num_phys_blocks - 1, generator=gen) + 1).tolist()
    seq_blocks = non_null_perm[:blocks_per_seq]
    _scatter_kv_to_paged_cache(k_seq, v_seq, key_cache, value_cache, seq_blocks, start_pos=0)
    assert torch.isnan(key_cache[0]).all() and torch.isnan(value_cache[0]).all()

    def _evicted_bt_for_step(ctx_len: int) -> torch.Tensor:
        min_needed_tok = max(0, ctx_len - w_left)
        row = [
            0 if ((b_idx + 1) * kv_block_size - 1) < min_needed_tok else blk_id
            for b_idx, blk_id in enumerate(seq_blocks)
        ]
        return torch.tensor([row], dtype=torch.int32, device=dev)

    # 1. Irregular chunked prefill ([333, 277, 193, 349] = 1,152) with active block eviction to NaN block 0
    chunks = [333, 277, 193, 349]
    chunk_outs = []
    pos = 0
    for c in chunks:
        bt_step = _evicted_bt_for_step(pos)
        if pos > W + kv_block_size:
            assert int((bt_step == 0).sum().item()) > 0, "Expected evicted prefix blocks reset to null block 0"
        cu_c = torch.tensor([0, c], dtype=torch.int32, device=dev)
        sl_c = torch.tensor([pos + c], dtype=torch.int32, device=dev)
        out_c = fleet_packed_paged_attention_forward(
            q_seq[pos : pos + c],
            key_cache,
            value_cache,
            cu_c,
            sl_c,
            bt_step,
            max_query_len=c,
            window_left=w_left,
            sinks=sinks,
        )
        assert not torch.isnan(out_c).any(), f"NaN leaked from evicted block 0 at chunk start={pos}"
        chunk_outs.append(out_c)
        pos += c
    out_chunked = torch.cat(chunk_outs, dim=0)
    assert _bit_equal(out_chunked, ref_swa), (
        f"vLLM chunked prefill SWA diverged from swa_forward (kv_block_size={kv_block_size}, sinks={use_sinks})"
    )

    # 2. 1-token decode across every sub-page 16-token eviction boundary inside 64-token logical pages
    decode_probes = [0, 15, 63, 64, 510, 511, 512, 527, 528, 543, 544, 559, 560, 575, 576, 1024, 1151]
    for p in decode_probes:
        bt_d = _evicted_bt_for_step(p)
        cu_d = torch.tensor([0, 1], dtype=torch.int32, device=dev)
        sl_d = torch.tensor([p + 1], dtype=torch.int32, device=dev)
        out_d = fleet_packed_paged_attention_forward(
            q_seq[p : p + 1],
            key_cache,
            value_cache,
            cu_d,
            sl_d,
            bt_d,
            max_query_len=1,
            window_left=w_left,
            sinks=sinks,
        )
        assert not torch.isnan(out_d).any(), f"NaN leaked at decode pos={p}"
        assert _bit_equal(out_d[0], ref_swa[p]), (
            f"vLLM S=1 decode SWA diverged from swa_forward at pos={p} (kv_block_size={kv_block_size})"
        )

    # 3. Speculative verification multi-token query tile (`S = 17`) straddling both sub-page & 64-page boundaries
    spec_start, spec_len = 520, 17
    bt_spec = _evicted_bt_for_step(spec_start)
    out_spec = fleet_packed_paged_attention_forward(
        q_seq[spec_start : spec_start + spec_len],
        key_cache,
        value_cache,
        torch.tensor([0, spec_len], dtype=torch.int32, device=dev),
        torch.tensor([spec_start + spec_len], dtype=torch.int32, device=dev),
        bt_spec,
        max_query_len=spec_len,
        window_left=w_left,
        sinks=sinks,
    )
    assert not torch.isnan(out_spec).any()
    assert _bit_equal(out_spec, ref_swa[spec_start : spec_start + spec_len])


def test_vllm_hook_routes_swa_and_sinks_and_falls_back_on_bidirectional(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `enable_vllm_fleet_invariant_mode` routes SWA + `sinks` to fleet kernel and rejects bidirectional windows."""
    from fleet_invariant_ops.swa import swa_forward

    dev = _device()
    H_q, H_kv, D_h = 4, 2, 32
    W = 64
    w_left = W - 1
    L = 96

    class _AttnType(enum.Enum):
        DECODER = "decoder"

    class _TritonBackend:
        pass

    class _FallbackBackend:
        pass

    fallback_calls = {"fwd": 0, "sel": 0}

    class _TritonImpl:
        def __init__(
            self,
            sliding_window: tuple[int, int] = (-1, -1),
            sinks: torch.Tensor | None = None,
        ) -> None:
            self.attn_type = _AttnType.DECODER
            self.head_size = D_h
            self.scale = 1.0 / math.sqrt(D_h)
            self.kv_cache_dtype = "auto"
            self.alibi_slopes = None
            self.logits_soft_cap = 0
            self.sliding_window = sliding_window
            self.sinks = sinks

        def forward(self, layer, query, key, value, kv_cache, attn_metadata, output, output_scale=None, output_block_scale=None):
            fallback_calls["fwd"] += 1
            return output.fill_(-42.0)

    def _orig_sel(head_size, dtype, kv_cache_dtype, block_size, use_mla=False, has_sink=False, attn_type=None):
        fallback_calls["sel"] += 1
        return _FallbackBackend

    for name in (
        "vllm",
        "vllm.v1",
        "vllm.v1.attention",
        "vllm.v1.attention.backend",
        "vllm.v1.attention.backends",
        "vllm.v1.attention.backends.triton_attn",
        "vllm.v1.attention.selector",
    ):
        m = types.ModuleType(name)
        monkeypatch.setitem(sys.modules, name, m)
    sys.modules["vllm.v1.attention.backend"].AttentionType = _AttnType  # type: ignore[attr-defined]
    sys.modules["vllm.v1.attention.backends.triton_attn"].TritonAttentionImpl = _TritonImpl  # type: ignore[attr-defined]
    sys.modules["vllm.v1.attention.backends.triton_attn"].TritonAttentionBackend = _TritonBackend  # type: ignore[attr-defined]
    sys.modules["vllm.v1.attention.selector"].get_attn_backend = _orig_sel  # type: ignore[attr-defined]

    @dataclass
    class _Meta:
        num_actual_tokens: int
        query_start_loc: torch.Tensor
        seq_lens: torch.Tensor
        block_table: torch.Tensor
        max_query_len: int
        causal: bool = True

    gen = torch.Generator(device="cpu").manual_seed(20261223)
    q = (torch.randn((L, H_q, D_h), generator=gen, dtype=torch.bfloat16).to(dev) * 0.25).contiguous()
    k = (torch.randn((L, H_kv, D_h), generator=gen, dtype=torch.bfloat16).to(dev) * 0.25).contiguous()
    v = (torch.randn((L, H_kv, D_h), generator=gen, dtype=torch.bfloat16).to(dev) * 0.25).contiguous()
    sinks = nn.Parameter(torch.randn((H_q,), generator=gen, dtype=torch.float32).to(dev) * 0.5)

    # vLLM TritonAttentionImpl kv_cache layout: [num_blocks, H_kv, block_size, 2 * D_h] (transposed(1,2) inside impl)
    block_size = 16
    n_blks = L // block_size
    kv_cache_vllm = torch.full((n_blks + 2, H_kv, block_size, 2 * D_h), float("nan"), dtype=torch.bfloat16, device=dev)
    blk_ids = list(range(1, n_blks + 1))
    for pos in range(L):
        pb = blk_ids[pos // block_size]
        bo = pos % block_size
        kv_cache_vllm[pb, :, bo, :D_h] = k[pos]
        kv_cache_vllm[pb, :, bo, D_h:] = v[pos]

    meta = _Meta(
        num_actual_tokens=L,
        query_start_loc=torch.tensor([0, L], dtype=torch.int32, device=dev),
        seq_lens=torch.tensor([L], dtype=torch.int32, device=dev),
        block_table=torch.tensor([blk_ids], dtype=torch.int32, device=dev),
        max_query_len=L,
    )

    with vllm_fleet_invariant_mode(True, prewarm_before_cudagraph_capture=False), torch.no_grad():
        # Selector now picks TritonAttentionBackend even when has_sink=True (since _TritonImpl accepts sinks)
        picked = sys.modules["vllm.v1.attention.selector"].get_attn_backend(
            D_h, torch.bfloat16, "auto", block_size, has_sink=True, attn_type=_AttnType.DECODER
        )
        assert picked is _TritonBackend

        impl_swa_sink = _TritonImpl(sliding_window=(w_left, 0), sinks=sinks)
        out = torch.empty_like(q)
        impl_swa_sink.forward(nn.Identity(), q, k, v, kv_cache_vllm, meta, out)
        assert fallback_calls["fwd"] == 0, "Expected fleet paged kernel, not fallback orig_attn_fwd"

        ref = swa_forward(
            q.transpose(0, 1).unsqueeze(0).contiguous(),
            k.transpose(0, 1).unsqueeze(0).contiguous(),
            v.transpose(0, 1).unsqueeze(0).contiguous(),
            window_size=W,
            sinks=sinks,
            slab_pages=0,
        )[0].transpose(0, 1).contiguous()
        assert _bit_equal(out, ref)

        # Bidirectional window `(w_left, 16)` must fall back cleanly to orig_attn_fwd
        impl_bidir = _TritonImpl(sliding_window=(w_left, 16), sinks=sinks)
        out_bidir = torch.empty_like(q)
        impl_bidir.forward(nn.Identity(), q, k, v, kv_cache_vllm, meta, out_bidir)
        assert fallback_calls["fwd"] == 1
        assert torch.all(out_bidir == -42.0)
