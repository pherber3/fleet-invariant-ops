"""Behavioral and bit-exactness tests for `fleet_invariant_ops.vllm_backend`."""

from __future__ import annotations

import enum
import os
import sys
import types

import pytest
import torch
import torch.nn as nn

from fleet_invariant_ops.attention import (
    CANONICAL_ATTENTION_BLOCK_SIZE,
    BatchInvariantFlashDecodeWorkspace,
    flashdecode_gqa_bi_forward,
)
from fleet_invariant_ops.hybrid import batch_invariant_rmsnorm_fast
from fleet_invariant_ops.ops import (
    batch_invariant_rmsnorm,
    is_batch_invariant_mode_enabled,
    set_batch_invariant_mode,
)
from fleet_invariant_ops.vllm_backend import (
    batch_invariant_fused_add_rmsnorm,
    batch_invariant_vllm_rmsnorm,
    disable_vllm_fleet_invariant_mode,
    enable_vllm_fleet_invariant_mode,
    fleet_packed_paged_attention_forward,
    fleet_vllm_linear,
    is_vllm_fleet_invariant_mode_enabled,
    vllm_fleet_invariant_mode,
    warmup_vllm_gemm_cache,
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


def test_vllm_mode_lifecycle_and_context_manager() -> None:
    assert not is_vllm_fleet_invariant_mode_enabled()

    info = enable_vllm_fleet_invariant_mode()
    assert not info["already_enabled"]
    assert is_vllm_fleet_invariant_mode_enabled()

    info2 = enable_vllm_fleet_invariant_mode()
    assert info2["already_enabled"]
    disable_vllm_fleet_invariant_mode()
    assert not is_vllm_fleet_invariant_mode_enabled()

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


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("D", [128, 512])
def test_fused_add_rmsnorm_batch_invariance_and_step_equivalence(dtype: torch.dtype, D: int) -> None:
    """Fused add + RMSNorm must be 0-bit batch-invariant across B=1,3,17,64 and match unfused add+rmsnorm."""
    dev = _device()
    torch.manual_seed(2026)
    B_max = 64
    x = torch.randn((B_max, D), dtype=dtype, device=dev) * 0.5
    res = torch.randn((B_max, D), dtype=dtype, device=dev) * 0.5
    w = (torch.ones((D,), dtype=dtype, device=dev) + 0.1 * torch.randn((D,), dtype=dtype, device=dev)).contiguous()
    eps = 1e-6

    out_64, res_64 = batch_invariant_fused_add_rmsnorm(x, res, w, eps=eps)
    assert out_64.shape == x.shape and res_64.shape == res.shape
    assert out_64.dtype == dtype and res_64.dtype == dtype

    for b in (1, 3, 17, 33):
        out_b, res_b = batch_invariant_fused_add_rmsnorm(x[:b], res[:b], w, eps=eps)
        assert _bit_equal(out_b[:1], out_64[:1]), f"fused_add_rmsnorm out mismatch at B={b}, D={D}, dtype={dtype}"
        assert _bit_equal(res_b[:1], res_64[:1]), f"fused_add_rmsnorm res mismatch at B={b}, D={D}, dtype={dtype}"

    # Verify exact match with separate FP32 add -> cast -> batch_invariant_vllm_rmsnorm
    res_expected = (x[:1].float() + res[:1].float()).to(dtype)
    out_expected = batch_invariant_vllm_rmsnorm(res_expected, w, eps=eps)
    assert _bit_equal(res_64[:1], res_expected)
    assert _bit_equal(out_64[:1], out_expected)

    # Also test weightless (weight=None) and 3D shape
    out_nw_64, res_nw_64 = batch_invariant_fused_add_rmsnorm(x.view(8, 8, D), res.view(8, 8, D), None, eps=eps)
    out_nw_1, res_nw_1 = batch_invariant_fused_add_rmsnorm(x[:1].view(1, 1, D), res[:1].view(1, 1, D), None, eps=eps)
    assert _bit_equal(out_nw_64[0, 0], out_nw_1[0, 0])
    assert _bit_equal(res_nw_64[0, 0], res_nw_1[0, 0])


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

    # Allocate paged KV cache with NaN poison in unused slots to verify strict bounds masking!
    blocks_per_seq = (T_cap + kv_block_size - 1) // kv_block_size
    num_total_blocks = blocks_per_seq * 5 + 7
    key_cache = torch.full((num_total_blocks, kv_block_size, H_kv, D_h), float("nan"), dtype=dtype, device=dev)
    value_cache = torch.full((num_total_blocks, kv_block_size, H_kv, D_h), float("nan"), dtype=dtype, device=dev)

    # Scrambled non-contiguous physical block IDs for target sequence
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

    # Pack: [other_prefill(73), target_chunk(37..87), other_decode(1), empty_pad(0)]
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

    # 5. Compare against `attention.py`'s `flashdecode_gqa_bi_forward(..., n_splits=1)`!
    k_pad = torch.zeros((1, H_kv, T_cap, D_h), dtype=dtype, device=dev)
    v_pad = torch.zeros((1, H_kv, T_cap, D_h), dtype=dtype, device=dev)
    k_pad[0, :, :L, :] = k_seq.transpose(0, 1)
    v_pad[0, :, :L, :] = v_seq.transpose(0, 1)

    q_probe = q_seq[probe_positions]  # [S, H_q, D_h]
    q_4d = q_probe.transpose(0, 1).unsqueeze(0).contiguous()  # [1, H_q, S, D_h]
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
    out_bi = out_bi_4d[0].transpose(0, 1).contiguous()  # [S, H_q, D_h]
    # Both `vllm_backend` and `attention.py` now share exact Layer-2 `.rn` + `_exp_f32` +
    # `_reduce_sum_axis1_rn` page-64 arithmetic (`max_ulp == 0`!).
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

    # CUDA Graph capture & replay check for linear + fused_add_rmsnorm + paged attention
    warmup_vllm_gemm_cache([(K, N, dtype, True)], m_buckets=(1, 16, 32), device=dev)
    x_s = x[:16].clone()
    res_s = torch.randn_like(x_s) * 0.2
    rw = torch.ones((K,), dtype=dtype, device=dev)

    eager_norm, eager_res = batch_invariant_fused_add_rmsnorm(x_s, res_s, rw, eps=1e-6)
    eager_lin = fleet_vllm_linear(eager_norm, w, b)

    # Warmup stream before capture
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


def test_vllm_mode_preserves_outer_batch_invariant_scope_and_forces_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    `HIGH-9` & `CRITICAL-1`:
      1. `vllm_fleet_invariant_mode` must NEVER clobber an outer `set_batch_invariant_mode(True)` scope.
      2. `enable_vllm_fleet_invariant_mode()` must force `VLLM_ATTENTION_BACKEND="TRITON_ATTN"`
         (and multiprocessing/flashinfer/aot flags) even when `"FLASHINFER"` was pre-set in
         `os.environ`, and restore the previous env values on `disable_vllm_fleet_invariant_mode()`.
    """
    monkeypatch.setenv("VLLM_ATTENTION_BACKEND", "FLASHINFER")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
    monkeypatch.setenv("VLLM_USE_FLASHINFER_SAMPLER", "1")
    monkeypatch.setenv("VLLM_USE_AOT_COMPILE", "1")

    assert not is_batch_invariant_mode_enabled()
    assert not is_vllm_fleet_invariant_mode_enabled()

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
                # Outer `set_batch_invariant_mode(True)` MUST still be active!
                assert is_batch_invariant_mode_enabled()
                assert os.environ.get("VLLM_ATTENTION_BACKEND") == "FLASHINFER"

            assert is_vllm_fleet_invariant_mode_enabled()
            assert is_batch_invariant_mode_enabled()
            assert os.environ.get("VLLM_ATTENTION_BACKEND") == "TRITON_ATTN"

        # After exiting `vllm_fleet_invariant_mode`, outer `set_batch_invariant_mode(True)` MUST stay active!
        assert not is_vllm_fleet_invariant_mode_enabled()
        assert is_batch_invariant_mode_enabled(), "Outer set_batch_invariant_mode(True) was clobbered!"
        assert os.environ.get("VLLM_ATTENTION_BACKEND") == "FLASHINFER"
        assert os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") == "1"
        assert os.environ.get("VLLM_USE_FLASHINFER_SAMPLER") == "1"
        assert os.environ.get("VLLM_USE_AOT_COMPILE") == "1"

        with pytest.raises(ValueError, match="inner_err"), vllm_fleet_invariant_mode(True):
            raise ValueError("inner_err")
        assert is_batch_invariant_mode_enabled()

    assert not is_batch_invariant_mode_enabled()


def test_vllm_selector_rope_f64_and_capture_model_verification(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Verify mock `vLLM` integration hooks:
      - `vllm.v1.attention.selector.get_attn_backend` selects `TritonAttentionBackend` automatically
      - `AttentionConfig()` defaults `backend` to `TRITON_ATTN`
      - `RotaryEmbedding._compute_cos_sin_cache` evaluates `cos`/`sin` in `float64` on CPU
      - `GPUModelRunner.capture_model` verifies decoder layers use `TritonAttentionImpl`
    """
    class _MockAttnType(enum.Enum):
        DECODER = "decoder"
        ENCODER = "encoder"

    class _MockTritonAttentionImpl:
        def forward(self, *args, **kwargs):
            return kwargs.get("output")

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
        def __init__(self, rotary_dim: int = 16, max_pos: int = 32, base: float = 10000.0) -> None:
            super().__init__()
            self.rotary_dim = rotary_dim
            self.max_position_embeddings = max_pos
            self.base = base

        def _compute_inv_freq(self, base: float) -> torch.Tensor:
            # Stock vLLM uses float32 here; our hook upgrades this to float64 on CPU!
            return 1.0 / (base ** (torch.arange(0, self.rotary_dim, 2, dtype=torch.float32) / self.rotary_dim))

        def _compute_cos_sin_cache(self) -> torch.Tensor:
            inv_freq = self._compute_inv_freq(self.base)
            t = torch.arange(self.max_position_embeddings, dtype=torch.float32)
            freqs = torch.outer(t, inv_freq)
            return torch.cat((freqs.cos(), freqs.sin()), dim=-1)

        def forward_cuda(self, positions: torch.Tensor, query: torch.Tensor, key: torch.Tensor | None = None):
            return query, key

        def forward_native(self, positions: torch.Tensor, query: torch.Tensor, key: torch.Tensor | None = None):
            raise AssertionError("forward_native should redirect to forward_cuda")

    class _MockGPUModelRunner:
        def __init__(self, model: nn.Module) -> None:
            self.model = model
            self.vllm_config = None
            self.captured = False

        def capture_model(self) -> str:
            self.captured = True
            return "ok"

    # Build lightweight mock vllm module hierarchy in sys.modules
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
        "vllm.model_executor.layers.rotary_embedding",
        "vllm.model_executor.layers.rotary_embedding.base",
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
    mods["vllm.model_executor.layers.rotary_embedding.base"].RotaryEmbedding = _MockRotaryEmbedding  # type: ignore[attr-defined]
    mods["vllm.v1.worker.gpu.model_runner"].GPUModelRunner = _MockGPUModelRunner  # type: ignore[attr-defined]

    with vllm_fleet_invariant_mode(True, prewarm_before_cudagraph_capture=False):
        # 1. Selector automatically picks TritonAttentionBackend for BF16/FP16 decoder attention
        sel_cls = mods["vllm.v1.attention.selector"].get_attn_backend(
            128, torch.bfloat16, "auto", 16, use_mla=False, attn_type=_MockAttnType.DECODER
        )
        assert sel_cls is _MockTritonAttentionBackend
        # MLA falls back cleanly to original selector
        mla_cls = mods["vllm.v1.attention.selector"].get_attn_backend(
            128, torch.bfloat16, "auto", 16, use_mla=True, attn_type=_MockAttnType.DECODER
        )
        assert mla_cls is _MockFlashInferBackend

        # 2. AttentionConfig() defaults backend to TRITON_ATTN when omitted
        cfg_default = _MockAttentionConfig()
        assert cfg_default.backend == "TRITON_ATTN"
        cfg_explicit = _MockAttentionConfig(backend="CUSTOM")
        assert cfg_explicit.backend == "CUSTOM"

        # 3. RotaryEmbedding._compute_cos_sin_cache matches exact float64 CPU reference to 0 bits!
        rope = _MockRotaryEmbedding(rotary_dim=16, max_pos=64, base=500000.0)
        cache = rope._compute_cos_sin_cache()
        inv_f64 = 1.0 / (500000.0 ** (torch.arange(0, 16, 2, dtype=torch.float64) / 16.0))
        freqs_f64 = torch.outer(torch.arange(64, dtype=torch.float64), inv_f64)
        expected_cache = torch.cat((freqs_f64.cos(), freqs_f64.sin()), dim=-1).to(torch.float32)
        assert _bit_equal(cache.cpu(), expected_cache)

        # 4. GPUModelRunner.capture_model passes on TritonAttentionImpl and rejects FlashInferImpl
        class _AttnLayer(nn.Module):
            def __init__(self, impl) -> None:
                super().__init__()
                self.attn_type = _MockAttnType.DECODER
                self.kv_cache_dtype = "auto"
                self.impl = impl

        good_runner = _MockGPUModelRunner(nn.Sequential(_AttnLayer(_MockTritonAttentionImpl())))
        assert good_runner.capture_model() == "ok" and good_runner.captured

        bad_runner = _MockGPUModelRunner(nn.Sequential(_AttnLayer(_MockFlashInferImpl())))
        with pytest.raises(RuntimeError, match="TritonAttentionImpl"):
            bad_runner.capture_model()


@pytest.mark.parametrize("D", [64, 128, 256, 512, 33000])
def test_unified_rmsnorm_tree_across_d_including_gt_32768(D: int) -> None:
    """
    `vllm_backend` RMSNorm (`D <= 256` single-pass `CHUNK_W = next_pow2(D, 32)` & `D > 256` `CHUNK_W = 256`,
    including `D = 33000 > 32768`) must match `hybrid.batch_invariant_rmsnorm_fast` and `B=1 == B=4` to 0 bits.
    """
    dev = _device()
    torch.manual_seed(31415 + D)
    x = (torch.randn((4, D), dtype=torch.bfloat16, device=dev) * 0.4).contiguous()
    w = (torch.ones((D,), dtype=torch.bfloat16, device=dev) * 0.9).contiguous()

    y_vllm_4 = batch_invariant_vllm_rmsnorm(x, w, eps=1e-6)
    y_vllm_1 = batch_invariant_vllm_rmsnorm(x[:1], w, eps=1e-6)
    y_hyb_4 = batch_invariant_rmsnorm_fast(x, w, eps=1e-6)
    y_red_4 = batch_invariant_rmsnorm(x, (D,), w, 1e-6)
    assert _bit_equal(y_vllm_4[:1], y_vllm_1)
    assert _bit_equal(y_vllm_4, y_hyb_4)
    assert _bit_equal(y_vllm_4, y_red_4)

