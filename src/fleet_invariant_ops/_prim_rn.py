"""
Canonical IEEE-754 Round-to-Nearest-Even (`.rn`) Triton Primitives (`_prim_rn.py`).

Single source of truth for Layer-2 (`PTX -> SASS` / `ptxas`) operator sealing across
all `fleet-invariant-ops` kernels:

1. Exact IEEE-754 `.rn` inline PTX scalar/vector elementwise arithmetic (`_fadd_rn`,
   `_fsub_rn`, `_fmul_rn`, `_fdiv_rn`, `_fsqrt_rn`) — opaque to LLVM and `ptxas`,
   preventing intra-thread register re-association (`sizePerThread > 1`) and
   architecture-dependent `mul + add/sub -> FFMA` contraction across Hopper (`sm_90`),
   Blackwell (`sm_100`), Ada (`sm_89`), and Ampere (`sm_80`).
2. IEEE-compliant CUDA `libdevice` transcendentals (`_exp_f32`, `_log_f32`, `_tanh_f32`),
   avoiding fast-math `MUFU.EX2` / `MUFU.LG2` drift across GPU generations.
3. Explicit pairwise binary-butterfly row reduction `_reduce_sum_axis1_rn` for 2D
   `[BM, BN]` tiles (`BN in {8, 16, 32, 64, 128}`), guaranteeing the exact contiguous
   complete flag `(n_0 < n_1 < ...)` regardless of `#mma` `BLOCK_M` or `warpsPerCTA`.
"""

from __future__ import annotations


def _next_pow2(x: int, min_val: int = 1) -> int:
    """Return the smallest power of 2 `>= max(x, min_val, 1)`."""
    v = max(min_val, 1)
    while v < x:
        v <<= 1
    return v


try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    HAS_TRITON = False

if HAS_TRITON:
    try:
        from triton.language.extra.cuda import libdevice as _libdevice
    except Exception:
        try:
            from triton.language.extra import libdevice as _libdevice  # type: ignore[no-redef]
        except Exception:
            _libdevice = tl.math  # type: ignore[assignment]

    @triton.jit
    def _fadd_rn(a, b):
        """IEEE-754 exact round-to-nearest-even FP32 add (blocks `ptxas` re-association & FFMA)."""
        return tl.inline_asm_elementwise(
            "add.rn.f32 $0, $1, $2;",
            "=f,f,f",
            args=[a, b],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _fsub_rn(a, b):
        """IEEE-754 exact round-to-nearest-even FP32 subtract (blocks `ptxas` FFMA contraction)."""
        return tl.inline_asm_elementwise(
            "sub.rn.f32 $0, $1, $2;",
            "=f,f,f",
            args=[a, b],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _fmul_rn(a, b):
        """IEEE-754 exact round-to-nearest-even FP32 multiply (blocks `ptxas` FFMA contraction)."""
        return tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            args=[a, b],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _fdiv_rn(a, b):
        """IEEE-754 exact round-to-nearest-even FP32 divide (0-ULP across all SM architectures)."""
        return tl.inline_asm_elementwise(
            "div.rn.f32 $0, $1, $2;",
            "=f,f,f",
            args=[a, b],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _fsqrt_rn(a):
        """IEEE-754 exact round-to-nearest-even FP32 square root (0-ULP across all SM architectures)."""
        return tl.inline_asm_elementwise(
            "sqrt.rn.f32 $0, $1;",
            "=f,f",
            args=[a],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _exp_f32(a):
        """IEEE-compliant FP32 exponential via CUDA libdevice (avoids `ex2.approx` drift)."""
        return _libdevice.exp(a)

    @triton.jit
    def _log_f32(a):
        """IEEE-compliant FP32 natural logarithm via CUDA libdevice (avoids `lg2.approx` drift)."""
        return _libdevice.log(a)

    @triton.jit
    def _tanh_f32(a):
        """IEEE-compliant FP32 hyperbolic tangent via CUDA libdevice."""
        return _libdevice.tanh(a)

    @triton.jit
    def _reduce_sum_axis1_rn(x, BM: tl.constexpr, BN: tl.constexpr):
        """
        Canonical contiguous pairwise `.rn` binary-butterfly sum along `axis=1` of `[BM, BN]`.

        Pairs `(2i, 2i+1)` at every tree level via `tl.reshape` + `tl.split` + `_fadd_rn`,
        enforcing the exact complete flag `(n_0 < n_1 < ...)` regardless of `#mma` layout,
        `BLOCK_M`, `warpsPerCTA`, or SM generation (`BN in {8, 16, 32, 64, 128}`).
        """
        tl.static_assert(BN == 8 or BN == 16 or BN == 32 or BN == 64 or BN == 128)
        s = x
        if BN >= 128:
            a, b = tl.split(tl.reshape(s, [BM, 64, 2]))
            s = _fadd_rn(a, b)
        if BN >= 64:
            a, b = tl.split(tl.reshape(s, [BM, 32, 2]))
            s = _fadd_rn(a, b)
        if BN >= 32:
            a, b = tl.split(tl.reshape(s, [BM, 16, 2]))
            s = _fadd_rn(a, b)
        if BN >= 16:
            a, b = tl.split(tl.reshape(s, [BM, 8, 2]))
            s = _fadd_rn(a, b)
        a4, b4 = tl.split(tl.reshape(s, [BM, 4, 2]))
        s4 = _fadd_rn(a4, b4)
        a2, b2 = tl.split(tl.reshape(s4, [BM, 2, 2]))
        s2 = _fadd_rn(a2, b2)
        a1, b1 = tl.split(tl.reshape(s2, [BM, 2]))
        return _fadd_rn(a1, b1)


__all__ = [
    "HAS_TRITON",
    "_exp_f32",
    "_fadd_rn",
    "_fdiv_rn",
    "_fmul_rn",
    "_fsqrt_rn",
    "_fsub_rn",
    "_log_f32",
    "_next_pow2",
    "_reduce_sum_axis1_rn",
    "_tanh_f32",
]
