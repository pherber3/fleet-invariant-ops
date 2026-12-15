"""
Exhaustive AGL_d(F2) Enumeration & Bit-Exact Hardware MMA Oracles
=================================================================

Provides:
- :func:`enumerate_gl_f2` and :func:`enumerate_agl_schedules`: exact enumeration
  of ``GL_d(F2)`` and affine reduction schedules ``AGL_d(F2) = GL_d(F2) |x F2^d``.
- :func:`tcgen05_mma_oracle_u32`: bit-exact software model of Blackwell
  ``tcgen05.mma`` / Hopper ``HGMMA`` / Ada ``HMMA`` fixed-point accumulation
  (``W = 25`` mantissa bits, truncate-to-zero window).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from .f2_flag_algebra import (
    CombinatorKind,
    LinearLayout,
    ReductionStage,
    TypedReductionSchedule,
)


def enumerate_gl_f2(d: int) -> list[tuple[int, ...]]:
    """
    Enumerate all invertible d x d matrices over F2 (|GL_2(F2)| = 6, |GL_3(F2)| = 168).
    """
    if d <= 0:
        return [()]
    n_vecs = 1 << d
    results: list[tuple[int, ...]] = []

    def backtrack(cols: list[int], span_set: set[int]) -> None:
        if len(cols) == d:
            results.append(tuple(cols))
            return
        for v in range(1, n_vecs):
            if v not in span_set:
                new_span = set(span_set)
                for s in span_set:
                    new_span.add(s ^ v)
                cols.append(v)
                backtrack(cols, new_span)
                cols.pop()

    backtrack([], {0})
    return results


def enumerate_agl_schedules(
    d: int,
    combinator: CombinatorKind,
    d_carry: int | None = None,
) -> list[TypedReductionSchedule]:
    """
    Enumerate ALL |AGL_d(F2)| = |GL_d(F2)| * 2^d affine reduction schedules
    (24 for d=2, 1,344 for d=3).
    """
    gl_mats = enumerate_gl_f2(d)
    hw_dims = {"Reg": d, "Thr": 0, "Wrp": 0, "CTA_K": 0, "Iter_K": 0}
    hw_basis = tuple(1 << i for i in range(d))
    L_out_cols = (0,) * d

    schedules: list[TypedReductionSchedule] = []
    for C_cols in gl_mats:
        for sigma in range(1 << d):
            lay = LinearLayout(
                hw_dims=hw_dims,
                d_out=0,
                d_red=d,
                L_out_cols=L_out_cols,
                L_red_cols=C_cols,
                affine_red_offset=sigma,
            )
            st = ReductionStage(kappa=combinator, hw_basis=hw_basis, d_carry=d_carry)
            schedules.append(
                TypedReductionSchedule(
                    layout=lay,
                    stages=(st,),
                    name=f"{combinator}_d{d}_C{C_cols}_sig{sigma}",
                )
            )
    return schedules


def _decode_truncated_container(
    raw_u32: int,
    frac_bits_kept: int,
) -> tuple[str, int, int, int, int]:
    """
    Step 1 & 2 of SF Tensor's B200 `tcgen05.mma` model:
      1. Truncate raw F32 bits to container BEFORE special-value classification:
         - TF32: frac_bits_kept = 10 (`bits & 0xffffe000`)
         - BF16: frac_bits_kept = 7  (`bits & 0xffff0000`)
         - F32:  frac_bits_kept = 23 (`bits & 0xffffffff`)
      2. Classify NaN / Inf / Zero / Finite.
      3. Decode finite nonzero to exact integers `(sign_mult, mant_int, lsb_exp, unbiased_raw_exp)`
         so exact value is `sign_mult * mant_int * 2^lsb_exp`.
    """
    shift_chop = 23 - frac_bits_kept
    mask = (0xFFFFFFFF << shift_chop) & 0xFFFFFFFF
    bits = raw_u32 & mask

    sign_bit = (bits >> 31) & 1
    sign_mult = -1 if sign_bit else 1
    raw_exp = (bits >> 23) & 0xFF
    frac_top = (bits >> shift_chop) & ((1 << frac_bits_kept) - 1)

    if raw_exp == 0xFF:
        if frac_top != 0:
            return ("nan", sign_mult, 0, 0, 0)
        return ("inf", sign_mult, 0, 0, 0)

    if raw_exp == 0:
        if frac_top == 0:
            return ("zero", sign_mult, 0, 0, 0)
        # Subnormal in container
        unbiased_exp = -126
        lsb_exp = -126 - frac_bits_kept
        return ("finite", sign_mult, frac_top, lsb_exp, unbiased_exp)

    unbiased_exp = raw_exp - 127
    mant = (1 << frac_bits_kept) | frac_top
    lsb_exp = unbiased_exp - frac_bits_kept
    return ("finite", sign_mult, mant, lsb_exp, unbiased_exp)


def _trunc_shift_signed(signed_val: int, shift: int) -> int:
    """Shift `signed_val` by `shift` bits, truncating magnitude toward zero when `shift < 0`."""
    if signed_val == 0:
        return 0
    if shift >= 0:
        return signed_val << shift
    r = -shift
    mag = abs(signed_val) >> r
    return -mag if signed_val < 0 else mag


def _emit_f32_trunc_magnitude(total_int: int, quantum_exp: int) -> int:
    """
    Step 5 of SF Tensor's B200 `tcgen05.mma` model:
    Convert `total_int * 2^quantum_exp` to raw F32 bits by truncating magnitude
    toward zero (no RNE rounding!), canonicalizing zero and finite underflow to +0.0f (`0x00000000`).
    """
    if total_int == 0:
        return 0x00000000

    out_sign = 1 if total_int < 0 else 0
    mag = abs(total_int)
    bl = mag.bit_length()
    top_exp = quantum_exp + bl - 1

    if top_exp > 127:
        return (out_sign << 31) | 0x7F800000

    if top_exp >= -126:
        raw_out_exp = top_exp + 127
        mant24 = (mag >> (bl - 1 - 23)) if (bl - 1 >= 23) else (mag << (23 - (bl - 1)))
        frac23 = mant24 & 0x7FFFFF
        return (out_sign << 31) | (raw_out_exp << 23) | frac23

    # Subnormal F32 (LSB at 2^-149) or underflow to +0.0f
    sub_shift = quantum_exp + 149
    frac23 = (mag << sub_shift) if sub_shift >= 0 else (mag >> (-sub_shift))
    if frac23 == 0:
        return 0x00000000
    return (out_sign << 31) | (frac23 & 0x7FFFFF)


def tcgen05_mma_oracle_u32(
    a_u32_seq: Sequence[int],
    b_u32_seq: Sequence[int],
    c_u32: int,
    ab_format: Literal["tf32", "bf16"] = "tf32",
    d_carry: int | None = None,
    carry_guard_bits: int = 4,
    carry_flag_dims: Sequence[int] | None = None,
) -> int:
    """
    Bit-exact integer software model of Blackwell B200 `tcgen05.mma` (`UTCHMMA`):
      - Unscaled (`d_carry=None`):
          quantum_exp = max(max_k(exp(A_k) + exp(B_k)), exp(C)) - 25
          Every product A_k * B_k and C shifts into 2^quantum_exp with truncation toward zero,
          sums as exact integers, and emits F32 by truncating magnitude.
      - Block-scaled (`d_carry` in 1..d):
          Partitions the 2^d ordered products into contiguous groups of size 2^{d_carry};
          sums products within each carry group at `quantum_exp - carry_guard_bits` first,
          then truncates each group sum toward zero into `quantum_exp` before inter-group sum + C
          (preserving intra-group sub-quantum carries while dropping cross-group carries, matching
          `scale_vec::2X`/`4X` MXF4/NVFP4 carry groups).
    """
    assert len(a_u32_seq) == len(b_u32_seq)
    frac_bits = 10 if ab_format == "tf32" else 7

    c_kind, c_sign, c_mant, c_lsb, c_unb = _decode_truncated_container(c_u32, 23)
    if c_kind == "nan":
        return 0x7FFFFFFF

    inf_signs: set[int] = set()
    if c_kind == "inf":
        inf_signs.add(c_sign)

    # Decode products
    products: list[tuple[int, int, int] | None] = []  # (signed_prod_mant, prod_lsb_exp, prod_unb_exp)
    nonzero_exps: list[int] = []
    if c_kind == "finite":
        nonzero_exps.append(c_unb)

    for a_raw, b_raw in zip(a_u32_seq, b_u32_seq, strict=True):
        ak, asign, amant, alsb, aunb = _decode_truncated_container(a_raw, frac_bits)
        bk, bsign, bmant, blsb, bunb = _decode_truncated_container(b_raw, frac_bits)

        if ak == "nan" or bk == "nan":
            return 0x7FFFFFFF
        if (ak == "inf" and bk == "zero") or (ak == "zero" and bk == "inf"):
            return 0x7FFFFFFF
        if ak == "inf" or bk == "inf":
            inf_signs.add(asign * bsign)
            products.append(None)
            continue
        if ak == "zero" or bk == "zero":
            products.append(None)
            continue

        p_sign = asign * bsign
        p_mant = amant * bmant
        p_lsb = alsb + blsb
        p_unb = aunb + bunb
        products.append((p_sign * p_mant, p_lsb, p_unb))
        nonzero_exps.append(p_unb)

    if len(inf_signs) > 1:
        return 0x7FFFFFFF
    if len(inf_signs) == 1:
        only_sign = next(iter(inf_signs))
        return 0xFF800000 if only_sign < 0 else 0x7F800000

    if not nonzero_exps:
        return 0x00000000

    quantum_exp = max(nonzero_exps) - 25

    total_int = 0
    if c_kind == "finite":
        total_int += _trunc_shift_signed(c_sign * c_mant, c_lsb - quantum_exp)

    flag_dims = (
        tuple(carry_flag_dims)
        if carry_flag_dims
        else ((d_carry,) if d_carry is not None else ())
    )
    if not flag_dims:
        for p in products:
            if p is not None:
                pm, plsb, _ = p
                total_int += _trunc_shift_signed(pm, plsb - quantum_exp)
    elif len(flag_dims) == 1:
        grp_sz = 1 << flag_dims[0]
        fine_q = quantum_exp - carry_guard_bits
        for g_start in range(0, len(products), grp_sz):
            grp_fine_sum = 0
            for p in products[g_start : g_start + grp_sz]:
                if p is not None:
                    pm, plsb, _ = p
                    grp_fine_sum += _trunc_shift_signed(pm, plsb - fine_q)
            # Quantize group sum from fine_q to quantum_exp with truncation toward zero
            total_int += _trunc_shift_signed(grp_fine_sum, -carry_guard_bits)
    else:
        r_steps = len(flag_dims)
        fine_q = quantum_exp - (r_steps - 1) - carry_guard_bits
        cur_vals = [
            0 if p is None else _trunc_shift_signed(p[0], p[1] - fine_q)
            for p in products
        ]
        prev_k = 0
        for step_idx, k_dim in enumerate(flag_dims):
            fan_in = 1 << (k_dim - prev_k)
            trunc_bits = carry_guard_bits if step_idx == 0 else 1
            cur_vals = [
                _trunc_shift_signed(sum(cur_vals[i : i + fan_in]), -trunc_bits)
                for i in range(0, len(cur_vals), fan_in)
            ]
            prev_k = k_dim
        total_int += sum(cur_vals)

    return _emit_f32_trunc_magnitude(total_int, quantum_exp)
