"""
Typed F2 Flag-Coset Reduction & Scale-Scope Algebra
===================================================

Exact F2 LinearLayout + TypedReductionSchedule equivalence checker, Borel/parabolic
stabilizer decision procedure, canonical warp-shuffle synthesizer for Triton
BLOCK_M={16, 64, 128} MMA-to-tt.reduce layouts, and bit-exact IEEE-754 + B200
tcgen05.mma software evaluation oracles.
"""

from __future__ import annotations

import struct
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import torch

HW_LEVELS: tuple[str, ...] = ("Reg", "Thr", "Wrp", "CTA_K", "Iter_K")

CombinatorKind = Literal[
    "Butterfly",
    "Comb",
    "CombHeadless",
    "Atom_UTCHMMA",
    "Atom_BlockScaled",
]


# ---------------------------------------------------------------------------
# Fast F2 Bitmask Linear Algebra (columns packed as Python ints)
# ---------------------------------------------------------------------------


def cols_from_matrix(mat: np.ndarray | Sequence[Sequence[int]]) -> tuple[int, ...]:
    """Pack an (r x c) binary matrix over F2 into c integer column bitmasks."""
    arr = np.asarray(mat, dtype=np.uint8)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {arr.shape}")
    rows, cols = arr.shape
    out: list[int] = []
    for j in range(cols):
        mask = 0
        for i in range(rows):
            if int(arr[i, j]) & 1:
                mask |= 1 << i
        out.append(mask)
    return tuple(out)


def matrix_from_cols(cols: Sequence[int], n_rows: int) -> np.ndarray:
    """Unpack integer column bitmasks into an (n_rows x len(cols)) uint8 matrix."""
    n_cols = len(cols)
    mat = np.zeros((n_rows, n_cols), dtype=np.uint8)
    for j, col in enumerate(cols):
        for i in range(n_rows):
            if (col >> i) & 1:
                mat[i, j] = 1
    return mat


def f2_matvec(cols: Sequence[int], x_bits: int) -> int:
    """Evaluate A @ x over F2 where cols are columns of A and x_bits is bitmask x."""
    acc = 0
    x = x_bits
    while x:
        lsb = x & -x
        idx = lsb.bit_length() - 1
        acc ^= cols[idx]
        x ^= lsb
    return acc


def f2_matmul(a_cols: Sequence[int], b_cols: Sequence[int]) -> tuple[int, ...]:
    """Compute A @ B over F2 in column-bitmask representation."""
    return tuple(f2_matvec(a_cols, b_col) for b_col in b_cols)


def f2_rank(cols: Sequence[int]) -> int:
    """Compute rank over F2 of a list of column bitmasks."""
    basis: list[int] = []
    for v in cols:
        cur = v
        for b in basis:
            msb_b = 1 << (b.bit_length() - 1)
            if cur & msb_b:
                cur ^= b
        if cur:
            basis.append(cur)
            basis.sort(reverse=True)
    return len(basis)


def f2_rref_basis(cols: Sequence[int]) -> tuple[int, ...]:
    """Canonical reduced echelon basis for span(cols), unique for each subspace."""
    pivots: dict[int, int] = {}
    for v in cols:
        cur = v
        while cur:
            top = cur.bit_length() - 1
            if top in pivots:
                cur ^= pivots[top]
            else:
                # Eliminate this pivot from existing basis vectors, and reduce cur by lower pivots
                for p_bit in sorted(pivots.keys()):
                    if p_bit < top and ((cur >> p_bit) & 1):
                        cur ^= pivots[p_bit]
                for p_bit in list(pivots.keys()):
                    if p_bit > top and ((pivots[p_bit] >> top) & 1):
                        pivots[p_bit] ^= cur
                pivots[top] = cur
                break
    return tuple(pivots[k] for k in sorted(pivots.keys(), reverse=True))


def f2_same_subspace(cols1: Sequence[int], cols2: Sequence[int]) -> bool:
    """Exact subspace equality span(cols1) == span(cols2) via canonical echelon basis."""
    return f2_rref_basis(cols1) == f2_rref_basis(cols2)


def _f2_augmented_rref(
    cols: Sequence[int],
    *,
    indices: Sequence[int] | None = None,
    require_independent: bool = False,
) -> dict[int, tuple[int, int]] | None:
    """Build augmented RREF pivot table mapping top_bit -> (reduced_vec, domain_coeff_mask)."""
    pivots: dict[int, tuple[int, int]] = {}
    iter_idx = range(len(cols)) if indices is None else indices
    for j in iter_idx:
        cur = cols[j]
        coeff = 1 << j
        while cur:
            top = cur.bit_length() - 1
            if top in pivots:
                p_vec, p_coeff = pivots[top]
                cur ^= p_vec
                coeff ^= p_coeff
            else:
                for p_bit in list(pivots.keys()):
                    if p_bit < top and ((cur >> p_bit) & 1):
                        p_vec, p_coeff = pivots[p_bit]
                        cur ^= p_vec
                        coeff ^= p_coeff
                for p_bit in list(pivots.keys()):
                    if p_bit > top and ((pivots[p_bit][0] >> top) & 1):
                        o_vec, o_coeff = pivots[p_bit]
                        pivots[p_bit] = (o_vec ^ cur, o_coeff ^ coeff)
                pivots[top] = (cur, coeff)
                break
        else:
            if require_independent:
                return None
    return pivots


def _f2_solve_many_in_pivots(
    pivots: dict[int, tuple[int, int]],
    targets: Sequence[int],
) -> tuple[int, ...] | None:
    """Express each vector in targets in the RREF pivot basis, or return None if any lies outside span."""
    out: list[int] = []
    for w in targets:
        cur = w
        coeff = 0
        while cur:
            top = cur.bit_length() - 1
            entry = pivots.get(top)
            if entry is None:
                return None
            p_vec, p_coeff = entry
            cur ^= p_vec
            coeff ^= p_coeff
        out.append(coeff)
    return tuple(out)


def f2_solve_transition(c1_cols: Sequence[int], c2_cols: Sequence[int]) -> tuple[int, ...] | None:
    """
    Solve C1 @ M = C2 over F2 where C1, C2 each have d linearly independent columns.
    Returns M_cols (d columns in F2^d) if span(C1) == span(C2) and rank == d, else None.
    """
    d = len(c1_cols)
    if len(c2_cols) != d:
        return None
    if d == 0:
        return ()

    pivots = _f2_augmented_rref(c1_cols, require_independent=True)
    if pivots is None:
        return None

    m_cols = _f2_solve_many_in_pivots(pivots, c2_cols)
    if m_cols is None or f2_rank(m_cols) != d:
        return None
    return m_cols


def f2_invert(cols: Sequence[int]) -> tuple[int, ...]:
    """Invert an invertible d x d F2 matrix packed as columns."""
    d = len(cols)
    ident = tuple(1 << j for j in range(d))
    inv = f2_solve_transition(cols, ident)
    if inv is None:
        raise ValueError("Matrix is singular over F2")
    return inv


def is_identity_f2(m_cols: Sequence[int]) -> bool:
    """Check M == I_d."""
    return all(col == (1 << j) for j, col in enumerate(m_cols))


def is_unit_upper_triangular_f2(m_cols: Sequence[int]) -> bool:
    """
    Check M in U_d(F2) (Borel subgroup of unit upper-triangular matrices over F2):
    diagonal entry (j, j) == 1 and all entries (i, j) with i > j are 0.
    Bitwise: (col >> j) == 1.
    """
    return all((col >> j) == 1 for j, col in enumerate(m_cols))


def is_parabolic_f2(m_cols: Sequence[int], d_carry: int | Sequence[int]) -> bool:
    """
    Check M in P_F(F2), the parabolic subgroup stabilizing the flag of prefixes
    span(e_0, ..., e_{k - 1}) for each k in d_carry (1-step maximal parabolic when d_carry is an int).
    """
    dims = (d_carry,) if isinstance(d_carry, int) else d_carry
    return all((m_cols[j] >> k) == 0 for k in dims for j in range(k))


def f2_right_inverse_min_weight(
    l_cols: Sequence[int],
    d_codomain: int,
    allowed_indices: Sequence[int] | None = None,
) -> tuple[int, ...]:
    """
    Compute a linear right-inverse R: F2^{d_codomain} -> F2^{n_H} such that
    L @ R = I_{d_codomain}, restricted to allowed_indices (e.g., H_out complement of H_red),
    setting slack variables to zero (minimum-Hamming-weight basis pivot choice).
    """
    if d_codomain == 0:
        return ()
    pivots = _f2_augmented_rref(l_cols, indices=allowed_indices)
    assert pivots is not None
    if len(pivots) != d_codomain:
        raise ValueError(
            f"Layout L_out is not surjective onto F2^{d_codomain} from allowed hardware axes "
            f"(rank {len(pivots)} < {d_codomain})"
        )
    return tuple(pivots[i][1] for i in range(d_codomain))


# ---------------------------------------------------------------------------
# 1. Exact F2 LinearLayout & TypedReductionSchedule
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LinearLayout:
    """
    Exact F2-linear (or F2-affine on C_red) layout:
        (L_out, L_red): H -> C_out x C_red
    over H = Reg x Thr x Wrp x CTA_K x Iter_K.
    """

    hw_dims: dict[str, int]
    d_out: int
    d_red: int
    L_out_cols: tuple[int, ...]
    L_red_cols: tuple[int, ...]
    affine_red_offset: int = 0
    hw_axis_labels: tuple[tuple[str, int], ...] = field(init=False)
    level_offsets: dict[str, tuple[int, int]] = field(init=False)

    def __post_init__(self) -> None:
        labels: list[tuple[str, int]] = []
        offsets: dict[str, tuple[int, int]] = {}
        pos = 0
        for lvl in HW_LEVELS:
            dim = int(self.hw_dims.get(lvl, 0))
            offsets[lvl] = (pos, pos + dim)
            labels.extend((lvl, b) for b in range(dim))
            pos += dim
        if len(self.L_out_cols) != pos or len(self.L_red_cols) != pos:
            raise ValueError(
                f"Expected {pos} hardware columns from {self.hw_dims}, "
                f"got L_out={len(self.L_out_cols)}, L_red={len(self.L_red_cols)}"
            )
        object.__setattr__(self, "hw_axis_labels", tuple(labels))
        object.__setattr__(self, "level_offsets", offsets)

    @property
    def n_hw(self) -> int:
        return len(self.hw_axis_labels)

    def hw_bit_index(self, level: str, bit: int) -> int:
        start, end = self.level_offsets[level]
        idx = start + bit
        if not (start <= idx < end):
            raise IndexError(f"Hardware axis ({level}, {bit}) out of bounds for {self.hw_dims}")
        return idx

    def hw_unit_vec(self, level: str, bit: int) -> int:
        return 1 << self.hw_bit_index(level, bit)

    def eval_out(self, h_bits: int) -> int:
        return f2_matvec(self.L_out_cols, h_bits)

    def eval_red(self, h_bits: int) -> int:
        return f2_matvec(self.L_red_cols, h_bits) ^ self.affine_red_offset

    def to_numpy(self) -> tuple[np.ndarray, np.ndarray]:
        return (
            matrix_from_cols(self.L_out_cols, self.d_out),
            matrix_from_cols(self.L_red_cols, self.d_red),
        )

    @classmethod
    def from_matrices(
        cls,
        hw_dims: dict[str, int],
        L_out: np.ndarray | Sequence[Sequence[int]],
        L_red: np.ndarray | Sequence[Sequence[int]],
        affine_red_offset: int = 0,
    ) -> LinearLayout:
        arr_out = np.asarray(L_out, dtype=np.uint8)
        arr_red = np.asarray(L_red, dtype=np.uint8)
        return cls(
            hw_dims={lvl: int(hw_dims.get(lvl, 0)) for lvl in HW_LEVELS},
            d_out=int(arr_out.shape[0]),
            d_red=int(arr_red.shape[0]),
            L_out_cols=cols_from_matrix(arr_out),
            L_red_cols=cols_from_matrix(arr_red),
            affine_red_offset=int(affine_red_offset),
        )


@dataclass(frozen=True)
class ReductionStage:
    """
    A single typed stage (kappa_s, B_s) of a TypedReductionSchedule.
    - kappa: combinator kind ('Comb' = externally seeded chain across arbitrary incoming
      accumulators; 'CombHeadless' = zero-initialized or unseeded chain; 'Butterfly' =
      complete-flag pairwise tree; 'Atom_BlockScaled' = partial-flag parabolic block atom;
      'Atom_UTCHMMA' = full affine integer-grid atom).
    - hw_basis: ordered tuple of hardware vectors b_{s,1}, ..., b_{s,d_s} in H (as bitmasks)
    - d_carry: 1-step carry block dimension for Atom_BlockScaled (1 <= d_carry <= d_s)
    - carry_flag_dims: optional multi-step partial flag dimensions (0 < k_1 < ... < k_r <= d_s)
      stabilized by the general parabolic subgroup P_F(F2) (defaults to (d_carry,))
    - W_carry_explicit: optional explicit logical carry subspace basis in C_red
    """

    kappa: CombinatorKind
    hw_basis: tuple[int, ...]
    d_carry: int | None = None
    W_carry_explicit: tuple[int, ...] | None = None
    carry_flag_dims: tuple[int, ...] | None = None

    @property
    def dim(self) -> int:
        return len(self.hw_basis)


@dataclass(frozen=True)
class _CompiledStage:
    """Precomputed bitmask invariants for <10 us schedule equivalence checks."""

    kappa: CombinatorKind
    d_s: int
    C_cols: tuple[int, ...]          # Logical basis c_{s,1}, ..., c_{s,d_s} in C_red
    W_rref: tuple[int, ...]          # Canonical RREF basis of W_s = span(C_cols)
    swizzle_lin_cols: tuple[int, ...]  # Linear map C_out -> W_s (in C_red coordinates)
    swizzle_const: int               # Constant affine shift sigma_{0,s} in W_s
    swizzle_lin_nonzero: bool        # True iff exists y with L_red(h_out(y))|_s != 0
    d_carry: int                     # Primary carry dimension for Atom_BlockScaled
    carry_flag_dims: tuple[int, ...] = ()
    W_carry_flag_rrefs: tuple[tuple[int, ...], ...] = ()


class TypedReductionSchedule:
    """
    Typed Linear Reduction Schedule (L, S = [(kappa_1, B_1), ..., (kappa_m, B_m)]).

    Validates:
      1. L_out(H_red) == {0}
      2. Direct-sum independence of hardware reduction basis vectors B_1 || ... || B_m
      3. Pushforward logical stage bases C_s = L_red(B_s) linearly independent
      4. Extracts output-dependent XOR swizzle sigma(y) = L_red(h_out(y)) ^ sigma_0
         and decomposes sigma(y) = (+)_s sigma_s(y) with sigma_s(y) in W_s.
    """

    def __init__(
        self,
        layout: LinearLayout,
        stages: Sequence[ReductionStage],
        h_out_cols: Sequence[int] | None = None,
        name: str = "",
    ) -> None:
        self.layout = layout
        self.raw_stages = tuple(stages)
        self.name = name

        # Gather all hardware basis vectors across stages
        all_hw_red: list[int] = []
        all_logical_c: list[int] = []
        stage_c_cols: list[tuple[int, ...]] = []

        for st in self.raw_stages:
            if st.dim == 0:
                raise ValueError("ReductionStage must have non-empty hw_basis")
            c_cols_s: list[int] = []
            for b_vec in st.hw_basis:
                if layout.eval_out(b_vec) != 0:
                    raise ValueError(
                        "Invalid reduction schedule: L_out(b) != 0 for hardware reduction vector"
                    )
                c_vec = f2_matvec(layout.L_red_cols, b_vec)
                all_hw_red.append(b_vec)
                all_logical_c.append(c_vec)
                c_cols_s.append(c_vec)
            stage_c_cols.append(tuple(c_cols_s))

        if f2_rank(all_hw_red) != len(all_hw_red):
            raise ValueError("Hardware reduction basis vectors are not linearly independent")
        if f2_rank(all_logical_c) != len(all_logical_c):
            raise ValueError("Logical reduction basis vectors C_s = L_red(B_s) are not independent")

        self.stage_C_cols: tuple[tuple[int, ...], ...] = tuple(stage_c_cols)

        # Compute h_out: C_out -> H complementary to H_red
        if h_out_cols is not None:
            self.h_out_cols = tuple(h_out_cols)
        elif layout.d_out == 0:
            self.h_out_cols = ()
        else:
            # Prefer pure hardware axes outside span(H_red)
            h_red_rref = f2_rref_basis(all_hw_red)
            complement_axes: list[int] = []
            cur_basis = list(h_red_rref)
            for idx in range(layout.n_hw):
                unit = 1 << idx
                if f2_rank([*cur_basis, unit]) > len(cur_basis):
                    complement_axes.append(idx)
                    cur_basis.append(unit)
            self.h_out_cols = f2_right_inverse_min_weight(
                layout.L_out_cols, layout.d_out, allowed_indices=complement_axes
            )

        # Verify L_out o h_out == I_{C_out}
        for j, h_col in enumerate(self.h_out_cols):
            if layout.eval_out(h_col) != (1 << j):
                raise ValueError("h_out is not a valid right inverse of L_out")

        # Total linear swizzle S_swiz = L_red o h_out : C_out -> C_red
        self.swizzle_lin_cols: tuple[int, ...] = tuple(
            f2_matvec(layout.L_red_cols, h_col) for h_col in self.h_out_cols
        )
        self.swizzle_const: int = layout.affine_red_offset

        # Coalesce adjacent Butterfly stages so multi-level (Reg, Thr, Wrp) trees compare
        # canonically via their induced complete flag Fl(W_s).
        merged_specs: list[
            tuple[
                CombinatorKind,
                list[int],
                int | None,
                tuple[int, ...] | None,
                tuple[int, ...] | None,
            ]
        ] = []
        for st, c_cols_s in zip(self.raw_stages, self.stage_C_cols, strict=True):
            if (
                st.kappa == "Butterfly"
                and merged_specs
                and merged_specs[-1][0] == "Butterfly"
            ):
                merged_specs[-1][1].extend(c_cols_s)
            else:
                merged_specs.append(
                    (st.kappa, list(c_cols_s), st.d_carry, st.W_carry_explicit, st.carry_flag_dims)
                )

        # Build projection onto direct sum (+)_s W_s inside span(all_logical_c)
        flat_c: list[int] = []
        ranges: list[tuple[int, int]] = []
        pos = 0
        for _, c_list, _, _, _ in merged_specs:
            ranges.append((pos, pos + len(c_list)))
            flat_c.extend(c_list)
            pos += len(c_list)

        # Solve flat_c @ Coeff = v once to decompose any nonzero swizzle vector into stage components
        has_swizzle = any(self.swizzle_lin_cols) or self.swizzle_const != 0
        if has_swizzle:
            flat_pivots = _f2_augmented_rref(flat_c)
            assert flat_pivots is not None
            solved = _f2_solve_many_in_pivots(flat_pivots, (*self.swizzle_lin_cols, self.swizzle_const))
            if solved is None:
                raise ValueError("Swizzle vector lies outside span of reduction stages")
            lin_coeffs = solved[:-1]
            const_coeff = solved[-1]
        else:
            lin_coeffs = (0,) * len(self.swizzle_lin_cols)
            const_coeff = 0

        compiled: list[_CompiledStage] = []
        for (kappa, c_list, d_carry_opt, w_carry_exp, flag_dims_opt), (lo, hi) in zip(
            merged_specs, ranges, strict=True
        ):
            c_tuple = tuple(c_list)
            d_s = len(c_tuple)
            w_rref = f2_rref_basis(c_tuple)

            if has_swizzle:
                mask_stage = ((1 << (hi - lo)) - 1) << lo
                proj_lin = tuple(f2_matvec(c_tuple, (cm & mask_stage) >> lo) for cm in lin_coeffs)
                proj_const = f2_matvec(c_tuple, (const_coeff & mask_stage) >> lo)
            else:
                proj_lin = (0,) * len(self.swizzle_lin_cols)
                proj_const = 0

            if kappa == "Atom_BlockScaled":
                if flag_dims_opt is not None:
                    f_dims = tuple(int(x) for x in flag_dims_opt)
                    if not f_dims or any(not (1 <= k <= d_s) for k in f_dims) or list(f_dims) != sorted(set(f_dims)):
                        raise ValueError(
                            f"carry_flag_dims must be strictly increasing in 1..{d_s}, got {flag_dims_opt}"
                        )
                    flag_rrefs = tuple(f2_rref_basis(c_tuple[:k]) for k in f_dims)
                    d_c = f_dims[0]
                elif w_carry_exp is not None:
                    w_carry_rref = f2_rref_basis(w_carry_exp)
                    d_c = len(w_carry_rref) if d_carry_opt is None else int(d_carry_opt)
                    if f2_rref_basis(c_tuple[:d_c]) != w_carry_rref:
                        raise ValueError(
                            "Schedule hardware carry basis does not span explicit W_carry"
                        )
                    f_dims = (d_c,)
                    flag_rrefs = (w_carry_rref,)
                else:
                    if d_carry_opt is None or not (1 <= d_carry_opt <= d_s):
                        raise ValueError(
                            f"Atom_BlockScaled requires 1 <= d_carry <= {d_s}, got {d_carry_opt}"
                        )
                    d_c = int(d_carry_opt)
                    f_dims = (d_c,)
                    flag_rrefs = (f2_rref_basis(c_tuple[:d_c]),)
            else:
                d_c = 0
                f_dims = ()
                flag_rrefs = ()

            compiled.append(
                _CompiledStage(
                    kappa=kappa,
                    d_s=d_s,
                    C_cols=c_tuple,
                    W_rref=w_rref,
                    swizzle_lin_cols=proj_lin,
                    swizzle_const=proj_const,
                    swizzle_lin_nonzero=any(col != 0 for col in proj_lin),
                    d_carry=d_c,
                    carry_flag_dims=f_dims,
                    W_carry_flag_rrefs=flag_rrefs,
                )
            )

        self._compiled: tuple[_CompiledStage, ...] = tuple(compiled)

    def swizzle_at(self, y_bits: int) -> int:
        """Total XOR swizzle sigma(y) = L_red(h_out(y)) ^ sigma_0 in C_red."""
        return f2_matvec(self.swizzle_lin_cols, y_bits) ^ self.swizzle_const

    def stage_swizzle_at(self, stage_idx: int, y_bits: int) -> int:
        """Stage-s XOR swizzle component sigma_s(y) in W_s."""
        st = self._compiled[stage_idx]
        return f2_matvec(st.swizzle_lin_cols, y_bits) ^ st.swizzle_const


# ---------------------------------------------------------------------------
# 2. Static <10 us Schedule Equivalence & ScaleScope Checkers
# ---------------------------------------------------------------------------


def check_schedule_equivalence(
    sched1: TypedReductionSchedule,
    sched2: TypedReductionSchedule,
) -> bool:
    """
    Exact <10 us static equivalence decision procedure over AGL_{d_s}(F2) = GL_{d_s}(F2) |x F2^{d_s}.

    Checks stage-by-stage (after coalescing adjacent Butterfly stages):
      - Butterfly: W_s^(1) == W_s^(2) and (C_s^(1))^{-1} C_s^(2) in U_{d_s}(F2)
        (identical complete flag Fl(W_s)), arbitrary XOR swizzle sigma_s(y) in W_s.
      - Comb: C_s^(1) == C_s^(2), sigma_{0,s}^(1) == sigma_{0,s}^(2), and
        linear row-swizzle sigma_{lin,s}^(1)(y) == sigma_{lin,s}^(2)(y) == 0.
      - CombHeadless: exact stabilizer for fixed -0.0f identity (size 2 for d_s in {1,2},
        trivial {I} x {0} for d_s >= 3).
      - Atom_UTCHMMA: W_s^(1) == W_s^(2) (full AGL_{d_s}(F2)).
      - Atom_BlockScaled: W_s^(1) == W_s^(2) and W_carry^(1) == W_carry^(2)
        (maximal parabolic subgroup P_{d_carry, d_s - d_carry}(F2) |x F2^{d_s}).
    """
    s1 = sched1._compiled
    s2 = sched2._compiled
    if len(s1) != len(s2):
        return False

    for a, b in zip(s1, s2, strict=True):
        if a.kappa != b.kappa or a.d_s != b.d_s:
            return False
        if a.W_rref != b.W_rref:
            return False

        kappa = a.kappa
        if kappa == "Atom_UTCHMMA":
            # Full affine group GL(W_s) |x W_s; W_rref equality already proves W_s^(1) == W_s^(2)
            continue

        if kappa == "Atom_BlockScaled":
            if a.carry_flag_dims != b.carry_flag_dims:
                return False
            if a.W_carry_flag_rrefs != b.W_carry_flag_rrefs:
                return False
            continue

        if kappa == "Butterfly":
            if a.C_cols == b.C_cols:
                continue
            m_cols = f2_solve_transition(a.C_cols, b.C_cols)
            if m_cols is None or not is_unit_upper_triangular_f2(m_cols):
                return False

        elif kappa == "Comb":
            if a.C_cols != b.C_cols:
                return False
            if a.swizzle_lin_nonzero or b.swizzle_lin_nonzero:
                return False
            if a.swizzle_const != b.swizzle_const:
                return False

        elif kappa == "CombHeadless":
            if a.d_s == 1:
                # 2-element unseeded addition is commutative under any shift or row swizzle in W_s
                continue
            if a.swizzle_lin_nonzero or b.swizzle_lin_nonzero:
                return False
            diff_vec = a.swizzle_const ^ b.swizzle_const
            if a.d_s == 2:
                # Order-2 stabilizer swapping the initial pair (x_0 + x_1): shear c_1 -> c_0 ^ c_1 with offset c_0
                same = b.C_cols == a.C_cols and diff_vec == 0
                head_swap = (
                    b.C_cols == (a.C_cols[0], a.C_cols[0] ^ a.C_cols[1])
                    and diff_vec == a.C_cols[0]
                )
                if not (same or head_swap):
                    return False
            elif b.C_cols != a.C_cols or diff_vec != 0:
                return False
        else:
            raise ValueError(f"Unknown combinator {kappa}")

    return True


@dataclass(frozen=True)
class ScaleScope:
    """
    Quantization Scale-Scope Subspace S_scale subset C_batch (+) C_seq (+) C_feat.
    Checks subspace projections:
      - pi_batch(S_scale) == {0}  (batch invariance across co-scheduled requests)
      - pi_seq(S_scale) == {0}    (sequence slicing, causal, and speculative verify-slot invariance)
    """

    d_batch: int
    d_seq: int
    d_feat: int
    scale_basis_cols: tuple[int, ...]
    name: str = ""

    @property
    def batch_mask(self) -> int:
        return (1 << self.d_batch) - 1

    @property
    def seq_mask(self) -> int:
        return ((1 << self.d_seq) - 1) << self.d_batch

    @property
    def feat_mask(self) -> int:
        return ((1 << self.d_feat) - 1) << (self.d_batch + self.d_seq)

    def pi_batch(self) -> tuple[int, ...]:
        m = self.batch_mask
        return f2_rref_basis([v & m for v in self.scale_basis_cols if (v & m) != 0])

    def pi_seq(self) -> tuple[int, ...]:
        m = self.seq_mask
        return f2_rref_basis([(v & m) >> self.d_batch for v in self.scale_basis_cols if (v & m) != 0])

    def pi_feat(self) -> tuple[int, ...]:
        m = self.feat_mask
        shift = self.d_batch + self.d_seq
        return f2_rref_basis([(v & m) >> shift for v in self.scale_basis_cols if (v & m) != 0])

    def is_batch_invariant(self) -> bool:
        m = self.batch_mask
        return all((v & m) == 0 for v in self.scale_basis_cols)

    def is_seq_invariant(self) -> bool:
        m = self.seq_mask
        return all((v & m) == 0 for v in self.scale_basis_cols)

    def check_invariance(self) -> dict[str, bool]:
        b_inv = self.is_batch_invariant()
        s_inv = self.is_seq_invariant()
        return {
            "batch_invariant": b_inv,
            "seq_invariant": s_inv,
            "verify_slot_invariant": s_inv,
            "fully_token_independent": b_inv and s_inv,
        }

    @classmethod
    def mxfp8_1x32_row_strip(cls, d_batch: int = 4, d_seq: int = 8, d_feat: int = 7) -> ScaleScope:
        shift = d_batch + d_seq
        basis = tuple(1 << (shift + i) for i in range(5))  # 32 = 2^5 feature elements
        return cls(d_batch, d_seq, d_feat, basis, name="MXFP8_1x32_RowStrip")

    @classmethod
    def mxfp8_32x32_square(
        cls,
        d_batch: int = 4,
        d_seq: int = 8,
        d_feat: int = 7,
        pack_batch_in_rows: bool = True,
    ) -> ScaleScope:
        """
        32x32 square activation block scale: reduces 5 row bits + 5 feature bits.
        When verify slots (l_q = 1 vs k+1) or sequence tokens share a 32-row tile,
        row bits include C_seq; when ragged requests co-batch in a 32-row tile, row bits
        also project onto C_batch.
        """
        row_bits: list[int] = []
        if pack_batch_in_rows:
            # Say 3 seq bits (8 verify slots) + 2 batch bits = 32 rows per block
            n_seq_in_tile = min(3, d_seq)
            n_batch_in_tile = min(5 - n_seq_in_tile, d_batch)
            row_bits.extend(1 << i for i in range(n_batch_in_tile))
            row_bits.extend(1 << (d_batch + j) for j in range(n_seq_in_tile))
        else:
            row_bits.extend(1 << (d_batch + j) for j in range(min(5, d_seq)))
        shift = d_batch + d_seq
        feat_bits = [1 << (shift + i) for i in range(min(5, d_feat))]
        return cls(d_batch, d_seq, d_feat, tuple(row_bits + feat_bits), name="MXFP8_32x32_Square")

    @classmethod
    def nvfp4_1x16_row_strip(cls, d_batch: int = 4, d_seq: int = 8, d_feat: int = 7) -> ScaleScope:
        shift = d_batch + d_seq
        basis = tuple(1 << (shift + i) for i in range(4))  # 16 = 2^4 feature elements
        return cls(d_batch, d_seq, d_feat, basis, name="NVFP4_1x16_RowStrip")


# ---------------------------------------------------------------------------
# 3. Canonical Shuffle Synthesizer & Realistic Triton BLOCK_M={16,64,128} Layouts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ShuffleExchangeStep:
    """
    A single warp shuffle or SMEM exchange step moving a Reg reduction axis across
    Thr (via __shfl_xor_sync) or Wrp (via SMEM), either as a 1-bit predicated swap
    or an unconditional half-register shear (`is_shear=True` on `r_j == 1`).
    """

    mechanism: Literal["xor_shuffle", "smem_warp_exchange"]
    reg_red_bit: int          # Index within reduction-Reg bits [0 .. d_reg_red - 1] (<0 for post-reg Thr<->Wrp swap)
    peer_level: Literal["Thr", "Wrp"]
    peer_hw_bit: int          # Predicate bit index within Thr [0..4] or Wrp (-1 when is_shear=True)
    lane_xor_mask: int        # Legacy mask: thr_xor_mask for xor_shuffle / post-reg swap, warp_xor_mask if thr_xor_mask==0
    vector_width_elems: int   # 2^{|V|}: number of registers moved together per round
    is_shear: bool = False    # True: unconditional half-register shear (r_j == 1 reads warp^warp_xor_mask, lane^thr_xor_mask)
    thr_xor_mask: int = 0     # Physical Thr lane XOR mask in [0..31]
    warp_xor_mask: int = 0    # Physical Wrp XOR mask


@dataclass(frozen=True)
class CanonicalShufflePlan:
    """
    Synthesized minimal conversion + reduction schedule transforming sched_src's
    accumulator distribution into sched_target's exact reduction flag coset across all GL_d(F2).
    """

    src_name: str
    target_name: str
    already_equivalent: bool
    M_transition_cols: tuple[int, ...]        # C_target^{-1} C_src in GL_d(F2)
    borel_factor_U_cols: tuple[int, ...]      # Absorbed Borel factor U in U_d(F2) (free!)
    exchange_steps: tuple[ShuffleExchangeStep, ...]
    reg_perm_indices: tuple[int, ...] = ()    # Compile-time post-exchange register permutation (0 SASS ops)
    post_reg_thr_xor_masks: tuple[int, ...] = ()
    post_thr_wrp_xor_masks: tuple[int, ...] = ()
    synthesis_time_us: float = 0.0
    pre_reg_perm_indices: tuple[int, ...] = ()   # Compile-time pre-exchange register relabeling (0 SASS ops)
    post_reg_tw_perm_indices: tuple[int, ...] = ()  # Optional 1-barrier scalar (Thr, Wrp) SMEM permutation

    @property
    def num_xor_shuffles_pre_reduce(self) -> int:
        return sum(1 for s in self.exchange_steps if s.mechanism == "xor_shuffle")

    @property
    def num_smem_exchanges_pre_reduce(self) -> int:
        return sum(1 for s in self.exchange_steps if s.mechanism == "smem_warp_exchange" and s.reg_red_bit >= 0)


def make_triton_mma_reduce_schedule(
    block_m: Literal[16, 64, 128],
    block_n: int = 64,
    num_warps: int = 4,
    mma_version: Literal["mmav2_m16n8", "wgmma_m64n64", "blocked_1x4"] = "mmav2_m16n8",
    smem_swizzle_bits: int = 0,
    reg_combinator: CombinatorKind = "Butterfly",
) -> TypedReductionSchedule:
    """
    Construct exact F2 LinearLayout + TypedReductionSchedule for upstream Triton's
    [BLOCK_M, BLOCK_N] -> [BLOCK_M] row reduction (`tl.sum(acc, axis=1)`) across
    BLOCK_M in {16, 64, 128}.

    Models NVIDIA PTX `mma.sync.aligned.m16n8k16` (MMAv2), Hopper `wgmma.mma_async`
    (MMAv3), and Triton `BlockedEncodingAttr`:
      - Base m16n8 atom per warp (32 threads = t0..t4):
        r0 -> n0, r1 -> m3; t0 -> n1, t1 -> n2, t2 -> m0, t3 -> m1, t4 -> m2.
      - For BLOCK_M = 16, num_warps = 4: warpsPerCTA = [1, 4], so w0 -> n3, w1 -> n4,
        and r2 -> n5! Thus `tt.reduce` (Reg -> Thr -> Wrp) evaluates flag:
            (n0, n5 | n1, n2 | n3, n4).
      - For BLOCK_M = 64, num_warps = 4: warpsPerCTA = [4, 1], so w0 -> m4, w1 -> m5,
        and Reg holds (n0, n3, n4, n5)! Thus `tt.reduce` evaluates flag:
            (n0, n3, n4, n5 | n1, n2).
      - For BLOCK_M = 128, num_warps = 4:
        In `mmav2_m16n8` (`warpsPerCTA = [4, 1]`), row bit `m6` resides in `Reg` alongside
        `n3..n_{d_n-1}`, matching `BLOCK_M = 64`'s reduction coset while diverging from
        `BLOCK_M = 16`; in `wgmma_m64n64` (`warpsPerCTA = [4, 1]`), `Reg` packs `(n0, n1, n4..)`
        with `Thr` holding `(n2, n3)`; and in `blocked_1x4`, `threadsPerWarp` shifts across
        all three `{16, 64, 128}` tile heights so every `BLOCK_M` lands in a distinct coset.
    """
    if block_n & (block_n - 1) != 0 or block_n < 16:
        raise ValueError("block_n must be a power of 2 >= 16")
    if num_warps != 4:
        raise ValueError("This constructor models 4-warp CTAs (d_Wrp = 2)")

    d_m = block_m.bit_length() - 1      # 4, 6, or 7
    d_n = block_n.bit_length() - 1      # e.g. 6 for BLOCK_N=64
    d_thr = 5                           # 32 threads/warp
    d_wrp = 2                           # 4 warps/CTA
    d_reg = (d_m + d_n) - (d_thr + d_wrp)

    hw_dims = {"Reg": d_reg, "Thr": d_thr, "Wrp": d_wrp, "CTA_K": 0, "Iter_K": 0}
    L_out_cols: list[int] = [0] * (d_reg + d_thr + d_wrp)
    L_red_cols: list[int] = [0] * (d_reg + d_thr + d_wrp)

    reg_red_axes: list[int] = []
    thr_red_axes: list[int] = []
    wrp_red_axes: list[int] = []

    def set_out(lvl: str, bit: int, m_bit: int) -> None:
        idx = bit if lvl == "Reg" else (d_reg + bit if lvl == "Thr" else d_reg + d_thr + bit)
        L_out_cols[idx] = 1 << m_bit

    def set_red(lvl: str, bit: int, n_bit: int) -> None:
        idx = bit if lvl == "Reg" else (d_reg + bit if lvl == "Thr" else d_reg + d_thr + bit)
        L_red_cols[idx] = 1 << n_bit
        if lvl == "Reg":
            reg_red_axes.append(1 << idx)
        elif lvl == "Thr":
            thr_red_axes.append(1 << idx)
        elif lvl == "Wrp":
            wrp_red_axes.append(1 << idx)

    if mma_version == "mmav2_m16n8":
        # Base PTX mma.m16n8 fragment: r0->n0, r1->m3, t0->n1, t1->n2, t2->m0, t3->m1, t4->m2
        set_red("Reg", 0, 0)
        set_out("Reg", 1, 3)
        set_red("Thr", 0, 1)
        set_red("Thr", 1, 2)
        set_out("Thr", 2, 0)
        set_out("Thr", 3, 1)
        set_out("Thr", 4, 2)

        if block_m == 16:
            # warpsPerCTA = [1, 4]: warps split N (n3, n4); remaining N bits in Reg
            set_red("Wrp", 0, 3)
            set_red("Wrp", 1, 4)
            r_ptr = 2
            for nb in range(5, d_n):
                set_red("Reg", r_ptr, nb)
                r_ptr += 1
        elif block_m == 64:
            # warpsPerCTA = [4, 1]: warps split M (m4, m5); remaining N bits n3..n_{d_n-1} in Reg
            set_out("Wrp", 0, 4)
            set_out("Wrp", 1, 5)
            r_ptr = 2
            for nb in range(3, d_n):
                set_red("Reg", r_ptr, nb)
                r_ptr += 1
        elif block_m == 128:
            # warpsPerCTA = [4, 1] on MMAv2: m6 occupies Reg 2 and N-tiles shift to Reg 3..d_reg-1,
            # preserving the N-reduction flag (n0, n3, n4, n5 | n1, n2) of BLOCK_M=64 while
            # diverging from BLOCK_M=16 (whereas blocked_1x4 separates all three of {16, 64, 128}).
            set_out("Wrp", 0, 4)
            set_out("Wrp", 1, 5)
            set_out("Reg", 2, 6)
            r_ptr = 3
            for nb in range(3, d_n):
                set_red("Reg", r_ptr, nb)
                r_ptr += 1

    elif mma_version == "wgmma_m64n64":
        if block_m < 64:
            raise ValueError("Hopper wgmma.m64 requires BLOCK_M >= 64")
        # Hopper wgmma m64n64: 4 warps form 1 warpgroup covering M=64 (w0->m4, w1->m5),
        # r0->n0, r1->n1 (2 contiguous fp32 regs per core step!), t0->n2, t1->n3, t2..t4->m0..m2, r2->m3
        set_red("Reg", 0, 0)
        set_red("Reg", 1, 1)
        set_out("Reg", 2, 3)
        set_red("Thr", 0, 2)
        set_red("Thr", 1, 3)
        set_out("Thr", 2, 0)
        set_out("Thr", 3, 1)
        set_out("Thr", 4, 2)
        set_out("Wrp", 0, 4)
        set_out("Wrp", 1, 5)
        r_ptr = 3
        for mb in range(6, d_m):
            set_out("Reg", r_ptr, mb)
            r_ptr += 1
        for nb in range(4, d_n):
            set_red("Reg", r_ptr, nb)
            r_ptr += 1

    elif mma_version == "blocked_1x4":
        # Triton BlockedEncodingAttr where threadsPerWarp shifts with BLOCK_M (warpsPerCTA=[4, 1]):
        # BLOCK_M=16: threadsPerWarp=[4, 8] (3 Thr N-bits, 4*4=16 rows)
        #   m0,m1 <- t3,t4; m2,m3 <- w0,w1; n0,n1 <- r0,r1; n2,n3,n4 <- t0,t1,t2; n5.. <- r2..
        # BLOCK_M=64: threadsPerWarp=[8, 4] (2 Thr N-bits), warpsPerCTA=[4, 1]
        #   n0,n1 <- r0,r1; n2,n3 <- t0,t1; n4,n5.. <- r3..
        # BLOCK_M=128: threadsPerWarp=[16, 2] (1 Thr N-bit), warpsPerCTA=[4, 1]
        #   n0,n1 <- r0,r1; n2 <- t0; n3,n4,n5.. <- r4..
        set_red("Reg", 0, 0)
        set_red("Reg", 1, 1)
        if block_m == 16:
            set_red("Thr", 0, 2)
            set_red("Thr", 1, 3)
            set_red("Thr", 2, 4)
            set_out("Thr", 3, 0)
            set_out("Thr", 4, 1)
            set_out("Wrp", 0, 2)
            set_out("Wrp", 1, 3)
            r_ptr = 2
            for nb in range(5, d_n):
                set_red("Reg", r_ptr, nb)
                r_ptr += 1
        elif block_m == 64:
            set_red("Thr", 0, 2)
            set_red("Thr", 1, 3)
            set_out("Thr", 2, 0)
            set_out("Thr", 3, 1)
            set_out("Thr", 4, 2)
            set_out("Wrp", 0, 3)
            set_out("Wrp", 1, 4)
            set_out("Reg", 2, 5)
            r_ptr = 3
            for nb in range(4, d_n):
                set_red("Reg", r_ptr, nb)
                r_ptr += 1
        elif block_m == 128:
            set_red("Thr", 0, 2)
            set_out("Thr", 1, 0)
            set_out("Thr", 2, 1)
            set_out("Thr", 3, 2)
            set_out("Thr", 4, 3)
            set_out("Wrp", 0, 4)
            set_out("Wrp", 1, 5)
            set_out("Reg", 2, 6)
            r_ptr = 3
            for nb in range(3, d_n):
                set_red("Reg", r_ptr, nb)
                r_ptr += 1
    else:
        raise ValueError(f"Unknown mma_version {mma_version}")

    # Optional SMEM bank-conflict XOR swizzle: XOR low `smem_swizzle_bits` of M into N!
    if smem_swizzle_bits > 0:
        for idx in range(len(L_out_cols)):
            m_mask = L_out_cols[idx]
            swiz = m_mask & ((1 << smem_swizzle_bits) - 1)
            L_red_cols[idx] ^= swiz

    layout = LinearLayout(
        hw_dims=hw_dims,
        d_out=d_m,
        d_red=d_n,
        L_out_cols=tuple(L_out_cols),
        L_red_cols=tuple(L_red_cols),
    )

    stages: list[ReductionStage] = []
    if reg_red_axes:
        stages.append(ReductionStage(reg_combinator, tuple(reg_red_axes)))
    if thr_red_axes:
        stages.append(ReductionStage("Butterfly", tuple(thr_red_axes)))
    if wrp_red_axes:
        stages.append(ReductionStage("Butterfly", tuple(wrp_red_axes)))

    return TypedReductionSchedule(
        layout=layout,
        stages=stages,
        name=f"{mma_version}_BM{block_m}_BN{block_n}_W{num_warps}_swiz{smem_swizzle_bits}",
    )


def synthesize_canonical_shuffle(
    sched_src: TypedReductionSchedule,
    sched_target: TypedReductionSchedule,
) -> CanonicalShufflePlan:
    """
    Synthesize a minimal pre-reduction exchange + register permutation + warp xor_shuffle
    plan so `sched_src` evaluates the EXACT reduction flag coset of `sched_target`.

    Algorithm (O(d^3) bit-operations, <15 us in Python):
      1. Solve C_target @ M = C_src over F2. If check_schedule_equivalence(sched_src, sched_target)
         already holds, emit 0 shuffles and identity register order.
      2. Partition sched_src's hardware reduction axes into (Reg_red, Thr_red, Wrp_red) of
         dimensions (d_R, d_T, d_W), total d = d_R + d_T + d_W.
      3. Target complete flag requires:
           - First d_R reduction steps span W_R^* = span(c^*_1, ..., c^*_{d_R})
           - Next d_T reduction steps (modulo W_R^*) span W_{R+T}^* = span(c^*_1, ..., c^*_{d_R+d_T})
           - Remaining d_W reduction steps complete W^*.
      4. Maximize subspace retention W_R^{src} cap W_R^* (zero-cost register retention!):
         only k_swap = d_R - dim(W_R^{src} cap W_R^*) basis vectors in Reg_red are exchanged
         with Thr_red (via vectorized __shfl_xor_sync) or Wrp_red (via SMEM).
      5. Inside the updated Reg_red subspace (which now equals W_R^*), solve the exact
         register index permutation P_Reg in GL_{d_R}(F2) modulo U_{d_R}(F2) so the in-thread
         butterfly matches Fl(W_R^*), and solve Thr / Wrp xor_shuffle masks for the quotient flags!
    """
    t0 = time.perf_counter()

    if len(sched_src._compiled) != 1 or len(sched_target._compiled) != 1:
        # Support pure Butterfly schedules (which coalesce to 1 _CompiledStage)
        raise ValueError(
            "synthesize_canonical_shuffle expects Butterfly reduction schedules "
            "(adjacent Reg/Thr/Wrp Butterfly stages coalesce into one complete flag)"
        )

    st_src = sched_src._compiled[0]
    st_tgt = sched_target._compiled[0]
    if st_src.kappa != "Butterfly" or st_tgt.kappa != "Butterfly":
        raise ValueError("synthesize_canonical_shuffle targets Butterfly flag cosets")

    C_src = st_src.C_cols
    C_tgt = st_tgt.C_cols
    d = st_src.d_s

    # Solve C_tgt @ M = C_src  =>  M = C_tgt^{-1} C_src
    M_cols = f2_solve_transition(C_tgt, C_src)
    if M_cols is None:
        raise ValueError("sched_src and sched_target do not span the same logical reduction space")

    # Classify sched_src's raw hardware reduction axes by level (Reg, Thr, Wrp)
    lay = sched_src.layout
    reg_lo, reg_hi = lay.level_offsets["Reg"]
    thr_lo, thr_hi = lay.level_offsets["Thr"]
    wrp_lo, wrp_hi = lay.level_offsets["Wrp"]

    reg_hw: list[int] = []
    thr_hw: list[int] = []
    wrp_hw: list[int] = []
    for raw_st in sched_src.raw_stages:
        for b_vec in raw_st.hw_basis:
            bit_idx = b_vec.bit_length() - 1
            if reg_lo <= bit_idx < reg_hi:
                reg_hw.append(bit_idx - reg_lo)
            elif thr_lo <= bit_idx < thr_hi:
                thr_hw.append(bit_idx - thr_lo)
            elif wrp_lo <= bit_idx < wrp_hi:
                wrp_hw.append(bit_idx - wrp_lo)
            else:
                raise ValueError("Unsupported reduction level in shuffle synthesizer")

    d_R = len(reg_hw)
    d_T = len(thr_hw)
    d_W = len(wrp_hw)
    n_reg_elems = 1 << d_R

    # Fast path: already in the exact same Borel flag coset!
    ident_reg_perm = tuple(range(n_reg_elems))
    if is_unit_upper_triangular_f2(M_cols):
        dt_us = (time.perf_counter() - t0) * 1e6
        return CanonicalShufflePlan(
            src_name=sched_src.name,
            target_name=sched_target.name,
            already_equivalent=True,
            M_transition_cols=M_cols,
            borel_factor_U_cols=M_cols,
            exchange_steps=(),
            reg_perm_indices=ident_reg_perm,
            post_reg_thr_xor_masks=tuple(1 << b for b in thr_hw),
            post_thr_wrp_xor_masks=tuple(1 << b for b in wrp_hw),
            synthesis_time_us=dt_us,
            pre_reg_perm_indices=ident_reg_perm,
            post_reg_tw_perm_indices=(),
        )

    # Work in target flag coordinates: each vector v in C_red is represented in C_tgt basis!
    # In C_tgt coordinates, C_tgt is I_d = (e_0, ..., e_{d-1}), and C_src IS M_cols!
    cur_reg_cols = list(M_cols[:d_R])
    cur_thr_cols = list(M_cols[d_R : d_R + d_T])
    cur_wrp_cols = list(M_cols[d_R + d_T :])
    thr_hw_vecs = [1 << b for b in thr_hw]
    wrp_hw_vecs = [1 << b for b in wrp_hw]

    # Target subspace masks in C_tgt coordinates:
    # W_R^* = span(e_0 .. e_{d_R - 1})  => bits >= d_R must be 0!
    # W_{R+T}^* = span(e_0 .. e_{d_R + d_T - 1}) => bits >= d_R + d_T must be 0!
    exchange_steps: list[ShuffleExchangeStep] = []

    # Step A: Partition Reg vs Thr/Wrp columns so Reg spans W_R^* in exact minimum
    # k_reg = d_R - dim(W_R^{src} cap W_R^*) exchanges across ALL M in GL_d(F2).
    # Track compile-time pre-exchange register basis transform G_pre in GL_{d_R}(F2) (0 SASS ops).
    reg_mat = list(cur_reg_cols)
    G_pre = [1 << j for j in range(d_R)]
    g_pre_mutated = False

    # Eliminate high bits (bits >= d_R) across reg_mat columns so maximal intersection has high bits == 0
    used_cols: set[int] = set()
    for bit in range(d - 1, d_R - 1, -1):
        piv = None
        for j in range(d_R):
            if j not in used_cols and ((reg_mat[j] >> bit) & 1):
                piv = j
                break
        if piv is not None:
            used_cols.add(piv)
            for j in range(d_R):
                if j != piv and ((reg_mat[j] >> bit) & 1):
                    reg_mat[j] ^= reg_mat[piv]
                    G_pre[j] ^= G_pre[piv]
                    g_pre_mutated = True

    # Columns j not in used_cols have (reg_mat[j] >> d_R) == 0 -> they ALREADY lie in W_R^*!
    keep_in_reg = [j for j in range(d_R) if j not in used_cols]
    evict_from_reg = [j for j in range(d_R) if j in used_cols]
    kept_vecs = [reg_mat[j] for j in keep_in_reg]
    vector_width = 1 << len(keep_in_reg)

    for idx_step in range(len(evict_from_reg)):
        ev_j = evict_from_reg[idx_step]
        # Fast path: check single coordinate-aligned Thr or Wrp axis lying directly in W_R^*
        pure_hit: tuple[Literal["Thr", "Wrp"], int, int] | None = None
        for idx_t, p_col in enumerate(cur_thr_cols):
            if (p_col >> d_R) == 0 and f2_rank([*kept_vecs, p_col]) > len(kept_vecs):
                pure_hit = ("Thr", idx_t, p_col)
                break
        if pure_hit is None:
            for idx_w, p_col in enumerate(cur_wrp_cols):
                if (p_col >> d_R) == 0 and f2_rank([*kept_vecs, p_col]) > len(kept_vecs):
                    pure_hit = ("Wrp", idx_w, p_col)
                    break

        if pure_hit is not None:
            p_lvl, p_slot, p_col = pure_hit
            old_reg_col = reg_mat[ev_j]
            reg_mat[ev_j] = p_col
            kept_vecs.append(p_col)
            if p_lvl == "Thr":
                cur_thr_cols[p_slot] = old_reg_col
                hw_bit = thr_hw[p_slot]
                t_mask = 1 << hw_bit
                exchange_steps.append(
                    ShuffleExchangeStep(
                        mechanism="xor_shuffle",
                        reg_red_bit=ev_j,
                        peer_level="Thr",
                        peer_hw_bit=hw_bit,
                        lane_xor_mask=t_mask,
                        vector_width_elems=vector_width,
                        is_shear=False,
                        thr_xor_mask=t_mask,
                        warp_xor_mask=0,
                    )
                )
            else:
                cur_wrp_cols[p_slot] = old_reg_col
                hw_bit = wrp_hw[p_slot]
                w_mask = 1 << hw_bit
                exchange_steps.append(
                    ShuffleExchangeStep(
                        mechanism="smem_warp_exchange",
                        reg_red_bit=ev_j,
                        peer_level="Wrp",
                        peer_hw_bit=hw_bit,
                        lane_xor_mask=w_mask,
                        vector_width_elems=vector_width,
                        is_shear=False,
                        thr_xor_mask=0,
                        warp_xor_mask=w_mask,
                    )
                )
            continue

        # General GL_d(F2) composite-mask path: pick next target basis vector in W_R^* \ span(kept_vecs)
        w_target = 0
        for e_bit in range(d_R):
            cand_v = 1 << e_bit
            if f2_rank([*kept_vecs, cand_v]) > len(kept_vecs):
                w_target = cand_v
                break
        rem_evict = evict_from_reg[idx_step:]
        cur_all = kept_vecs + [reg_mat[j] for j in rem_evict] + cur_thr_cols + cur_wrp_cols
        pivs = _f2_augmented_rref(cur_all, require_independent=True)
        assert pivs is not None
        solved = _f2_solve_many_in_pivots(pivs, [w_target])
        assert solved is not None
        coeff = solved[0]
        n_kept = len(kept_vecs)
        n_rem = len(rem_evict)
        c_kept = coeff & ((1 << n_kept) - 1)
        c_rem = (coeff >> n_kept) & ((1 << n_rem) - 1)
        c_thr = (coeff >> (n_kept + n_rem)) & ((1 << d_T) - 1)
        c_wrp = (coeff >> (n_kept + n_rem + d_T)) & ((1 << d_W) - 1)
        w_clean = w_target ^ f2_matvec(kept_vecs, c_kept)
        t_mask = f2_matvec(thr_hw_vecs, c_thr)
        w_mask = f2_matvec(wrp_hw_vecs, c_wrp)

        if c_rem != 0:
            # Hoist in-register column XOR among untouched rem_evict columns into G_pre (0 SASS ops),
            # then execute ONE unconditional half-register shear on r_{ev_j} == 1!
            b_rem = (c_rem & -c_rem).bit_length() - 1
            ev_j = rem_evict[b_rem]
            for o_bit in range(n_rem):
                if o_bit != b_rem and ((c_rem >> o_bit) & 1):
                    reg_mat[ev_j] ^= reg_mat[rem_evict[o_bit]]
                    G_pre[ev_j] ^= G_pre[rem_evict[o_bit]]
                    g_pre_mutated = True
            pos = evict_from_reg.index(ev_j)
            evict_from_reg[idx_step], evict_from_reg[pos] = evict_from_reg[pos], evict_from_reg[idx_step]
            reg_mat[ev_j] ^= f2_matvec(cur_thr_cols, c_thr) ^ f2_matvec(cur_wrp_cols, c_wrp)
            kept_vecs.append(w_clean)
            if c_wrp == 0:
                exchange_steps.append(
                    ShuffleExchangeStep(
                        mechanism="xor_shuffle",
                        reg_red_bit=ev_j,
                        peer_level="Thr",
                        peer_hw_bit=-1,
                        lane_xor_mask=t_mask,
                        vector_width_elems=vector_width,
                        is_shear=True,
                        thr_xor_mask=t_mask,
                        warp_xor_mask=0,
                    )
                )
            else:
                exchange_steps.append(
                    ShuffleExchangeStep(
                        mechanism="smem_warp_exchange",
                        reg_red_bit=ev_j,
                        peer_level="Wrp",
                        peer_hw_bit=-1,
                        lane_xor_mask=w_mask if t_mask == 0 else t_mask,
                        vector_width_elems=vector_width,
                        is_shear=True,
                        thr_xor_mask=t_mask,
                        warp_xor_mask=w_mask,
                    )
                )
        else:
            old_reg_col = reg_mat[ev_j]
            reg_mat[ev_j] = w_clean
            kept_vecs.append(w_clean)
            if c_wrp == 0:
                b_t = (c_thr & -c_thr).bit_length() - 1
                hw_bit = thr_hw[b_t]
                cur_thr_cols[b_t] ^= old_reg_col ^ w_clean
                exchange_steps.append(
                    ShuffleExchangeStep(
                        mechanism="xor_shuffle",
                        reg_red_bit=ev_j,
                        peer_level="Thr",
                        peer_hw_bit=hw_bit,
                        lane_xor_mask=t_mask,
                        vector_width_elems=vector_width,
                        is_shear=False,
                        thr_xor_mask=t_mask,
                        warp_xor_mask=0,
                    )
                )
            else:
                b_w = (c_wrp & -c_wrp).bit_length() - 1
                hw_bit = wrp_hw[b_w]
                cur_wrp_cols[b_w] ^= old_reg_col ^ w_clean
                exchange_steps.append(
                    ShuffleExchangeStep(
                        mechanism="smem_warp_exchange",
                        reg_red_bit=ev_j,
                        peer_level="Wrp",
                        peer_hw_bit=hw_bit,
                        lane_xor_mask=w_mask if t_mask == 0 else t_mask,
                        vector_width_elems=vector_width,
                        is_shear=False,
                        thr_xor_mask=t_mask,
                        warp_xor_mask=w_mask,
                    )
                )

    # Step B: Compile-time pre- and post-exchange register permutations (0 SASS ops)
    pre_reg_perm = (
        tuple(f2_matvec(G_pre, r_idx) for r_idx in range(n_reg_elems)) if g_pre_mutated else ident_reg_perm
    )
    P_post = f2_invert(reg_mat) if d_R > 0 else ()
    reg_perm_indices = tuple(f2_matvec(P_post, r_idx) for r_idx in range(n_reg_elems))

    # Step C: Align quotient flag W_{R+T}^* / W_R^* across Thr and Wrp
    post_tw_perm: tuple[int, ...] = ()
    if any((c >> (d_R + d_T)) != 0 for c in cur_thr_cols):
        # Try 1-to-1 coordinate-aligned Thr<->Wrp swaps first (fast path for BLOCK_M=16 MMAv2)
        trial_thr = list(cur_thr_cols)
        trial_wrp = list(cur_wrp_cols)
        trial_steps: list[ShuffleExchangeStep] = []
        for t_slot in range(d_T):
            if (trial_thr[t_slot] >> (d_R + d_T)) != 0:
                other_tq = [
                    (trial_thr[i] >> d_R) & ((1 << d_T) - 1)
                    for i in range(d_T)
                    if i != t_slot and (trial_thr[i] >> (d_R + d_T)) == 0
                ]
                for w_slot in range(d_W):
                    cand_w = trial_wrp[w_slot]
                    if (cand_w >> (d_R + d_T)) == 0:
                        wq = (cand_w >> d_R) & ((1 << d_T) - 1)
                        if f2_rank([*other_tq, wq]) > len(other_tq):
                            trial_thr[t_slot], trial_wrp[w_slot] = cand_w, trial_thr[t_slot]
                            t_mask = 1 << thr_hw[t_slot]
                            w_mask = 1 << wrp_hw[w_slot]
                            trial_steps.append(
                                ShuffleExchangeStep(
                                    mechanism="smem_warp_exchange",
                                    reg_red_bit=-1 - t_slot,
                                    peer_level="Wrp",
                                    peer_hw_bit=wrp_hw[w_slot],
                                    lane_xor_mask=t_mask,
                                    vector_width_elems=1,
                                    is_shear=False,
                                    thr_xor_mask=t_mask,
                                    warp_xor_mask=w_mask,
                                )
                            )
                            break

        trial_tq = [(c >> d_R) & ((1 << d_T) - 1) for c in trial_thr]
        if all((c >> (d_R + d_T)) == 0 for c in trial_thr) and f2_rank(trial_tq) == d_T:
            cur_thr_cols = trial_thr
            cur_wrp_cols = trial_wrp
            exchange_steps.extend(trial_steps)
            P_T = f2_invert(trial_tq) if d_T > 0 else ()
            post_thr_masks = tuple(f2_matvec(thr_hw_vecs, col) for col in P_T)
            wrp_quot = [(col >> (d_R + d_T)) & ((1 << d_W) - 1) for col in cur_wrp_cols]
            P_W = f2_invert(wrp_quot) if d_W > 0 else ()
            post_wrp_masks = tuple(f2_matvec(wrp_hw_vecs, col) for col in P_W)
        else:
            # General mixed Thr/Wrp quotient: 1-barrier scalar SMEM permutation P_TW = tw_cols^{-1}
            tw_cols = [(c >> d_R) & ((1 << (d_T + d_W)) - 1) for c in (cur_thr_cols + cur_wrp_cols)]
            P_TW = f2_invert(tw_cols)
            post_tw_perm = tuple(f2_matvec(P_TW, idx) for idx in range(1 << (d_T + d_W)))
            post_thr_masks = tuple(1 << b for b in thr_hw)
            post_wrp_masks = tuple(1 << b for b in wrp_hw)
    else:
        thr_quot = [(col >> d_R) & ((1 << d_T) - 1) for col in cur_thr_cols]
        P_T = f2_invert(thr_quot) if d_T > 0 else ()
        post_thr_masks = tuple(f2_matvec(thr_hw_vecs, col) for col in P_T)
        wrp_quot = [(col >> (d_R + d_T)) & ((1 << d_W) - 1) for col in cur_wrp_cols]
        P_W = f2_invert(wrp_quot) if d_W > 0 else ()
        post_wrp_masks = tuple(f2_matvec(wrp_hw_vecs, col) for col in P_W)

    U_ident = tuple(1 << j for j in range(d))
    dt_us = (time.perf_counter() - t0) * 1e6

    return CanonicalShufflePlan(
        src_name=sched_src.name,
        target_name=sched_target.name,
        already_equivalent=False,
        M_transition_cols=M_cols,
        borel_factor_U_cols=U_ident,
        exchange_steps=tuple(exchange_steps),
        reg_perm_indices=reg_perm_indices,
        post_reg_thr_xor_masks=post_thr_masks,
        post_thr_wrp_xor_masks=post_wrp_masks,
        synthesis_time_us=dt_us,
        pre_reg_perm_indices=pre_reg_perm,
        post_reg_tw_perm_indices=post_tw_perm,
    )


def eval_canonical_shuffle_plan_f32(
    plan: CanonicalShufflePlan,
    sched_src: TypedReductionSchedule,
    x_logical: np.ndarray | Sequence[float],
    row_y: int = 0,
) -> np.float32:
    """
    Execute a synthesized `CanonicalShufflePlan` on physical IEEE-754 float32 hardware
    registers, warp XOR shuffles, and shared-memory warp exchanges for output row `row_y`.
    """
    arr = np.asarray(x_logical, dtype=np.float32)
    lay = sched_src.layout
    reg_lo, reg_hi = lay.level_offsets["Reg"]
    thr_lo, thr_hi = lay.level_offsets["Thr"]
    wrp_lo, wrp_hi = lay.level_offsets["Wrp"]
    dim_thr = thr_hi - thr_lo
    dim_wrp = wrp_hi - wrp_lo

    reg_vecs: list[int] = []
    thr_vecs: list[int] = []
    wrp_vecs: list[int] = []
    thr_hw: list[int] = []
    wrp_hw: list[int] = []
    for raw_st in sched_src.raw_stages:
        for b_vec in raw_st.hw_basis:
            bit_idx = b_vec.bit_length() - 1
            if reg_lo <= bit_idx < reg_hi:
                reg_vecs.append(b_vec)
            elif thr_lo <= bit_idx < thr_hi:
                thr_vecs.append(b_vec)
                thr_hw.append(bit_idx - thr_lo)
            elif wrp_lo <= bit_idx < wrp_hi:
                wrp_vecs.append(b_vec)
                wrp_hw.append(bit_idx - wrp_lo)
            else:
                raise ValueError("Unsupported reduction level in shuffle plan evaluator")

    d_R, d_T, d_W = len(reg_vecs), len(thr_vecs), len(wrp_vecs)
    h_base = f2_matvec(sched_src.h_out_cols, row_y)

    # Map physical Thr/Wrp masks on the full warp/CTA down to compact [0..2^{d_T}-1] / [0..2^{d_W}-1] fiber indices
    def compact_mask(phys_mask: int, hw_bits: list[int]) -> int:
        out_m = 0
        for slot_i, hb in enumerate(hw_bits):
            if (phys_mask >> hb) & 1:
                out_m |= 1 << slot_i
        return out_m

    state = np.empty((1 << d_W, 1 << d_T, 1 << d_R), dtype=np.float32)
    for w_idx in range(1 << d_W):
        hw_w = h_base ^ f2_matvec(wrp_vecs, w_idx)
        for t_idx in range(1 << d_T):
            hw_wt = hw_w ^ f2_matvec(thr_vecs, t_idx)
            for r_idx in range(1 << d_R):
                h_addr = hw_wt ^ f2_matvec(reg_vecs, r_idx)
                state[w_idx, t_idx, r_idx] = arr[lay.eval_red(h_addr)]

    if plan.pre_reg_perm_indices:
        state = state[:, :, plan.pre_reg_perm_indices].copy()

    for step in plan.exchange_steps:
        if step.reg_red_bit < 0:
            continue
        rb = step.reg_red_bit
        tm = compact_mask(step.thr_xor_mask, thr_hw)
        wm = compact_mask(step.warp_xor_mask, wrp_hw)
        nxt = state.copy()
        if step.is_shear:
            for w_idx in range(1 << d_W):
                for t_idx in range(1 << d_T):
                    for r_idx in range(1 << d_R):
                        if (r_idx >> rb) & 1:
                            nxt[w_idx, t_idx, r_idx] = state[w_idx ^ wm, t_idx ^ tm, r_idx]
        elif step.peer_level == "Thr":
            pred_slot = thr_hw.index(step.peer_hw_bit)
            for w_idx in range(1 << d_W):
                for t_idx in range(1 << d_T):
                    p = (t_idx >> pred_slot) & 1
                    for r_idx in range(1 << d_R):
                        if ((r_idx >> rb) & 1) != p:
                            nxt[w_idx, t_idx, r_idx] = state[w_idx, t_idx ^ tm, r_idx ^ (1 << rb)]
        else:
            pred_slot = wrp_hw.index(step.peer_hw_bit)
            for w_idx in range(1 << d_W):
                p = (w_idx >> pred_slot) & 1
                for t_idx in range(1 << d_T):
                    for r_idx in range(1 << d_R):
                        if ((r_idx >> rb) & 1) != p:
                            nxt[w_idx, t_idx, r_idx] = state[w_idx ^ wm, t_idx ^ tm, r_idx ^ (1 << rb)]
        state = nxt

    if plan.reg_perm_indices:
        state = state[:, :, plan.reg_perm_indices]

    # Pairwise IEEE-754 float32 butterfly inside each thread's registers
    cur_reg = state
    while cur_reg.shape[2] > 1:
        cur_reg = np.float32(cur_reg[:, :, 0::2] + cur_reg[:, :, 1::2])
    thr_red = cur_reg[:, :, 0].copy()

    # Post-register Thr <-> Wrp scalar SMEM exchanges
    if plan.post_reg_tw_perm_indices:
        flat = np.empty(1 << (d_T + d_W), dtype=np.float32)
        for idx_tw, src_tw in enumerate(plan.post_reg_tw_perm_indices):
            flat[idx_tw] = thr_red[src_tw >> d_T, src_tw & ((1 << d_T) - 1)]
        thr_red = flat.reshape((1 << d_W, 1 << d_T))
    else:
        for step in plan.exchange_steps:
            if step.reg_red_bit >= 0:
                continue
            tm = compact_mask(step.thr_xor_mask, thr_hw)
            wm = compact_mask(step.warp_xor_mask, wrp_hw)
            t_pred = thr_hw.index(step.thr_xor_mask.bit_length() - 1)
            w_pred = wrp_hw.index(step.peer_hw_bit)
            nxt_tr = thr_red.copy()
            for w_idx in range(1 << d_W):
                wb = (w_idx >> w_pred) & 1
                for t_idx in range(1 << d_T):
                    tb = (t_idx >> t_pred) & 1
                    if wb != tb:
                        nxt_tr[w_idx, t_idx] = thr_red[w_idx ^ wm, t_idx ^ tm]
            thr_red = nxt_tr

    # Intra-warp butterfly reduction via post_reg_thr_xor_masks
    for phys_tmask in plan.post_reg_thr_xor_masks:
        assert phys_tmask < (1 << max(dim_thr, 1))
        tm = compact_mask(phys_tmask, thr_hw)
        nxt_tr = np.empty_like(thr_red)
        for t_idx in range(1 << d_T):
            nxt_tr[:, t_idx] = np.float32(thr_red[:, t_idx] + thr_red[:, t_idx ^ tm])
        thr_red = nxt_tr

    cur_w = thr_red[:, 0].copy()
    for phys_wmask in plan.post_thr_wrp_xor_masks:
        assert phys_wmask < (1 << max(dim_wrp, 1))
        wm = compact_mask(phys_wmask, wrp_hw)
        nxt_w = np.empty_like(cur_w)
        for w_idx in range(1 << d_W):
            nxt_w[w_idx] = np.float32(cur_w[w_idx] + cur_w[w_idx ^ wm])
        cur_w = nxt_w

    return np.float32(cur_w[0])


# ---------------------------------------------------------------------------
# 4. Exhaustive AGL_d(F2) Enumeration & Bit-Exact IEEE-754 + B200 Oracles
# ---------------------------------------------------------------------------


def raw_bits_tensor(t: torch.Tensor) -> np.ndarray:
    """Extract raw IEEE-754 integer bit patterns (distinguishing +0.0 from -0.0)."""
    if t.dtype == torch.float32:
        return t.detach().cpu().view(torch.uint32).numpy()
    if t.dtype == torch.bfloat16:
        return t.detach().cpu().view(torch.uint16).numpy()
    raise ValueError(f"Unsupported dtype {t.dtype}")


def max_ulp_diff_f32(u1: np.ndarray, u2: np.ndarray) -> float:
    """
    Exact IEEE-754 float32 ULP distance between uint32 raw bit arrays.
    Note: treats +0.0 vs -0.0 sign-bit discrepancy as 1.0 sign-bit ULP when strict_sign_zero=True,
    or reports both raw bit mismatches and ordered float ULP!
    """
    a = u1.astype(np.int64)
    b = u2.astype(np.int64)
    if np.array_equal(a, b):
        return 0.0

    # Map IEEE sign-magnitude uint32 to lexicographic int64 (keeping +0 and -0 distinct by 1 step
    # if strict, or standard IEEE magnitude order)
    def to_lex(x: np.ndarray) -> np.ndarray:
        neg = (x & 0x80000000) != 0
        mag = x & 0x7FFFFFFF
        # Map -0 -> -1, +0 -> 0 so even sign-of-zero corruption registers >0 ULP!
        return np.where(neg, -1 - mag, mag)

    diff = np.abs(to_lex(a) - to_lex(b))
    return float(np.max(diff))


# ---------------------------------------------------------------------------
# Bit-Exact Software Model of NVIDIA B200 `tcgen05.mma` (`UTCHMMA`)
# ---------------------------------------------------------------------------


def f32_to_u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", val))[0]


def u32_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]
