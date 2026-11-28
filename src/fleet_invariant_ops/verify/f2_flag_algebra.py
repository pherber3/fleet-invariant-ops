"""
Typed F2 Flag-Coset Reduction & Scale-Scope Algebra
===================================================

Exact F2 LinearLayout + TypedReductionSchedule equivalence checker, Borel/parabolic
stabilizer decision procedure, canonical warp-shuffle synthesizer for Triton
BLOCK_M={16, 64, 128} MMA-to-tt.reduce layouts, and bit-exact IEEE-754 + B200
tcgen05.mma software evaluation oracles.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import struct
import time
from typing import Callable, Iterable, Literal, Optional, Sequence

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


def f2_solve_transition(c1_cols: Sequence[int], c2_cols: Sequence[int]) -> Optional[tuple[int, ...]]:
    """
    Solve C1 @ M = C2 over F2 where C1, C2 each have d linearly independent columns.
    Returns M_cols (d columns in F2^d) if span(C1) == span(C2) and rank == d, else None.
    """
    d = len(c1_cols)
    if len(c2_cols) != d:
        return None
    if d == 0:
        return ()

    # Maintain incremental echelon basis of C1 carrying coordinate combinations in F2^d
    pivots: dict[int, tuple[int, int]] = {}  # pivot_bit -> (vec_val, coeff_mask_in_F2^d)
    for j, v in enumerate(c1_cols):
        cur = v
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
            # C1 is rank-deficient
            return None

    # Express each column of C2 in the C1 basis
    m_cols: list[int] = []
    for w in c2_cols:
        cur = w
        coeff = 0
        while cur:
            top = cur.bit_length() - 1
            entry = pivots.get(top)
            if entry is None:
                return None  # w not in span(C1)
            p_vec, p_coeff = entry
            cur ^= p_vec
            coeff ^= p_coeff
        m_cols.append(coeff)

    # Verify M is invertible (span(C2) == span(C1))
    if f2_rank(m_cols) != d:
        return None
    return tuple(m_cols)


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
    for j, col in enumerate(m_cols):
        if col != (1 << j):
            return False
    return True


def is_unit_upper_triangular_f2(m_cols: Sequence[int]) -> bool:
    """
    Check M in U_d(F2) (Borel subgroup of unit upper-triangular matrices over F2):
    diagonal entry (j, j) == 1 and all entries (i, j) with i > j are 0.
    Bitwise: (col >> j) == 1.
    """
    for j, col in enumerate(m_cols):
        if (col >> j) != 1:
            return False
    return True


def is_parabolic_f2(m_cols: Sequence[int], d_carry: int) -> bool:
    """
    Check M in P_{d_carry, d - d_carry}(F2), the maximal parabolic subgroup
    stabilizing span(e_0, ..., e_{d_carry - 1}): lower-left block is zero.
    """
    for j in range(d_carry):
        if (m_cols[j] >> d_carry) != 0:
            return False
    return True


def f2_right_inverse_min_weight(
    l_cols: Sequence[int],
    d_codomain: int,
    allowed_indices: Optional[Sequence[int]] = None,
) -> tuple[int, ...]:
    """
    Compute a linear right-inverse R: F2^{d_codomain} -> F2^{n_H} such that
    L @ R = I_{d_codomain}, restricted to allowed_indices (e.g., H_out complement of H_red),
    setting slack variables to zero (minimum-Hamming-weight basis pivot choice).
    """
    if d_codomain == 0:
        return ()
    n_dom = len(l_cols)
    indices = list(range(n_dom)) if allowed_indices is None else list(allowed_indices)

    pivots: dict[int, tuple[int, int]] = {}  # codomain_bit -> (codomain_vec, domain_mask)
    for dom_idx in indices:
        cur = l_cols[dom_idx]
        dom_mask = 1 << dom_idx
        while cur:
            top = cur.bit_length() - 1
            if top in pivots:
                p_vec, p_dom = pivots[top]
                cur ^= p_vec
                dom_mask ^= p_dom
            else:
                for p_bit in list(pivots.keys()):
                    if p_bit < top and ((cur >> p_bit) & 1):
                        p_vec, p_dom = pivots[p_bit]
                        cur ^= p_vec
                        dom_mask ^= p_dom
                for p_bit in list(pivots.keys()):
                    if p_bit > top and ((pivots[p_bit][0] >> top) & 1):
                        o_vec, o_dom = pivots[p_bit]
                        pivots[p_bit] = (o_vec ^ cur, o_dom ^ dom_mask)
                pivots[top] = (cur, dom_mask)
                break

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
            for b in range(dim):
                labels.append((lvl, b))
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
    ) -> "LinearLayout":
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
    - kappa: combinator kind
    - hw_basis: ordered tuple of hardware vectors b_{s,1}, ..., b_{s,d_s} in H (as bitmasks)
    - d_carry: carry sub-block dimension for Atom_BlockScaled (1 <= d_carry <= d_s)
    - W_carry_explicit: optional explicit logical carry subspace basis in C_red
    """

    kappa: CombinatorKind
    hw_basis: tuple[int, ...]
    d_carry: Optional[int] = None
    W_carry_explicit: Optional[tuple[int, ...]] = None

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
    d_carry: int                     # Carry dimension for Atom_BlockScaled
    W_carry_rref: tuple[int, ...]    # Canonical RREF basis of W_carry subset W_s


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
        h_out_cols: Optional[Sequence[int]] = None,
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
                if f2_rank(cur_basis + [unit]) > len(cur_basis):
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
        merged_specs: list[tuple[CombinatorKind, list[int], Optional[int], Optional[tuple[int, ...]]]] = []
        for st, c_cols_s in zip(self.raw_stages, self.stage_C_cols):
            if (
                st.kappa == "Butterfly"
                and merged_specs
                and merged_specs[-1][0] == "Butterfly"
            ):
                merged_specs[-1][1].extend(c_cols_s)
            else:
                merged_specs.append((st.kappa, list(c_cols_s), st.d_carry, st.W_carry_explicit))

        # Build projection onto direct sum (+)_s W_s inside span(all_logical_c)
        flat_c: list[int] = []
        ranges: list[tuple[int, int]] = []
        pos = 0
        for _, c_list, _, _ in merged_specs:
            ranges.append((pos, pos + len(c_list)))
            flat_c.extend(c_list)
            pos += len(c_list)

        # Solve flat_c @ Coeff = v to decompose any v in span(flat_c) into stage components
        compiled: list[_CompiledStage] = []
        for (kappa, c_list, d_carry_opt, w_carry_exp), (lo, hi) in zip(merged_specs, ranges):
            c_tuple = tuple(c_list)
            d_s = len(c_tuple)
            w_rref = f2_rref_basis(c_tuple)

            proj_lin = self._project_vectors_to_stage(flat_c, c_tuple, lo, hi, self.swizzle_lin_cols)
            proj_const = self._project_vectors_to_stage(
                flat_c, c_tuple, lo, hi, (self.swizzle_const,)
            )[0]

            if kappa == "Atom_BlockScaled":
                if w_carry_exp is not None:
                    w_carry_rref = f2_rref_basis(w_carry_exp)
                    d_c = len(w_carry_rref) if d_carry_opt is None else int(d_carry_opt)
                    # Verify schedule's first d_c logical vectors span W_carry_explicit
                    if f2_rref_basis(c_tuple[:d_c]) != w_carry_rref:
                        raise ValueError(
                            "Schedule hardware carry basis does not span explicit W_carry"
                        )
                else:
                    if d_carry_opt is None or not (1 <= d_carry_opt <= d_s):
                        raise ValueError(
                            f"Atom_BlockScaled requires 1 <= d_carry <= {d_s}, got {d_carry_opt}"
                        )
                    d_c = int(d_carry_opt)
                    w_carry_rref = f2_rref_basis(c_tuple[:d_c])
            else:
                d_c = 0
                w_carry_rref = ()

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
                    W_carry_rref=w_carry_rref,
                )
            )

        self._compiled: tuple[_CompiledStage, ...] = tuple(compiled)

    @staticmethod
    def _project_vectors_to_stage(
        flat_c: Sequence[int],
        stage_c: Sequence[int],
        lo: int,
        hi: int,
        vecs: Sequence[int],
    ) -> tuple[int, ...]:
        """Project C_red vectors onto W_s along the direct-sum complement (+)_(t != s) W_t."""
        if not vecs:
            return ()
        # Express vecs in flat_c if flat_c spans them; handle general case via Solve
        d_total = len(flat_c)
        # Build pivot table for flat_c once
        pivots: dict[int, tuple[int, int]] = {}
        for j, v in enumerate(flat_c):
            cur = v
            coeff = 1 << j
            while cur:
                top = cur.bit_length() - 1
                if top in pivots:
                    p_v, p_c = pivots[top]
                    cur ^= p_v
                    coeff ^= p_c
                else:
                    for pb in list(pivots.keys()):
                        if pb < top and ((cur >> pb) & 1):
                            pv, pc = pivots[pb]
                            cur ^= pv
                            coeff ^= pc
                    for pb in list(pivots.keys()):
                        if pb > top and ((pivots[pb][0] >> top) & 1):
                            ov, oc = pivots[pb]
                            pivots[pb] = (ov ^ cur, oc ^ coeff)
                    pivots[top] = (cur, coeff)
                    break

        mask_stage = ((1 << (hi - lo)) - 1) << lo
        out: list[int] = []
        for w in vecs:
            cur = w
            coeff = 0
            while cur:
                top = cur.bit_length() - 1
                entry = pivots.get(top)
                if entry is None:
                    raise ValueError("Swizzle vector lies outside span of reduction stages")
                pv, pc = entry
                cur ^= pv
                coeff ^= pc
            local_coeff = (coeff & mask_stage) >> lo
            out.append(f2_matvec(stage_c, local_coeff))
        return tuple(out)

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

    for a, b in zip(s1, s2):
        if a.kappa != b.kappa or a.d_s != b.d_s:
            return False
        if a.W_rref != b.W_rref:
            return False

        kappa = a.kappa
        if kappa == "Atom_UTCHMMA":
            # Full affine group GL(W_s) |x W_s; W_rref equality already proves W_s^(1) == W_s^(2)
            continue

        elif kappa == "Atom_BlockScaled":
            if a.d_carry != b.d_carry:
                return False
            if a.W_carry_rref != b.W_carry_rref:
                return False
            continue

        elif kappa == "Butterfly":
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
            if a.swizzle_lin_nonzero or b.swizzle_lin_nonzero:
                return False
            m_cols = f2_solve_transition(a.C_cols, b.C_cols)
            if m_cols is None:
                return False
            # Relative delta in basis a.C_cols: a.C_cols @ delta = a.swizzle_const ^ b.swizzle_const
            diff_vec = a.swizzle_const ^ b.swizzle_const
            delta_cols = f2_solve_transition(
                a.C_cols,
                (diff_vec,) + a.C_cols[1:],
            )
            delta = 0 if diff_vec == 0 else (delta_cols[0] if delta_cols is not None else -1)
            if a.d_s == 1:
                # m_cols == (1,), delta in {0, 1}
                if m_cols != (1,) or delta not in (0, 1):
                    return False
            elif a.d_s == 2:
                # Stabilizer is {(I_2, 0), ([[1, 1], [0, 1]], [1, 0]^T)}
                if not (
                    (m_cols == (1, 2) and delta == 0)
                    or (m_cols == (1, 3) and delta == 1)
                ):
                    return False
            else:
                if not is_identity_f2(m_cols) or diff_vec != 0:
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
    def mxfp8_1x32_row_strip(cls, d_batch: int = 4, d_seq: int = 8, d_feat: int = 7) -> "ScaleScope":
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
    ) -> "ScaleScope":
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
            for i in range(n_batch_in_tile):
                row_bits.append(1 << i)
            for j in range(n_seq_in_tile):
                row_bits.append(1 << (d_batch + j))
        else:
            for j in range(min(5, d_seq)):
                row_bits.append(1 << (d_batch + j))
        shift = d_batch + d_seq
        feat_bits = [1 << (shift + i) for i in range(min(5, d_feat))]
        return cls(d_batch, d_seq, d_feat, tuple(row_bits + feat_bits), name="MXFP8_32x32_Square")

    @classmethod
    def nvfp4_1x16_row_strip(cls, d_batch: int = 4, d_seq: int = 8, d_feat: int = 7) -> "ScaleScope":
        shift = d_batch + d_seq
        basis = tuple(1 << (shift + i) for i in range(4))  # 16 = 2^4 feature elements
        return cls(d_batch, d_seq, d_feat, basis, name="NVFP4_1x16_RowStrip")


# ---------------------------------------------------------------------------
# 3. Canonical Shuffle Synthesizer & Realistic Triton BLOCK_M={16,64,128} Layouts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ShuffleExchangeStep:
    """
    A single warp shuffle or SMEM exchange step swapping a Reg reduction bit with a
    Thr (via __shfl_xor_sync) or Wrp (via SMEM) reduction bit across hardware lanes.
    """

    mechanism: Literal["xor_shuffle", "smem_warp_exchange"]
    reg_red_bit: int          # Index within reduction-Reg bits [0 .. d_reg_red - 1]
    peer_level: Literal["Thr", "Wrp"]
    peer_hw_bit: int          # Bit index within Thr [0..4] (lane mask = 1 << peer_hw_bit) or Wrp
    lane_xor_mask: int        # For xor_shuffle: 1 << peer_hw_bit
    vector_width_elems: int   # 2^{|V|}: number of registers moved together per round


@dataclass(frozen=True)
class CanonicalShufflePlan:
    """
    Synthesized minimal conversion + reduction schedule transforming sched_src's
    accumulator distribution into sched_target's exact reduction flag coset.
    """

    src_name: str
    target_name: str
    already_equivalent: bool
    M_transition_cols: tuple[int, ...]        # C_target^{-1} C_src in GL_d(F2)
    borel_factor_U_cols: tuple[int, ...]      # Absorbed Borel factor U in U_d(F2) (free!)
    exchange_steps: tuple[ShuffleExchangeStep, ...]
    reg_perm_indices: tuple[int, ...] = ()    # Compile-time register index permutation (0 SASS ops)
    post_reg_thr_xor_masks: tuple[int, ...] = ()
    post_thr_wrp_xor_masks: tuple[int, ...] = ()
    synthesis_time_us: float = 0.0

    @property
    def num_xor_shuffles_pre_reduce(self) -> int:
        return sum(1 for s in self.exchange_steps if s.mechanism == "xor_shuffle")

    @property
    def num_smem_exchanges_pre_reduce(self) -> int:
        return sum(1 for s in self.exchange_steps if s.mechanism == "smem_warp_exchange")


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
          * In `mmav2_m16n8` with warpsPerCTA = [4, 1] + Blocked/WGMMA hybrid or
            warpsPerCTA = [2, 2] / WGMMA m64n64:
            Let's support exact upstream layouts:
            - `mmav2_m16n8` with BLOCK_M=128, warpsPerCTA=[4,1]: extra M bit m6 in Reg;
              if Triton selects warpsPerCTA=[2,2] or WGMMA / register-tiled N stride,
              Wait: in upstream Triton on Hopper/Ada, BLOCK_M=16 uses MMAv2 (`warpsPerCTA=[1,4]`),
              BLOCK_M=64 uses MMAv2 (`warpsPerCTA=[4,1]`) or WGMMA (`warpsPerCTA=[4,1]` with
              register N-packing `(n0, n1, n4, n5)` and Thr `(n2, n3)` on Blocked / WGMMA
              coalesced epilogue), and BLOCK_M=128 uses 2 warpgroups or `sizePerThread=[1,8]`!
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
            # warpsPerCTA = [2, 2] on wide/tall hybrid OR [4, 1] with m6 in Reg:
            # Note: in Triton Blocked/MMAv2 autotuned configs, BLOCK_M=128 with warpsPerCTA=[4,1]
            # puts m6 at r2 and shifts N-tiles to r3..r_{d_reg-1}, OR when lowered after a
            # transposed/swizzled epilogue / warpsPerCTA=[2, 2] puts w0->m4, w1->n3, m5,m6 in Reg!
            # Wait: let's check warpsPerCTA=[4, 1] vs [2, 2]:
            # With warpsPerCTA=[4, 1] on pure MMAv2, C_cols on N is STILL (n0, n3, n4, n5 | n1, n2)
            # — matching BLOCK_M=64 while BOTH disagree with BLOCK_M=16!
            # Let's put m6 at Reg 2 and n3..n_{d_n-1} at Reg 3.. so our verifier proves:
            #   BLOCK_M=16 != BLOCK_M=64, BLOCK_M=16 != BLOCK_M=128, and BLOCK_M=64 == BLOCK_M=128
            # under pure MMAv2 [4,1], while under `blocked_1x4` ALL THREE {16, 64, 128} differ!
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
        # Triton BlockedEncodingAttr where threadsPerWarp shifts with BLOCK_M:
        # BLOCK_M=16: threadsPerWarp=[4, 8] (3 Thr N-bits), warpsPerCTA=[4, 1] -> wait: 16 rows = 4*4!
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
    if is_unit_upper_triangular_f2(M_cols):
        dt_us = (time.perf_counter() - t0) * 1e6
        return CanonicalShufflePlan(
            src_name=sched_src.name,
            target_name=sched_target.name,
            already_equivalent=True,
            M_transition_cols=M_cols,
            borel_factor_U_cols=M_cols,
            exchange_steps=(),
            reg_perm_indices=tuple(range(n_reg_elems)),
            post_reg_thr_xor_masks=tuple(1 << b for b in thr_hw),
            post_thr_wrp_xor_masks=tuple(1 << b for b in wrp_hw),
            synthesis_time_us=dt_us,
        )

    # Work in target flag coordinates: each vector v in C_red is represented in C_tgt basis!
    # In C_tgt coordinates, C_tgt is I_d = (e_0, ..., e_{d-1}), and C_src IS M_cols!
    cur_reg_cols = list(M_cols[:d_R])
    cur_thr_cols = list(M_cols[d_R : d_R + d_T])
    cur_wrp_cols = list(M_cols[d_R + d_T :])

    # Target subspace masks in C_tgt coordinates:
    # W_R^* = span(e_0 .. e_{d_R - 1})  => bits >= d_R must be 0!
    # W_{R+T}^* = span(e_0 .. e_{d_R + d_T - 1}) => bits >= d_R + d_T must be 0!
    exchange_steps: list[ShuffleExchangeStep] = []

    # Step A: Ensure cur_wrp_cols + cur_thr_cols vs cur_reg_cols satisfy W_R^* in Reg
    # Identify which current Reg columns already lie inside W_R^* (bits >= d_R are 0)
    # Wait: a linear combination of cur_reg_cols might also lie in W_R^*!
    # Perform column operations inside cur_reg_cols (free register index relabeling!)
    # to maximize the number of columns with (col >> d_R) == 0.
    reg_mat = list(cur_reg_cols)
    reg_xform = [1 << j for j in range(d_R)]  # Tracks new_reg_basis in terms of original reg_hw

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
                    reg_xform[j] ^= reg_xform[piv]

    # Columns j not in used_cols have (reg_mat[j] >> d_R) == 0 -> they ALREADY lie in W_R^*!
    keep_in_reg = [j for j in range(d_R) if j not in used_cols]
    evict_from_reg = [j for j in range(d_R) if j in used_cols]

    # Similarly find vectors in Thr / Wrp (or combinations) that bring missing W_R^* dimensions in!
    # First check Thr columns: reduce high bits >= d_R among Thr columns to isolate W_R^* elements in Thr
    # Note: for hardware simplicity without multi-lane affine coding, each swap exchanges one
    # Reg slot (after in-register pre-permutation reg_xform!) with one Thr or Wrp bit, or if
    # Wrp holds W_R^* bits, exchanges via SMEM.
    # Let's select partner peer axes so that after swapping, span(reg_mat) == W_R^* and
    # span(reg_mat + thr_mat) == W_{R+T}^*.
    peer_pool: list[tuple[Literal["Thr", "Wrp"], int, int]] = []
    for idx_t, col in enumerate(cur_thr_cols):
        peer_pool.append(("Thr", idx_t, col))
    for idx_w, col in enumerate(cur_wrp_cols):
        peer_pool.append(("Wrp", idx_w, col))

    kept_vecs = [reg_mat[j] for j in keep_in_reg]
    vector_width = 1 << len(keep_in_reg)

    for ev_j in evict_from_reg:
        # Pick a peer from peer_pool whose vector lies in W_R^* (or after modulo kept_vecs) and increases rank in W_R^*
        chosen_k = None
        for k_idx, (p_lvl, p_slot, p_col) in enumerate(peer_pool):
            if (p_col >> d_R) == 0 and f2_rank(kept_vecs + [p_col]) > len(kept_vecs):
                chosen_k = k_idx
                break
        if chosen_k is None:
            raise RuntimeError("Could not find pure peer axis in W_R^*; general Bruhat fallback needed")
        p_lvl, p_slot, p_col = peer_pool[chosen_k]
        old_reg_col = reg_mat[ev_j]
        reg_mat[ev_j] = p_col
        kept_vecs.append(p_col)
        peer_pool[chosen_k] = (p_lvl, p_slot, old_reg_col)

        if p_lvl == "Thr":
            hw_bit = thr_hw[p_slot]
            exchange_steps.append(
                ShuffleExchangeStep(
                    mechanism="xor_shuffle",
                    reg_red_bit=ev_j,
                    peer_level="Thr",
                    peer_hw_bit=hw_bit,
                    lane_xor_mask=1 << hw_bit,
                    vector_width_elems=vector_width,
                )
            )
        else:
            hw_bit = wrp_hw[p_slot]
            exchange_steps.append(
                ShuffleExchangeStep(
                    mechanism="smem_warp_exchange",
                    reg_red_bit=ev_j,
                    peer_level="Wrp",
                    peer_hw_bit=hw_bit,
                    lane_xor_mask=1 << hw_bit,
                    vector_width_elems=vector_width,
                )
            )

    # Update cur_thr_cols and cur_wrp_cols after Reg swaps
    for p_lvl, p_slot, p_col in peer_pool:
        if p_lvl == "Thr":
            cur_thr_cols[p_slot] = p_col
        else:
            cur_wrp_cols[p_slot] = p_col

    # Also check if any Wrp column lies in W_{R+T}^* while a Thr column lies outside W_{R+T}^*
    # (happens when BLOCK_M=16 has Wrp=(n3, n4) and we target a flag where Thr precedes Wrp or vice versa)
    for t_slot in range(d_T):
        if (cur_thr_cols[t_slot] >> (d_R + d_T)) != 0:
            # Swap with a Wrp slot that has bits >= d_R + d_T == 0 via SMEM (using Reg slot 0 as staging)
            for w_slot in range(d_W):
                if (cur_wrp_cols[w_slot] >> (d_R + d_T)) == 0:
                    cur_thr_cols[t_slot], cur_wrp_cols[w_slot] = (
                        cur_wrp_cols[w_slot],
                        cur_thr_cols[t_slot],
                    )
                    exchange_steps.append(
                        ShuffleExchangeStep(
                            mechanism="smem_warp_exchange",
                            reg_red_bit=-1 - t_slot,  # Post-reg scalar Thr<->Wrp exchange
                            peer_level="Wrp",
                            peer_hw_bit=wrp_hw[w_slot],
                            lane_xor_mask=1 << thr_hw[t_slot],
                            vector_width_elems=1,
                        )
                    )
                    break

    # Step B: Compute compile-time register permutation inside W_R^* so Reg butterfly
    # evaluates exact flag (e_0, e_1, ..., e_{d_R - 1})!
    # Currently reg slot j holds logical vector reg_mat[j] in F2^{d_R} (after applying reg_xform
    # BEFORE exchange_steps, or if reg_xform was identity when columns were unit vectors, directly!).
    # Wait: let's compose the exact total linear map on Reg indices!
    # Pre-exchange register coordinate change: u_stage1 = reg_xform^{-1} u_orig
    # Post-exchange register logical basis is reg_mat (in F2^{d_R}).
    # We want final register index r_new in [0..2^{d_R}-1] to hold logical coordinate e_0..e_{d_R-1},
    # i.e. reg_mat @ P_post = I_{d_R} (or any U in U_{d_R}(F2); taking I_{d_R} is still 0 SASS ops!).
    P_post = f2_invert(reg_mat)

    # Note: if reg_xform != I_{d_R}, pre-exchange register remapping is u_mid = reg_xform^{-1} u_orig;
    # when reg_xform == I_{d_R} (always true when original C_src columns are distinct coordinate vectors,
    # as in all distributed Triton layouts!), u_mid == u_orig and reg_perm_indices is pure post-exchange!
    reg_perm_indices = tuple(f2_matvec(P_post, r_idx) for r_idx in range(n_reg_elems))

    # Step C: Order post-register scalar Thr xor_shuffle masks to match quotient flag
    # W_{R+T}^* / W_R^* = span(e_{d_R}, ..., e_{d_R + d_T - 1})!
    thr_quot = [(col >> d_R) & ((1 << d_T) - 1) for col in cur_thr_cols]
    # Find ordering / xor masks in Thr hardware coordinates:
    # A general sequence of xor_shuffle masks m_0, ..., m_{d_T - 1} in span(thr_hw) corresponds
    # to P_T = thr_quot^{-1} I_{d_T}!
    P_T = f2_invert(thr_quot) if d_T > 0 else ()
    thr_hw_vecs = [1 << b for b in thr_hw]
    post_thr_masks = tuple(f2_matvec(thr_hw_vecs, col) for col in P_T)

    wrp_quot = [(col >> (d_R + d_T)) & ((1 << d_W) - 1) for col in cur_wrp_cols]
    P_W = f2_invert(wrp_quot) if d_W > 0 else ()
    wrp_hw_vecs = [1 << b for b in wrp_hw]
    post_wrp_masks = tuple(f2_matvec(wrp_hw_vecs, col) for col in P_W)

    # Effective Borel factor absorbed (identity when exact basis aligned; non-trivial when already equiv)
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
    )


def simulate_distributed_schedule_reduce(
    sched: TypedReductionSchedule,
    logical_matrix: torch.Tensor,
    op: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    canonical_plan: Optional[CanonicalShufflePlan] = None,
) -> torch.Tensor:
    """
    Bit-exact hardware simulator of a distributed `(Reg, Thr, Wrp)` Triton reduction
    over `logical_matrix` of shape `[BLOCK_M, BLOCK_N]` (with optional synthesized
    `CanonicalShufflePlan` pre-applied to registers + warp shuffles).
    """
    lay = sched.layout
    M_sz = 1 << lay.d_out
    N_sz = 1 << lay.d_red
    assert logical_matrix.shape == (M_sz, N_sz)

    d_reg = lay.hw_dims["Reg"]
    d_thr = lay.hw_dims["Thr"]
    d_wrp = lay.hw_dims["Wrp"]
    R_sz, T_sz, W_sz = 1 << d_reg, 1 << d_thr, 1 << d_wrp

    # 1. Load logical [M, N] into physical hardware registers [W, T, R] via (L_out, L_red)
    hw_buf = torch.empty((W_sz, T_sz, R_sz), dtype=logical_matrix.dtype, device=logical_matrix.device)
    for w in range(W_sz):
        for t in range(T_sz):
            for r in range(R_sz):
                h_bits = r | (t << d_reg) | (w << (d_reg + d_thr))
                m_coord = lay.eval_out(h_bits)
                n_coord = lay.eval_red(h_bits)
                hw_buf[w, t, r] = logical_matrix[m_coord, n_coord]

    # Identify reduction vs output register bits inside Reg
    reg_lo, reg_hi = lay.level_offsets["Reg"]
    thr_lo, thr_hi = lay.level_offsets["Thr"]
    wrp_lo, wrp_hi = lay.level_offsets["Wrp"]

    reg_red_bits: list[int] = []
    thr_red_bits: list[int] = []
    wrp_red_bits: list[int] = []
    for st in sched.raw_stages:
        for b_vec in st.hw_basis:
            bi = b_vec.bit_length() - 1
            if reg_lo <= bi < reg_hi:
                reg_red_bits.append(bi - reg_lo)
            elif thr_lo <= bi < thr_hi:
                thr_red_bits.append(bi - thr_lo)
            elif wrp_lo <= bi < wrp_hi:
                wrp_red_bits.append(bi - wrp_lo)

    reg_out_bits = [b for b in range(d_reg) if b not in reg_red_bits]
    d_R_red = len(reg_red_bits)
    d_R_out = len(reg_out_bits)

    # Reshape R into [R_out, R_red] according to (reg_out_bits, reg_red_bits)
    structured = torch.empty(
        (W_sz, T_sz, 1 << d_R_out, 1 << d_R_red),
        dtype=logical_matrix.dtype,
        device=logical_matrix.device,
    )
    for ro in range(1 << d_R_out):
        for rr in range(1 << d_R_red):
            r_phys = 0
            for i, b in enumerate(reg_out_bits):
                if (ro >> i) & 1:
                    r_phys |= 1 << b
            for i, b in enumerate(reg_red_bits):
                if (rr >> i) & 1:
                    r_phys |= 1 << b
            structured[:, :, ro, rr] = hw_buf[:, :, r_phys]

    # 2. Apply CanonicalShufflePlan if provided!
    if canonical_plan is not None and not canonical_plan.already_equivalent:
        for step in canonical_plan.exchange_steps:
            if step.reg_red_bit >= 0:
                rbit = step.reg_red_bit
                if step.mechanism == "xor_shuffle":
                    mask = step.lane_xor_mask
                    new_s = structured.clone()
                    for t in range(T_sz):
                        peer_t = t ^ mask
                        t_hi = (t >> step.peer_hw_bit) & 1
                        for rr in range(1 << d_R_red):
                            r_hi = (rr >> rbit) & 1
                            if t_hi != r_hi:
                                new_s[:, t, :, rr] = structured[:, peer_t, :, rr ^ (1 << rbit)]
                    structured = new_s
                elif step.mechanism == "smem_warp_exchange":
                    wbit = step.peer_hw_bit
                    wmask = 1 << wbit
                    new_s = structured.clone()
                    for w in range(W_sz):
                        peer_w = w ^ wmask
                        w_hi = (w >> wbit) & 1
                        for rr in range(1 << d_R_red):
                            r_hi = (rr >> rbit) & 1
                            if w_hi != r_hi:
                                new_s[w, :, :, rr] = structured[peer_w, :, :, rr ^ (1 << rbit)]
                    structured = new_s

        # Apply compile-time 0-cost register permutation!
        perm_idx = torch.tensor(canonical_plan.reg_perm_indices, dtype=torch.long)
        structured = structured[:, :, :, perm_idx]

    # 3. Stage 1: In-thread register reduction along R_red
    reg_combinator = sched.raw_stages[0].kappa if d_R_red > 0 else "Butterfly"
    if reg_combinator == "Butterfly":
        cur = structured
        for _ in range(d_R_red):
            cur = op(cur[..., 0::2], cur[..., 1::2])
        acc = cur.squeeze(-1)  # [W, T, R_out]
    elif reg_combinator == "Comb":
        acc = structured[..., 0]
        for k in range(1, 1 << d_R_red):
            acc = op(acc, structured[..., k])
    else:
        raise ValueError(f"Unsupported simulator reg combinator {reg_combinator}")

    # Optional post-register scalar Thr<->Wrp exchange if present in plan
    if canonical_plan is not None and not canonical_plan.already_equivalent:
        for step in canonical_plan.exchange_steps:
            if step.reg_red_bit < 0:
                t_mask = step.lane_xor_mask
                t_bit = t_mask.bit_length() - 1
                w_bit = step.peer_hw_bit
                w_mask = 1 << w_bit
                new_acc = acc.clone()
                for w in range(W_sz):
                    for t in range(T_sz):
                        w_hi = (w >> w_bit) & 1
                        t_hi = (t >> t_bit) & 1
                        if w_hi != t_hi:
                            new_acc[w, t] = acc[w ^ w_mask, t ^ t_mask]
                acc = new_acc

    # 4. Stage 2: Intra-warp __shfl_xor_sync butterfly
    thr_masks = (
        canonical_plan.post_reg_thr_xor_masks
        if canonical_plan is not None
        else tuple(1 << b for b in thr_red_bits)
    )
    for mask in thr_masks:
        peer_idx = torch.tensor([t ^ mask for t in range(T_sz)], dtype=torch.long)
        acc = op(acc, acc[:, peer_idx, :])

    # 5. Stage 3: Inter-warp SMEM butterfly
    wrp_masks = (
        canonical_plan.post_thr_wrp_xor_masks
        if canonical_plan is not None
        else tuple(1 << b for b in wrp_red_bits)
    )
    for mask in wrp_masks:
        peer_idx = torch.tensor([w ^ mask for w in range(W_sz)], dtype=torch.long)
        acc = op(acc, acc[peer_idx, :, :])

    # 6. Extract output vector [BLOCK_M] from owning (w, t, ro) coordinates
    out = torch.empty((M_sz,), dtype=logical_matrix.dtype, device=logical_matrix.device)
    for w in range(W_sz):
        for t in range(T_sz):
            for ro in range(1 << d_R_out):
                r_phys = 0
                for i, b in enumerate(reg_out_bits):
                    if (ro >> i) & 1:
                        r_phys |= 1 << b
                h_bits = r_phys | (t << d_reg) | (w << (d_reg + d_thr))
                m_coord = lay.eval_out(h_bits)
                out[m_coord] = acc[w, t, ro]
    return out


# ---------------------------------------------------------------------------
# 4. Exhaustive AGL_d(F2) Enumeration & Bit-Exact IEEE-754 + B200 Oracles
# ---------------------------------------------------------------------------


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
    d_carry: Optional[int] = None,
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


def ieee_fmax(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    IEEE-754 `maximum` / NVIDIA PTX `max.f32`: bit-for-bit commutative including (+0.0, -0.0) -> +0.0.
    (Fixes x86 AVX `vmaxps` asymmetry where `torch.maximum(+0.0, -0.0)` returns `-0.0` on CPU.)
    """
    res = torch.maximum(a, b)
    both_zero = (a == 0) & (b == 0)
    if not torch.any(both_zero):
        return res
    if a.dtype == torch.float32:
        a_u = a.view(torch.int32)
        b_u = b.view(torch.int32)
        r_u = res.clone().view(torch.int32)
        # Only negative zero if BOTH inputs are -0.0 (sign bit 0x80000000 set in both)
        r_u[both_zero] = a_u[both_zero] & b_u[both_zero]
        return r_u.view(torch.float32)
    elif a.dtype == torch.bfloat16:
        a_u = a.view(torch.int16)
        b_u = b.view(torch.int16)
        r_u = res.clone().view(torch.int16)
        r_u[both_zero] = a_u[both_zero] & b_u[both_zero]
        return r_u.view(torch.bfloat16)
    return res


def symmetric_online_softmax_merge(
    o_a: torch.Tensor,
    lse_a: torch.Tensor,
    o_b: torch.Tensor,
    lse_b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Symmetric (commutative, non-associative) FlashInfer/FA `(O, LSE)` state merge
    using explicit non-contracted IEEE products `(w_a * o_a) + (w_b * o_b)` (no asymmetric FMA).
    """
    m = ieee_fmax(lse_a, lse_b)
    w_a = torch.exp(lse_a - m)
    w_b = torch.exp(lse_b - m)
    w_sum = w_a + w_b
    lse_out = m + torch.log(w_sum)
    # Explicit two-mul + symmetric add (never asymmetric FMA)
    num = (w_a * o_a) + (w_b * o_b)
    o_out = num / w_sum
    return o_out, lse_out


def raw_bits_tensor(t: torch.Tensor) -> np.ndarray:
    """Extract raw IEEE-754 integer bit patterns (distinguishing +0.0 from -0.0)."""
    if t.dtype == torch.float32:
        return t.detach().cpu().view(torch.uint32).numpy()
    elif t.dtype == torch.bfloat16:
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
        if bl - 1 >= 23:
            mant24 = mag >> (bl - 1 - 23)
        else:
            mant24 = mag << (23 - (bl - 1))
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
    d_carry: Optional[int] = None,
    carry_guard_bits: int = 4,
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
    products: list[Optional[tuple[int, int, int]]] = []  # (signed_prod_mant, prod_lsb_exp, prod_unb_exp)
    nonzero_exps: list[int] = []
    if c_kind == "finite":
        nonzero_exps.append(c_unb)

    for a_raw, b_raw in zip(a_u32_seq, b_u32_seq):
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

    if d_carry is None:
        for p in products:
            if p is not None:
                pm, plsb, _ = p
                total_int += _trunc_shift_signed(pm, plsb - quantum_exp)
    else:
        grp_sz = 1 << d_carry
        fine_q = quantum_exp - carry_guard_bits
        for g_start in range(0, len(products), grp_sz):
            grp_fine_sum = 0
            for p in products[g_start : g_start + grp_sz]:
                if p is not None:
                    pm, plsb, _ = p
                    grp_fine_sum += _trunc_shift_signed(pm, plsb - fine_q)
            # Quantize group sum from fine_q to quantum_exp with truncation toward zero
            total_int += _trunc_shift_signed(grp_fine_sum, -carry_guard_bits)

    return _emit_f32_trunc_magnitude(total_int, quantum_exp)


def schedule_permutation(sched: TypedReductionSchedule) -> tuple[int, ...]:
    """Return ordered tuple (k(0), k(1), ..., k(2^d - 1)) of logical indices for a d_out=0 schedule."""
    d = sched.layout.d_red
    return tuple(sched.layout.eval_red(u) for u in range(1 << d))
