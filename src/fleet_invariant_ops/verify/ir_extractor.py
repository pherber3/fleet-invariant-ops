"""
Compiler IR Extractor & PTX/SASS Auditor (`ir_extractor.py`).

Parses Triton `.ttgir`, NVPTX `.ptx`, and `cuobjdump --dump-sass` `.sass` dumps
directly into typed F2 linear layouts and reduction schedules:
  1. Extracts `#ttg.blocked`, `#ttg.nvidia_mma`, `#ttg.linear`, and `#ttg.swizzled_shared`
     layout attributes plus `tt.reduce` / `tt.dot` tensor shapes and dtypes directly into
     exact `f2_flag_algebra.LinearLayout` and `TypedReductionSchedule` objects.
  2. Audits PTX & SASS for:
     - `.rn` rounding compliance vs contractible unqualified `mul.f32`/`add.f32` -> `FFMA`,
     - `.approx` transcendentals (`ex2.approx`, `rcp.approx`, `lg2.approx`, `MUFU.*`),
     - accumulator width downgrades (`f16` / `tf32` MMA or `HADD2`/`HFMA2` on fp32 specs),
     - `-0.0f` (`0f80000000`) vs `+0.0f` (`0f00000000`) masked tail constants,
     - warp-wide cross-request vote hazards (`VOTE.ANY` / `vote.sync.any`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .f2_flag_algebra import (
    LinearLayout,
    ReductionStage,
    TypedReductionSchedule,
    f2_rank,
)

# ---------------------------------------------------------------------------
# 1. TTGIR Layout Attribute Parsers -> Exact LinearLayout / TypedReductionSchedule
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParsedBlockedAttr:
    alias: str
    size_per_thread: tuple[int, ...]
    threads_per_warp: tuple[int, ...]
    warps_per_cta: tuple[int, ...]
    order: tuple[int, ...]


@dataclass(frozen=True)
class ParsedMmaAttr:
    alias: str
    version_major: int
    version_minor: int
    warps_per_cta: tuple[int, ...]
    instr_shape: tuple[int, ...]


@dataclass(frozen=True)
class ParsedLinearAttr:
    alias: str
    register: tuple[tuple[int, ...], ...]
    lane: tuple[tuple[int, ...], ...]
    warp: tuple[tuple[int, ...], ...]
    block: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class ParsedSwizzledSharedAttr:
    alias: str
    vec: int
    per_phase: int
    max_phase: int
    order: tuple[int, ...]

    @property
    def swizzle_bits(self) -> int:
        return max(0, self.max_phase.bit_length() - 1)


@dataclass(frozen=True)
class ParsedReduceOp:
    shape: tuple[int, ...]
    dtype: str
    encoding_alias: str
    axis: int
    has_unsealed_addf: bool = False
    has_inline_fadd_rn: bool = False
    size_per_thread_on_axis: int = 1
    elems_per_thread_on_axis: int = 1


@dataclass
class ParsedTTGIRModule:
    source_name: str
    blocked_attrs: dict[str, ParsedBlockedAttr]
    mma_attrs: dict[str, ParsedMmaAttr]
    linear_attrs: dict[str, ParsedLinearAttr]
    shared_attrs: dict[str, ParsedSwizzledSharedAttr]
    reduces: list[ParsedReduceOp]
    dot_dtypes: list[str]
    num_warps: int | None
    target: str | None


_RE_INT_LIST = re.compile(r"-?\d+")


def _parse_int_tuple(text: str) -> tuple[int, ...]:
    return tuple(int(x) for x in _RE_INT_LIST.findall(text))


def _parse_nested_int_tuples(text: str) -> tuple[tuple[int, ...], ...]:
    inner = text.strip()
    if not inner:
        return ()
    groups = re.findall(r"\[([^\[\]]+)\]", inner)
    return tuple(_parse_int_tuple(g) for g in groups)


def _compute_reduce_elems_per_thread(
    shape: tuple[int, ...],
    axis: int,
    enc: str,
    blocked_attrs: dict[str, ParsedBlockedAttr],
    mma_attrs: dict[str, ParsedMmaAttr],
    linear_attrs: dict[str, ParsedLinearAttr],
) -> tuple[int, int]:
    """
    Compute `(size_per_thread_on_axis, elems_per_thread_on_axis)` for a `tt.reduce` op
    across `#ttg.blocked`, `#ttg.nvidia_mma`, and `#ttg.linear` encodings.
    """
    if not (0 <= axis < len(shape)):
        return 1, 1
    dim_sz = max(1, shape[axis])

    if enc in blocked_attrs:
        b_attr = blocked_attrs[enc]
        if axis < len(b_attr.size_per_thread):
            spt = max(1, b_attr.size_per_thread[axis])
            tpw = max(1, b_attr.threads_per_warp[axis])
            wpc = max(1, b_attr.warps_per_cta[axis])
            cta_cov = spt * tpw * wpc
            tile_reps = max(1, (dim_sz + cta_cov - 1) // cta_cov)
            return spt, min(spt, dim_sz) * tile_reps
        return 1, 1

    if enc in mma_attrs:
        m_attr = mma_attrs[enc]
        rel_ax = axis - (len(shape) - 2)
        if len(shape) >= 2 and rel_ax in (0, 1) and len(m_attr.warps_per_cta) >= 2:
            wm = max(1, m_attr.warps_per_cta[-2])
            wn = max(1, m_attr.warps_per_cta[-1])
            if m_attr.version_major == 2:
                spt = 2
                cta_cov = (16 * wm) if rel_ax == 0 else (8 * wn)
                tile_reps = max(1, (dim_sz + cta_cov - 1) // cta_cov)
                return spt, min(spt, dim_sz) * tile_reps
            if m_attr.version_major == 3:
                if rel_ax == 0:
                    spt = 2
                    cta_cov = 16 * wm
                else:
                    spt = min(4, dim_sz)
                    cta_cov = max(1, 4 * spt * wn)
                tile_reps = max(1, (dim_sz + cta_cov - 1) // cta_cov)
                return spt, min(spt, dim_sz) * tile_reps
        return 1, 1

    if enc in linear_attrs:
        l_attr = linear_attrs[enc]
        reg_axis_vals = [
            v[axis]
            for v in l_attr.register
            if axis < len(v)
            and v[axis] != 0
            and all(v[a] == 0 for a in range(len(v)) if a != axis)
        ]
        d_reg = f2_rank(reg_axis_vals)
        elems = 1 << d_reg
        contig_bits = 0
        while contig_bits < d_reg and f2_rank([*reg_axis_vals, 1 << contig_bits]) == d_reg:
            contig_bits += 1
        return 1 << contig_bits, elems

    return 1, 1


def parse_ttgir_text(text: str, source_name: str = "<memory>") -> ParsedTTGIRModule:
    """Parse all `#ttg.blocked`, `#ttg.nvidia_mma`, `#ttg.linear`, `#ttg.swizzled_shared`, and `tt.reduce` ops."""
    blocked_attrs: dict[str, ParsedBlockedAttr] = {}
    mma_attrs: dict[str, ParsedMmaAttr] = {}
    linear_attrs: dict[str, ParsedLinearAttr] = {}
    shared_attrs: dict[str, ParsedSwizzledSharedAttr] = {}
    reduces: list[ParsedReduceOp] = []
    dot_dtypes: list[str] = []

    for m in re.finditer(
        r"(#\w+)\s*=\s*#ttg\.blocked<\{sizePerThread\s*=\s*\[([^\]]+)\],\s*"
        r"threadsPerWarp\s*=\s*\[([^\]]+)\],\s*warpsPerCTA\s*=\s*\[([^\]]+)\],\s*"
        r"order\s*=\s*\[([^\]]+)\]\}>",
        text,
        flags=re.DOTALL,
    ):
        alias = m.group(1)
        blocked_attrs[alias] = ParsedBlockedAttr(
            alias=alias,
            size_per_thread=_parse_int_tuple(m.group(2)),
            threads_per_warp=_parse_int_tuple(m.group(3)),
            warps_per_cta=_parse_int_tuple(m.group(4)),
            order=_parse_int_tuple(m.group(5)),
        )

    for m in re.finditer(
        r"(#\w+)\s*=\s*#ttg\.nvidia_mma<\{versionMajor\s*=\s*(\d+),\s*"
        r"versionMinor\s*=\s*(\d+),\s*warpsPerCTA\s*=\s*\[([^\]]+)\],\s*"
        r"instrShape\s*=\s*\[([^\]]+)\]\}>",
        text,
        flags=re.DOTALL,
    ):
        alias = m.group(1)
        mma_attrs[alias] = ParsedMmaAttr(
            alias=alias,
            version_major=int(m.group(2)),
            version_minor=int(m.group(3)),
            warps_per_cta=_parse_int_tuple(m.group(4)),
            instr_shape=_parse_int_tuple(m.group(5)),
        )

    for m in re.finditer(
        r"(#\w+)\s*=\s*#ttg\.linear<\{register\s*=\s*\[(.*?)\],\s*"
        r"lane\s*=\s*\[(.*?)\],\s*warp\s*=\s*\[(.*?)\],\s*block\s*=\s*\[(.*?)\]\}>",
        text,
        flags=re.DOTALL,
    ):
        alias = m.group(1)
        linear_attrs[alias] = ParsedLinearAttr(
            alias=alias,
            register=_parse_nested_int_tuples(m.group(2)),
            lane=_parse_nested_int_tuples(m.group(3)),
            warp=_parse_nested_int_tuples(m.group(4)),
            block=_parse_nested_int_tuples(m.group(5)),
        )

    for m in re.finditer(
        r"(#\w+)\s*=\s*#ttg\.swizzled_shared<\{vec\s*=\s*(\d+),\s*perPhase\s*=\s*(\d+),\s*"
        r"maxPhase\s*=\s*(\d+),\s*order\s*=\s*\[([^\]]+)\]\}>",
        text,
        flags=re.DOTALL,
    ):
        alias = m.group(1)
        shared_attrs[alias] = ParsedSwizzledSharedAttr(
            alias=alias,
            vec=int(m.group(2)),
            per_phase=int(m.group(3)),
            max_phase=int(m.group(4)),
            order=_parse_int_tuple(m.group(5)),
        )

    # Extract `"tt.reduce"(...) <{axis = A : i32}> ({ ... }) : (tensor<...xdtype, #enc>) -> ...`
    for m in re.finditer(
        r'"tt\.reduce"\([^)]+\)\s*<?\{axis\s*=\s*(\d+)\s*:\s*i32\}>?\s*(\{(.*?)\}|(\(\{(.*?)\}\)))\s*:\s*'
        r"\(tensor<(\d+(?:x\d+)*)x([a-z][a-z0-9]*),\s*(#\w+)>\)",
        text,
        flags=re.DOTALL,
    ):
        axis = int(m.group(1))
        body = m.group(5) if m.group(5) is not None else (m.group(3) or "")
        shape = tuple(int(d) for d in m.group(6).split("x"))
        dtype = m.group(7)
        enc = m.group(8)
        clean_body = re.sub(r"//[^\n]*", "", body)
        has_unsealed_addf = bool(re.search(r"\barith\.addf\b", clean_body))
        has_inline_fadd_rn = bool(re.search(r"\badd\.rn(?:\.ftz)?\.f(?:16|32|64)\b", clean_body))
        spt_ax, elems_ax = _compute_reduce_elems_per_thread(
            shape, axis, enc, blocked_attrs, mma_attrs, linear_attrs
        )
        reduces.append(
            ParsedReduceOp(
                shape=shape,
                dtype=dtype,
                encoding_alias=enc,
                axis=axis,
                has_unsealed_addf=has_unsealed_addf,
                has_inline_fadd_rn=has_inline_fadd_rn,
                size_per_thread_on_axis=spt_ax,
                elems_per_thread_on_axis=elems_ax,
            )
        )

    dot_dtypes = [m.group(1) for m in re.finditer(r"tt\.dot\b[^\n]+->\s*tensor<[0-9x]+x([a-z0-9]+),", text)]

    m_w = re.search(r'"ttg\.num-warps"\s*=\s*(\d+)', text)
    m_t = re.search(r'ttg\.target\s*=\s*"([^"]+)"', text)

    return ParsedTTGIRModule(
        source_name=source_name,
        blocked_attrs=blocked_attrs,
        mma_attrs=mma_attrs,
        linear_attrs=linear_attrs,
        shared_attrs=shared_attrs,
        reduces=reduces,
        dot_dtypes=dot_dtypes,
        num_warps=int(m_w.group(1)) if m_w else None,
        target=m_t.group(1) if m_t else None,
    )


def _log2_exact(val: int) -> int:
    if val <= 0 or (val & (val - 1)) != 0:
        raise ValueError(f"Expected power of 2, got {val}")
    return val.bit_length() - 1


def blocked_attr_to_schedule(
    attr: ParsedBlockedAttr,
    shape: tuple[int, int],
    reduce_axis: int = 1,
    swizzle_bits: int = 0,
    name: str = "",
) -> TypedReductionSchedule:
    """
    Convert a parsed 2D `#ttg.blocked` attribute and tensor shape `(M, N)` into an exact
    `LinearLayout` + `TypedReductionSchedule` (following Triton's exact BlockedEncoding semantics).
    """
    M, N = shape
    assert len(attr.size_per_thread) == 2 and reduce_axis in (0, 1)
    d_dims = [_log2_exact(M), _log2_exact(N)]
    out_axis = 1 - reduce_axis

    s_bits = [_log2_exact(x) for x in attr.size_per_thread]
    t_bits = [_log2_exact(x) for x in attr.threads_per_warp]
    w_bits = [_log2_exact(x) for x in attr.warps_per_cta]
    order = attr.order  # order[0] is fastest-varying (innermost) dimension

    # Remaining tile repeat bits per dimension go into upper Reg bits
    rep_bits = [d_dims[ax] - (s_bits[ax] + t_bits[ax] + w_bits[ax]) for ax in (0, 1)]
    if rep_bits[0] < 0 or rep_bits[1] < 0:
        raise ValueError(f"Blocked attr {attr} exceeds tensor shape {shape}")

    d_reg = s_bits[0] + s_bits[1] + rep_bits[0] + rep_bits[1]
    d_thr = t_bits[0] + t_bits[1]
    d_wrp = w_bits[0] + w_bits[1]
    hw_dims = {"Reg": d_reg, "Thr": d_thr, "Wrp": d_wrp, "CTA_K": 0, "Iter_K": 0}

    L_out_cols = [0] * (d_reg + d_thr + d_wrp)
    L_red_cols = [0] * (d_reg + d_thr + d_wrp)
    reg_red: list[int] = []
    thr_red: list[int] = []
    wrp_red: list[int] = []

    bit_cursor = [0, 0]  # Next unassigned logical bit per axis [0, 1]

    def assign(level_offset: int, level_list: list[int] | None, axis: int, count: int, cursor_idx: int) -> int:
        for _ in range(count):
            logical_bit = bit_cursor[axis]
            bit_cursor[axis] += 1
            if axis == reduce_axis:
                L_red_cols[cursor_idx] = 1 << logical_bit
                if level_list is not None:
                    level_list.append(1 << cursor_idx)
            else:
                L_out_cols[cursor_idx] = 1 << logical_bit
            cursor_idx += 1
        return cursor_idx

    # 1. Reg (sizePerThread in `order`)
    reg_cur = 0
    for ax in order:
        reg_cur = assign(0, reg_red, ax, s_bits[ax], reg_cur)

    # 2. Thr (threadsPerWarp in `order`)
    thr_cur = d_reg
    for ax in order:
        thr_cur = assign(d_reg, thr_red, ax, t_bits[ax], thr_cur)

    # 3. Wrp (warpsPerCTA in `order`)
    wrp_cur = d_reg + d_thr
    for ax in order:
        wrp_cur = assign(d_reg + d_thr, wrp_red, ax, w_bits[ax], wrp_cur)

    # 4. Upper Reg tile-repeat bits in `order`
    for ax in order:
        reg_cur = assign(0, reg_red, ax, rep_bits[ax], reg_cur)

    if swizzle_bits > 0:
        mask = (1 << min(swizzle_bits, d_dims[out_axis], d_dims[reduce_axis])) - 1
        for i in range(len(L_out_cols)):
            L_red_cols[i] ^= L_out_cols[i] & mask

    lay = LinearLayout(
        hw_dims=hw_dims,
        d_out=d_dims[out_axis],
        d_red=d_dims[reduce_axis],
        L_out_cols=tuple(L_out_cols),
        L_red_cols=tuple(L_red_cols),
    )
    stages: list[ReductionStage] = []
    if reg_red:
        stages.append(ReductionStage("Butterfly", tuple(reg_red)))
    if thr_red:
        stages.append(ReductionStage("Butterfly", tuple(thr_red)))
    if wrp_red:
        stages.append(ReductionStage("Butterfly", tuple(wrp_red)))

    return TypedReductionSchedule(
        layout=lay,
        stages=stages,
        name=name or f"blocked_{M}x{N}_{attr.alias}",
    )


def mma_attr_to_schedule(
    attr: ParsedMmaAttr,
    shape: tuple[int, int],
    reduce_axis: int = 1,
    swizzle_bits: int = 0,
    name: str = "",
) -> TypedReductionSchedule:
    """
    Convert a parsed `#ttg.nvidia_mma` attribute (`versionMajor = 2` m16n8 or `versionMajor = 3`
    wgmma m64n*) and tensor shape `(M, N)` into an exact `LinearLayout` + `TypedReductionSchedule`.
    """
    assert reduce_axis == 1, "Row-reduction (axis=1) over MMA accumulator"
    M, N = shape
    d_m = _log2_exact(M)
    d_n = _log2_exact(N)
    wm, wn = attr.warps_per_cta
    d_wm = _log2_exact(wm)
    d_wn = _log2_exact(wn)
    d_thr = 5
    d_wrp = d_wm + d_wn
    d_reg = (d_m + d_n) - (d_thr + d_wrp)
    if d_reg < 2:
        raise ValueError(f"Shape {shape} too small for MMA {attr}")

    hw_dims = {"Reg": d_reg, "Thr": d_thr, "Wrp": d_wrp, "CTA_K": 0, "Iter_K": 0}
    L_out_cols = [0] * (d_reg + d_thr + d_wrp)
    L_red_cols = [0] * (d_reg + d_thr + d_wrp)
    reg_red: list[int] = []
    thr_red: list[int] = []
    wrp_red: list[int] = []

    def set_out(lvl: str, bit: int, m_bit: int) -> None:
        idx = bit if lvl == "Reg" else (d_reg + bit if lvl == "Thr" else d_reg + d_thr + bit)
        L_out_cols[idx] = 1 << m_bit

    def set_red(lvl: str, bit: int, n_bit: int) -> None:
        idx = bit if lvl == "Reg" else (d_reg + bit if lvl == "Thr" else d_reg + d_thr + bit)
        L_red_cols[idx] = 1 << n_bit
        if lvl == "Reg":
            reg_red.append(1 << idx)
        elif lvl == "Thr":
            thr_red.append(1 << idx)
        else:
            wrp_red.append(1 << idx)

    if attr.version_major == 2:
        # PTX mma.sync.m16n8 fragment: r0->n0, r1->m3, t0->n1, t1->n2, t2..t4->m0..m2
        set_red("Reg", 0, 0)
        set_out("Reg", 1, 3)
        set_red("Thr", 0, 1)
        set_red("Thr", 1, 2)
        set_out("Thr", 2, 0)
        set_out("Thr", 3, 1)
        set_out("Thr", 4, 2)

        # Warps: Triton orders fastest N warps then M warps
        w_cur = 0
        for b in range(d_wn):
            set_red("Wrp", w_cur, 3 + b)
            w_cur += 1
        for b in range(d_wm):
            set_out("Wrp", w_cur, 4 + b)
            w_cur += 1

        # Remaining N and M tile-repeat bits in Reg
        r_cur = 2
        for nb in range(3 + d_wn, d_n):
            set_red("Reg", r_cur, nb)
            r_cur += 1
        for mb in range(4 + d_wm, d_m):
            set_out("Reg", r_cur, mb)
            r_cur += 1
    elif attr.version_major == 3:
        # Hopper WGMMA m64n*: r0->n0, r1->n1, r2->m3, t0..t1->n2..n3, t2..t4->m0..m2, w0..w1->m4..m5
        set_red("Reg", 0, 0)
        set_red("Reg", 1, 1)
        set_out("Reg", 2, 3)
        set_red("Thr", 0, 2)
        set_red("Thr", 1, 3)
        set_out("Thr", 2, 0)
        set_out("Thr", 3, 1)
        set_out("Thr", 4, 2)
        w_cur = 0
        for b in range(d_wm):
            set_out("Wrp", w_cur, 4 + b)
            w_cur += 1
        for b in range(d_wn):
            set_red("Wrp", w_cur, 4 + b)
            w_cur += 1
        r_cur = 3
        for nb in range(4 + d_wn, d_n):
            set_red("Reg", r_cur, nb)
            r_cur += 1
        for mb in range(4 + d_wm, d_m):
            set_out("Reg", r_cur, mb)
            r_cur += 1
    else:
        raise ValueError(f"Unsupported MMA versionMajor={attr.version_major}")

    if swizzle_bits > 0:
        mask = (1 << min(swizzle_bits, d_m, d_n)) - 1
        for i in range(len(L_out_cols)):
            L_red_cols[i] ^= L_out_cols[i] & mask

    lay = LinearLayout(
        hw_dims=hw_dims,
        d_out=d_m,
        d_red=d_n,
        L_out_cols=tuple(L_out_cols),
        L_red_cols=tuple(L_red_cols),
    )
    stages: list[ReductionStage] = []
    if reg_red:
        stages.append(ReductionStage("Butterfly", tuple(reg_red)))
    if thr_red:
        stages.append(ReductionStage("Butterfly", tuple(thr_red)))
    if wrp_red:
        stages.append(ReductionStage("Butterfly", tuple(wrp_red)))

    return TypedReductionSchedule(
        layout=lay,
        stages=stages,
        name=name or f"mma_v{attr.version_major}_{M}x{N}_w{wm}x{wn}",
    )


def linear_attr_to_schedule(
    attr: ParsedLinearAttr,
    reduce_axis: int = 1,
    name: str = "",
) -> TypedReductionSchedule:
    """
    Convert a Triton `#ttg.linear<{register=..., lane=..., warp=..., block=...}>` basis directly
    into a `LinearLayout` + `TypedReductionSchedule` (filtering broadcast `[0, 0]` basis columns).
    """
    out_axis = 1 - reduce_axis
    reg_vecs = [v for v in attr.register if v[0] != 0 or v[1] != 0]
    thr_vecs = [v for v in attr.lane if v[0] != 0 or v[1] != 0]
    wrp_vecs = [v for v in attr.warp if v[0] != 0 or v[1] != 0]

    all_vecs = reg_vecs + thr_vecs + wrp_vecs
    max_out = max((v[out_axis] for v in all_vecs), default=0)
    max_red = max((v[reduce_axis] for v in all_vecs), default=0)
    d_out = max_out.bit_length()
    d_red = max_red.bit_length()

    hw_dims = {"Reg": len(reg_vecs), "Thr": len(thr_vecs), "Wrp": len(wrp_vecs), "CTA_K": 0, "Iter_K": 0}
    L_out_cols = tuple(v[out_axis] for v in all_vecs)
    L_red_cols = tuple(v[reduce_axis] for v in all_vecs)

    reg_red = tuple(1 << i for i, v in enumerate(reg_vecs) if v[out_axis] == 0 and v[reduce_axis] != 0)
    thr_off = len(reg_vecs)
    thr_red = tuple(1 << (thr_off + i) for i, v in enumerate(thr_vecs) if v[out_axis] == 0 and v[reduce_axis] != 0)
    wrp_off = thr_off + len(thr_vecs)
    wrp_red = tuple(1 << (wrp_off + i) for i, v in enumerate(wrp_vecs) if v[out_axis] == 0 and v[reduce_axis] != 0)

    lay = LinearLayout(
        hw_dims=hw_dims,
        d_out=d_out,
        d_red=d_red,
        L_out_cols=L_out_cols,
        L_red_cols=L_red_cols,
    )
    stages: list[ReductionStage] = []
    if reg_red:
        stages.append(ReductionStage("Butterfly", reg_red))
    if thr_red:
        stages.append(ReductionStage("Butterfly", thr_red))
    if wrp_red:
        stages.append(ReductionStage("Butterfly", wrp_red))
    return TypedReductionSchedule(layout=lay, stages=stages, name=name or f"linear_{attr.alias}")


def extract_reduce_schedules_from_ttgir(mod: ParsedTTGIRModule) -> list[tuple[ParsedReduceOp, TypedReductionSchedule]]:
    """Convert every 2D `tt.reduce` op in a parsed TTGIR module into a `TypedReductionSchedule`."""
    results: list[tuple[ParsedReduceOp, TypedReductionSchedule]] = []
    for idx, red in enumerate(mod.reduces):
        if len(red.shape) != 2:
            continue
        enc = red.encoding_alias
        if enc in mod.mma_attrs:
            sched = mma_attr_to_schedule(
                mod.mma_attrs[enc],
                shape=(red.shape[0], red.shape[1]),
                reduce_axis=red.axis,
                name=f"{mod.source_name}:reduce{idx}:{enc}",
            )
            results.append((red, sched))
        elif enc in mod.blocked_attrs:
            sched = blocked_attr_to_schedule(
                mod.blocked_attrs[enc],
                shape=(red.shape[0], red.shape[1]),
                reduce_axis=red.axis,
                name=f"{mod.source_name}:reduce{idx}:{enc}",
            )
            results.append((red, sched))
        elif enc in mod.linear_attrs:
            sched = linear_attr_to_schedule(
                mod.linear_attrs[enc],
                reduce_axis=red.axis,
                name=f"{mod.source_name}:reduce{idx}:{enc}",
            )
            results.append((red, sched))
    return results


# ---------------------------------------------------------------------------
# 2. TTGIR Intra-Thread Layer-2 `.rn` Sealing Auditor
# ---------------------------------------------------------------------------

_FLOAT_TTGIR_DTYPES: frozenset[str] = frozenset({"f16", "bf16", "f32", "f64"})


@dataclass(frozen=True)
class TTGIRSealingViolation:
    reduce_index: int
    shape: tuple[int, ...]
    dtype: str
    encoding_alias: str
    axis: int
    size_per_thread_on_axis: int
    elems_per_thread_on_axis: int
    reason: str


@dataclass(frozen=True)
class TTGIRSealingAuditReport:
    source_name: str
    total_reduces: int
    float_reduces: int
    sealed_rn_reduces: int
    single_elem_per_thread_reduces: int
    violations: tuple[TTGIRSealingViolation, ...]
    has_unsealed_intra_thread_reduce: bool
    is_compliant: bool


def audit_ttgir_sealing(
    mod_or_text: ParsedTTGIRModule | str,
    source_name: str = "<ttgir>",
) -> TTGIRSealingAuditReport:
    """
    Audit a `ParsedTTGIRModule` or raw `.ttgir` string for unsealed Layer-2 intra-thread
    floating-point reductions (`dtype in {"f16", "bf16", "f32", "f64"}` where
    `has_unsealed_addf and elems_per_thread_on_axis > 1`), which LLVM / `ptxas` can
    re-associate differently across GPU architectures (`sm_90` vs `sm_100`).
    """
    mod = (
        parse_ttgir_text(mod_or_text, source_name=source_name)
        if isinstance(mod_or_text, str)
        else mod_or_text
    )
    violations: list[TTGIRSealingViolation] = []
    float_reduces = 0
    sealed_rn = 0
    single_elem = 0

    for idx, red in enumerate(mod.reduces):
        if red.dtype not in _FLOAT_TTGIR_DTYPES:
            continue
        float_reduces += 1
        if red.has_inline_fadd_rn and not red.has_unsealed_addf:
            sealed_rn += 1
        if red.elems_per_thread_on_axis <= 1:
            single_elem += 1
        if red.has_unsealed_addf and red.elems_per_thread_on_axis > 1:
            shape_str = "x".join(str(d) for d in red.shape)
            violations.append(
                TTGIRSealingViolation(
                    reduce_index=idx,
                    shape=red.shape,
                    dtype=red.dtype,
                    encoding_alias=red.encoding_alias,
                    axis=red.axis,
                    size_per_thread_on_axis=red.size_per_thread_on_axis,
                    elems_per_thread_on_axis=red.elems_per_thread_on_axis,
                    reason=(
                        f"Unsealed arith.addf in tt.reduce #{idx} on "
                        f"tensor<{shape_str}x{red.dtype}, {red.encoding_alias}> axis={red.axis} "
                        f"with elems_per_thread_on_axis={red.elems_per_thread_on_axis} "
                        f"(sizePerThread={red.size_per_thread_on_axis})"
                    ),
                )
            )

    has_unsealed = len(violations) > 0
    return TTGIRSealingAuditReport(
        source_name=mod.source_name,
        total_reduces=len(mod.reduces),
        float_reduces=float_reduces,
        sealed_rn_reduces=sealed_rn,
        single_elem_per_thread_reduces=single_elem,
        violations=tuple(violations),
        has_unsealed_intra_thread_reduce=has_unsealed,
        is_compliant=not has_unsealed,
    )


# ---------------------------------------------------------------------------
# 3. PTX & SASS Lower-Compiler Compliance Auditors
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PTXAuditReport:
    source_name: str
    explicit_rn_ops: int
    unqualified_mul_f32_ops: int
    unqualified_add_sub_f32_ops: int
    unqualified_fma_f32_ops: int
    fma_rn_f32_ops: int
    approx_transcendentals: dict[str, int]
    fp16_accum_ops: int
    tf32_mma_ops: int
    neg_zero_constants: int
    pos_zero_constants: int
    vote_any_ops: int
    has_contractible_mul_add_pair: bool
    has_approx_transcendentals: bool
    has_accum_downgrade: bool


def audit_ptx(ptx_text: str, source_name: str = "<ptx>") -> PTXAuditReport:
    """
    Audit PTX instruction stream for lower-compiler numerical soundness hazards:
      - Unqualified `mul.f32` + `add.f32`/`sub.f32` (which `ptxas` may contract to FFMA),
      - Explicit `.rn` ops (`add.rn.f32`, `mul.rn.f32`, `sub.rn.f32`, `fma.rn.f32`, `rcp.rn.f32`),
      - `.approx` transcendentals (`ex2.approx`, `rcp.approx`, `lg2.approx`, `sin.approx`, `rsqrt.approx`),
      - Accumulator width downgrades (`mma.sync...f16.f16.f16.f16`, `fma.rn.f16`, `mma.sync...tf32`),
      - `-0.0f` (`0f80000000`) vs `+0.0f` (`0f00000000`) masked-tail constants,
      - Warp-wide `vote.sync.any` cross-request hazards.
    """
    # Strip single-line // comments so comments never trigger false matches
    clean = re.sub(r"//[^\n]*", "", ptx_text)

    explicit_rn = len(re.findall(r"\b(?:add|sub|mul|div|rcp)\.rn(?:\.ftz)?\.f32\b", clean))
    fma_rn = len(re.findall(r"\bfma\.rn(?:\.ftz)?\.f32\b", clean))
    unqual_mul = len(re.findall(r"\bmul(?:\.ftz)?\.f32\b", clean))
    unqual_add_sub = len(re.findall(r"\b(?:add|sub)(?:\.ftz)?\.f32\b", clean))
    unqual_fma = len(re.findall(r"\bfma(?:\.ftz)?\.f32\b", clean))

    approx_counts: dict[str, int] = {}
    for op_name in ("ex2", "rcp", "lg2", "sin", "cos", "sqrt", "rsqrt", "div"):
        c = len(re.findall(rf"\b{op_name}\.approx(?:\.ftz)?\.f32\b", clean))
        if c > 0:
            approx_counts[f"{op_name}.approx.f32"] = c

    fp16_accum = len(
        re.findall(
            r"\b(?:mma\.sync\.aligned\.[a-z0-9_]+\.f16\.f16\.f16\.f16|(?:add|fma|mul)(?:\.rn)?\.f16x?2?)\b",
            clean,
        )
    )
    tf32_mma = len(re.findall(r"\bmma\.sync\.aligned\.[a-z0-9_]+\.tf32\b", clean))
    neg_zero = len(re.findall(r"\b0f80000000\b", clean, flags=re.IGNORECASE))
    pos_zero = len(re.findall(r"\b0f00000000\b", clean, flags=re.IGNORECASE))
    vote_any = len(re.findall(r"\bvote\.sync\.any\b", clean))

    return PTXAuditReport(
        source_name=source_name,
        explicit_rn_ops=explicit_rn,
        unqualified_mul_f32_ops=unqual_mul,
        unqualified_add_sub_f32_ops=unqual_add_sub,
        unqualified_fma_f32_ops=unqual_fma,
        fma_rn_f32_ops=fma_rn,
        approx_transcendentals=approx_counts,
        fp16_accum_ops=fp16_accum,
        tf32_mma_ops=tf32_mma,
        neg_zero_constants=neg_zero,
        pos_zero_constants=pos_zero,
        vote_any_ops=vote_any,
        has_contractible_mul_add_pair=((unqual_mul > 0 and unqual_add_sub > 0) or unqual_fma > 0),
        has_approx_transcendentals=(len(approx_counts) > 0),
        has_accum_downgrade=(fp16_accum > 0 or tf32_mma > 0),
    )


@dataclass(frozen=True)
class SASSFunctionAudit:
    function_name: str
    ffma_count: int
    fmul_count: int
    fadd_count: int
    hmma_f32_bf16_count: int
    hmma_f16_f16_count: int
    hmma_tf32_count: int
    hfma2_hadd2_count: int
    mufu_ops: dict[str, int]
    vote_any_count: int
    neg_rz_fadd_count: int
    pos_rz_fadd_count: int


def audit_sass_functions(sass_text: str) -> list[SASSFunctionAudit]:
    """
    Split a `cuobjdump --dump-sass` dump into per-kernel functions and audit each function's
    SASS opcodes for FFMA contraction, FMUL+FADD separation, HMMA accumulator dtype, MUFU
    approximate transcendentals, VOTE.ANY cross-request warp votes, and `-RZ` vs `RZ` tail padding.
    """
    parts = re.split(r"(?=Function\s*:\s*\S+)", sass_text)
    audits: list[SASSFunctionAudit] = []

    for part in parts:
        m_fn = re.match(r"Function\s*:\s*(\S+)", part)
        if not m_fn:
            continue
        fn_name = m_fn.group(1)

        # Extract instruction text lines (ignoring hex encodings /* 0x... */)
        instr_lines: list[str] = []
        for line in part.splitlines():
            if "/*" not in line or ";" not in line:
                continue
            body = re.sub(r"/\*.*?\*/", "", line).strip()
            if body:
                instr_lines.append(body)
        joined = "\n".join(instr_lines)

        ffma = len(re.findall(r"\bFFMA(?:\.[A-Z0-9]+)*\b", joined))
        fmul = len(re.findall(r"\bFMUL(?:\.[A-Z0-9]+)*\b", joined))
        fadd = len(re.findall(r"\bFADD(?:\.[A-Z0-9]+)*\b", joined))
        hmma_bf16 = len(re.findall(r"\bHMMA\.\d+\.F32\.BF16\b", joined))
        hmma_f16 = len(re.findall(r"\bHMMA\.\d+\.F16\.F16\b", joined))
        hmma_tf32 = len(re.findall(r"\bHMMA\.\d+\.F32\.TF32\b", joined))
        hfma2 = len(re.findall(r"\b(?:HFMA2|HADD2|HMUL2)(?:\.[A-Z0-9]+)*\b", joined))

        mufu_ops: dict[str, int] = {}
        for m_op in re.findall(r"\b(MUFU\.[A-Z0-9]+)\b", joined):
            mufu_ops[m_op] = mufu_ops.get(m_op, 0) + 1

        vote_any = len(re.findall(r"\bVOTE\.ANY\b", joined))
        neg_rz_fadd = len(re.findall(r"\bFADD\b[^;]*-RZ\b", joined))
        pos_rz_fadd = len(re.findall(r"\bFADD\b[^;]*(?<!-)\bRZ\b", joined))

        audits.append(
            SASSFunctionAudit(
                function_name=fn_name,
                ffma_count=ffma,
                fmul_count=fmul,
                fadd_count=fadd,
                hmma_f32_bf16_count=hmma_bf16,
                hmma_f16_f16_count=hmma_f16,
                hmma_tf32_count=hmma_tf32,
                hfma2_hadd2_count=hfma2,
                mufu_ops=mufu_ops,
                vote_any_count=vote_any,
                neg_rz_fadd_count=neg_rz_fadd,
                pos_rz_fadd_count=pos_rz_fadd,
            )
        )
    return audits
