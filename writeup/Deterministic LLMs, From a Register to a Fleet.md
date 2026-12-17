*Patrick Herbert*
[GitHub Repo](https://github.com/pherber3/fleet-invariant-ops)
[Part 2 →](part2.html)
# Intro

*"In theory, there is no difference between theory and practice. In practice, there is."*

*In theory*, one row of a matrix multiply never depends on the rows beside it. Load a fixed checkpoint, set temperature to zero, and the same prompt should return the same completion every time you ask.

*In practice*, the tokens wander. They agree for ten, twenty, or a hundred steps, then split into different branches.

We do not have to solve this mystery from scratch. [Thinking Machines (TML)](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) already did the detective work. In floating-point arithmetic, `a + b` equals `b + a`, but `(a + b) + c` does not always equal `a + (b + c)`. As server traffic changes the batch size, cuBLAS picks different tile shapes, moving those parentheses and flipping low-order bits. Lock every layer to one fixed schedule, and a GPU will finally say the same thing twice.

That lock also shuts off everything dynamic in the stack, dropping autotuners and Split-K reductions. cuBLAS swaps tile shapes for a reason: a prefill of 4,000 tokens and a decode step of 4 need very different shapes to stay fast. Freeze a single 128×128 tile across every batch size, and small decode batches leave most of the silicon idle. On Qwen3-8B, serving slowed from 26 seconds to 42.

Those guarantees also stop at the edge of one GPU, right where reinforcement learning needs them most. During RL, one pool of GPUs samples rollouts while another scores them to update weights. A small rounding gap between the two sides pulls their log-probabilities apart. TML showed that this drift can push KL upward until reward collapses, and that matching sampler and trainer bit for bit drops the KL curve to zero. Shard a model across four chips with tensor parallelism, though, and NCCL swaps its own reduction trees as tensors change size. Sample rollouts on H100s while training on B200s, and the two generations can return different bits.

All of these limits come from one frozen shape. It turns out this is an unnecessary constraint: any schedule that preserves the same pairings along the reduction tree produces the exact same bits. Once you know which schedules share a tree, the autotuner can move freely again. It stays within ~20% of cuBLAS on one GPU (beating it on some shapes) and beats NCCL on decode-sized all-reduces across tensor-parallel GPUs. Put together, it runs a 300-step RL loop across separate nodes, chip generations (H100 and B200), tensor-parallel sizes, and batch shapes with exactly zero KL between sampler and learner. We will use LLMs to demonstrate these reduction rules, but they apply to any model running on GPUs (and, to an extent, other accelerators).

---
# What floats actually care about

Suppose you have four floating-point numbers to add: `[a, b, c, d]`. Write out `(a + b) + (c + d)`. IEEE-754 addition is commutative, not associative. Swap `a` with `b`, or swap the two halves to compute `(c + d) + (a + b)`, and every rounding step adds the same two operands. The bits change only when you reach across the parentheses to pair `a` with `c`.

Take `[2^30, -2^30, 1, 0]` in fp32. Under `(a + b) + (c + d)`, the left pair cancels to 0, the right sums to 1, and the final sum is 1.0. Pair `2^30` with 1 instead, and `2^30 + 1` rounds back to `2^30`. Subtract `2^30`, and you get 0.0.

On a GPU, compilers rearrange positions constantly. Kernels XOR thread and element indices to avoid bank conflicts in shared memory, a trick called swizzling. When batch sizes change, Triton shifts how elements land across registers, threads, and warps. Every move permutes the order in which numbers enter the sum. Some reach across the parentheses. How do you tell which ones?

## Parentheses are hardware

A GPU groups threads into warps of 32. Inside a warp, each thread has a lane from 0 to 31, and each thread holds its own values in registers. Across these three levels, the hardware adds in a fixed order: registers first, lanes next, warps last. Give two lanes two numbers apiece, and each adds its own two registers before anything crosses the warp.

$$\underbrace{\underbrace{(\underbrace{a}_{\text{reg 0}} + \underbrace{b}_{\text{reg 1}})}_{\text{lane 0}} + \underbrace{(\underbrace{c}_{\text{reg 0}} + \underbrace{d}_{\text{reg 1}})}_{\text{lane 1}}}_{\text{warp}}$$

Each pair of parentheses is one lane. Lane 0 holds `[a, b]` and lane 1 holds `[c, d]`, so the kernel computes `(a + b) + (c + d)`. Reorder the values inside a lane, or trade the two lanes whole, and the bits match. Put `[a, c]` in lane 0 and `[b, d]` in lane 1, and the same instructions compute `(a + c) + (b + d)`, turning 1.0 into 0.0 in the example above.

The question becomes: which assignments keep each lane's group together? For thousands of elements, we need better bookkeeping than parentheses.

## Every position is a string of bits

Number the elements by their position in the tensor, and write those positions in binary. This is each element's **logical index**:

| Element       | `a`  | `b`  | `c`  | `d`  |
| ------------- | ---- | ---- | ---- | ---- |
| Logical index | `00` | `01` | `10` | `11` |

Flip one bit and watch what moves:
- Flip the last bit: `a ↔ b`, `c ↔ d`. Both pairs stay inside their parentheses.
- Flip the first bit: `a ↔ c`, `b ↔ d`. Elements cross between them.

The first bit picks which pair of parentheses an element belongs to; the last bit picks its spot inside that pair.

On the hardware side, each value lives at a **hardware location**: one register of one lane in one warp. Write a location's lane and register as bits (lane first), and you get its **hardware index**. Lane 1, register 0 is `10`.

A **layout** connects the two: it maps every hardware location to the logical index of the element held there. In our starting example, every location holds the element whose logical index matches its own hardware index. Lane 1, register 0 (`10`) holds `c` (`10`). Call this the **identity layout**.

## Changing the rule

Let lane 1 flip the last bit (its register bit) before loading:
- Lane 1, register 0 (`10`) loads `11`, which is `d`.
- Lane 1, register 1 (`11`) loads `10`, which is `c`.
- Lane 1 now holds `[d, c]`.
- It computes `d + c`, matching `c + d` bit for bit. Safe.

Now let register 1, in both lanes, flip the first bit (its lane bit):
- Lane 0, register 1 (`01`) loads `11`, which is `d`.
- Lane 1, register 1 (`11`) loads `01`, which is `b`.
- Lane 0 now holds `[a, d]` and lane 1 holds `[c, b]`.
- The warp computes `(a + d) + (c + b)`. Broken.

Crossing between lanes is not what broke it. Let *every* location flip the first bit, and every element moves to the other lane. Lane 0 holds `[c, d]` and lane 1 holds `[a, b]`. The lanes swapped, but the same pairs still get added. Safe.

In the broken layout, the first (lane) bit flipped whenever the register bit was 1:

| Lane | Register | First bit |
| ---- | -------- | --------- |
| 0    | 0        | 0         |
| 0    | 1        | 1         |
| 1    | 0        | 1         |
| 1    | 1        | 0         |

Read across each row: the first bit is `lane XOR register`, written $\text{lane} \oplus \text{register}$. XOR is a controlled switch: $x \oplus 0$ leaves $x$ alone, and $x \oplus 1$ flips it. Every layout above uses that one move: flipping some address bits depending on others.

Safe layouts keep each original group together. Which lane a group lands in, and its order inside that lane, do not matter. Our rule is simple: **within a lane, the first bit must flip for every register or for none.** Whether it flips may depend on the lane, never on the register.

## Entering the matrix

Single bits obey arithmetic modulo 2, the finite field $\mathbb{F}_2$: addition is XOR, multiplication is AND. Triton already represents GPU tensor layouts as binary matrices over $\mathbb{F}_2$ ([Zhou et al., 2026](https://doi.org/10.1145/3760250.3762221); see also [Krishna's walkthrough](https://people.eecs.berkeley.edu/~krishna/kernel/tensor-layouts-1.html)). Over $\mathbb{F}_2$, every layout computes each bit of the logical index as the XOR of some hardware bits. Tile changes and swizzles like `col ^ row` work the same way. We only have to record, for each logical bit, which hardware bits feed into it. A binary matrix does that: one row per logical bit, one column per hardware bit, and a 1 wherever that logical bit depends on that hardware bit.

By convention, the rows list the last bit on top, and the columns run from the lowest hardware level up, the same order the hardware adds in. Our identity layout (last bit = register, first bit = lane) is:

$$
I \;=\;
\begin{array}{r|cc}
 & \text{reg} & \text{lane} \\ \hline
\text{last bit} & 1 & 0 \\
\text{first bit} & 0 & 1
\end{array}
$$

Each row is one logical bit, and its 1s mark the hardware bits that determine it. In the identity, the last-bit row has a single 1 under reg, so the last bit is just the register bit. The first bit is just the lane bit. When a row has multiple 1s, we XOR all of those hardware bits together.

In the broken layout, the last bit is still the register bit, while the first bit is $\text{reg} \oplus \text{lane}$, so the bottom row gets a 1 under both columns:

$$
M \;=\;
\begin{array}{r|cc}
 & \text{reg} & \text{lane} \\ \hline
\text{last bit} & 1 & 0 \\
\text{first bit} & 1 & 1
\end{array}
$$

Applying the layout is a matrix-vector product, $y = Mx \pmod 2$, where $x = (\text{reg}, \text{lane})^T$ holds the hardware bits and $y = (\text{last}, \text{first})^T$ holds the logical index. Multiply with AND, add with XOR. For lane 1, register 1, $x = (1, 1)^T$:

$$
\begin{pmatrix} 1 & 0 \\ 1 & 1 \end{pmatrix}
\begin{pmatrix} 1 \\ 1 \end{pmatrix}
=
\begin{pmatrix} 1 \cdot 1 + 0 \cdot 1 \\ 1 \cdot 1 + 1 \cdot 1 \end{pmatrix}
=
\begin{pmatrix} 1 \\ 0 \end{pmatrix} \pmod 2
$$

Last bit 1, first bit 0: written normally, that is logical index `01`, which is `b`, the exact result we worked out by hand.

Our rule about first bits now becomes a rule about matrix entries. Put a 1 below the diagonal, and the first bit depends on the register: register 1 crosses into the other parentheses while register 0 stays put, splitting the groups. Put a 1 above the diagonal, and only the last bit depends on the lane. Because the lane bit stays constant inside a lane, it either flips nothing or flips the last bit for both registers at once. Lane 1 swaps its pair to `[d, c]`, the first safe layout we tried.

Now swap the two rows in $I$:

$$
\begin{array}{r|cc}
 & \text{reg} & \text{lane} \\ \hline
\text{last bit} & 0 & 1 \\
\text{first bit} & 1 & 0
\end{array}
$$

The first bit depends on the register again, and lane 0 ends up holding `[a, c]`. Broken. What about this matrix?

$$
\begin{array}{r|cc}
 & \text{reg} & \text{lane} \\ \hline
\text{last bit} & 1 & 1 \\
\text{first bit} & 0 & 0
\end{array}
$$

Nothing sits below the diagonal: the first bit depends on nothing, so it stays 0. Work out the product and the four locations hold `a, b, b, a` (Mamma Mia!).

Another constraint: the layout needs to give every original element a place, so this matrix is broken. A reduction needs an exact one-to-one mapping (bijective), so its matrix must be invertible: $\det(M) \neq 0$. For a triangular matrix, the determinant is the product along the diagonal, and over $\mathbb{F}_2$ the only nonzero value is 1. That gives our final rule: **a layout preserves the bits when its matrix is upper triangular with 1s on the diagonal**, also called unit upper triangular.

Constant offsets come for free. A layout can XOR a fixed constant $c$ into every index: $y = Mx \oplus c$. That flips the same bits at every location, either swapping registers in every lane at once or trading whole lanes. Neither splits a group. This is also why a swizzle like `row ^ col` acts like a constant shift inside any single row: the row bits do not change across that row.

## Scaling up

Add a warp bit and the rule extends as expected. The matrix becomes $3 \times 3$: rows for last, middle, and first bits; columns for register, lane, and warp:

$$
\begin{array}{r|ccc}
 & \text{reg} & \text{lane} & \text{warp} \\ \hline
\text{last bit} & 1 & * & * \\
\text{middle bit} & 0 & 1 & * \\
\text{first bit} & 0 & 0 & 1
\end{array}
$$

The last bit can depend on anything. The middle bit can depend on the lane or the warp, never the register. The first bit can depend only on the warp. Each bit may depend on its own level (more on that in a moment) or any level that adds later, never on a level that adds earlier.

![[nondeterminism-visual-2.svg|949]]

A real kernel just has more bits. Take a $32 \times 32$ tile of fp32 split across 4 warps: 128 threads for 1,024 elements, 8 registers per thread. Every hardware location now has a 10-bit hardware index (3 register bits, 5 lane bits, 2 warp bits), mapped to a 10-bit logical index (5 row bits, 5 column bits). Under the identity layout, warp 1, lane 6, register 3 holds row 9, column 19:

$$\overbrace{\underbrace{0\,1}_{\text{warp (4)}}\;\big|\;\underbrace{0\,0\,1\,1\,0}_{\text{lane (32)}}\;\big|\;\underbrace{0\,1\,1}_{\text{reg (8)}}}^{\text{hardware index (10 bits)}} \quad\xrightarrow{\text{layout}}\quad \overbrace{\underbrace{0\,1\,0\,0\,1}_{\text{row (32)}}\;\big|\;\underbrace{1\,0\,0\,1\,1}_{\text{col (32)}}}^{\text{logical index (10 bits)}}$$

Here, both sides read `0100110011`. Kernels rarely use the identity, though: Triton picks an optimized layout to fit the instructions and memory accesses it emits, and that layout changes whenever the tile shape changes.

## Losing our identity

So far we have measured every tile against the tensor's own order, the identity $I$:

$$
I = \begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix}
\;\longleftrightarrow\;
\begin{array}{c|cc}
 & L_0 & L_1 \\ \hline
r_0 & a & c \\
r_1 & b & d
\end{array}
$$

Suppose a 128-row prefill tile $A$ puts `[a, c]` in lane 0 and `[b, d]` in lane 1, while a 16-row decode tile $B$ puts `[a, c]` in lane 0 and `[d, b]` in lane 1:

$$
A = \begin{pmatrix} 0 & 1 \\ 1 & 0 \end{pmatrix}
\;\longleftrightarrow\;
\begin{array}{c|cc}
 & L_0 & L_1 \\ \hline
r_0 & a & b \\
r_1 & c & d
\end{array}
\qquad
B = \begin{pmatrix} 0 & 1 \\ 1 & 1 \end{pmatrix}
\;\longleftrightarrow\;
\begin{array}{c|cc}
 & L_0 & L_1 \\ \hline
r_0 & a & d \\
r_1 & c & b
\end{array}
$$

Against the identity, both matrices put a 1 below the diagonal, so both look broken. Yet both return 0.0. **We only need $B$ to agree with $A$.**

Stop measuring against $I$. We already showed $A$ must be invertible, so $A^{-1}$ exists and reverses the mapping, sending each tensor element back to the hardware location where $A$ kept it. Multiply $A^{-1}$ by $B$, and $A^{-1}B$ maps $B$'s hardware locations straight into $A$'s:

$$
A^{-1} = \begin{pmatrix} 0 & 1 \\ 1 & 0 \end{pmatrix}, \qquad A^{-1}B = \begin{pmatrix} 1 & 1 \\ 0 & 1 \end{pmatrix} \text{ over } \mathbb{F}_2
$$

Now the rows of $A^{-1}B$ are $A$'s hardware bits, and the columns are $B$'s:

$$
A^{-1}B \;=\;
\begin{array}{r|cc}
 & B\text{'s reg} & B\text{'s lane} \\ \hline
A\text{'s reg} & 1 & 1 \\
A\text{'s lane} & 0 & 1
\end{array}
$$

The bottom row ($A$'s lane) depends only on $B$'s lane, so every lane in $B$ holds one of $A$'s groups intact. The top row ($A$'s register) depends on $B$'s register and $B$'s lane, flipping `[b, d]` to `[d, b]` inside lane 1. The sum stays identical.

In $A$'s basis, one matrix multiplication over $\mathbb{F}_2$ checks whether two tile shapes share a reduction tree. Whenever $A^{-1}B$ is unit upper triangular, the 16-row decode tile runs as is, switching shapes across batch sizes at zero runtime cost.

And when a faster decode tile puts a 1 below the diagonal, that matrix shows which registers crossed. Instead of falling back to a frozen kernel, lanes trade **only those entries** before adding, repairing the tree at a small cost so the fast tile still matches $A$.

On an H100 reduction across 12 candidate 4-warp tile layouts (`BLOCK_M` in 16, 64, and 128), unrestricted autotuning flips 42,067 of 65,536 outputs at `M = 16`. Filtering for unit upper-triangular transitions keeps 4 of the 12 layouts at zero shuffles (1.78× faster than freezing the 128-row prefill tile). Repairing the other 8 layouts with two `__shfl_xor_sync` swaps keeps all 12 valid with zero flips, running 3.78× faster warm (3.32× cold-L2) and within 2% of unrestricted autotuning.

---
# Chains, trees, and hardware atoms

Zooming out from single bits to whole Reg, Lane, and Warp blocks, each grey block on the diagonal hides one of three ways a GPU adds: chains, trees, and hardware atoms. They differ in how freely you can reorder their inputs without changing the bits. Trees like `(a + b) + (c + d)` sit between the two extremes.

At the rigid end sit **chains**. When one thread adds four registers in a loop, or walks down the shared dimension $K$ of a matrix multiply, each number piles onto the running total: `(((a + b) + c) + d)`. Almost every tree swap breaks a chain. Flip the halves into `(((c + d) + a) + b)`, and the bits shift. Swap `c` with `d`, and they shift again, because every step rounds against the running total before it. A chain has no green upper triangle and no XOR freedom.

At the free end sit **hardware atoms**. Inside a Tensor Core, each output of one MMA instruction sums 16 products (in bf16). The hardware aligns all 16 onto a shared 25-bit integer grid, adds them exactly, and rounds once at the end. Integer addition is associative, so parentheses vanish: `(a + b) + (c + d)`, `(a + c) + (b + d)`, and `(((a + b) + c) + d)` all return the same bits. Inside an atom, the entire square turns green. Every permutation and every XOR swizzle across those 16 elements survives.

![[nondeterminism-visual-4.svg|949]]

Every output entry of a matrix multiply sums across the shared dimension $K$:

$$C_{i,j} = \sum_{k=0}^{K-1} A_{i,k} B_{k,j}$$

A single output uses two of the three mechanisms: Tensor Cores reduce 16 elements of $K$ at a time, and the loop down $K$ chains those atoms onto a running total. Trees show up wherever partial sums meet across threads and warps, as in RMSNorm or Split-K.

That outer chain is why deterministic inference normally shuts Split-K off. During prefill, one SM walks down $K$ in sequence, folding chunk 0, then 1, then 2 onto its running total. A 4-token decode batch leaves most of the chip's SMs idle, so a fast kernel slices $K$ across separate SMs (Split-K) and merges their partial sums afterward. Slice $K$ differently, or merge the partial sums out of order, and you break the prefill chain. Profiling cuBLAS across 20 batch sizes confirms this: the output bits change at the exact batch sizes where cuBLAS changes its Split-K partition from the B = 1 launch. Tile shapes changed many times while $K$ stayed unsplit, and never flipped a single bit.

Prefill and decode match as soon as they share that outer chain. Pick one fixed chunk width along $K$, a multiple of the 16-element hardware atom, and accumulate each chunk on its own before adding it to the running total. Prefill walks through those chunks sequentially on one SM. Decode computes the exact same chunks in parallel across idle SMs, then adds their partial sums strictly from chunk 0 upward. The outer chain stays locked while everything underneath moves freely for speed.

![[nondeterminism-visual-5.svg|949]]

Hopper and Blackwell happen to share that exact hardware atom. Hopper dispatches `wgmma`, Blackwell moves to `tcgen05` and dedicated tensor memory, and the RTX Pro 6000 uses neither. Yet all three align 16 bf16 products onto a 25-bit grid and round once at the end.[^1] Ada (L4) accumulates 8 elements on a 24-bit grid instead, putting it outside native parity without software emulation.

Lock the outer $K$ chunks and keep trees inside the upper triangle, and H100 matches B200 down to the bit. Across 280 standalone operator tests (14 GEMM, linear, and reduction shapes across 20 batch sizes from 1 to 4,096), `wgmma` and `tcgen05` return 280 identical SHA-256 hashes (as do fixed tiles on isolated single-GPU operators, before engine attention kernels and multi-GPU collectives diverge below).

With the autotuner free again, the speed comes back. Across batches 1 to 4,096, the fleet-invariant kernels hit zero bit flips where cuBLAS drops hundreds, and run up to 13.3× faster than fixed tiles on H100 and 12.5× faster on B200. (The fixed-tile baseline throughout is TML's batch-invariant kernels, which lock every layer to a single tile shape.)

![[nondeterminism-fig-gemm.svg|905]]
**Figure (GEMM, wide vs deep).** BF16 GEMM throughput across 20 batch sizes, B = 1 to 4,096, on H100 (`wgmma`) and B200 (`tcgen05`); batch size on a log scale. Bit flips count bf16 output elements that differ from the B = 1 result, over 57 probe rows. Fixed tiles are TML's batch-invariant kernels. On the wide-N shape cuBLAS never splits K, so it stays bit-stable.

## Atomic habits

Which bits belong inside the green square, and how the atom rounds, depend on the silicon datapath, not just the instruction name. For bf16 on Hopper and Blackwell, one MMA sums 16 products, covering the first 4 bits of $K$. Ada also issues a 16-element bf16 MMA, but its datapath adds it in two 8-element passes, so only 3 bits of $K$ fall inside the green square. For two chips to match, checking $A^{-1}B$ is not enough: both chips must share the same green square. Between Ada and Hopper, the fourth bit of $K$ is free on Hopper and fixed on Ada, so a reordering that is harmless on one chip flips bits on the other.

Lower precision changes the atom again. Hopper's fp8 `wgmma` sums 32 products (5 bits of $K$), aligning them to the largest exponent and truncating the low bits before adding. Probing a 64×32×64 `float8_e4m3fn` dot product on both chips confirms that addition stays order-free inside those 32 elements on both H100 and B200, yet the two chips disagree on rounding: given `[+448², -448², 2^-k]` for `k = 0..9`, H100 `wgmma` truncates all 10 outputs to 0.0, while B200 `tcgen05` returns the exact `2^-k` on all 10. Hopper and Blackwell do not share an fp8 atom.

Block-scaled formats split the green square into blocks. NVFP4 attaches an E4M3 scale to every 16 elements along $K$. One Blackwell MMA (`tcgen05.mma` with `scale_vec::4X`) sums 64 elements, packing 4 scale blocks into a single atom. (MXFP8 uses one scale per 32 elements, which is one full MMA, so its blocks split at the chunk boundary instead.) Inside an NVFP4 atom, the 6 bits of $K$ split into two groups: the low 4 address an element inside a scale block, and the high 2 pick the block. Because the MMA applies each scale to a fixed group of 16 slots, any element routed into a different block's slot gets multiplied by the wrong scale. With within-block bits first, the allowed matrices take block upper-triangular form:

$$\begin{pmatrix} G_{\text{within}} & * \\ 0 & G_{\text{block}} \end{pmatrix}$$

Both diagonal blocks can be any invertible matrix, and the upper-right corner is free. The lower-left corner must stay zero: which block an element lands in can depend on its original block, never on its offset inside that block. That gives us four levels of freedom: a chain allows only the identity, a tree allows the unit upper triangle, a multi-block scaled atom (like NVFP4 or MXFP8) allows this block upper triangle, and an unscaled atom allows any invertible matrix.[^algebra]

![[nondeterminism-visual-8.svg|949]]

Block scales can also reintroduce batch dependence. Each scale is computed over some set of tensor elements; write the address bits spanned by that set as a subspace $S$ of the logical index (batch, sequence, feature). A token's quantized value stays independent of its neighbors only if $S$ touches no batch or sequence bits:

$$\pi_{\text{batch}}(S) = \pi_{\text{seq}}(S) = \{0\}$$

A 1×32 row strip spans 5 feature bits and nothing else, so it passes. A 32×32 square tile spans 5 feature bits and 5 token-row bits, coupling every token's scale to the 31 rows beside it. Per-tensor scales couple everything, which is why the outer fp32 scale in NVFP4 has to be per-token.

Every scale block also has to fit inside the fixed $K$ chunks. The canonical chunk is 64 elements, a multiple of both 32 and 16, so the outer chain over chunks never cuts through a scale block.

Hopper still cannot match Blackwell in 4-bit or 8-bit: it has no MXFP8 or NVFP4 instructions in silicon. Exact H100 = B200 parity requires 16-bit execution, which is why low-bit checkpoints like Inkling-2-Mini unpack to bf16 on load in the cross-chip benchmarks below. Across an all-Blackwell fleet, native block-scaled kernels can stay batch- and parallel-invariant as long as both rules hold: scales never span tokens, and atom routing keeps each scale block together.

Probing live B200 silicon via Triton's scaled `tcgen05` dot confirms the block upper-triangular structure directly. On a 128×128 NVFP4 matmul ($K = 64$, 4 scale blocks of 16 inside one MMA), 8 random within-block permutations and 3 whole-block permutations returned 0 flips across 16,384 outputs, while swapping one element across unequally scaled blocks flipped 15,048 outputs by multiplying it by the wrong scale. Even when neighboring blocks share the exact same scale, pairs of tiny products that vanish alone still sum above the truncation floor across all 15 pairings inside a 16-element block (including across 4-element sub-groups). Split the same pair across two 16-element blocks, and both terms truncate to zero. On MXFP8 ($K = 128$, 4 separate 32-element MMAs), within-block permutations still returned 0 flips, while permuting whole 32-element blocks across MMAs flipped 39 to 101 outputs because each block is its own MMA on the outer chain.

## Full models under real traffic

Kernel benchmarks only prove one layer at a time. To test whole models end to end on both H100 and B200, I ran Qwen3-8B in vLLM on a 1,000-request serving workload inspired by TML's Feynman test, and checked two newer non-dense architectures (Inkling-2-Mini and Qwen3.5-9B) across multi-batch sweeps, greedy rollouts, and apples-to-apples cold-L2 kernel benchmarks.[^2]

**Dense GQA in vLLM (Qwen3-8B).** I interleaved 100 identical greedy prompts asking about Richard Feynman among 900 variable-length background requests (`max_num_seqs = 256`, CUDA Graphs on for all three stacks, 123,462 output tokens). Under stock vLLM, all 100 probes drifted from the solo baseline in first-token log-probabilities on both chips, and the generated text itself changed on 5 of 100 probes on H100 (3 distinct completions) and 1 of 100 on B200 (2 distinct completions). Fixed tiles stopped batch drift on each chip on its own, returning one completion on H100 and one on B200, but they were two totally **different completions**, not just different low-order bits. Fleet-invariant kernels returned the exact same completion and bit-identical first-token log-probabilities on both chips. On H100, serving ran at 9,557 tok/s (83% of stock vLLM's 11,539 tok/s and 1.24× fixed tiles' 7,697 tok/s); on B200, it reached 16,132 tok/s (1.89× fixed tiles' 8,554 tok/s, with pure GPU kernel time of 7.34 s vs. 5.16 s for stock FlashInfer).

<figure class="divergence">
<div class="dv-card">
<p class="dv-prefix">…was an American theoretical physicist, Nobel laureate, and one of the most influential scientists of the 20th century. His <span class="dv-blank" aria-label="blank"></span></p>
<div class="dv-group dv-fixed"><div class="dv-head">Fixed tiles</div><div class="dv-row"><span class="dv-label">H100</span><span class="dv-text"><span class="dv-stem">His</span> contributions to physics are vast and span…</span><code class="dv-hash">eba02799</code></div><div class="dv-row"><span class="dv-label">B200</span><span class="dv-text"><span class="dv-stem">His</span> work spanned multiple areas of physics, and…</span><code class="dv-hash">3dbb6e23</code></div></div>
<div class="dv-group dv-ours"><div class="dv-head">Fleet-invariant</div><div class="dv-row"><span class="dv-label">H100 and B200</span><span class="dv-text"><span class="dv-stem">His</span> contributions to physics are vast and span…</span><code class="dv-hash">8962d7a0</code></div></div>
</div>
<figcaption><strong>Figure (Feynman probe, H100 vs. B200).</strong> The greedy continuation of the Feynman prompt in vLLM, and the first eight hex digits of the SHA-256 of its first-token log-probabilities.</figcaption>
</figure>

**Looped Mixture-of-Experts (Inkling-2-Mini).** This model loops through 128 Top-8 experts for 48 effective passes (unpacked to bf16 on load for all three stacks, as above). Both stock and fixed tiles dropped 785K to 1.54M flips across batch sizes and disagreed between H100 and B200. Fleet-invariant kernels flipped zero bits and produced identical H100 and B200 greedy rollouts. Scoring 256 H100 decode tokens with one B200 prefill pass flipped 252 chosen tokens under stock and 253 under fixed tiles, vs. zero under fleet-invariant kernels. Single-chip decode also matched prefill past the 1,024-token sliding window. On its expert GEMM shapes (2,304 × 2,304 and 1,152 × 2,304, cold-L2), decode (B = 1) runs at 80–86% of cuBLAS on H100 (3.0×–4.3× fixed tiles) and 81–99% on B200 (2.6×–3.8× fixed tiles).

**Hybrid linear attention (Qwen3.5-9B).** Twenty-four Gated DeltaNet layers run alongside 8 full GQA layers. Fixed tiles held steady on fixed-length batches, then flipped 233 of 256 chosen tokens when comparing H100 recurrent decode against B200 prefill. Unifying the single-token and chunked recurrence dropped all 256 flips to zero and matched H100 to B200 bit for bit. On its MLP shapes (4,096 × 24,576 and 12,288 × 4,096, cold-L2), decode runs at 101–102% of cuBLAS on H100 (4.7×–6.9× fixed tiles) and 95–121% on B200 (7.1×–8.2× fixed tiles), with zero flips where cuBLAS drops 499 on the down-projection.

![[nondeterminism-fig-models.svg|930]]
**Figure (three architectures, bitwise parity).** Single-chip batch invariance, cross-chip H100 = B200 parity, and decode-vs.-prefill match across Qwen3-8B (dense GQA in vLLM), Inkling-2-Mini (looped 128-expert MoE), and Qwen3.5-9B (hybrid Gated DeltaNet + GQA). Green means bit-identical output; red means at least one value differs.

[^1]: An offline fingerprinting [probe](https://github.com/pherber3/fleet-invariant-ops/blob/820b8823d7c25be971fbd8108344bbd080882db3/src/fleet_invariant_ops/gemm.py#L900) runs permuted 16-element bf16 dot products across 26 tile configurations (LDG, TMA, and `tcgen05`) and hashes their outputs (known GPUs resolve through a static table at runtime, running the probe only on unrecognized SKUs). H100, H200, B200, and RTX Pro 6000 all land in the same single atom class (16-element bf16 sum on a 25-bit grid, single final rounding), while Ada (L4) splits into an 8-element, 24-bit class. The fp8 check in *Atomic habits* uses the same permutation-and-cancellation probe strategy on a 64×32×64 `float8_e4m3fn` dot product.
[^2]: In full-model eager Hugging Face sweeps, the fleet-invariant Inkling-2-Mini and Qwen3.5-9B stacks also run 1.39×–1.92× faster than stock Hugging Face. That gap comes from fusing unfused Python MoE and linear-attention loops into Triton kernels; a non-invariant fused kernel would get the same speedup, so the apples-to-apples speed comparisons are the cold-L2 kernel numbers and vLLM run above.
[^algebra]: *For algebraists: unit upper-triangular matrices over $\mathbb{F}_2$ form the Borel subgroup $B_d(\mathbb{F}_2)$ stabilizing the complete flag of reduction levels, the block upper-triangular matrices form a parabolic subgroup, and the layouts matching $A$ are the left coset $A \cdot B_d(\mathbb{F}_2)$. (An unseeded 2- or 4-element chain also admits swapping its initial pair `a + b = b + a`; seeded chains carrying an incoming accumulator, and unseeded chains of 8 or more elements, lock to the identity.) View the [flag algebra here](https://github.com/pherber3/fleet-invariant-ops/blob/main/src/fleet_invariant_ops/verify/f2_flag_algebra.py).*
[^tbik]: [Zhang et al. (2026)](https://proceedings.mlr.press/v306/zhang26ag.html) independently used a unified binary-tree reduction (TBIK) to remove TP-size mismatch on L40S and RTX PRO 6000 GPUs. Benchmarking TBIK head to head on H100 and B200 separates the tree idea from kernel scope: TBIK's Triton kernel and our fp32 chunks both hold 18/18 cross-chip parity on Qwen3-8B projections, whereas pairing TBIK's `sm_90a`-only CuTe C++ kernel on H100 with its B200 Triton fallback drops parity to 9/18 (flipping 58% of `down_proj` outputs) and folding the tree in bf16 raises fp64 RMSE by 2.4× to 2.8×. Restoring Split-K makes our 16-chunk kernel 2.1× to 5.4× faster at small decode batches, while TBIK's warp-specialized CuTe tile and register-tree schedule can target our chunks at large batches provided the tree fold stays in fp32.

---
# From one chip to a fleet

Now you have one deterministic GPU. One GPU does not get you very far these days. Shard a layer across four GPUs with tensor parallelism, and the matrix multiply cuts straight across $K$. Each chip sums its own slice of $K$ locally before NVLink merges their partial sums with an AllReduce.

NCCL breaks parity here in two ways. As tensor sizes change, NCCL switches between ring and tree topologies, moving parentheses across GPUs the way cuBLAS moves them across tiles. Even locking NCCL to one algorithm will not make TP = 1, 2, 4 match: each GPU sums its local slice before anything crosses NVLink, so changing the shard count moves the parentheses at every boundary.

The fix turns that shard boundary into one more level of the same tree. Instead of chaining fixed $K$ chunks in sequence as single-GPU Split-K did, every configuration (even TP = 1 prefill) folds its partial totals in a binary tree: `(C₀ + C₁) + (C₂ + C₃)`. Double the GPUs, and the tree shape stays fixed; more of its `+` nodes simply cross NVLink. GPU rank becomes a new rung in one continuous hierarchy: `Register -> Lane -> Warp -> Chunk -> Rank`.[^tbik]

![[nondeterminism-visual-6.svg|949]]

That fixed binary tree is a butterfly reduction, and locking it lets the kernel bypass NCCL altogether. Instead of launching separate NCCL stages, each GPU reads its peers' partial sums directly over CUDA-IPC pointers and finishes the sum in registers. Direct CUDA-IPC all-reduce is a known low-latency trick (serving engines like [vLLM](https://github.com/vllm-project/vllm/blob/main/csrc/custom_all_reduce.cuh) use non-deterministic versions of it too); fixing its reduction tree keeps that decode-payload speed win while guaranteeing bit-exact parity across TP = 1, 2, 4 over NVLink (and any power-of-two TP dividing the chunk count, verified via shard emulation up to TP = 16 with 16 chunks by default).

![[nondeterminism-fig-tp.svg|947]]
**Figure (TP AllReduce).** AllReduce latency on 2× and 4× H100 over NVLink, both axes log scale; shading marks payloads where the CUDA-IPC butterfly is faster than NCCL. Strip: each cell compares the row-0 log-softmax (32,000 fp32 values) at one TP size and batch size against TP = 1, B = 1. Green means bitwise identical, red means it differs.

## Multi-node communication

Past one node, GPUs talk over the network instead of NVLink, and the network is much slower. The sum depends only on where the parentheses sit, not on which wire carries an add, so we put the slow wire at the top. Place `C₀` and `C₁` on node 0, and `C₂` and `C₃` on node 1. The first additions stay on NVLink, and only the final add crosses the network. A bad placement runs slower, not differently. The hierarchy just gains one more rung at the top: `Register -> Lane -> Warp -> Chunk -> Rank -> Node`.

![[nondeterminism-visual-7.svg|949]]

Tensor parallelism is one of five standard ways to split a model across GPUs. The others split the batch (data parallelism, DP), the layers (pipeline, PP), the sequence (context, CP), or the experts of a mixture-of-experts layer (expert, EP). In the forward pass, DP and PP never split a sum, so stock kernels already match on both. CP, TP, and EP do split sums: ring attention merges partial attention outputs in rank order, NCCL reorders the AllReduce, and expert all-to-all reorders MoE combines. Locking each one to a fixed tree uses the same rule as before.

I ran the multi-node checks on Modal over ordinary IPv6 container networking rather than InfiniBand RDMA (Modal's RDMA clusters require two full 8-GPU nodes, beyond my free account). You cannot infer RDMA latency from IPv6, so I report only bit parity here. On one node with 2 or 4 H100s, and on two nodes with 2 H100s each, all five parallelism axes matched a single GPU bit for bit. Stock tensor parallelism across two nodes flipped 262,510 values.

![[nondeterminism-fig-5d.svg|949]]
**Figure (5D parallelism).** Bitwise match against a single GPU for each parallelism axis on one node with 2 or 4 H100s (1×2, 1×4) and two nodes with 2 H100s each (2×2). Green means bit-identical output; red means at least one value differs. The baselines are stock NCCL for TP, ring attention for CP, and a DeepEP-style all-to-all for EP.

---
# On-policy RL across a fleet

To test everything together, I sampled rollouts on two H100s at TP = 2 and trained on one B200 at TP = 1: different chips, different TP sizes, and different batch shapes, hitting every failure mode of normal kernels at once. The model is Qwen3-8B with a rank-16 LoRA on layers 24–35, trained with GRPO for 300 steps of 64 rollouts (128 new tokens per rollout). The task is 160 procedurally generated integer-math problems (modular arithmetic, 2×2 linear systems, arithmetic progressions, inclusion–exclusion), split 128 for training and 32 held out. Qwen3-8B starts at 25% on this set, unlike GSM8K, where it already scores near 90% and leaves GRPO's advantages near zero.

I ran four arms:
- stock cuBLAS + NCCL
- stock cuBLAS + NCCL with truncated importance sampling (weighting each token's gradient by the learner-to-sampler probability ratio, capped at 2)
- fixed tiles + NCCL
- fleet-invariant

Three of the four arms train on a slightly different policy than the one that sampled the rollouts. Over 300 steps, the chosen token's log-probability differed between H100 and B200 on 26.1% of tokens under stock kernels, 23.0% with importance sampling, and 17.8% with fixed tiles. Importance sampling reweights the mismatch without removing it. Fixed tiles hold bits steady across batch sizes on one GPU, but break across chips and TP sizes.

The fleet-invariant arm flipped zero of its 2,457,600 chosen tokens. KL stayed at exactly zero on every step, and the full log-probability slice hashed identically on both sides across all 300 weight updates (182 million fp32 values in a row). Because the importance ratio is 1 everywhere, the run is on-policy by construction.

On the same 2× H100 TP = 2 setup with CUDA Graphs enabled on all three stacks (B = 64, 128-token decode), steady-state decode runs at 8.36 ms/tok for stock, 13.83 ms/tok for fixed tiles, and 9.05 ms/tok for fleet-invariant: 92% of stock speed and 1.53× faster than fixed tiles, with zero chosen-token flips.

This run does not try to reproduce RL collapse. TML already showed collapse around step 318 on rollouts up to 4,096 tokens without importance weighting; this 300-step run uses 128-token rollouts, so all four arms keep learning with overlapping reward curves. What it does show is zero mismatch across different chips and TP sizes at a small speed penalty.

![[nondeterminism-fig-rlvr.svg|949]]
**Figure (cross-fleet RLVR).** 300 steps of RLVR on Qwen3-8B, with 2× H100 at TP = 2 sampling and 1× B200 at TP = 1 learning. "Flipped" is the share of 2,457,600 chosen tokens per arm whose fp32 log-probability differs between sampler and learner. Reward is a 10-step moving average. IS is importance sampling, or weighting.

Managed RL stacks are moving toward the same baseline. TML recently shipped [zero train-inference mismatch on Tinker](https://thinkingmachines.ai/news/zero-train-inference-mismatch/) by default across supported models, noting efficiency limits on multi-head latent attention and sliding-window replay (without open kernels or documented cross-TP and cross-chip support). In asynchronous or low-precision RL, where rollouts lag behind the learner or sample in NVFP4 while training in bf16, bitwise kernels do not replace off-policy estimators like Score Centering ([Marek & Ryabinin, 2026](https://arxiv.org/abs/2609.20807)) composed with Masked Importance Sampling. They remove the unforced floating-point noise underneath them, where bf16 Hopper FA3 samplers reached 1.8× to 2.4× the sampler-trainer KL of NVFP4 B200 samplers in [Modal's mixed-precision sampler study](https://modal.com/blog/toward-rl-on-mixed-precision-mixed-accelerator-samplers). Importance masks then fire only on real policy lag or precision gaps rather than random tile switches.

---
# What's next

The [code](https://github.com/pherber3/fleet-invariant-ops/tree/main) is open source, and these kernels still have room to improve. Anyone can write faster Triton, CuTe, or PTX kernels, plug them into the same $\mathbb{F}_2$ coset check and fixed-chunk / butterfly contract, and keep exact parity across batches, TP ranks, and chip generations. Outside of text models, we run into these same reduction problems in computer vision, diffusion, robotics, audio, and more (for example, when changing image resolution, classifier-free guidance batching, shard counts, or GPU types). In vLLM serving today, my fixed-page Triton attention on H100 is already within 6% of FlashAttention-3. Part of the remaining GPU-time gap (10.65 s vs. 8.84 s on H100, 7.34 s vs. 5.16 s on B200) comes from the extra work of fixed-chunk folds and warp shuffles over unconstrained stock kernels. The rest is headroom between reference Triton code and hand-tuned C++/TMA kernels (such as 2-CTA cluster multicast in GEMMs and a native `tcgen05` persistent paged-attention kernel on B200), which can run inside the exact same reduction tree. [Part 2 (*Strict Forwards and Fast Backwards*)](https://pherber3.github.io/fleet-invariant-ops/writeup/part2.html) picks up from here, pairing strict forward reductions with unconstrained backward passes across C++ 16-slab TP GEMMs, Multi-Head Latent Attention, Compressed Sparse Attention 2, 32K sliding-window training, and state-space layers.

The bigger question is whether a compiler can do this automatically instead of hand-writing kernels, repairing any layout that drops a 1 below the diagonal. Three things get in the way today:

1. **Below Triton's IR:** Even when a Triton pass produces a valid `.ttgir` layout, NVIDIA's closed-source `ptxas` backend freely re-associates intra-thread floating-point additions unless you seal them with inline `.rn` PTX.
2. **Closed-source libraries:** A compiler pass cannot reach inside cuBLAS's Split-K epilogue or NCCL's ring-and-tree collectives.
3. **Cross-launch contracts:** Compilers optimize one kernel launch at a time. Fleet invariance requires agreeing on one canonical $K$-chunk width and butterfly tree across separate launches: prefill and decode, TP = 2 sampler and TP = 1 learner, H100 and B200.

Solving those inside the compiler stack is a much bigger project than a kernel library, so I did not attempt it.

## AMD GPUs and Google TPUs

The same $\mathbb{F}_2$ layout math works inside AMD (MI300X, 64-lane waves instead of 32-lane warps) or Google TPUs. TPUs drift across batch sizes too: on a TPU v5e, a 14,336 × 1,024 bf16 matmul holds steady from B = 2 to 1,024, then flips 920 of 1,024 outputs at B = 1 when XLA drops off its batched MXU path. 

Matching bf16 across vendors is a different story, since Hopper and Blackwell's 16-wide, 25-bit round-toward-zero atom, MI300X's 24-bit round-to-nearest-even atom ([Khattak et al., 2026](https://arxiv.org/abs/2609.14845)), Ada's 8-wide atom, and TPU v5e's 4-product systolic group (probed directly on v5e, matching TPUv4i's 4-input MXU adder in [Jouppi et al., 2021](https://dl.acm.org/doi/10.1109/ISCA52012.2021.00010)) all round differently. Google hasn't disclosed whether v6e's 256×256 MXU keeps that same 4-input adder, and I couldn't get a v6e on Colab to probe it myself; if it does, 256-wide chunks will make v5e match v6e in bf16 while still differing from NVIDIA and AMD.

One format shares an exact atom across all of them: int8, where every vendor's matrix unit accumulates into int32 with no intermediate rounding. Slicing a 4,096 × 1,024 int8 matmul into 64-element chunks with shared power-of-two (E8M0) scales returned the same SHA-256 hash on a TPU v5e, an Ada L4, an H100, a B200, and an x86 CPU using stock XLA and PyTorch calls. If you ever want one RL fleet mixing TPUs and GPUs (or AMD and NVIDIA), bf16 cannot get you there natively, while block-scaled int8 already can (at least in theory, and you know what they say about that).

## Looped transformers and speculative decoding

Batch-size drift also shows up in places that have nothing to do with server traffic. Looped transformers normally keep a separate KV cache on every loop pass, since freezing Pass 1's cache breaks models like Ouro-2.6B and Huginn-0125 and hurts multi-hop recall on Inkling-2-Mini. In a companion project, I fold those per-pass caches into one shared cache (2.5× to 5.6× less KV memory on looped layers), updating keys on later passes only for tokens whose states are still moving. As settled tokens drop out and requests exit at different loop counts, the active batch shrinks from a full batch down to a handful of rows on every pass.

As the batch shrinks, stock cuBLAS drifts (shifting Pass 3's selected KV keys on roughly half of Inkling-2-Mini's tokens) and fixed tiles slow down, where compacting 112 rows down to 16 runs 1.5× to 1.8× *slower* than computing all 112 (and mixed-pass MoE routing still flips around 90% of Inkling-2-Mini's logits). Fleet-invariant kernels switch to a small Split-K schedule on the same reduction tree, holding zero bit flips across H100 and B200 while running compacted projections 2.1× to 3.0× faster than fixed tiles.

The same repo also speeds up speculative decoding by 1.49× using a small draft model that reads only the top KV blocks chosen from scores FlashAttention already computes. Verifying a 5-token draft widens the target pass from 1 token to 6, causing stock cuBLAS to corrupt 4 of 40 rollouts, whereas fleet-invariant verification keeps all 40 exact. That project is still a work in progress for another day.

---
*Thanks to Horace He and Thinking Machines Lab for [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) and for open-sourcing `batch_invariant_ops`, which inspired this work and served as the baseline and API throughout. Thanks also to Keren Zhou et al. for Triton's [Linear Layouts](https://doi.org/10.1145/3760250.3762221) formulation.*
