# Accepted TLX stage 3 versus AITER: trace and source comparison

The principal gaps are operand reuse and the schedule between TDM, LDS reads,
WMMA and slot reuse. Both kernels use dense BF16 16×16×32 WMMA with FP32
accumulation, K panels of 128 and two LDS slots. AITER has a substantially
finer register pipeline and a larger output tile; its advantage does not require
fused descriptor posting, multicast or a different numerical contract.

This comparison uses accepted TLX code `d2940d44c94a857f954f82955d49b46ec9f63c6c`,
compiler `c3d9acacf154a962410450c95059053eba385a6c`, and AITER
`da5345189b300210f24b5668e4abdbacf2009946`. The pending rolled-fragment candidate
is excluded. No GPU work was run for this analysis.

## Geometry, work and request accounting

| Quantity | TLX stage 3 | AITER reference |
| --- | ---: | ---: |
| Workgroup tile M×N×K | 128×128×128 | 256×256×128 |
| Waves / M×N wave grid | 4 / 2×2 | 8 / 2×4 |
| Output tile per wave | 64×64 | 128×64 |
| WMMA per wave/K panel | 64 | 128 |
| FP32 accumulator elements per lane | 128 | 256 |
| Code-object VGPRs / SGPRs | 403 / 68 | 444 / 73 |
| Actual LDS allocation | 143312 B | 278528 B |
| Spills / private segment | Zero | Zero |
| M padding | 4224 (2.72%) | 4352 (5.84%) |
| Input / output workgroups | 14256 / 1584 | 3672 / 408 |
| Nominal panel requests, input / output | 44.85 / 19.93 GB | 23.10 / 10.27 GB |
| Nominal WMMA fragment reads, input / output | 89.69 / 39.86 GB | 69.31 / 30.80 GB |

Larger tiles roughly halve global operand-panel requests (48.5% less nominal
payload). AITER issues 3.03% more matrix work than TLX because of its larger
M tail, yet its panel reuse is better. The 2×4 wave grid loads 96 LDS b128
instructions per 128 WMMAs, versus 128 for TLX: 25% fewer LDS fragment bytes
per issued matrix FLOP. Including padded tails, nominal full-call fragment
payload is 22.7% lower. These models exclude epilogue/descriptor traffic and
are not measured HBM/L2 bandwidth. Bounds can suppress zero-filled edge rows.

AITER obtains twice as many accumulator elements per lane with only 41 more
allocated VGPRs. TLX's whole-K-panel operand bundle accounts for about 256
VGPRs in addition to 128 accumulator registers. AITER's smaller live fragment
bundles make its larger wave tile feasible. Subtracting accumulator counts
from allocated VGPRs is a resource-budget clue, not exact live-range accounting.

## Interior trace measurements

We decoded every sampled wave, excluded its first and last K panel, and measured
consecutive WMMA issue timestamps. This removes the large prologue argument
wait and output/drain costs from the interior comparison.

| Shape / provider | Sampled waves | Median gap | P90 gap | P99 gap | Mean cycles per WMMA over interior span |
| --- | ---: | ---: | ---: | ---: | ---: |
| Input / AITER | 30 | 8 | 40 | 91 | 16.97 |
| Input / TLX | 56 | 8 | 42 | 573 | 30.36 |
| Output / AITER | 4 | 8 | 41 | 92 | 17.12 |
| Output / TLX | 6 | 8 | 42 | 532 | 27.09 |

Both produce dense 8-cycle WMMA sequences. TLX has much longer intermittent
gaps. Its long-gap intervals commonly contain tensor-completion waits and
LDS waits; AITER's remaining long gaps concentrate around its barrier handoff.
These single-SIMD instruction timestamps do not measure device-wide matrix
utilization or translate directly into whole-kernel speedup.

To avoid misleading stall-share percentages, normalize interior instruction
stall to the same issued matrix work:

| Stall cycles per issued WMMA | Input TLX / AITER | Output TLX / AITER |
| --- | ---: | ---: |
| Tensor waits | 5.87 / 0.18 | 4.95 / 0.38 |
| LDS waits | 4.74 / 1.55 | 4.26 / 1.54 |
| Barrier waits | 2.71 / 1.69 | 1.93 / 1.62 |
| WMMA instruction stall | 5.54 / 4.04 | 5.51 / 4.08 |

The extra `s_wait_tensorcnt 0xa` instructions are compiler hazard/throttle
waits, present in both kernels. They cost about two decoded stall cycles per
hit; they are not zero-pending drains that collapse the pipeline. TLX’s large
steady wait is the source readiness `s_wait_tensorcnt 0x2` at address 7012
in the input capture. AITER’s steady zero-pending readiness wait is usually
short because transfer work has been overlapped.

Summed instruction stalls can overlap other activity and are not wall-time
fractions. AITER's larger *fraction* of stalls on WMMA does not mean its WMMA
instructions stall more: the normalized values are lower.

Median interior windows contain the same 128 issued WMMAs (about 2.10 million
matrix FLOPs per wave):

![Input schedules](plots/input-schedule.png)

![Output schedules](plots/output-schedule.png)

AITER windows span 2145 / 2154 decoded cycles; TLX windows span 3572 / 3358.
Windows are selected by median duration from all complete interior 128-WMMA
windows, not by visual appeal. Each starts at a WMMA and ends at the next
window's first WMMA, including the intervening panel handoff. Their different
CTA/wave coverage means they are not whole-device timing comparisons.

## What AITER actually implements

1. **WMMA-sized register prefetch and four quadrants.** Its `interleave=True`
   branch steps K by 32, subdivides each wave's output into four quadrants,
   and issues future fragment loads between groups of eight WMMAs. It loads
   a second A/B half while computing earlier quadrants and preloads the next
   K step during the final quadrants. Explicit `sched_mfma`/`sched_dsrd`
   directives and scheduling fences help preserve that instruction order.
   TLX loads a full 128-wide A/B fragment bundle for one `tl.dot`; compiler
   scheduling has freedom inside the dot but lacks this cross-step schedule.

2. **Split barrier and early slot refill.** At the final K=32 step of a panel,
   AITER drains relevant LDS reads, waits for the next TDM panel, and signals
   the workgroup barrier before the third quadrant. It executes register-only
   WMMAs before waiting for peers, then refills the old LDS slot while the
   remaining WMMAs still consume registers. Future LDS loads are distributed
   through the final quadrants. All consumers have released LDS before reuse.
   TLX waits/barriers before consuming the entire panel, then barriers again
   after it. Per 128 issued WMMAs, the interior trace has one AITER barrier
   wait versus four TLX barrier waits. Both need correct lifetime handoffs;
   AITER overlaps more register-only work with them.

3. **Opposite wave-parity quadrant orders.** Even and odd waves use opposite
   traversal/load orders, changing which operand is read/prefetched first.
   This is explicit in the pinned source. The SIMD0 trace samples one parity,
   so it does not establish pair-wide LDS balance or partition-conflict counts.
   A TLX translation must use valid tensor layouts or explicit execution
   regions, preserving the block programming model; copying hardware-ID
   scalar branching into a block-uniform TLX program would be invalid.

4. **XCD-oriented workgroup permutation.** Before group-M tiling, AITER maps
   `pid` to `(pid % 8) * (num_wg // 8) + pid // 8`. It enables this when the
   grid has at least 256 workgroups and is divisible by eight. Both focus
   grids (3672 and 408) qualify. TLX currently has group-M ordering without
   this extra permutation. It changes launch-to-tile locality; actual XCD/L2
   placement and the speedup attributable to it remain unmeasured.

5. **LDS-staged TDM epilogue.** AITER converts accumulator fragments to BF16,
   stages them in a row-padded C tile, synchronizes and performs
   `tensor_store_from_lds`. The output shares allocation with the now-dead
   operand slots; it does not add to the 272 KiB peak allocation. TLX uses
   ordinary vector stores. The reference input capture attributes about
   65161 summed stall cycles to the final TDM-store wait, so this path has a
   visible cost and is not automatically a win, especially for small M tails.

6. **Explicit scheduling hints.** AITER requests expert scheduling, `coexec`,
   post-MI scheduling and a barrier signal/wait latency model of 32. Current
   four-wave TLX already uses expert scheduling and `coexec`; those two flags
   alone do not explain today's gap. Crucially, the pinned Triton compiler
   adds `coexec` only when `num_warps <= 4`. The rejected eight-wave TLX object
   lacks it, while AITER explicitly retains it at eight waves. The eight-wave
   experiment changed both wave count and an automatic compiler policy, so
   it must not be generalized to all eight-wave plans. Restoring `coexec` is
   a separate controlled experiment. Both trace prologues also contain the
   same wave-mode/scheduler register setup, so it is not an exclusive AITER win.

AITER posts A/B separately. The selected `split_k=1` path has no split reduction
or multi-CTA cluster/multicast; the hot operand path has no explicit L2 hint
or weight packing. Both use ordinary padded row layouts and `ds_load_b128`;
neither uses `ds_load_tr*` in these traces. AITER pads both operand rows to
136 BF16 elements; TLX’s propagated layouts use 136 for A and 144 for physical
B. That difference is an explicit layout experiment candidate, not evidence
of bank conflicts. Trace data does not establish a
partitioned LDS allocation or a bank-conflict mechanism.

## Implications for the next experiments

The highest-priority schedule experiment is a small explicit WMMA-fragment
pipeline that interleaves LDS reads with compute, then a separately proven
split-barrier/early-refill stage. It targets the long-gap evidence directly.
Avoid adding further LDS slots until the schedule/resource budget explains
why they should help: our three-slot candidate shortened TDM waits but regressed
whole-kernel timing. Preserve correctness for short loops, M/N edges and slot
reuse before any benchmark.

For reuse, widen one output-tile axis at a time with an explicit register budget.
A full 128-wide register bundle risks spills when tiles grow. Eight waves with
matched scheduling policy can then be evaluated independently. The XCD
workgroup permutation is a small, independent locality experiment that should
include hot and rotating-weight measurements. TDM epilogue and parity/LDS
placement follow only with separate cost and trace evidence.

We cannot assign exact percentages of the remaining 1.62× / 1.57× latency gap
to these features from existing captures. Active clocks, actual HBM/L2/LDS
transactions, reliable conflict counters and device-wide residency are missing.
ATT sample scopes and AITER's separately pinned code-generation environment
also differ. The source and ISA establish mechanisms; only controlled, correct,
matched benchmarks can establish each feature's contribution.

## Reproduction sources

Offline extraction scripts, per-wave intervals, normalized interior counts
and representative-window selections are under
`data/flux2-gfx1250/mm-ladder/12-aiter-comparison/`.
Raw AITER captures: `20261202-reference/ladder-reference-single_{input,output}-att`.
Raw TLX captures: `07-wide-k/r0/results/ladder-s07-r0-{input,output}-att`.

Pinned AITER source:
[fragment/quadrant pipeline](https://github.com/ROCm/aiter/blob/da5345189b300210f24b5668e4abdbacf2009946/aiter/ops/flydsl/kernels/gemm_a16w16_tdm_gfx1250.py#L459),
[split barrier/refill](https://github.com/ROCm/aiter/blob/da5345189b300210f24b5668e4abdbacf2009946/aiter/ops/flydsl/kernels/gemm_a16w16_tdm_gfx1250.py#L603),
[TDM epilogue](https://github.com/ROCm/aiter/blob/da5345189b300210f24b5668e4abdbacf2009946/aiter/ops/flydsl/kernels/gemm_a16w16_tdm_gfx1250.py#L859),
[workgroup swizzle](https://github.com/ROCm/aiter/blob/da5345189b300210f24b5668e4abdbacf2009946/aiter/ops/flydsl/kernels/gemm_a16w16_gfx950_utils.py#L61).
