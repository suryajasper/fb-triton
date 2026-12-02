# Stage 1: asynchronous operand copies with two compiler stages

The first measured improvement changes only the register plan's `num_stages`
from 1 to 2. The 128×128×64 tile, four waves, group-M 4, BF16/FP32 contract,
strides, clamped M/N input tails, masked K tail and row-major output match
stage 0. The source keeps the gfx950-derived register loop; the existing
upstream gfx1250 compiler enables asynchronous direct-to-LDS transfers and
buffering when given two stages. No compiler source, bias, split-K, packing,
cluster, tile, cache policy or clock-policy change is included.

## Measured comparison

| Projection | Paired one-stage µs | Two-stage µs | Latency reduction | Throughput gain | Two-stage useful TFLOP/s | Paired AITER µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Input: 4112 × 55296 × 6144 | 2789.03 | 2145.47 | 23.07% | 1.300× | 1302.29 | 1195.67 |
| Output: 4112 × 6144 × 24576 | 1480.71 | 1004.94 | 32.13% | 1.473× | 1235.67 | 544.41 |

Three independent processes per shape, alternating provider order, compare
AITER, the frozen one-stage TLX plan and the two-stage plan in each process.
Each provider uses five allocating forward calls per hot HIP graph, seven
warm replays and 21 measured samples, with the same inputs, weights and
FP32 reference. Reported values are medians of process medians.

Two-stage process ranges are 2136.02–2148.98 µs and 1004.94–1011.43 µs;
one-stage ranges are 2786.97–2792.27 µs and 1478.42–1481.45 µs. The gain is
well separated from process spread for both focus shapes. TLX remains
1.794× / 1.846× slower than the fresh paired AITER target. The plot keeps
the fixed historical AITER lines at 2337.27 / 2258.18 TFLOP/s; the report
uses fresh paired AITER measurements rather than claiming those lines
are new measurements.

## Correctness gate

All 48 one-stage/two-stage repository cases pass: both operand major orders,
padded input strides, M/N/K tails, exact integer/zero/cancellation inputs,
output identity/padding, HIP graphs, non-default streams and invalid-input
rejection. Both complete FLUX shapes pass full FP32 reference comparisons,
independent CPU FP64 spot checks, finite/BF16 output checks and bitwise
eager-versus-graph checks in every timing process and both ATT captures.
NRMSE is 0.00166028 / 0.00165992, below 0.008. Changing the public default
to the validated two-stage plan passed a separate final 48-case correctness
run and both full-shape public-operator checks before commit. Final public
latencies were 2141.28 / 1004.29 µs, consistent with the three-process result.

## ATT, generated instructions and resource tradeoff

Both traces select the seventh warmed matching `_register_kernel` launch
on shader engine 0 / CU0 / SIMD0, with a 256 MiB buffer and parsed trace.
Raw `.att`, decoded statistics, UI wave data and correctness metadata are
nonempty. Capture logs report no ATT overflow/truncation. The profile and
uninstrumented timing are separate processes. All runs use the stable
shared host `heliosr-1b114-d04-1.mnb.dcgpu`, physical PCI `0001:01:00.0`;
host pre/post checks verify idle allocation and healthy cleanup.

| Observed steady-loop change | One stage | Two stages |
| --- | --- | --- |
| Operand transfer | `buffer_load_b128` into VGPRs, then `ds_store_b128` | `global_load_async_to_lds_b128` directly fills LDS |
| Barrier wait phases per wave/K step | 16 | About 3, including pipeline handoffs; prologue/drain counted separately |
| LDS fragment loads / WMMA instructions | 32 / 32 | 32 / 32 |
| VGPRs from code-object metadata | 268 | 294 |
| SGPRs | 68 | 68 |
| Compiler-reported dynamic LDS | 16384 bytes | 69600 bytes |
| VGPR/SGPR spills and private segment | Zero | Zero |

The two-stage input trace has 86016 async global-copy hits, 172032 fragment
load hits and 172032 WMMA hits across 56 sampled waves and 96 K steps.
The output trace has 36864 / 73728 / 73728 hits across six sampled waves and
384 K steps. Thus matrix work and global panel payload stay consistent with
the baseline model. Removing explicit VGPR-to-LDS stores **does not remove
LDS writes**: the async instructions still populate the shared buffers.
The compiler overlaps transfer and consumption, replaces many small shared
conversion handoffs, and adds register/LDS lifetime. The measured gain
outweighs that resource cost for both rectangles.

| Share of summed sampled instruction stall | Input | Output |
| --- | ---: | ---: |
| LDS waits | 26.9% | 29.8% |
| Async-copy waits | 19.1% | 7.8% |
| Barriers | 14.7% | 13.2% |
| WMMA | 13.7% | 14.2% |
| LDS load instructions | 10.1% | 13.7% |
| 64-bit address shift/add | 8.6% | 14.3% |

These are sampled stall shares, not wall-time fractions. Promotion is based
on correctness, repeatable uninstrumented improvement and the observed
instruction/pipeline change, following the user's specified gates. The
remaining address arithmetic, async/LDS waits and allocation cost identify
possible next experiments, without establishing an HBM/cache/LDS-bound
classification or attributing an exact fraction of the speedup to one wait.

## Counter and roofline limits

Four built-in PMC passes compare the one-stage/two-stage implementations
for both shapes. `SQ_WAVES` is 57024 / 6336 for both implementations, matching
14256 / 1584 workgroups × four waves. `SQ_WAIT_ANY` and `SQ_WAVE_CYCLES` return
zero despite populated instruction traces; the earlier `SQ_INSTS_LDS` pass
also returns zero. These events cannot corroborate wait/utilization claims
in this environment. Profiler fixed-LDS/resource columns also differ from
the launcher's dynamic allocation; use compiler and code-object metadata.
No host register writes or MCGC override were performed. Detailed counter
setup remains a separate profiling task; no zero counter is interpreted as
absence of the corresponding work or stall.

An independent, correctness-checked register-only BF16 compute probe reaches
4111.24 TFLOP/s under the same environment and default clock policy. Its ISA has 128 WMMA instructions in an eight-iteration-unrolled loop,
with 256 loop trips, confirming the issued-work count. It
includes one operand load and output store per workgroup and is a sustained
probe, not an architectural maximum. A 1 GiB input + 1 GiB output copy reaches
18.33 TB/s from logical read+write payload; actual HBM/cache bytes are not
counter-verified. Both probes are independent of FLUX and AITER. Active clock
samples and sustainable L2/LDS ceilings are still missing.

Useful FLOPs and minimum tensor I/O are unchanged: 2.79401×10¹² / 1.24178×10¹²
FLOPs and 1.18476 / 0.554631 GB. Full-tile work pads M to 4224, adding 2.72%
issued matrix work. Global panel payload remains 44.8455 / 19.9313 GB, before
cache reuse; memory-level service traffic remains unmeasured. The minimum-I/O
reference cannot rule out a memory bottleneck. Useful throughput is about
31.68% / 30.06% of the independent compute probe; this indicates opportunity
rather than identifying the limiting resource.

## Source and evidence

Branch: `gfx1250-flux2-tlx-dense-matmul`; baseline code commit:
`8116d0e383a491ea50ba4e87e95b96bd965e8adc`. Stage code commit: `b7b1b23d05783e55964a48746388fb2bb04e630a`,
also recorded in `ledger.json`. Compiler/upstream:
`c3d9acacf154a962410450c95059053eba385a6c`; AITER:
`da5345189b300210f24b5668e4abdbacf2009946`; FlyDSL 0.5.3;
Torch 2.12.0+rocm10.1.0; HIP 7.16.26385. The source manifest and wheel hash
identify the execution copy; the public-default revision has its own manifest.

Raw evidence: `data/flux2-gfx1250/mm-ladder/04-two-stages/`, including
`summary.json`, raw samples, JUnit, pre/post health, both ATTs, instruction
analyses, code-object resources, all PMC CSVs, independent calibration,
source/cache archives and `promoted-source/` for final public-default checks.
The three rejected experiments remain under `experiments/`; their source
paths and unproven layout/staging features are not retained in this stage.
