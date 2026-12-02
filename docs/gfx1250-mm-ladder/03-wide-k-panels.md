# Stage 3: 256-byte contiguous TDM rows

K panels widen from 64 to 128 BF16 elements. Output tiles stay 128×128,
with four waves, group-M 4, separate A/B posting, two LDS slots, FP32
accumulation and ordinary row-major BF16 stores. No fused posting, cluster,
register lookahead, L2 hint or epilogue change is included.

| Projection | Paired stage-2 µs | Wide-K µs | Latency reduction | Useful TFLOP/s | Paired AITER µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Input, 4112×55296×6144 | 1964.44 | 1936.95 | 1.40% | 1442.48 | 1193.86 |
| Output, 4112×6144×24576 | 911.81 | 793.15 | 13.01% | 1565.64 | 506.39 |

Three independent processes alternate provider order. Every input process
improves (candidate 1922.33–1938.12 µs versus control 1963.67–1970.46 µs).
Output candidate medians span 737.66–796.99 µs versus control 911.24–915.61 µs;
all improve despite appreciable output process spread. The paired reduction
uses the ratio of median process medians. Historical stage-0 latency reductions
are about 30.61% / 46.35%. TLX still takes 1.62× / 1.57× paired AITER time.

Timing remains five allocating forward calls per hot HIP graph, seven warm
replays and 21 samples, seed 42, no cache flush or clock-policy change. These
isolated operator measurements do not measure end-to-end FLUX.2 latency.

## Correctness and dispatch

All 168 repository cases pass for baseline, two-stage, 64-wide TDM and
128-wide TDM plans. Forced wide-path cases prevent fallback hiding a failure
and exercise the one-step drain and partial M/N tiles. K=192 exercises a
width fallback, alongside general major orders, padded strides, M/N/K tails,
integer/zero/cancellation inputs, output identity/padding, graphs, streams and
invalid-input rejection. Both complete focus shapes pass full FP32 reference,
independent CPU FP64 spots, finite/BF16 checks and bitwise graph comparisons
in every timing and trace process. NRMSE is 0.00166028 / 0.00165992.

The public path selects 128-wide panels when K is divisible by 128 and inputs
satisfy the aligned NT TDM contract. Aligned K divisible only by 64 retains
accepted 64-wide TDM; other valid layouts/tails retain stage-1 register copies.
Output stays row-major BF16, with caller-provided padded row strides supported.
Final public-default validation passed all 168 cases and both complete shapes;
public latencies were 1933.58 / 736.69 µs. These final checks verify dispatch;
the three-process medians above remain the published performance result.

## ATT and resource justification

Both raw ATTs and decoded instruction statistics are valid, targeting launch
7 on SE0/CU0/SIMD0 with a 256 MiB buffer. No overflow/truncation is reported.
The same sampled waves perform the same total WMMA/LDS fragment work:
172032 hits each for input, 73728 each for output. TDM postings halve from
10752 / 4608 to 5376 / 2304; K steps halve from 96 / 384 to 48 / 192.
Steady readiness still waits for pending two, with workgroup handoff and
consumer-drain barriers, and a zero-pending final drain. Barrier instruction
hits halve (21392→10640 / 9204→4596), accounting for prologue/drain edges.

| Resource / sampled stall share | Stage 2 | Wide-K |
| --- | ---: | ---: |
| Code-object VGPRs | 274 | 403 |
| SGPRs | 68 | 68 |
| Compiler dynamic LDS bytes | 71632 | 143312 |
| Spills / private segment | Zero | Zero |
| Input tensor wait | 47.0% | 28.3% |
| Output tensor wait | 48.9% | 27.8% |
| Input WMMA | 10.0% | 25.0% |
| Output WMMA | 10.9% | 30.2% |

The larger panels amortize posting/handoff phases over twice the matrix work
per step. The observed wait/instruction changes and repeatable whole-operator
gain support promotion, while higher VGPR/LDS allocations explain why further
widening needs fresh evidence. Sampled stall shares are not wall-time fractions,
occupancy measurements or bandwidth classifications. Native `SQ_WAVES` confirms
57024 / 6336 waves (workgroups × four); profiler resource columns differ from
code-object counts, so the latter and compiler dynamic LDS are used above.
Native wait/cycle events previously returned zero and are not used for causal
claims. No host register override was performed.

## Work and traffic budget

Useful work remains 2.79401 / 1.24178 trillion FLOPs, with 2.72% padded M work
and 14256 / 1584 workgroups. Total nominal source panels remain 44.8455 /
19.9313 GB; each interior step transfers 64 KiB and consumes about 128 KiB
LDS fragments. Two-slot nominal storage doubles to 128 KiB, with padding and
scratch reflected in actual allocation above. Request bytes are not measured
HBM/cache traffic. Minimum A+B+C I/O remains 1.18476 / 0.554631 GB.

Independent sustained references remain 4111.24 TFLOP/s dense-BF16 register
compute and 18.33 TB/s large-copy logical payload. Active clocks, actual HBM/L2
bytes, per-level bandwidth and residency are missing; minimum I/O is not used
to rule out memory service bottlenecks.

## Reproduction and evidence

Physical GPU0, PCI `0001:01:00.0`, on
`heliosr-1b114-d04-1.mnb.dcgpu`, gfx1250, 256 reported compute units. Compiler
`c3d9acacf154a962410450c95059053eba385a6c`; AITER
`da5345189b300210f24b5668e4abdbacf2009946`; FlyDSL 0.5.3; Torch
2.12.0+rocm10.1.0; HIP 7.16.26385. Branch is
`gfx1250-flux2-tlx-dense-matmul`; code commit is `d2940d44c94a857f954f82955d49b46ec9f63c6c` (also in the ledger).

Raw source/hash manifests, JUnit, samples, clean pre/post health checks,
ATT/PMC evidence, instruction analyses/resources and cache archives are local
under `data/flux2-gfx1250/mm-ladder/07-wide-k/r0/`. Public-default checks use
`07-wide-k/public-validation/`. Fused posting remains a rejected experiment
in `experiments/06-fused-tdm.md` and never enters accepted plots.
