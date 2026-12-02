# AITER reference targets

The two priority FLUX.2 projections now have correctness-verified AITER ATTs.
Both launch `hgemm_bf16_t256x256x128x2_w2x4_gm4_bias0_lnt_sk1_mma16x16x32_interleave_0`:
256×256×128 tiles, two LDS stages, 2×4 waves, group-M 4, interleaving, no
bias or split-K. A is row-major BF16; B is the transpose view of physical
BF16 `[N,K]` weights; C is row-major BF16, with FP32 accumulation.

## Uninstrumented timing target

| Projection (M × N × K) | Median µs | Useful TFLOP/s | Independent-process median range µs |
| --- | ---: | ---: | ---: |
| Input: 4112 × 55296 × 6144 | 1195.41 | 2337.27 | 1178.29–1195.60 |
| Output: 4112 × 6144 × 24576 | 549.90 | 2258.18 | 507.36–556.99 |

Each projection runs 48 times per DiT forward. Timing uses three independent
processes, five public forward calls per HIP graph, seven warm graph replays,
and 21 measured replays per process; operands stay hot, without a cache flush.
The reported latency is the median of the process medians. Preserve the output
projection's appreciable process spread when judging future improvements.
These historical reference lines must be accompanied by fresh paired AITER
measurements for each TLX stage; they do not establish a matched comparison
with a compiler/environment that has since changed.

Timing evidence: `data/flux2-gfx1250/gemm-20261202/summary.json` and its raw runs.
Full FP32 comparisons and independent CPU FP64 spot checks passed, as did
bitwise eager-versus-graph comparisons.

## ATT capture and instruction evidence

Captured on 2026-12-02 UTC on `heliosr-1b114-d04-1.mnb.dcgpu`, physical GPU0,
PCI `0001:01:00.0`, gfx1250, 256 reported CUs. Host pre/post checks found no
resident GPU process, and post-run health found no new GPU errors. No clocks,
host registers, driver state or power policy were changed.

AITER: `da5345189b300210f24b5668e4abdbacf2009946`; FlyDSL 0.5.3;
PyTorch 2.12.0+rocm10.1.0; HIP 7.16.26385. The AITER-only reference environment
contains Triton `9277b2648001e3bca8f02e7ddaa97084bd9fa2e4`; TLX development
will use upstream `c3d9acacf154a962410450c95059053eba385a6c`.

ATT selects the seventh matching launch, after a full FP32 correctness check
and five warm calls. Only shader engine 0, CU0 and SIMD0 are sampled, with a
256 MiB buffer, decoded trace, and no PMC counters. Both captures have nonempty
raw `.att`, decoded instruction CSVs and UI wave data. Full-reference NRMSE
was 0.00166028 / 0.00165992, scaled maximum error 0.00217008 / 0.00224227;
both passed the 0.008 / 0.02 limits and bitwise eager repetition.

| Sampled instruction stall | Input | Output |
| --- | ---: | ---: |
| WMMA | 46.2% | 48.2% |
| Barrier | 22.1% | 19.6% |
| LDS wait (`s_wait_dscnt`) | 18.0% | 18.3% |
| TDM wait (`s_wait_tensorcnt`) | 8.6% | 5.6% |
| Kernel-argument/scalar-memory wait (`s_wait_kmcnt`) | 3.6% | 7.6% |

Percentages are shares of summed sampled instruction stall, **not fractions
of kernel wall time**. These are observations, not a compute/memory-bound
classification. The two steady-loop `s_barrier_wait` addresses (24528 and
27208) have 690 hits apiece for input and 380 for output, accounting for most
barrier stall. `ds_load_*` and WMMA are present; transpose-load eligibility should be
checked separately for a future LDS-layout experiment. The kernel-argument wait is
in the prologue; profiler interception can amplify it, so it is not evidence
of operand HBM latency. Source-line debug information is absent; correlate
instruction addresses and disassembly with the pinned AITER kernel source.

Raw evidence and analysis:
`data/flux2-gfx1250/mm-ladder/20261202-reference/`, including
`input-analysis.txt`, `output-analysis.txt`, capture metadata, health checks,
capture commands/configuration and the process-only SDK loader workaround.
The target object reports 444 VGPRs, 73 SGPRs, 272 KiB fixed LDS and
zero spills/private segment; see `aiter-resources.json`. No PMC data was collected. Counter corroboration remains outstanding before
making causal utilization or memory-traffic claims.

## Initial work and traffic budget

| Quantity | Input | Output |
| --- | ---: | ---: |
| Useful matrix FLOPs | 2.79401×10¹² | 1.24178×10¹² |
| Full-tile issued FLOPs | 2.95708×10¹² | 1.31426×10¹² |
| Output workgroups | 3672 | 408 |
| K iterations | 48 | 192 |
| Minimum A+B+C tensor I/O, GB | 1.18476 | 0.554631 |
| Logical per-workgroup operand-panel payload, GB | 23.1022 | 10.2677 |

Both shapes pad M from 4112 to 4352, issuing 5.84% more matrix work than is
useful at this tile size. The final M tile contains only 16 useful rows.
Minimum tensor I/O counts each input once and the output once. Logical panel
payload counts each A/B tile request across all workgroups and K steps; cache
reuse can reduce HBM service, and multicast can reduce L2 returns. It excludes
padding beyond K/N, descriptors, epilogue LDS traffic and any spills. The
payload is therefore a model, not measured HBM traffic. Wave-level LDS reads
can further repeat shared panels according to wave ownership.

One interior K step issues 16,777,216 matrix FLOPs and requests 131,072 operand
bytes: 128 FLOPs/byte at the panel-delivery level. Algorithmic minimum-I/O
intensity is approximately 2358 / 2239 FLOPs/byte, which cannot rule out a
cache/LDS bandwidth or latency bottleneck. Independent sustainable dense-BF16,
HBM, L2 and LDS ceilings for this exact SKU and clock policy are not calibrated
yet. Do not substitute sparse/FP4 marketing peaks or infer a ceiling from
AITER's throughput. The 408-workgroup output grid also deserves attention
for scheduling and final-wave imbalance, particularly if clusters are added.

The next control is the gfx950-derived register baseline, with its own tile
budget, correctness, timing and ATT. Select the first optimization from that
trace; the AITER schedule is a performance target rather than a prescription.
