# Stage 2: descriptor TDM operand loads

This stage replaces per-element asynchronous-copy addressing with two tensor
descriptors. Geometry remains 128×128×64, four waves and group-M 4; the
operand pipeline retains two slots. Output uses the same masked ordinary
BF16 stores. Posting is separate for A and B. No tile change, fused posting,
L2 prefetch, cluster, register lookahead or TDM epilogue is included.

| Projection | Paired stage-1 µs | TDM µs | Latency reduction | Useful TFLOP/s | Paired AITER µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Input, 4112×55296×6144 | 2138.07 | 1973.32 | 7.71% | 1415.89 | 1196.52 |
| Output, 4112×6144×24576 | 1008.87 | 908.53 | 9.95% | 1366.80 | 559.80 |

Three independent processes per shape alternate provider order. They use
five allocating forward calls per hot HIP graph, seven warm replays and 21
samples, with seed 42, unchanged clocks/cache policy and the pinned compiler.
Candidate process medians span 1962.02–1974.17 / 899.23–909.82 µs. This is a
repeatable gain for both shapes, although TLX still trails AITER.

## Correctness and supported contract

All 114 tests pass across one-stage, two-stage and TDM dispatch: input major
orders/padded strides, M/N/K tails, integer/zero/cancellation cases, output
identity/padding, graphs, streams and invalid-input rejection. Forced-TDM
cases additionally prevent fallback hiding a broken descriptor path. Both
full shapes pass complete FP32 comparisons, independent CPU FP64 spot checks,
finite/BF16 checks and eager/graph bitwise comparisons in every timing process
and ATT capture. NRMSE is 0.00166028 / 0.00165992.

Descriptors view physical `[M,K]` A and `[N,K]` B. Aligned K-contiguous inputs
with row strides divisible by eight BF16 elements, 16-byte bases and K≥128
in multiples of 64 use TDM. Other valid matrices retain the verified stage-1
register path, including unsupported major order or ragged K. Descriptor
bounds zero-fill padded M/N rows; ordinary output masks protect the caller's
row-major result. The public-default revision passed a separate 114-case suite and full-shape
checks before commit; final public latency is 1958.02 / 898.64 µs. No input/weight repacking or bias is added.

## Profile justification and resource tradeoff

Both valid ATTs select matching launch 7 on SE0/CU0/SIMD0 with a 256 MiB buffer.
They contain the intended `_tdm_kernel`, raw trace, decoded statistics and
source-aware wave/ISA data. No overflow/truncation is reported. Capture and
uninstrumented timing are separate processes on physical GPU0,
PCI `0001:01:00.0`, `heliosr-1b114-d04-1.mnb.dcgpu`; host pre/post checks and
healthy task-only cleanup are saved for every process.

| Evidence | Stage 1 | TDM |
| --- | ---: | ---: |
| Operand transfer | `global_load_async_to_lds_b128` | `tensor_load_to_lds` |
| VGPRs from code-object metadata | 294 | 274 |
| SGPRs | 68 | 68 |
| Dynamic LDS bytes from compiler | 69600 | 71632 |
| Spills/private segment | Zero | Zero |
| LDS fragment loads / WMMA per wave per K step | 32 / 32 | 32 / 32 |

Input samples contain 10752 TDM load hits and 172032 LDS-load/WMMA hits:
56 waves × 96 K steps × two descriptor loads / 32 fragment loads / 32 WMMAs.
Output has 4608 / 73728 / 73728 across six sampled waves and 384 K steps.
The per-element 64-bit shift/add stream seen in stage 1 is absent from the
steady operand transfer path. The descriptor cost is primarily scalar.
The two consumer barriers serve distinct roles: transfer-completion handoff
before reading the older slot, and consumer drain before slot reuse.

Tensor waits account for 47.0% / 48.9% of summed sampled stalls, LDS waits
22.7% / 22.7%, barriers 13.1% / 13.7%, and WMMA 10.0% / 10.9%. These shares
are not wall-time fractions and do not classify HBM/cache/LDS bandwidth.
The measured gain and observed instruction/resource changes justify promotion
under the user's correctness + performance + ATT gates. The next independent
experiment is fused A/B posting, without changing geometry or buffering.

## Work, traffic and limits

Useful FLOPs remain 2.79401×10¹² / 1.24178×10¹². Padded M is 4224, adding 2.72%
issued matrix work. Workgroup/K-step counts remain 14256/96 and 1584/384.
Nominal full-panel payload is 44.8455 / 19.9313 GB; zero-filled edge rows can
suppress 0.5945 / 0.2642 GB of A requests. This is logical request accounting,
not measured HBM/L2 traffic. Each interior K step still transfers 32 KiB of
A+B panels and consumes about 64 KiB of LDS fragments for the 2×2 wave grid.
Descriptor padding/scratch increases the two full slots beyond their nominal
64 KiB. Minimum A+B+C I/O is unchanged at 1.18476 / 0.554631 GB.

Independent references remain 4111.24 TFLOP/s dense-BF16 register compute and
18.33 TB/s logical large-copy payload, under the unmodified policy. They are
sustained probes, not strict kernel ceilings. Active clocks, cache/HBM bytes
and L2/LDS ceilings remain missing. Native wait/cycle PMC events were previously
zero despite valid ATT; do not use them for stall or utilization claims.

## Source and evidence

Compiler/upstream `c3d9acacf154a962410450c95059053eba385a6c`; AITER
`da5345189b300210f24b5668e4abdbacf2009946`, FlyDSL 0.5.3; Torch
2.12.0+rocm10.1.0; HIP 7.16.26385. Branch:
`gfx1250-flux2-tlx-dense-matmul`. Code commit: `d4e919950eed0a6cfdd47c4f323ce21528e04c2c`, recorded in the ledger.
Raw source manifests, JUnit, samples, health checks, both ATTs, instruction
analyses/resources and cache archives are under
`data/flux2-gfx1250/mm-ladder/05-tdm/`. Public-default validation has its own
snapshot. Important sources/results are durable in the local workspace.

The subsequent input PMC pass is excluded: its postcheck detected another
user’s `blind_sim` GPU process. Earlier correctness, timing and ATT postchecks
were clean. No measurements on the occupied device are accepted.
