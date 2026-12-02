# Stage 4: XCD-oriented tile permutation

Stage 4 is the validated public default for eligible aligned BF16 NT grids.
The controlled three-provider comparison improves input/output latency by
**3.90% / 1.79%**; a separate eight-weight rotation improves them by
**4.65% / 2.03%**. Every independent process has a positive paired median.
Correctness, profiling, and the public-default validation all pass. These
are isolated GEMM measurements, not measured FLUX.2 request latency.

## One changed kernel feature

The workgroup ID is permuted as `(pid % 8) * (grid_tiles // 8) + pid // 8`
before the existing grouped-M tile mapping. The rule applies only when the
grid has at least 256 tiles and is divisible by eight, following the pinned
AITER rule. It is a bijective tile permutation, not a hardware-affinity request.
Both focus grids qualify: 14256 input tiles and 1584 output tiles.

Geometry stays 128×128×128 with four waves, two LDS slots, separate descriptor
posting, the same waits/barriers, FP32 accumulation and BF16 vector stores.
The compiler and coexec policy are unchanged. The aligned 64-only K path and
register fallback retain their previous schedules. Kernel code, tests, and
benchmark/profiler utilities are under the dedicated branch; the stage's
commit is `9c80428376430fe01009cc8612c672d813bb1a3e` (also recorded in `ledger.json`).

## Roofline and work accounting

| Quantity | Input 4112×55296×6144 | Output 4112×6144×24576 |
| --- | ---: | ---: |
| Useful matrix FLOPs | 2.79401 trillion | 1.24178 trillion |
| Minimum tensor I/O | 1.18476 GB | 0.55463 GB |
| Nominal TDM operand panel requests | 44.8455 GB | 19.9313 GB |
| Nominal consumer LDS loads | 89.6910 GB | 39.8627 GB |
| M padding / redundant matrix work | 2.72% | 2.72% |

These quantities do not change with the permutation. Request budgets are not
measured HBM/L2 traffic. The prior stable-host dense BF16 calibration is
4111.24 TFLOP/s, and the copy reference is 18.33 TB/s logical payload; active
clocks and per-level traffic are not calibrated anew. Minimum I/O cannot rule
out a memory bottleneck or classify this kernel. The experiment tests service
locality/distribution while leaving useful work and issued matrix work fixed.

## Correctness and measurement controls

All GPU execution used physical GPU0, PCI `0001:01:00.0`, 256 CUs on
`heliosr-1b114-d04-1.mnb.dcgpu`, under `/data/lock/amd-gpu.lock`. Each process
passed host process/utilization and identity checks before and after execution,
with bounded owned process-group cleanup. The four-GPU host is reserved for
correctness/development when this host is unavailable.

The forced XCD dispatch cases pass (7/7), including eligible tail grids and
fallback grids. The full suite passes 230/230, including graph/stream contracts,
strides, K tails, rejection cases, and NaN-initialized tile-coverage checks.
Both complete focus shapes pass full FP32 references, independent CPU FP64
spots and exact eager/graph comparisons. After public-default promotion,
another 230/230 cases and six uniform-ladder benchmark processes pass.

The preceding identical-kernel noise refresh passed 168 cases and six processes.
Its paired median differences were −0.070% / +0.173%, with maximum observed
absolute process-ratio deviations 0.38% / 0.18%. These are small samples, not
statistical confidence bounds.

| Protocol / shape | Stage-3 median µs | Stage-4 median µs | AITER median µs | Paired reduction | Independent process reductions |
| --- | ---: | ---: | ---: | ---: | --- |
| Hot paired-v2 / input | 1902.41 | 1836.66 | 1161.72 | 3.90% | 5.15%, 3.90%, 3.85% |
| Hot paired-v2 / output | 791.02 | 777.95 | 543.40 | 1.79% | 2.47%, 1.79%, 1.69% |
| Rotating-v1 / input | 1926.41 | 1838.06 | 1181.99 | 4.65% | 6.45%, 4.65%, 4.39% |
| Rotating-v1 / output | 796.64 | 778.78 | 544.39 | 2.03% | 2.32%, 1.28%, 2.03% |

Hot graphs contain five GEMMs, 21 rounds, seed 42, common C storage across
providers, one untimed graph replay before each timed replay, and rotating
provider positions. The three processes vary initial provider order.

Rotating-v1 uses eight distinct weight tensors per graph: 5.436 / 2.416 GB of
weight storage, shared A, and common indexed C addresses across providers.
All eight slots pass full numerical checks and exact graph checks before and
after provider switching. One untimed complete rotation precedes each timed
rotation. There is no flush or guarantee of cold HBM traffic; this is not a
full-model activation or weight sequence. Its results remain separate from
hot paired-v2.

The uniform public-default refresh compares all five accepted TLX stages and
AITER under paired-v2, six providers, 24 rounds and three independent processes.
The latest bars use this one cohort. Stage-4 paired process reductions are
4.21%, 5.25%, 3.37% for input and 0.17%, 3.02%, 0.75% for output. Output is
nearly neutral in one six-provider process: the gain is sensitive to benchmark
context, and 2% is not a universal claim. Stage-2 versus stage-3 input is also
nearly neutral in this refresh. Original evidence remains preserved in the
historical ledger/results; fresh timings do not silently replace proof claims.

## ATT justification and limits

Four primary ATTs compare control and candidate on both shapes at matching
launch 7, SE0/CU0/SIMD0, with a 256 MiB buffer. Every capture has full FP32/FP64
checks and exact repeated eager output checks; decoding and health checks pass.
Additional output control/candidate ATTs use a four-SE mask to investigate the
small original output sample. All six captures are saved locally.

All four primary code objects retain **403 VGPRs, 68 SGPRs, 143312 bytes of
runtime LDS and zero spills**. Code-object hashes match the corresponding
runtime cache metadata. Matrix and LDS instruction hitcounts are unchanged
within each comparison. The extra tile arithmetic is outside the K loop.
The improvement comes from ordering; it is not reduced useful work or a faster
WMMA instruction path.

| Sample / quantity | Control | XCD |
| --- | ---: | ---: |
| Input sampled waves | 56 | 56 |
| Input interior mean cycles/WMMA | 30.469 | 29.338 |
| Input P99 WMMA gap, cycles | 575 | 562 |
| Input descriptor wait `s_wait_tensorcnt 0x2`, cycles/hit | 418.07 | 356.00 |
| Input barrier wait, cycles/hit | 86.00 | 78.84 |
| Output sampled waves, one SE | 6 | 6 |
| Output interior mean cycles/WMMA, one SE | 27.103 | 27.310 |
| Output descriptor wait, one SE, cycles/hit | 298.91 | 328.73 |
| Output barrier wait, one SE, cycles/hit | 81.36 | 72.64 |
| Output sampled waves, four SEs | 27 | 27 |
| Output interior mean cycles/WMMA, four SEs | 26.570 | 26.421 |
| Output P99 WMMA gap, four SEs, cycles | 519 | 513 |

Input's interior span improves 3.71%, with shorter exposed descriptor and
barrier waits, supporting its measured gain. Median WMMA issue spacing remains
eight cycles. Cheap `s_wait_tensorcnt 0xa` hazard waits remain three cycles/hit.

Output's one-SE trace is mixed; the wider capture shows a smaller 0.56% interior
improvement, and its average whole-wave span improves about 0.41%. Neither
sample quantitatively explains the complete operator gain. Tile ordering can
change device-wide scheduling and near/far cache service, while these traces
sample only selected CUs/SIMDs. No reliable cache/conflict counters or matched
active-clock measurements establish a particular L2-hit or affinity mechanism.
We accept the measured ordering contribution, with this mechanism uncertainty
and output context sensitivity explicit. Raw trace sums are not wall-time
fractions or device-wide occupancy.

## Reproduction and next step

Compiler/native wheel stays pinned to upstream
`c3d9acacf154a962410450c95059053eba385a6c`; `libtriton.so` SHA256 is
`4f0ea0ae81ce4c583cfc567efab80021573db8f77788f056695a3f6d8958864d`.
AITER is `da5345189b300210f24b5668e4abdbacf2009946`, FlyDSL 0.5.3,
Torch 2.12.0+rocm10.1.0 and bundled HIP 7.16.26385. Exact source manifests,
commands, source archives and runtime versions accompany every batch.

Evidence root: `data/flux2-gfx1250/mm-ladder/14-xcd-permutation/`:

- `r0`: immutable candidate, forced/full correctness, hot timing and summary.
- `r1`: rotating timing, four ATTs, resource metadata and exact cache matching.
- `r2-multise`: two wider output ATTs and normalized analysis.
- `public-validation`: public-default correctness and uniform ladder refresh.

`tools/flux2/gemm_validation.py`, `rotating_gemm.py`, `graph_timing.py`, and
`analyze_gemm_att.py` provide reusable numerical, timing and analysis support.
`run-ladder-host.sh` is the bounded host runner; immutable queued capsules record
shared-lock launches. No host register, clock, power, partition or driver state
was changed.

The next feature is eight waves while keeping coexec scheduling equal. The
current compiler only enables coexec automatically at four waves or fewer;
that policy must be controlled explicitly before the earlier eight-wave
regression can serve as a valid wave-count comparison. No such feature is
stacked into stage 4.
