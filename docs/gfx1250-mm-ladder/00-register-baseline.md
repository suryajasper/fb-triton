# Stage 0: correctness-verified register baseline

Source: `third_party/tlx/ops/kernels/mm/gfx1250.py` on
`gfx1250-flux2-tlx-dense-matmul`, based on upstream
`c3d9acacf154a962410450c95059053eba385a6c`.

This is a compact port of the gfx950 register core and grouped output-tile
mapping. It uses ordinary global loads, FP32 dot-plus-add accumulation, a
masked K tail, clamped M/N input coordinates and masked row-major BF16 stores.
Offset arithmetic is 64-bit to preserve positive-stride addressing. The
initial supported contract is BF16 forward-only dense mm with positive input
strides, no bias, and an optional row-major non-overlapping output. It rejects
input/output aliases and unsupported spaces rather than falling back silently.

The fixed plan is 128×128×64, four waves, group-M 4 and one compiler pipeline
stage. No architecture-specific gfx950 MFMA layouts or shape heuristics were
copied. gfx1250's normal compiler lowering selects the legal matrix path;
generated WMMA instructions and resource use still need verification.

| Budget | Input | Output |
| --- | ---: | ---: |
| Output tiles | 14256 | 1584 |
| K steps per tile | 96 | 384 |
| Padded M | 4224 | 4224 |
| Excess issued matrix work from M padding | 2.72% | 2.72% |
| Logical operand-panel payload | 44.846 GB | 19.932 GB |

Each interior K step issues 2,097,152 matrix FLOPs and requests 32,768 operand
bytes, or 64 FLOPs/byte at panel-delivery level. The register baseline has
approximately twice AITER's panel-request payload, but more independent
output workgroups and less tail waste. Cache service, wave-level LDS delivery,
dot-plus-add arithmetic and resource occupancy must be measured before
attributing the performance difference to any one factor. The minimum tensor
I/O is unchanged; it is not a current HBM-traffic measurement.

The first wrapper revision rejected the public API’s empty invariance object;
19 cases failed before kernel execution and five invalid-input cases passed.
That revision is excluded. The corrected wrapper accepts empty requests;
all 24 edge/layout, exact arithmetic, graph/stream and rejection cases passed
on the pinned compiler. 

## Measured control

| Shape | TLX µs | Useful TFLOP/s | TLX process range µs | Paired AITER µs | AITER/TLX throughput ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Input | 2791.42 | 1000.93 | 2785.87–2792.34 | 1196.92 | 2.33× |
| Output | 1478.23 | 840.05 | 1477.96–1479.95 | 541.82 | 2.73× |

Three processes per shape, alternating provider order; the same five-call
hot HIP graph / seven warm replay / 21 sample protocol applies to both.
AITER output process medians span 506.93–543.11 µs, so use paired results and
retain this spread. TLX is a validated starting control, with no optimization
improvement claimed for stage 0. The fixed historical AITER plot lines remain
2337.27 / 2258.18 TFLOP/s; fresh paired AITER values are 2334.34 / 2291.88.

## ATT and resources

Both ATTs contain raw trace, decoded instruction statistics and source-aware
disassembly for the intended `_register_kernel`. Both metadata records report
full FP32 and independent FP64 correctness, plus bitwise eager repetition.
The compiler reports 16 KiB dynamic LDS conversion scratch. The code-object
metadata reports 268 VGPRs, 68 SGPRs and no VGPR/SGPR spills or private segment;
its zero *fixed* LDS field must not be confused with the launcher's dynamic
LDS allocation. AITER's object reports 444 VGPRs, 73 SGPRs, 272 KiB fixed LDS
and no spills. These resource counts alone do not establish residency.

| Share of sampled instruction stall | Input | Output |
| --- | ---: | ---: |
| LDS waits | 52.5% | 55.2% |
| Global-load waits | 24.1% | 26.7% |
| Barriers | 13.4% | 11.2% |
| WMMA | 5.5% | 5.1% |

Unlike AITER's TDM pipeline, this control loads global panels into VGPRs,
then converts operand layouts through a shared 16 KiB scratch allocation.
The steady loop contains repeated store/wait/barrier/load sequences and
`buffer_load_b128` / `ds_load_b128` / `v_wmma_f32_16x16x32_bf16`. The high-stall
`s_wait_loadcnt 0xf` precedes the first conversion stores; LDS waits then
appear throughout the operand delivery. All percentages are sampled stall
shares, not wall-time fractions or evidence of HBM bandwidth saturation.
The current trace supports investigating operand-layout delivery and
accumulator lifetime before adding deep TDM buffering.

The first single-feature experiment will carry FP32 `acc` directly into
`tl.dot(a,b,acc)` instead of adding a fresh dot result each K step. Inspect
whether this changes accumulator lifetime/layout, conversion sequences,
register use or emitted instructions. If compiler output and performance
are unchanged, reject it as an optimization. No candidate is included here.

Evidence: `data/flux2-gfx1250/mm-ladder/00-register-baseline/`, including
`summary.json`, per-process results and pre/post health, JUnit XML, both ATTs,
`input-analysis.txt`, `output-analysis.txt`, code-object resource JSON,
compiler/cache archives, pinned wheel hash and full source manifest.
