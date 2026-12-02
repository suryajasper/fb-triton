# Candidate: separate transfer width from register fragment width

Accepted stage 3 transfers 128-wide BF16 K panels into two LDS slots and
loads the full panel into WMMA fragments before dot. Candidate consumes each
panel as two sequential 64-wide true local subviews, carrying FP32 accumulation
between dots. Tile grid, descriptor requests/bounds, separate posting, waits,
workgroup barriers, cache policy and ordinary output stores remain fixed.
No additional register lookahead or TDM overlap is introduced.

Stage 3 uses 403 VGPRs and 143312 bytes of dynamic LDS with no spills. Its
sampled WMMA stall is 25.0% / 30.2%, TDM waits 28.3% / 27.8%, and LDS waits
21.3% / 23.3%. Smaller live operand fragments could reduce register allocation
while retaining amortized posting/handoff, but two dots may worsen scheduling
or add shared-layout repair. Inspect emitted loads, matrix work, conversions,
register/LDS allocation and synchronization; trace shares are not wall time.

Useful/padded FLOPs, grid, K steps, nominal source panels (44.8455 / 19.9313 GB)
and nominal LDS fragments (128 KiB/interior step) stay the same as stage 3.
Subview addressing must retain the parent's padded row stride and allocation.
No measured HBM/L2/LDS bytes, active clocks or per-level bandwidth are available;
minimum tensor I/O cannot classify this kernel. Independent compute/copy probes
remain 4111.24 TFLOP/s and 18.33 TB/s logical payload, with their existing limits.

## Result: inconclusive, not promoted

All 210 tests passed, including forced fragment dispatch, edge/tail/stride,
exact arithmetic, graph/stream and fallback cases. Both complete shapes passed
FP32-reference/CPU FP64 spots and bitwise graph checks in every timing/capture.
Two independent screens reversed order:

| Shape | Stage-3 µs (passes 1 / 2) | Fragments µs (passes 1 / 2) |
| --- | ---: | ---: |
| Input | 1940.98 / 1925.30 | 1936.86 / 1918.89 |
| Output | 789.97 / 789.83 | 787.43 / 740.33 |

Input improves only 0.21% / 0.33%. Output changes by 0.32% / 6.27%, consistent
with the previously observed provider-order spread. These screens do not
establish a discernible gain on both shapes, so no third confirmation/promotion
is warranted. Results do not enter accepted bars; the public default stays
stage 3.

Both raw/decoded ATTs are valid. Code-object VGPRs decrease only from 403 to
382, with SGPRs 68, dynamic LDS 143312 bytes and zero spills. The compiler can
schedule operands across source-level dots; writing two sequential dots does
not guarantee that only one half is live. LDS loads and WMMA remain 64 each
per sampled wave/K panel, with the same descriptor posting and barriers.
Output samples seven waves instead of six, so aggregate hits differ while
per-wave matrix work stays fixed. Sampled tensor-wait shares are 29.8% / 27.1%,
LDS waits 19.7% / 24.0%, WMMA 24.2% / 30.8%; instruction-share changes are not
wall-time fractions. Extra epilogue store waits appear in the input sample.

All evidence, source hashes, both screens, JUnit, clean pre/postchecks, ATTs,
analyses/resources and compiler cache are durable in
`data/flux2-gfx1250/mm-ladder/08-register-fragments/r0/`. The candidate source
is preserved there and removed from the public branch implementation.

Next independent experiment increases waves from four to eight at the same
128×128×128 transfer geometry, to test a different operand/accumulator
ownership and latency-hiding tradeoff. This also changes operand replication
on LDS, which must be counted separately from descriptor/global requests.
