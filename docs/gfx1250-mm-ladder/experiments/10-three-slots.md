# Candidate: third LDS operand slot

Accepted stage 3 uses 128×128×128 tiles, four waves, separate descriptor
posting and two operand slots. Candidate adds a third slot and posts panels
two steps ahead. It primes at most two panels, then posts the third before
waiting for the oldest. Six transfers can be pending per issuing wave;
`wait(4)` permits the newest two A/B pairs to remain in flight. The final
two panels drain to zero. Workgroup handoff and consumer-drain barriers
remain, preventing reads before completion and overwrites before all readers
finish. One/two/three/four-step forced tests cover prologue/steady/drain edges.

Useful/padded work, global panel payload, LDS fragment traffic and four-wave
grid remain fixed: 2.79401 / 1.24178 trillion useful FLOPs, 2.72% M padding,
14256 / 1584 workgroups, 48 / 192 panels, 44.8455 / 19.9313 GB nominal source
panels and 128 KiB LDS fragments per interior panel. Nominal slot allocation
rises from 128 to 192 KiB before padding/scratch. This can reduce workgroup
residency; verify actual resources and spills rather than assuming a gain.

Stage-3 tensor waits occupy 28.3% / 27.8% of sampled stall, with VGPRs 403 and
LDS 143312 bytes. Additional lookahead may hide exposed transfer latency;
eight waves were rejected because added LDS replication overwhelmed smaller
register footprints. No register prefetch, tile, cache or epilogue change is
included here. Trace shares are not wall time or measured bandwidth.

Independent references remain 4111.24 TFLOP/s dense-BF16 register compute and
18.33 TB/s large-copy logical payload. Actual per-level traffic/ceilings,
active clocks and residency remain missing. ## Result: rejected

All 220 repository cases passed, including forced one/two/three/four-panel
prologue and drain cases. Both complete shapes passed FP32/CPU FP64 checks and
bitwise graph comparisons. Clean pre/post-idle screens showed:

| Shape | Stage-3 µs | Three-slot µs | Latency regression |
| --- | ---: | ---: | ---: |
| Input | 1935.14 | 2105.98 | 8.83% |
| Output | 792.01 | 895.44 | 13.06% |

Both valid ATTs show steady `wait(4)` and zero-pending final drains, with
unchanged matrix/LDS-fragment work per wave. VGPRs decrease from 403 to 317,
SGPRs stay 68, dynamic LDS rises from 143312 to 214992 bytes, and no spills
appear. The larger allocation permits only one workgroup in the documented
320 KiB LDS budget, versus two by LDS alone for stage 3; actual residency is
not measured and register/launch limits can be tighter.

Tensor-wait sampled stall shares fall to 7.5% / 6.0%, while LDS waits occupy
35.7% / 40.6% and WMMA 37.3% / 42.5%. This demonstrates why shorter sampled
waits alone do not justify promotion: whole-operator timing regresses.
Shares are not wall-time fractions, and the output sample has seven waves
instead of six. The source/cache snapshot, JUnit, clean health checks, samples,
both ATTs and resource/instruction analyses remain under
`data/flux2-gfx1250/mm-ladder/10-three-slots/r0/`. Public code retains stage 3.

A subsequent experiment can use a rolled register-fragment loop to constrain
operand lifetimes without adding LDS slots. The static fragment attempt reduced
VGPRs only to 382 because source-level sequential dots did not limit compiler
scheduling. Generated loop/ISA and correctness must prove the rolled variant
before any timing claim.
