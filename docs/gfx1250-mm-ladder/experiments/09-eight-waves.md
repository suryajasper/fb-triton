# Candidate: eight consuming/posting waves

Control is stage 3 (128×128×128, four waves, two slots). Only `num_warps`
changes to eight. Descriptor width, separate posting, buffer count, grouped
tile order, barriers, FP32 accumulation and ordinary output stores stay fixed.
The public default remains the proven four-wave plan.

Stage 3's 403 VGPRs, 143312-byte LDS allocation and exposed WMMA/LDS/tensor
waits motivate testing smaller per-wave fragments/accumulators and more waves.
Eight waves alter WMMA ownership, descriptor subdivisions and synchronization
participation. Inspect the emitted wave grid and per-wave work rather than
assuming that doubling waves doubles useful work or effective concurrency.

Useful/padded work, output tiles and global panel payload remain fixed:
2.79401 / 1.24178 trillion useful FLOPs, 2.72% M padding, 14256 / 1584
workgroups, 48 / 192 K panels, 44.8455 / 19.9313 GB nominal source panels.
If the wave grid changes from 2×2 to 4×2 (or 2×4), logical LDS fragment reads
rise from 128 to 192 KiB per interior K panel, because one operand has twice
the consumers. Per-wave matrix work halves while total work stays fixed.
Actual VGPR/LDS allocation, spills and wave ownership must be checked.

Independent sustained references remain 4111.24 TFLOP/s dense BF16 register
compute and 18.33 TB/s large-copy logical payload. Actual per-level traffic,
clocks, residency and L2/LDS bandwidth are missing; minimum I/O cannot rule
out memory-service limits. ## Result: rejected

All 210 repository tests passed, plus full-shape FP32/CPU FP64 checks and
bitwise graph comparisons. The first input timing is excluded because its
postcheck saw a newly resident process. After it exited, a fresh pre/post-idle
screen on the same snapshot showed:

| Shape | Stage-3 µs | Eight-wave µs | Latency regression |
| --- | ---: | ---: | ---: |
| Input | 1929.72 | 2134.79 | 10.63% |
| Output | 801.25 | 941.08 | 17.45% |

Both ATTs are valid. The emitted WMMA wave grid is 2 along M and 4 along N,
so A fragment replication doubles while B is unchanged. VGPRs fall from 403
to 248, SGPRs stay 68, dynamic LDS stays 143312 bytes, and no spills appear.
However LDS-load hits rise 50% (172032→258048 / 73728→110592), while WMMA hits
stay 172032 / 73728. TDM instruction hits double because twice as many waves
subdivide the same panel requests; this is not doubled global payload.
LDS-wait sampled stall share rises to 84.3% / 88.5%, with dense repeated
zero/small-pending waits. These observations support rejection despite smaller
register allocation. They do not establish bank/partition conflict counters,
wall-time fractions or measured memory-level bandwidth.

Raw source/hash manifests, JUnit, the excluded run, clean replacement screen,
both ATTs, instruction/resource analyses and compiler caches are durable in
`data/flux2-gfx1250/mm-ladder/09-eight-waves/r0/`. The excluded JSON is under
`results/excluded/`; its failed postcheck remains in `health/`. The four-GPU
host still reported 17% utilization on all devices and was not used or reset.
No candidate code enters the accepted ladder. Public default stays stage 3.

Next independent experiment adds a third LDS operand slot at four waves,
retaining the same panel width and output geometry. This tests TDM lookahead
against larger allocation and fewer potentially resident workgroups.
