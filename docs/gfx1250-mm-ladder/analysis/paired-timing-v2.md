# Paired graph timing for subsequent GEMM experiments

The original `blocked-v1` measurements remain intact. Subsequent experiments
use `paired-v2`: all provider graphs are captured first, then each round rotates
their measurement positions. Every provider receives one untimed warm replay
immediately before its timed replay. Five calls per graph, 21 rounds, seed 42
and no cache flush remain fixed. GPU events bracket only the timed replay in
the same stream; CPU compilation/validation/submission is outside the interval.

All timed providers use the same preallocated row-major BF16 C storage. This
removes differences in output-address/cache placement between graph allocator
pools. Allocating eager calls still pass full FP32/CPU FP64 comparisons first;
preallocated graph calls are checked for bitwise equality before and after
interleaving. This is a kernel/`out=` contract, distinct from the historical
allocating graph contract. Fresh controls and AITER measurements accompany it;
historical plot values are not silently combined with new values.

The initial noise control compares the accepted public stage-3 path against an
explicit launch of that same stage-3 plan. Neither changes kernel geometry,
operand descriptors, precision, output layout or the compiler. Any measured
separation between these identical kernels defines a practical noise concern.
Candidate/control ratios are paired by round and summarized per independent
process, alongside ordinary process medians and raw samples.

The summarizer rejects mismatched protocol, input, source-manifest and runtime
identities or failed/missing postchecks. A new optimization still requires
correctness, repeatable performance improvement and both ATTs before promotion.

Fetched upstream is `4a1d8b057d096d7fe4679ce8314fea8f77c6e769`; the compiler and
accepted baseline stay pinned to `c3d9acacf154a962410450c95059053eba385a6c`
and stage-3 code `d2940d44c94a857f954f82955d49b46ec9f63c6c` for these comparisons.
The upstream additions concern barriers/warp-pipeline support, which this
locality experiment does not use. Compiler changes will receive a separate
baseline refresh and correctness/benchmark validation if needed later.

Source snapshot: `data/flux2-gfx1250/mm-ladder/13-paired-controls/r0/`.
CPU fake-event checks pass for time-unit conversion, warm/timed replay counts,
per-provider sample counts and balanced provider positions. They do not validate
real GPU timing or graph correctness. Target runs are pending device availability;
no new performance claim is made.

## Shared-lock queue execution

The stable-host control capsule is immutable and waits on
`/data/lock/amd-gpu.lock`, then independently verifies idle host processes and
usage before starting. The first service acquired the lock at 22:02 UTC on
2026-12-02 but failed before source installation or GPU work: systemd did not
inherit the SSH session's Docker group. A CPU-only transient-service query
confirmed `SupplementaryGroups=docker` fixes socket access. The same capsule
was requeued as `sujasper-flux2-paired-controls-20261202-r1.service` with that
explicit property; source, compiler, run labels, and health gates are unchanged.
The failed attempt and active service identity are recorded under
`19-single-gpu-queue/r0/`. A queued job is not a successful GPU validation.

## Stable-host validation, 2026-12-02

The repaired queue completed: all 168 correctness cases and six independent
paired-v2 processes passed with clean health checks. Source-pinned artifacts
are in `13-paired-controls/r0/results`, `health`, and `summary.json`.

| Shape | AITER median µs | Stage 3 median µs | Identical-plan median µs | Paired process ratio range | Median paired latency reduction |
| --- | ---: | ---: | ---: | --- | ---: |
| Input | 1175.99 | 1949.16 | 1954.23 | 0.99621–1.00284 | −0.070% |
| Output | 546.04 | 795.04 | 794.33 | 0.99824–1.00159 | +0.173% |

The nominal identical-plan separations are noise, not improvements. The
maximum absolute process-median ratio deviation is 0.38% for input and 0.18%
for output. This small observed sample is not a confidence bound; subsequent
candidates need a repeatable separation from controls. AITER output differs
from historical allocating-graph values; keep the new protocol's reference
line separate. All graph checks pass before and after interleaving.
