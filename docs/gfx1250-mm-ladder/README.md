# FLUX.2 TLX gfx1250 dense-MM optimization ladder

This directory records accepted, correctness-verified TLX optimization stages
against a fixed AITER target. Initial scope is BF16, batch1, 720p, TP1/SP1:

| Name | M × N × K | Calls per DiT forward |
| --- | --- | ---: |
| Single-stream input | 4112 × 55296 × 6144 | 48 |
| Single-stream output | 4112 × 6144 × 24576 | 48 |

Development branch: `gfx1250-flux2-tlx-dense-matmul` in the user's fork.
Local worktree: `worktrees/flux2-gfx1250-mm-ladder`.
Upstream control: `c3d9acacf154a962410450c95059053eba385a6c`.
AITER target: `da5345189b300210f24b5668e4abdbacf2009946`, FlyDSL0.5.3,
SGLang-selected BF16 TDM configuration. Kernel, compiler and measurement
identities remain pinned within each comparison.

## Promotion requirements

A baseline checkpoint must first pass correctness and establish benchmark and
ATT evidence. Every subsequent optimization changes one feature at a time.
A stage is accepted only after:

1. Full FP32-reference correctness, independent FP64 spot checks, and relevant
   repository tests pass for both focus shapes and supported edge/layout cases.
   Outputs must be finite, BF16, correctly shaped/strided, and graph/stream safe.
   Failed correctness excludes a candidate regardless of its performance.
2. Independent benchmark processes under the same device, cache, clock and
   input/output contract show a discernible gain over the preceding accepted
   TLX stage. Preserve individual samples, spread and regressions. AITER is a
   fixed target, not the definition of a per-stage improvement.
3. The stage has a valid raw ATT and decoded instruction statistics for both
   focus shapes. Analysis explains the intended scheduling/data-path change,
   resource use and observed stalls, with profiling limitations explicit.
4. A readable report links source identity, correctness evidence, benchmark
   evidence and ATT justification. Only then commit and push the proven stage.

The user explicitly authorized pushes for each proven optimization in this
ladder. No upstream PR or upstream push is authorized. Failed and inconclusive
experiments remain local evidence; they do not enter the accepted ladder.

## Accepted stages

Both AITER target ATTs are captured and analyzed in `reference.md`.
Stage 0 is the validated one-stage control. Stage 1 enables two compiler
stages and native asynchronous copies, improving both priority shapes with
correctness, three-process timing and ATT evidence. The public default is
stage 4: XCD-oriented tile order with 128-wide K panels for eligible aligned
NT grids, stage-3 ordering for ineligible grids, and stage-2 TDM for
64-only K multiples and stage-1 register fallback for other layouts/tails.
Seven rejected/inconclusive experiments remain under `experiments/`.

| Stage | Commit | Change | Correctness | Input µs / TFLOP/s | Output µs / TFLOP/s | ATT justification |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | `8116d0e383` | gfx950-derived register control | Passed | 2791.42 / 1000.93 | 1478.23 / 840.05 | [Report](00-register-baseline.md) |
| 1 | `b7b1b23d057` | Two-stage asynchronous copies | 48 cases + full shapes passed | 2145.47 / 1302.29 | 1004.94 / 1235.67 | [Report](01-two-stages.md) |
| 2 | `d4e919950ee` | Descriptor TDM loads | 114 cases + full shapes passed | 1973.32 / 1415.89 | 908.53 / 1366.80 | [Report](02-tdm-descriptors.md) |
| 3 | `d2940d44c94` | 256-byte TDM rows | 168 cases + full shapes passed | 1936.95 / 1442.48 | 793.15 / 1565.64 | [Report](03-wide-k-panels.md) |

Stage 4 adds the [XCD tile permutation](04-xcd-permutation.md). The controlled
three-provider hot comparison improves input/output 3.90% / 1.79%; the separate
rotating-weight comparison improves 4.65% / 2.03%. All 230 cases, six hot passes,
six rotating passes, six ATTs and public-default validation pass. Output gains
are context-sensitive and nearly neutral in one uniform-ladder process.

The table above preserves the original historical measurements. Current plots
and `ledger.json` use one fresh paired-v2 cohort for all five accepted stages
and AITER; `ledger-blocked-v1.json` preserves the prior ledger. No protocol is
silently mixed into the plotted sequence. See the stage-4 report for timing
policy, per-stage refreshed values and the preserved original proof evidence.

Next: eight waves with coexec held equal, following
[the sequential experiment order](analysis/next-experiments.md). The rolled-
fragment probe remains parked in its saved source snapshot.

## Uniform paired-v2 performance refresh

These values use the same six-provider cohort, shared output storage, 24
rounds and three independent processes. They are actual measured throughput;
original proof evidence and results remain in `ledger-blocked-v1.json` and
each stage report. AITER uses the same current cohort and is the plot's
horizontal line. Output context sensitivity is described in stage 4.

| Stage | Input µs / TFLOP/s | Output µs / TFLOP/s |
| --- | ---: | ---: |
| 0: register baseline | 2925.81 / 954.95 | 1505.20 / 825.00 |
| 1: async copies | 2053.73 / 1360.46 | 997.44 / 1244.97 |
| 2: TDM descriptors | 1940.35 / 1439.95 | 902.36 / 1376.15 |
| 3: wider K panels | 1944.62 / 1436.79 | 741.71 / 1674.21 |
| 4: XCD tile order | 1880.98 / 1485.40 | 738.04 / 1682.55 |
| AITER TDM | 1161.96 / 2404.58 | 520.89 / 2383.95 |

## Reports and plots

- `reference.md`: AITER correctness, timing, resource and ATT target evidence.
- Stage reports: one per accepted stage, including incremental and cumulative
  contributions and the commit that introduced it.
- `experiments/`: measured rejected/inconclusive experiments and their reason.
- `plots/`: one bar plot per focus shape. Bars show useful `2*M*N*K/t`
  throughput for accepted stages; AITER is a horizontal line under the same
  measurement policy. No unvalidated result is shown as a proven stage.
- Raw artifacts: `data/flux2-gfx1250/mm-ladder/`, grouped by stage and run.

## Measurement and interpretation

Correctness, uninstrumented timing and profiling are separate executions.
The host must be idle immediately before each GPU process, with physical PCI
mapping recorded. Keep cleanup confined to task-owned process groups/containers.
No reset/power cycle, host register write, or foreign process termination is
part of this workflow.

Use matched hot-graph and cold/rotating-weight measurements when evaluating
cache-sensitive changes. Include output handling, split reductions and packing
in complete-operator timing. Report useful versus issued matrix FLOPs and
separate HBM, cache and LDS request/traffic models. Calibrate hardware ceilings
independently; minimum tensor I/O is not kernel HBM traffic. Single-CU/SIMD ATT
sample totals are not wall-time fractions, and profiler kernel-argument/ring
changes can affect prologue stalls.

The gfx950 operation is the source reference for the initial execution
structure and contracts. Architecture enablement must replace MFMA-specific
layouts with legal gfx1250 WMMA layouts. Progress through the HipKittens ladder
as measured experiments: staged loads, independent LDS/register buffering,
tiles, partition placement, TDM, split barriers, multicast, epilogues and wave
occupancy. Preserve the valid Triton block programming model throughout.
