# FLUX.2 dense-GEMM ladder tools

Run GPU work only on the authorized remote MI450 after the host idle/health
checks described in the workspace workflow. Preserve the visibility mask and
set `BENCHMARK_EXPECTED_BDF` to the verified physical PCI identity.

`gemm_shapes.py` records all FLUX.2 DiT projection shapes and call frequencies.
`bench_gemm.py` runs full FP32-reference correctness, independent CPU FP64 spot
checks and bitwise HIP-graph checks **before** timing a provider. A correctness
failure raises and excludes its performance result. Providers are `tdm`
(pinned AITER TDM), `flydsl` (original AITER) and `tlx` (public TLX mm).

```bash
python tools/flux2/bench_gemm.py --case single_input --order tdm,tlx \
  --manifest /workspace/ladder-manifest.json --output /workspace/results/input-pass1.json
python tools/flux2/bench_gemm.py --case single_output --order tlx,tdm \
  --manifest /workspace/ladder-manifest.json --output /workspace/results/output-pass2.json
python -m pytest -s --tb=short python/test/unit/tlx_ops/test_mm_gfx1250.py \
  --junitxml=/workspace/results/edge-correctness.xml
```

Use three independent processes per shape, alternating provider order. The
default contract is five public forward calls per hot HIP graph, seven warm
replays and 21 samples, with no cache flush. Keep those conditions fixed and
retain raw samples and each process median. The manifest must identify the
AITER and compiler commits and transferred kernel/test/harness hashes;
uncommitted candidates need a source snapshot identity. The result also records
the imported compiler path, input seed, device and runtime versions.

The repository tests cover major-order and padded input strides, M/N/K tails,
exact integer and cancellation cases, output identity and padding, HIP graph
replay, non-default streams, and invalid-output/alias rejection. Both complete
priority shapes additionally pass the benchmark harness's FP32/FP64 checks.

`plot_ladder.py` renders PNG/SVG plots from the report ledger. Accepted bars
require correctness, benchmark and ATT evidence plus a commit. AITER is a
horizontal historical reference; fresh paired measurements belong in each
stage report. Candidates never appear as proven bars.

```bash
python tools/flux2/plot_ladder.py docs/gfx1250-mm-ladder/ledger.json \
  --output docs/gfx1250-mm-ladder/plots
```

Promotion requires correctness on this exact compiler/kernel/test snapshot,
discernible repeatable improvement over the preceding accepted TLX stage,
ATT analysis for both priority shapes and a documented justification. Retain
failed and inconclusive experiments outside the accepted ledger. Commit and
push each proven optimization to the user's fork before changing the next
feature; an upstream PR requires separate authorization.

The current public default is aligned NT descriptor TDM with two operand slots.
Unsupported layouts/K tails retain the validated two-stage register plan.
`--order tdm,tlx-baseline,tlx-candidate` compares AITER, the frozen one-stage
plan and the current explicit TDM candidate plan; the candidate label in saved runs
identifies the stage under evaluation. Use `--order tdm,tlx` for the public
operator. Record the plan and source snapshot for each new experiment.

`run-ladder-host.sh` is the execution capsule for the stable single-GPU task
host and its task-owned container. It requires the preinstalled host
`require_idle.py` and health wrapper plus the pinned profile environment.
Its `att` mode uses the workspace MI450 profiling skill and the process-only
SDK loader repair from the saved reference capture. Its `counters` mode uses
built-in events with no host MCGC writes. Copy `pmc-waits.json` to
`/workspace/ladder-reference/pmc-config.json` in that environment. Native wait
events currently return zero; retain this evidence and do not interpret it
as absence of waits. For another host/device, prepare and verify its identity
and execution capsule before running GPU work.

`calibrate.py` independently measures a register-only dense-BF16 compute
probe and a 1 GiB input / 1 GiB output copy, with exact arithmetic/copy
correctness before timing. Run through the same idle/health wrapper:

```bash
bash run-ladder-host.sh unique-calibration-label calibrate
```

The compute probe includes load/store overhead and is a sustained reference,
not an architectural maximum. Copy bandwidth uses logical read+write payload;
actual HBM/cache service bytes and L2/LDS ceilings remain to be measured.

`snapshot_ladder.py OUTPUT --stage NAME` saves all relevant kernel/helper,
test and harness files with their hashes and exact source/compiler identities.
It refuses to overwrite an existing snapshot. Run it locally before copying
an experiment to the target; include the new helper modules during installation.
