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
