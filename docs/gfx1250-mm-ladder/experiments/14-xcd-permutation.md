# Candidate: XCD-oriented workgroup-to-tile permutation

Control is accepted stage 3. The candidate maps launch ID `pid` to
`(pid % 8) * (grid_tiles // 8) + pid // 8`, then applies the existing group-M
mapping. It enables this only for grids of at least 256 workgroups divisible
by eight, matching the pinned AITER rule. Other shapes preserve grouped order.
This is tile ordering, not a hardware-affinity request.

Output tile 128×128, K width 128, four waves, separate TDM posting, two LDS
slots, waits/barriers, precision, output stores and compiler remain fixed.
Both priority grids qualify (14256 and 1584). Useful/padded matrix work,
nominal source requests (44.85 / 19.93 GB) and LDS fragments (89.69 / 39.86 GB)
are unchanged. Independent compute/copy references remain 4111.24 TFLOP/s and
18.33 TB/s logical payload. Per-level traffic/bandwidth and active clocks are
missing; minimum tensor I/O cannot classify this kernel.

The hypothesis is improved cache/service locality. ATT can show changed waits,
but cannot independently establish an XCD mapping or L2-hit mechanism. Resource
allocation and matrix instruction counts should stay close to the control;
check generated code rather than assuming this. Both hot paired timing and a
separate rotating-weight comparison are needed before a locality promotion.

Correctness includes forced dispatch on eligible grids with M/N tails and a
partial group-M, grids above the threshold that are not divisible by eight,
and divisible small grids below threshold. NaN-initialized output exposes
missing tiles. Full focus shapes additionally pass FP32/CPU FP64, dtype/finite
and graph checks before timing. Public default remains stage 3 until proof.

Source: `data/flux2-gfx1250/mm-ladder/14-xcd-permutation/r0/`.
GPU correctness, timing and ATT are pending device availability.


## CPU preparation and device blocker

CPU mapping checks prove bijective coverage for both focus grids and the
eligible/fallback test grids. Explicit-target offline compiles succeed for
control and candidate on both shapes: 391 VGPRs, 68 SGPRs, 143312 bytes of
LDS and zero spills for these offline configurations. They use explicit
pointer divisibility and are preliminary code-generation evidence; actual
runtime resource/ISA checks remain required. No GPU allocation or dispatch
was performed by the compiler inspection.

The stable host failed four availability checks. Its resident `python3`
process belongs to another container; the task-owned container contains only
its idle `sleep` process. The four-GPU host still reports 17% activity on every
device. No reset, host register write or foreign process termination occurred.
Both kernel and timing-harness GPU validation are pending. Source, manifests,
CPU checks/IR/ISA/HSACO and health records are durable locally. Resume first
with the paired control snapshot, then the candidate; see `r0/resume.md`.

## Stable-host queue

After paired-v2 controls passed all 168 correctness cases and six benchmark
processes, the immutable XCD snapshot was queued on the stable host as
`sujasper-flux2-xcd-20261202-r0.service`. It waits for the shared flock, checks
idle processes/usage, verifies the pinned compiler and manifest, then runs
forced XCD dispatch checks, the full 230-case suite, and three paired processes
per focus shape. Any correctness or health failure stops the batch. Queue
source and metadata are durable in `14-xcd-permutation/r0/queue/`.

## Rotating-weight protocol preparation

`tools/flux2/rotating_gemm.py` captures one visit to each of eight distinct
BF16 weight tensors per graph, using shared A and common indexed C addresses
across AITER, control and candidate. Each weight has full FP32, independent
CPU FP64 spot checks, and exact graph-output checks before/after interleaving.
Provider positions rotate per sample; one complete untimed rotation precedes
each timed rotation. The latency denominator is eight actual GEMMs, not the
number of callbacks. It records all resident tensor bytes, including retained
validation outputs. No flush, guaranteed cold-HBM claim or full-model claim
is made; `rotating-v1` results stay separate from hot `paired-v2` results.

Weight storage is 5.436 GB for input and 2.416 GB for output, plus shared A
and indexed outputs. CPU-only checks confirm the numerical validator rejects
zero/nonfinite/wrong-dtype outputs and graph comparison rejects swapped slots.
Python compilation/CLI parsing pass. Real GPU runner validation and timings
are pending and will only run on the stable host after the hot screen.

## Outcome

Accepted as stage 4 after full correctness, three hot passes per shape, three
rotating-weight passes per shape, six ATTs, and public-default validation.
See [the stage report](../04-xcd-permutation.md) for actual results, profiling
limits and output context sensitivity. Preparation/blocker notes above are
historical; the public default is now the proven XCD plan.
