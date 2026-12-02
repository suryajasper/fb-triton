# Rejected candidate: explicit cooperative LDS staging

The 128×128×64 register plan still uses four waves, group-M 4, one compiler
stage and the baseline's cooperative global loads. This candidate adds one
dedicated BF16 LDS slot for A `[128,64]` and physical B `[128,64]`. Each K
step writes both panels, performs a workgroup handoff, loads WMMA fragments
from the shared views and computes. A final workgroup barrier drains all
consumers before the slot is overwritten. B's shared transpose view gives
the logical `[K,N]` dot operand without repacking global weights.

The only optimization mechanism is the explicit operand staging path. Its
WMMA-v3 operand and accumulator requirements describe the same 2×2 wave grid
and 16×16×32 BF16 instruction as stage 0. Explicit accumulator carry is needed
for those concrete layouts to reconcile; experiment 1 showed that carry alone
already compiles identically to the baseline and contributes no claimed gain.

## Initial budget and hypothesis

Useful/issued FLOPs, output tiles, K iterations and algorithmic minimum I/O
are unchanged from stage 0. Global panel payload remains 44.8455 / 19.9313 GB
for input/output, unlike the rejected direct-load candidate. The two explicit
panels require 32 KiB LDS before any compiler conversion scratch, alignment
or epilogue storage. At each interior K step the model counts 32 KiB cooperative
LDS writes and 64 KiB fragment reads for the 2×2 consuming wave grid. This is
the same panel/fragment data volume as the baseline redistribution model;
the intended benefit is fewer serialized handoffs and a more direct shared
layout-to-WMMA path, rather than a claimed reduction in algorithmic traffic.

The baseline ISA interleaves many small shared conversion sequences and waits;
the candidate should hand off full A/B panels together. Check barrier and wait
placement in ATT, actual load/store widths, dynamic LDS and VGPR resources,
and built-in LDS instruction counters. Additional LDS allocation or changed
bank behavior can offset the intended benefit. Independent sustainable memory
ceilings are not yet calibrated; do not classify this from minimum I/O alone.

All 48 baseline/candidate correctness cases passed, along with full-shape
FP32-reference/FP64 spots and graph equality. The paired screen regressed:

| Shape | Baseline µs | Staged µs |
| --- | ---: | ---: |
| Input | 2787.48 | 5732.84 |
| Output | 1479.94 | 3002.19 |

Both ATTs are captured and analyzed. For the input trace, barrier wait phases
fall from 16 to 2 per sampled wave/K iteration (barrier instruction hits from
32 to 4). However exposed LDS loads and waits grow markedly: LDS waits are
44.4% and LDS load instructions 22.5% of sampled stall; global-load waits are
17.4%, barriers 7.5% and WMMA 3.1%. These fractions are not wall-time fractions.
The high stall on `ds_load_b128` is a reason to investigate shared layout and
bank/partition delivery before trying a staged pipeline again; it does not
by itself prove a particular conflict mechanism.

The candidate is rejected and removed from accepted source/plots. Evidence is
in `data/flux2-gfx1250/mm-ladder/03-lds-staging/`, including both raw ATTs,
decoded analyses, source/cache archives, JUnit, timing and health checks.
