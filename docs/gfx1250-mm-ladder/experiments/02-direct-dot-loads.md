# Rejected candidate: WMMA operand layout anchors

This candidate changes operand ownership for the same 128×128×64, four-wave,
group-M-4 register plan. It pins the A/B global-load pointer tensors to the
gfx1250 WMMA-v3 operand layouts (16×16×32 BF16, K width 8), with the same 2×2
wave grid chosen by the baseline compiler. It also pins the accumulator to
that same parent layout so operand and accumulator contracts agree. Tiles,
K-loop structure, cache policy, precision and row-major output stay fixed.

The baseline trace shows repeated VGPR-to-LDS-to-VGPR operand conversions,
barriers and LDS waits. The hypothesis is that direct fragment ownership can
remove those transfers. Verify this in ISA, ATT and built-in instruction
counters; do not infer a gain merely from adding a layout requirement.

The tradeoff is replicated global requests. Each A panel is needed by two N
waves and each B panel by two M waves. If loads use the expected replicated
WMMA ownership, logical operand payload doubles from 44.8455 / 19.9313 GB to
89.6910 / 39.8627 GB per complete input/output call, before cache merging.
Useful and issued FLOPs, tile counts and M-tail waste are unchanged. At the
logical fragment-load level, intensity falls from 64 to 32 FLOPs/byte. The
current conversion schedule writes each cooperative panel to LDS and reads
fragments according to consuming wave ownership; direct loads should reduce
that repeated LDS traffic and synchronization. HBM/L2 service and any epilogue
LDS traffic remain to be measured. Independently calibrated HBM/L2/LDS ceilings
are still unavailable, so these request counts do not classify the kernel.

The candidate is rejected; see results below. No accepted plot bar is added.

## Results and rejection

The first two revisions failed TLX layout reconciliation before executing a
matmul; neither was timed or retained. The third revision uses BF16 operand
anchors and an explicit accumulating dot and passed all 48 baseline/candidate
correctness tests plus full-shape FP32/FP64 and HIP graph checks.

| Paired screen | Baseline µs | Candidate µs | Latency regression |
| --- | ---: | ---: | ---: |
| Input | 2797.80 | 3141.28 | 12.3% |
| Output | 1485.04 | 1748.86 | 17.8% |

The ATTs show that the compiler **retained the repeated LDS conversion and
barrier sequences**. The intended direct fragment-load path was not realized.
Normalized sampled instruction counts still show 16 global loads and 32 LDS
loads per sampled wave/K step, as in stage 0. The prospective doubled global
payload model above must therefore not be treated as measured traffic or as
the explanation of this regression. The layout anchors changed scheduling
without eliminating the target shared conversions.

Input sampled stall shares are 40.1% LDS waits, 38.9% global-load waits, 14.1%
barriers and 4.3% WMMA. Output shares are 38.4%, 41.7%, 14.5% and 4.4%. These
are summed sampled instruction stalls, not wall-time fractions. Both traces
have nonempty raw/decoded data and correctness metadata.

A built-in PMC pass, with no host register writes, reports exactly 57024
`SQ_WAVES`, matching 14256 workgroups × four waves. However `SQ_INSTS_LDS` is
zero despite the LDS instructions in ATT, so that event is unusable in this
environment and cannot corroborate LDS activity. The profiler's resource
columns also require care: fixed-LDS metadata omits dynamic launch LDS.
Custom-counter setup or supported-event investigation remains outstanding.

The candidate is excluded from the accepted source and plots. Evidence,
including source snapshots for failed revisions, both ATTs, timing, JUnit,
health checks, instruction analysis and the counter CSV, is preserved under
`data/flux2-gfx1250/mm-ladder/02-direct-dot-loads/`.
