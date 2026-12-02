# Candidate: fused A/B descriptor posting

Control is accepted stage 2, with separate descriptor loads and two operand
slots. Candidate uses `async_amd_descriptor_load_fused` with disjoint member
hints 3 / 12. Geometry, buffers, scalar descriptor origins, bounds, matrix
precision and ordinary output stores are unchanged. No L2 hint or cluster is
introduced. Inspect emitted wave affinity before claiming a physical mapping.

Fused members issue one operation per participating wave rather than two
separate operations. The oldest-slot readiness wait therefore changes from
pending 2 to pending 1, while both workgroup handoff/drain barriers remain.
This is part of the valid fused-posting protocol, not an independent tuning
of the synchronization threshold. Prime, steady state and final drain must
all remain correct, including short loops and descriptor M/N edges.

The stage-2 sample shows tensor-completion waits dominating sampled stall
(47.0% / 48.9%). Fused posting may distribute independent transfer work more
well across permitted issuing waves. Confirm actual instruction/wave placement
and resource changes; sampled stall shares are not wall-time fractions.

Useful work, matrix padding, tile counts and nominal panel/fragment traffic
are unchanged from stage 2: 2.79401×10¹² / 1.24178×10¹² useful FLOPs, 2.72%
M padding, 14256/96 and 1584/384 workgroup/K-step counts, 32 KiB source panels
and about 64 KiB LDS fragments per interior K step. Dynamic LDS/register use
must be checked, rather than assumed unchanged. The independent 4111.24
TFLOP/s compute and 18.33 TB/s logical copy probes are sustained references;
actual per-level memory service and active clock samples remain unavailable.
No minimum-I/O argument is used to classify the kernel.

## Result: inconclusive, not promoted

All 152 tests, both full-shape FP32/CPU FP64 checks, finite/BF16 checks and
bitwise graph comparisons passed. Three independent processes alternated order:

| Shape | Separate µs | Fused µs | Median reduction | Fused process range µs |
| --- | ---: | ---: | ---: | ---: |
| Input | 1961.94 | 1954.10 | 0.40% | 1951.99–1963.49 |
| Output | 912.55 | 907.01 | 0.61% | 892.71–911.25 |

The first input process regressed; the output result varies with process/order.
These small median changes do not establish a discernible, repeatable gain.
Fused posting is excluded from the default and accepted plots.

Both valid ATTs show one `tensor_load_to_lds` per wave/K step, replacing two
separate instructions, with `s_wait_tensorcnt 1` in steady state and a zero
final drain. Sampled matrix work is unchanged: 172032 / 73728 WMMA and LDS-load
hits. VGPRs remain 274, SGPRs 68, dynamic LDS 71632 bytes, with no spills.
Input tensor-wait sampled stall share falls from 47.0% to 33.0% but barrier
share rises from 13.1% to 26.8%; output tensor waits remain 52.9%. Shorter
posting does not remove the transfer/consumer handoff cost. These shares are
not wall-time fractions or measured bandwidth. Hints 3/12 select two waves
per operand; they do not uniquely dedicate one even/odd SIMD pair to each.

Evidence, including hashes, JUnit, three-process samples, clean pre/postchecks,
both raw/decoded ATTs, analyses/resources and compiler cache, is durable under
`data/flux2-gfx1250/mm-ladder/06-fused-tdm/r1/`. No reset, register override or
foreign process termination was performed. The source snapshot preserves the
rejected candidate; the public implementation returns to accepted stage 2.

Next experiment widens K panels from 64 to 128 BF16 elements, independently
of fused posting. This supplies 256-byte contiguous rows and halves TDM
posting/wait/barrier phases, while doubling each operand slot. It must be
measured against separate-posting stage 2.
