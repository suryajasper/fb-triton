# Candidate: 256-byte contiguous TDM rows

Control is stage 2. Only K panel width changes: 64 to 128 BF16 elements.
Separate posting, 128×128 output tiles, four waves, group-M 4, two operand
slots, FP32 accumulation and ordinary BF16 stores remain unchanged.
Aligned K divisible only by 64 retains accepted stage-2 TDM; other valid
layouts/tails retain the accepted register path.

Useful/padded work, output grid and total nominal panel payload remain fixed:
2.79401 / 1.24178 trillion useful FLOPs, 2.72% M padding, 14256 / 1584
workgroups, 44.8455 / 19.9313 GB nominal source panels. K steps halve from
96 / 384 to 48 / 192. Each interior step transfers 64 KiB panels and reads
about 128 KiB WMMA fragments. Two-slot nominal storage rises to 128 KiB
before descriptor padding/scratch. This is request accounting, not measured
HBM/L2 traffic. Active clocks and per-level traffic/ceilings are still missing.
Independent references remain 4111.24 TFLOP/s BF16 register compute and
18.33 TB/s large-copy payload; minimum A+B+C I/O is not kernel memory traffic.

Stage 2 exposes tensor waits (47.0% / 48.9% of sampled stalls), and fused
posting did not yield a discernible gain. Wider contiguous requests and
fewer handoffs could improve feed efficiency, at a cost in LDS/VGPRs and
residency. Verify full/edge correctness, one-step drain, K=192 fallback,
actual LDS/resources/spills and same total matrix work before considering
promotion.

Accepted after 168-case correctness, full shapes, three-process paired gains
of 1.40% / 13.01%, both ATTs, native wave counts and final public-default
validation. See [stage 3](../03-wide-k-panels.md) for the complete report.
