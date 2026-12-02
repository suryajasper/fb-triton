# Accepted stage 3 reproduction on the four-GPU node

The four-GPU host runs both GEMMs correctly and gives repeatable measurements,
but it is **not interchangeable with the stable host**. Its selected GPU has
192 CUs instead of 256, a different PCI device ID, slower configured memory,
and a different driver/firmware stack. TLX is about 1.61–1.63× slower and AITER
1.85–1.92× slower, so the relative TLX/AITER gap also changes.

## Timing and correctness

Physical GPU0 (`0001:04:00.0`, UUID `c30075c7-0000-1000-8014-e42355c6d553`) on
`ctheliosp-rck-g02-h21-18.rck.dcgpu` ran the accepted wide-K public snapshot.
Three independent processes per shape used provider order AITER→TLX,
TLX→AITER, AITER→TLX. Timing retains the historical allocating hot HIP graph:
five calls, seven warm replays, 21 event samples, seed 42, and no cache flush or
clock-policy change. The historical published stage-3 development batch also
included its stage-2 control; the reproduction compares AITER and accepted
stage-3 TLX directly.

| Shape / provider | Stable published median µs | Four-host median µs | Four-host process range µs | Latency ratio |
| --- | ---: | ---: | ---: | ---: |
| Input / AITER | 1193.86 | 2207.41 | 2205.12–2211.26 | 1.849× |
| Input / TLX | 1936.95 | 3124.72 | 3113.37–3136.31 | 1.613× |
| Output / AITER | 506.39 | 970.92 | 970.22–976.94 | 1.917× |
| Output / TLX | 793.15 | 1293.30 | 1293.301–1293.421 | 1.631× |

The TLX/AITER latency ratio changes from 1.622→1.416 for input and
1.566→1.332 for output. Output TLX showed negligible order variation here;
the historical stable development runs spanned about 737–797 µs. Stable
public-default final checks were 1933.58 / 736.69 µs; these single-process
checks are separate from the published three-process medians above.

![Historical stable and four-host latency](plots/four-gpu-reproduction.png)

All six timing processes passed complete-shape FP32 comparisons, independent
CPU FP64 spots, finite/BF16 checks, and bitwise eager/graph comparisons before
timing. Four additional correctness-gated captures passed full FP32/FP64 spots
and bitwise repeated eager output. Every run had clean bounded process-group
cleanup and host health checks. No optimization candidate was evaluated or
promoted in this reproduction.

## Source and runtime match

The accepted source archive is the existing `07-wide-k/public-validation`
snapshot, SHA256 `b7d4ca216a246058b3a958701a2a2e3f34d4d4138a870e13d0cac6a0bd8a92c2`.
Compiler is `c3d9acacf154a962410450c95059053eba385a6c`; native `libtriton.so`
SHA256 is `4f0ea0ae81ce4c583cfc567efab80021573db8f77788f056695a3f6d8958864d`.
AITER is `da5345189b300210f24b5668e4abdbacf2009946`, FlyDSL 0.5.3, Torch
2.12.0+rocm10.1.0, and bundled HIP 7.16.26385. Source-file, harness, wheel and
native-library hashes are recorded in the installed manifest and environment.

The cached four-host image `e9ac470146f6` differs from stable image
`8070cccbc161`. All 16 Torch native shared libraries match stable byte-for-byte;
HIP, both core/devel COMGR, and ATT decoder hashes also match. The exact
stable-container main profiler SDK files were copied into this new task
container at both core/devel paths; their hashes are asserted. Python code
and profiling use the same pinned compiler wheel and process-only duplicate
SDK loader workaround. The image difference remains recorded rather than
being concealed by matching version strings.

An attempted immutable stable-image pull unpacked to 52.53 GB and exhausted
unprivileged disk headroom. It was removed immediately after confirming no
container referenced it; no global pruning or other user's cleanup occurred.
Docker reclaimed space to 30 GB before cached-base setup. Setup now requires
at least 10 GiB working/artifact headroom. No GPU workload ran while the
filesystem lacked headroom.

## Hardware and measurement limits

| Property | Four-host GPU0 | Stable GPU0 |
| --- | --- | --- |
| Architecture | gfx1250 | gfx1250 |
| CU count | 192; AMD SMI, HIP, rocminfo agree | 256; AMD SMI and HIP agree |
| GPU ASIC revision | rocminfo 1 / B0 | SMI chip revision 0x11; PCI revision 0x00 |
| PCI device ID | 0x75c7 | 0x75c1 |
| Compute / memory partition | SPX / NPS1 | SPX / NPS1 |
| Maximum GFX frequency | 2400 MHz | 2400 MHz |
| Configured memory level | 1650 MHz | 1900 MHz |
| Data-fabric level | 1950 MHz | 1950 MHz |
| PPT0 socket power limit | 1600 W | 2500 W |
| PPT1 reported socket limit | 2200 W | 3700 W |
| Driver | 7.1.1.31300009 | 7.2.4.31300009 |
| SMU firmware, earlier version capture | 125.8.119 | 125.15.121 |

The four-host snapshot after timing showed GFX 2355–2388 MHz, hotspot 67°C,
HBM 49°C and socket power about 1125 W. The contemporaneous stable snapshot
showed GFX 2230–2236 MHz, hotspot 46°C, HBM 34°C and about 968 W, while that
shared GPU had another user's workload. These are **not matched active-run
clock/power samples** and cannot determine throttling or explain an exact
fraction of the timing difference. Four-host temperature snapshots were below
reported thermal slowdown thresholds; this does not exclude active power
limiting. No clocks, partitioning, driver parameters or power limits changed.

Useful work, padding and issued instruction path are unchanged: input/output
useful work is 2.79401 / 1.24178 trillion FLOPs; nominal operand panels are
44.8455 / 19.9313 GB with the same 2.72% M padding. These are request budgets,
not measured HBM/L2 traffic. No new compute or per-level bandwidth ceiling was
calibrated on this host, so neither minimum I/O nor CU scaling establishes a
roofline classification. The arithmetic CU-only scaling reference is 256/192
=1.333×, smaller than the measured slowdowns.

## ATT and generated code

All four traces target matching launch 7, SE0/CU0/SIMD0 with a 256 MiB buffer,
and decode successfully without overflow/truncation errors. For **both shapes
and both providers**, every `Instruction` string in the decoded static stream
matches the corresponding existing stable trace exactly.

TLX retains 403 VGPRs, 68 SGPRs, dynamic LDS 143312 bytes and zero spills.
AITER retains 444 VGPRs, 73 SGPRs, fixed LDS 278528 bytes and zero spills.
This substantially narrows the source/compiler/environment explanations for
the gap; it does not establish identical device-wide scheduling.

The following are accumulated sampled instruction latency divided by hits,
in trace cycles; stable→four-host:

| Provider / shape | WMMA | LDS load | Barrier wait | Tensor wait |
| --- | ---: | ---: | ---: | ---: |
| TLX input | 13.53→13.40 | 2.93→2.45 | 90.00→93.24 | 135.69→152.82 |
| TLX output | 13.51→13.53 | 2.30→2.25 | 63.00→70.34 | 109.43→108.73 |
| AITER input | 12.05→12.04 | 1.02→1.02 | 239.00→224.95 | 47.42→44.66 |
| AITER output | 12.08→12.08 | 1.02→1.02 | 211.50→185.03 | 31.14→34.74 |

The sampled matrix/LDS paths are similar; TLX input tensor waits increase,
while output's tensor waits remain similar. These local changes do not
account quantitatively for the complete operator slowdown. Raw sums would
mislead: TLX input/output matrix hits are 1.339× / 1.333× stable, AITER input
1.267× and AITER output 1.000×, reflecting tile allocation and sample granularity
on one selected CU/SIMD. Their wave distributions are not device-wide occupancy
measurements or proof of an unavailable XCD.

## The persistent 17% hypothesis

The user authorized accepting only graphics baseline values 0/16/17; resident
GPU processes, nonzero UMC activity, missing telemetry, physical identity
mismatch and health errors still fail. Raw values and the override are saved
for each run. The final selected GPU remains unused by a user process even
though the known graphics reading persists.

Per-XCD instantaneous activity reports `[100,0,0,0,0,0,N/A,N/A]` after first HIP
use. One of six XCDs reporting 100% gives the aggregate 17%. If one complete
32-CU XCD were unavailable, effective CUs would be 160 and 256/160=1.6×, close
to the observed TLX ratios. **This remains a hypothesis:** the per-XCD counter
may be stale, its mapping to the trace target is not established, and sampled
trace waves do execute WMMA. The available single-CU traces cannot distinguish
counter error from firmware work or partial device availability.

AITER's unchanged eight-way workgroup permutation on a six-XCD configuration
is another locality hypothesis; it could affect AITER differently from TLX.
No controlled swizzle, clock, power, firmware or partition ablation was run.
The slower memory setting, different power limits, older stack and distribution
across fewer CUs all warrant caution before assigning the remaining gap.

## Practical conclusion and evidence

This host is useful for correctness, code development, ATT analysis and
candidate/control measurements using fresh controls on the same device. Keep
its results separate from the stable-host ladder; neither absolute latency
nor the TLX/AITER ratio transfers directly. An improvement here still needs
validation on the intended full-CU configuration before a claim about that
configuration.

All evidence is local under
`data/flux2-gfx1250/mm-ladder/18-four-gpu-reproduction/r0/`: `summary.json`,
`trace-comparison.json`, `resources.json`, source/environment manifests,
hardware snapshots, raw/decoded trace directories, per-process timings,
correctness metadata and health logs. Reports and the comparison plot are
outside the GEMM worktree; no pending optimization code was changed.
