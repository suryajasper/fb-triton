# Candidate: rolled register-fragment loop

Use a rolled loop over two 64-wide true K subviews of each 128-wide panel.
The static fragment attempt preserved broad operand liveness (382 VGPRs),
while accepted stage 3 uses 403. A rolled body may retain only one fragment
bundle, but compiler unrolling/scheduling must be inspected; source syntax
alone does not prove resource use. No compiler flags or hidden lane scalars
are introduced.

Descriptor geometry/bounds, two LDS slots, four waves, separate posting,
waits/barriers, grouped tile order, FP32 carry and ordinary output stores stay
fixed. Useful/padded matrix work, nominal panel payload and logical LDS
fragment bytes are unchanged from stage 3 (128 KiB/interior K panel).
Actual extra loop/address instructions, layout repair, LDS/VGPR use and spills
must be counted. Smaller fragments trade static register demand against
loop and operand-delivery overhead.

Independent sustained references remain 4111.24 TFLOP/s dense BF16 register
compute and 18.33 TB/s large-copy logical payload. Actual memory-level traffic,
active clocks and L2/LDS bandwidth remain missing. Minimum tensor I/O and ATT
instruction stall shares cannot classify the kernel. Correctness, paired
performance and ATT gates are pending; public default stays stage 3.


## Preliminary CPU-only inspection

Both explicit-target offline compiles succeed with pointer divisibility 16,
four waves and one compiler stage. GPU visibility is empty; no tensor allocation
or kernel launch occurs. Code objects report 343 VGPRs, 68 SGPRs, 143312 bytes
of dynamic LDS and zero spills. TTGIR has the outer panel loop plus two fragment
loops (steady state/drain), but final ISA still contains 128 static WMMAs and
128 LDS-load instructions across steady state/drain, as in the full-panel
control. LLVM has therefore unrolled the fragment bodies; the rolled source
loop does not guarantee a rolled final instruction schedule. The resource
change is preliminary compiler evidence, not correctness/performance proof.

Two GPU preflights were refused before execution because new resident GPU
processes appeared. A brief intervening idle check does not validate the
candidate. Source, generated IR/ISA/HSACO, CPU compile script/logs and preflight
telemetry are durable under `data/flux2-gfx1250/mm-ladder/11-rolled-fragments/r0/`.
No correctness test, GPU timing or ATT has run for this revision. The candidate
remains local and uncommitted; accepted public default remains stage 3.
