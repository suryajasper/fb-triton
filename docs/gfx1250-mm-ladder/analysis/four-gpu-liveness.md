# Four-GPU MI450 liveness check

All four GPUs on `ctheliosp-rck-g02-h21-18.rck.dcgpu` passed a user-authorized,
bounded HIP liveness probe. Physical PCI identities were verified after
selecting one logical GPU using HIP_VISIBLE_DEVICES. Each process had a
60-second timeout and a five-second forced-termination fallback, with cleanup
limited to its recorded task process group.

| Physical GPU | PCI BDF | Compute/copy/correctness/synchronization | Postcheck |
| --- | --- | --- | --- |
| 0 | 0001:04:00.0 | PASS | Healthy, no task leftovers |
| 1 | 0002:04:00.0 | PASS | Healthy, no task leftovers |
| 2 | 0003:04:00.0 | PASS | Healthy, no task leftovers |
| 3 | 0004:04:00.0 | PASS | Healthy, no task leftovers |

Each probe initializes HIP, allocates/uploads data, runs three vector kernels,
runs a 32×32 scalar-FMA matrix kernel, checks every result exactly against CPU
arithmetic, downloads/frees storage, and synchronizes. Runtime/driver version
reported 71626351 and architecture gfx1250. No GPU reset, driver reload or
host register change was performed. The host lacks lsof, so the task copy of
the standard health wrapper uses a read-only /proc descriptor scan instead.

All four still report 17% GPU activity afterward with no user GPU process
visible. That value therefore does not establish a complete compute hang.
The prior idle-check classification was conservative availability handling,
not a confirmed hang diagnosis. The prior read-only driver fence checks also
showed no outstanding emitted-but-uncompleted fences.

This does not yet validate WMMA/TDM, sustained GEMM performance or multi-GPU
communication. Those paths require their own correctness/profile checks before
using this host for the optimization ladder; new-host controls and environment
identity must remain distinct from the stable single-GPU measurements.

Source, compiler log, binary, hashes, per-GPU logs/process checks, telemetry
and post-health reports are durable under
`data/flux2-gfx1250/mm-ladder/16-four-gpu-liveness/r0/`; summary is `summary.json`.
