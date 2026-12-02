# Resumed sequential experiment order

The user authorized proceeding through this plan without per-stage approval.
Only proven kernel changes are promoted and pushed; the accepted default is
stage 4 after correctness, hot/rotating timing, and primary/wider ATT validation.

| Order | Experiment | Control |
| --- | --- | --- |
| 0 | Paired-v2 timing refresh; identical-kernel noise comparison | Stage 3 and pinned AITER, fresh protocol |
| 1 | XCD-oriented workgroup permutation | Same source with permutation disabled |
| 2 | Eight waves with `coexec` explicitly held equal | Proven four-wave plan |
| 3 | Explicit small register-fragment consumption | Proven TDM geometry/buffer plan |
| 4 | LDS-to-register prefetch interleaved with WMMA | Proven fragment path |
| 5 | Split barrier and early slot refill | Proven register pipeline |
| 6 | Output-tile growth, one axis/wave change at a time | Best proven per-shape schedule |
| 7 | LDS padding/ownership and then partition placement if supported | Proven geometry |
| 8 | LDS-staged TDM epilogue | Proven main loop |
| 9 | Clusters, cache hints, persistence/Stream-K or tail handling if traces justify them | Best proven complete operator |

The pending rolled-fragment probe is preserved separately and is not a proven
register pipeline. Neutral scaffolding cannot receive a claimed ladder gain.
Avoid stacking rejected features without fresh controlled ablations. New timing
protocols use fresh controls/reference lines, preserving historical results.
Locality changes also need a separate rotating-weight comparison before promotion.

Snapshots are `13-paired-controls/r0` and `14-xcd-permutation/r0` under
`data/flux2-gfx1250/mm-ladder/`. The paired control batch completed on stable
hardware; XCD correctness and timing are queued there. See the execution update
below. No reset or foreign process cleanup is authorized by this experiment.

## Execution update, 2026-12-02

Stable-host paired-v2 controls completed with 168 passing cases and all six
benchmark processes/health checks passing. XCD correctness and hot timing are
queued as `sujasper-flux2-xcd-20261202-r0.service` using the immutable stage-14
snapshot. The stable host is preferred for all performance/profiling and
promotion evidence. Per the user's updated policy, the four-GPU host is used
only for development and correctness when stable hardware is unavailable;
no further performance/profile experiments are planned there.

Stage 4 is now validated and promoted: see [the XCD report](../04-xcd-permutation.md).
The next untested kernel feature is eight waves with coexec held equal.
