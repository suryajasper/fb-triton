# Rejected experiment: explicit accumulator carry

Changing only `acc += tl.dot(a,b)` to `acc = tl.dot(a,b,acc)` passed all 48
baseline/candidate edge, layout, exact-arithmetic, graph, stream and rejection
cases. Both full shapes passed FP32-reference, FP64 spot and graph checks.

| Single paired screen | Baseline µs | Candidate µs | Apparent gain |
| --- | ---: | ---: | ---: |
| Input | 2789.33 | 2783.29 | 0.22% |
| Output | 1482.89 | 1479.29 | 0.24% |

This is **not promoted**. The pinned compiler already folds dot-plus-add into
`tt.dot` carrying an FP32 WMMA-layout loop accumulator. No `v_add_f32` remains
for an explicit accumulator addition in the baseline loop. All source variants
produce identical normalized instruction bodies for each full shape:

- Input SHA256: `f4b8da4d3f8a2bd1e85133d72eae62b7f906a06981510f5040023f836d59a761`
- Output SHA256: `4f2d43c4e6913ce62d8a7be0334c6dc7a984fc928271d8463825bf620107596b`

Normalization removes debug locations, CFI, comments and temporary debug labels;
it retains instructions and control-flow labels. Identical ISA plus a roughly
0.2% screen difference does not establish an improvement. No additional ATT
or confirmation timing was needed to promote a change that has no instruction
effect; the baseline ATT remains the relevant schedule. The experiment's
source and failed promotion evidence remain local under
`data/flux2-gfx1250/mm-ladder/01-accumulator-carry/`. The unproven feature is
removed from the development source and never enters accepted plot bars.

The next experiment changes global-load ownership to the WMMA operand layout,
targeting the repeated LDS conversions seen in the stage-0 ATT. It preserves
the tile, wave grid, group ordering, K schedule and output contract.
