#!/usr/bin/env bash
set -euo pipefail
ROOT=/home/sujasper/flux2-gemm-20261202
CONTAINER=sujasper-flux2-gemm-20261202
LABEL=${1:?unique run label}
MODE=${2:?test, bench, att, counters or calibrate}
shift 2
[[ "$LABEL" =~ ^[a-zA-Z0-9_-]+$ ]]
test ! -e "$ROOT/results/$LABEL.log"
export BENCH_PID="$ROOT/health/$LABEL.pgid" DMESG_WM="$ROOT/health/$LABEL.dmesg-watermark"
python3 "$ROOT/require_idle.py" --gpu 0 --output "$ROOT/health/$LABEL-before.json"
cleanup() {
    rc=$?
    if [ "$rc" -ne 0 ]; then docker stop -t 5 "$CONTAINER" >/dev/null 2>&1 || true; fi
}
trap cleanup EXIT
BASE=(docker exec -e ROCR_VISIBLE_DEVICES=0 -e HIP_FORCE_DEV_KERNARG=0 -e ENABLE_CK=0
    -e PYTHONPATH=/workspace/aiter-current -e BENCHMARK_EXPECTED_BDF=0001:01:00.0
    -e BENCHMARK_PHYSICAL_GPU=0 -e BENCHMARK_TARGET_HOST=heliosr-1b114-d04-1.mnb.dcgpu
    -e AITER_JIT_DIR=/workspace/aiter-jit -e AITER_FLYDSL_AOT_CACHE_DIR=/workspace/flydsl-aot
    -e TRITON_CACHE_DIR=/workspace/ladder-triton-cache -e ROCPROFV3_BIN=/opt/venv/bin/rocprofv3
    "$CONTAINER" timeout 9m env -u HIP_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES)
case "$MODE" in
    test) CMD=("${BASE[@]}" /opt/ladder-venv/bin/python -m pytest -s --tb=short
        /workspace/ladder-source/python/test/unit/tlx_ops/test_mm_gfx1250.py
        --junitxml="/workspace/results/$LABEL.xml" "$@");;
    bench) CMD=("${BASE[@]}" /opt/ladder-venv/bin/python /workspace/ladder-source/tools/flux2/bench_gemm.py
        --manifest /workspace/ladder-manifest.json --output "/workspace/results/$LABEL.json" "$@");;
    att) CMD=("${BASE[@]}" bash /workspace/perfmon-skill/scripts/bench.sh --mode att
        --att-config /workspace/ladder-reference/att-config.json --output "/workspace/results/$LABEL"
        --kernel-regex '_register_kernel|_tdm_kernel' --iteration 7 --decoder /opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib --
        /opt/ladder-venv/bin/python /workspace/ladder-reference/reuse_profiler_sdk.py
        /workspace/ladder-source/tools/flux2/capture_gemm.py --provider tlx
        --manifest /workspace/ladder-manifest.json --output "/workspace/results/$LABEL-metadata.json" "$@");;
    counters) CMD=("${BASE[@]}" /opt/venv/bin/rocprofv3
        -i /workspace/ladder-reference/pmc-config.json --output-format csv --output-directory "/workspace/results/$LABEL" --
        /opt/ladder-venv/bin/python /workspace/ladder-reference/reuse_profiler_sdk.py
        /workspace/ladder-source/tools/flux2/capture_gemm.py
        --manifest /workspace/ladder-manifest.json --output "/workspace/results/$LABEL-metadata.json" "$@");;
    calibrate) CMD=("${BASE[@]}" /opt/ladder-venv/bin/python /workspace/calibrate.py
        --output "/workspace/results/$LABEL.json" "$@");;
    *) exit 2;;
esac
bash "$ROOT/gpu_run.sh" -t 10m 0 "$ROOT/results/$LABEL.log" -- "${CMD[@]}"
python3 "$ROOT/require_idle.py" --gpu 0 --output "$ROOT/health/$LABEL-after.json"
