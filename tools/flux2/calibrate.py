#!/usr/bin/env python3
"""Independent dense-BF16 and large-copy probes for the pinned MI450 environment."""

import argparse
import json
import os
from pathlib import Path
import statistics

import torch
import triton
import triton.language as tl


@triton.jit
def _register_compute(A, B, C, ITERATIONS: tl.constexpr):
    m = tl.arange(0, 128)
    n = tl.arange(0, 128)
    k = tl.arange(0, 32)
    a = tl.load(A + m[:, None] * 32 + k[None, :])
    b = tl.load(B + k[:, None] * 128 + n[None, :])
    acc = tl.zeros((128, 128), tl.float32)
    for _ in range(ITERATIONS):
        acc = tl.dot(a, b, acc, allow_tf32=False)
    tl.store(C + tl.program_id(0) * 128 * 128 + m[:, None] * 128 + n[None, :], acc)


@triton.jit
def _large_copy(A, B, N: tl.constexpr, BLOCK: tl.constexpr):
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(B + x, tl.load(A + x, x < N, other=0), x < N)


def timing(call):
    for _ in range(10):
        call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(5):
            call()
    for _ in range(7):
        graph.replay()
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    samples = []
    for _ in range(21):
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / 5)
    return dict(samples_us=samples, median_us=statistics.median(samples))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if Path("/home/sujasper/triton-optimization/fb-triton").exists():
        raise RuntimeError("Run GPU calibration only on the authorized remote MI450")
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    torch.cuda.set_device(0)
    target = triton.runtime.driver.active.get_current_target()
    props = torch.cuda.get_device_properties(0)
    bdf = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
    if target.arch != "gfx1250" or bdf != os.environ["BENCHMARK_EXPECTED_BDF"]:
        raise RuntimeError(f"Unexpected target/device: {target}, {bdf}")
    a = torch.ones((128, 32), device="cuda", dtype=torch.bfloat16)
    b = torch.ones((32, 128), device="cuda", dtype=torch.bfloat16)
    c = torch.empty((512, 128, 128), device="cuda", dtype=torch.float32)
    def compute():
        return _register_compute[(512,)](a, b, c, 2048, num_warps=4, num_stages=1)
    kernel = compute()
    assert torch.isfinite(c).all() and (c == 32 * 2048).all()
    compute_result = timing(compute)
    compute_result.update(issued_flops=2 * 512 * 128 * 128 * 32 * 2048,
                          vgprs=kernel.n_regs, spills=kernel.n_spills,
                          lds_bytes=kernel.metadata.shared, correctness="exact FP32 integer sum passed")
    compute_result["sustained_tflops"] = compute_result["issued_flops"] / compute_result["median_us"] / 1e6
    del a, b, c
    count = 1 << 29  # 1 GiB each of BF16 input and output, larger than aggregate cache.
    a = torch.ones(count, device="cuda", dtype=torch.bfloat16)
    b = torch.empty_like(a)
    def copy():
        return _large_copy[(triton.cdiv(count, 4096),)](a, b, count, 4096, num_warps=4)
    copy()
    assert torch.equal(a, b)
    copy_result = timing(copy)
    copy_result.update(logical_read_write_bytes=4 * count, correctness="bitwise copy passed")
    copy_result["effective_copy_tb_s"] = 4 * count / copy_result["median_us"] / 1e6
    result = dict(pci_bdf=bdf, target=str(target), gpu=str(props), torch=torch.__version__,
                  hip=torch.version.hip, triton_module=triton.__file__, compute=compute_result, copy=copy_result,
                  caveats=["Register-compute probe includes one operand load and epilogue per CTA; it is a sustained probe, not an architectural maximum.",
                           "Copy rate uses logical read+write payload; actual HBM/cache bytes are not counter-verified.",
                           "No clock-policy or host-register changes. These probes are independent of FLUX/AITER."])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
