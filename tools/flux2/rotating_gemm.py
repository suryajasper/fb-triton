#!/usr/bin/env python3
"""Correctness-gated paired graphs cycling distinct FLUX.2 weight tensors.

Each graph visits every weight once with the same activation. Indexed output
addresses are shared across providers. This increases reuse distance; it does
not flush caches or claim cold HBM traffic or full-model execution.
"""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import statistics

from gemm_shapes import SHAPES
from gemm_validation import validate_outputs
from graph_timing import capture_graph, measure_graphs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', required=True, choices=['single_input', 'single_output'])
    parser.add_argument('--weight-sets', type=int, default=8)
    parser.add_argument('--rounds', type=int, default=21)
    parser.add_argument('--order', default='tdm,tlx,tlx-candidate')
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    providers = args.order.split(',')
    if (set(providers) != {'tdm', 'tlx', 'tlx-candidate'} or len(providers) != 3
            or args.weight_sets < 2 or args.rounds < 3):
        parser.error('Require three distinct providers, at least two weights and three rounds')
    if Path('/home/sujasper/triton-optimization/fb-triton').exists():
        raise RuntimeError('GPU experiments must run on the authorized remote host')
    if os.environ.get('BENCHMARK_TARGET_HOST') != 'heliosr-1b114-d04-1.mnb.dcgpu':
        raise RuntimeError('Performance experiments require the stable host')

    import torch
    import triton
    from triton.tlx.ops import mm
    from triton.tlx.ops.kernels.mm import gfx1250
    from aiter.ops.flydsl.gemm_a16w16_tdm import gemm_a16w16_tdm

    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_device(0)
    target = triton.runtime.driver.active.get_current_target()
    props = torch.cuda.get_device_properties(0)
    bdf = f'{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0'
    if target.arch != 'gfx1250' or bdf != os.environ['BENCHMARK_EXPECTED_BDF']:
        raise RuntimeError(f'Unexpected target or physical identity: {target}, {bdf}')
    shape = next(s for s in SHAPES if s.name == args.case)
    manifest = json.loads(args.manifest.read_text())
    torch.manual_seed(42)
    a = torch.randn((shape.m, shape.k), device='cuda', dtype=torch.bfloat16)
    weights = [torch.randn((shape.n, shape.k), device=a.device, dtype=a.dtype)
               for _ in range(args.weight_sets)]
    destinations = [torch.empty((shape.m, shape.n), device=a.device, dtype=a.dtype)
                    for _ in weights]
    tile_m = 256 if triton.cdiv(shape.m, 256) * triton.cdiv(shape.n, 256) >= props.multi_processor_count else 128
    configs = dict(tdm=dict(block_m=tile_m, block_n=256, block_k=128, stages=2,
                           m_waves=2, n_waves=4, group_m=4, interleave=True,
                           split_k=1, layout='nt'),
                   tlx=asdict(gfx1250.DEFAULT_PLAN),
                   **{'tlx-candidate': asdict(gfx1250.CANDIDATE_PLAN)})

    def call(provider, slot, out=None):
        b = weights[slot].T
        if provider == 'tdm':
            return gemm_a16w16_tdm(a, b, out=out, bias=None, **configs['tdm'])
        if provider == 'tlx-candidate':
            return gfx1250.launch_tdm(a, b, out=out, plan=gfx1250.CANDIDATE_PLAN,
                                      allow_fallback=False)
        return mm(a, b, out=out, space='heuristic')

    expected = {p: [] for p in providers}
    checks = {p: [] for p in providers}
    for slot, weight in enumerate(weights):
        outputs = {p: call(p, slot) for p in providers}
        metrics = validate_outputs(torch, a, weight, outputs)
        for p in providers:
            expected[p].append(outputs[p])
            checks[p].append(metrics[p])
    # One capture callback is one complete rotation, not one physical GEMM.
    def rotation(provider):
        return [call(provider, slot, destinations[slot]) for slot in range(len(weights))]

    graphs = {p: capture_graph(torch, lambda p=p: rotation(p), expected[p], 1)
              for p in providers}
    samples, order = measure_graphs(torch, graphs, providers, len(weights), args.rounds)
    row = dict(shape.record(), tile_m=tile_m, providers={}, order=providers,
               measurement_order=order,
               graph_output_contract='same indexed BF16 C addresses for every provider')
    for p in providers:
        graphs[p].replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(destinations, expected[p], atol=0, rtol=0)
        median = statistics.median(samples[p])
        row['providers'][p] = dict(config=configs[p], correctness='passed',
            slot_correctness=checks[p], samples_us=samples[p], median_us=median,
            useful_tflops=shape.useful_flops / median / 1e6,
            normalized_rms_error=max(c['normalized_rms_error'] for c in checks[p]),
            graph_correctness='all weight slots bitwise equal before and after interleaved replay')
        print(f'{shape.name} {p}: {median:.3f} us per GEMM, {len(weights)} weights', flush=True)
    ratios = [c / t for c, t in zip(samples['tlx-candidate'], samples['tlx'])]
    row.update(candidate_control_round_ratios=ratios,
               candidate_control_ratio_median=statistics.median(ratios))
    tensor_bytes = lambda tensors: sum(t.numel() * t.element_size() for t in tensors)
    report = dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),
        execution_host=os.environ['BENCHMARK_TARGET_HOST'], pci_bdf=bdf,
        physical_gpu=os.environ['BENCHMARK_PHYSICAL_GPU'], logical_gpu=0,
        gpu=str(props), compute_units=props.multi_processor_count, target=str(target),
        torch=torch.__version__, hip=torch.version.hip, triton=triton.__version__,
        triton_module=triton.__file__, flydsl=metadata.version('flydsl'),
        source_commits=manifest['source_commits'], source_manifest=manifest,
        calls_per_graph=len(weights), rounds=args.rounds, seed=42,
        timing_protocol='rotating-v1',
        timing='paired GPU events around one complete weight rotation; one untimed rotation before timing',
        cache_caveat='Distinct weight storage, shared A, no flush; no guaranteed cold HBM or full-model claim',
        working_set=dict(weight_sets=len(weights), weights_bytes=tensor_bytes(weights),
                         activation_bytes=tensor_bytes([a]), outputs_bytes=tensor_bytes(destinations),
                         retained_validation_outputs_bytes=tensor_bytes([t for ts in expected.values() for t in ts])),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        shape_script_sha256=hashlib.sha256(Path(__file__).with_name('gemm_shapes.py').read_bytes()).hexdigest(),
        visibility={k: os.environ.get(k) for k in ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES')},
        results=[row])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
