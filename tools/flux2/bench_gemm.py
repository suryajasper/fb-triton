#!/usr/bin/env python3
"""Benchmark source-pinned AITER and TLX BF16 FLUX.2 DiT projections on idle remote MI450."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import statistics
import time

from gemm_shapes import SHAPES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--scope', choices=['trunk','boundary','conditioning','all'], default='trunk')
    parser.add_argument('--case', help='One named projection')
    parser.add_argument('--order', default='tdm,tlx')
    parser.add_argument('--calls', type=int, default=5)
    parser.add_argument('--rounds', type=int, default=21)
    parser.add_argument('--timing-protocol', choices=['blocked-v1','paired-v2'], default='paired-v2')
    parser.add_argument('--manifest',type=Path,default=Path('/workspace/manifest.json'))
    args = parser.parse_args()
    accepted = {'tdm', 'flydsl', 'tlx', 'tlx-baseline', 'tlx-two-stages',
                'tlx-tdm', 'tlx-wide-k', 'tlx-candidate'}
    if set(args.order.split(',')) - accepted:
        parser.error(f'--order must contain providers from {sorted(accepted)}')
    if len(args.order.split(',')) != len(set(args.order.split(','))):
        parser.error('Require unique providers')
    if args.calls < 1 or args.rounds < 3:
        parser.error('Require positive calls and at least three samples')
    if Path('/home/sujasper/triton-optimization/fb-triton').exists():
        raise RuntimeError('Actual GPU benchmarking must run on an authorized remote MI450.')
    import torch
    import triton
    from dataclasses import asdict
    from triton.tlx.ops.kernels.mm import gfx1250
    from triton.tlx.ops import mm as tlx_mm
    from aiter.ops.flydsl.gemm_a16w16_gfx1250 import gemm_a16w16
    from aiter.ops.flydsl.gemm_a16w16_tdm import gemm_a16w16_tdm

    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_device(0)
    target = triton.runtime.driver.active.get_current_target()
    if target.arch != 'gfx1250':
        raise RuntimeError(f'Expected gfx1250, got {target}')
    props = torch.cuda.get_device_properties(0)
    bdf = f'{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0'
    if bdf.lower() != os.environ['BENCHMARK_EXPECTED_BDF'].lower():
        raise RuntimeError(f'Logical GPU 0 maps to {bdf}, expected {os.environ["BENCHMARK_EXPECTED_BDF"]}')
    cases = [shape for shape in SHAPES if (shape.name == args.case if args.case else
                                         args.scope == 'all' or shape.scope == args.scope)]
    if not cases:
        raise ValueError('No matching shapes')
    manifest = json.loads(args.manifest.read_text())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    report = dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),
        execution_host=os.environ.get('BENCHMARK_TARGET_HOST'), pci_bdf=bdf,
        physical_gpu=os.environ.get('BENCHMARK_PHYSICAL_GPU'), logical_gpu=0,
        gpu=str(props), compute_units=props.multi_processor_count, target=str(target),
        torch=torch.__version__,hip=torch.version.hip,triton=triton.__version__,triton_module=triton.__file__,
        flydsl=metadata.version('flydsl'),source_commits=manifest['source_commits'],source_manifest=manifest,
        calls_per_graph=args.calls,rounds=args.rounds,seed=42,
        timing_protocol=args.timing_protocol,
        timing=('GPU events around rotating hot HIP graphs, common preallocated C, one untimed replay before each sample'
                if args.timing_protocol=='paired-v2' else 'GPU events around hot HIP graphs, no cache flush, allocating public forward'),
        cache_caveat='Same inputs and weights reused across replays; not a full-model weight rotation.',
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        shape_script_sha256=hashlib.sha256(Path(__file__).with_name('gemm_shapes.py').read_bytes()).hexdigest(),
        visibility={key:os.environ.get(key) for key in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES')},
        results=[])
    for shape in cases:
        torch.manual_seed(42)
        a=torch.randn((shape.m,shape.k),device='cuda',dtype=torch.bfloat16)
        weight=torch.randn((shape.n,shape.k),device='cuda',dtype=torch.bfloat16)
        b=weight.t()
        tile_m=256 if triton.cdiv(shape.m,256)*triton.cdiv(shape.n,256)>=props.multi_processor_count else 128
        configs={'tdm':dict(block_m=tile_m,block_n=256,block_k=128,stages=2,
                           m_waves=2,n_waves=4,group_m=4,interleave=True,split_k=1,layout='nt'),
                 'flydsl':dict(tile_m=tile_m,tile_n=256,tile_k=64,m_warp=2,n_warp=4,
                               num_buffers=4,variant='compute_bound')}
        configs['tlx']=asdict(gfx1250.DEFAULT_PLAN)
        configs['tlx-baseline']=asdict(gfx1250.BASELINE_PLAN)
        configs['tlx-two-stages']=asdict(gfx1250.REGISTER_TWO_STAGE_PLAN)
        configs['tlx-tdm']=asdict(gfx1250.TDM_PLAN)
        configs['tlx-wide-k']=asdict(gfx1250.WIDE_K_TDM_PLAN)
        configs['tlx-candidate']=asdict(gfx1250.CANDIDATE_PLAN)
        providers=args.order.split(',') if shape.flydsl_selected else ['torch-fallback']
        def call(provider, out=None):
            if provider=='tlx-baseline': return gfx1250.launch_register(a,b,out=out,plan=gfx1250.BASELINE_PLAN)
            if provider=='tlx-two-stages': return gfx1250.launch_register(a,b,out=out,plan=gfx1250.REGISTER_TWO_STAGE_PLAN)
            if provider=='tlx-tdm': return gfx1250.launch_tdm(a,b,out=out,plan=gfx1250.TDM_PLAN,allow_fallback=False)
            if provider=='tlx-wide-k': return gfx1250.launch_tdm(a,b,out=out,plan=gfx1250.WIDE_K_TDM_PLAN,allow_fallback=False)
            if provider=='tlx-candidate': return gfx1250.launch_tdm(a,b,out=out,plan=gfx1250.CANDIDATE_PLAN,allow_fallback=False)
            if provider=='tlx': return tlx_mm(a,b,out=out,space='heuristic')
            if provider=='tdm': return gemm_a16w16_tdm(a,b,out=out,bias=None,**configs['tdm'])
            if provider=='flydsl': return gemm_a16w16(a,weight,y=out,bias=None,dtype=torch.bfloat16,**configs['flydsl'])
            return torch.mm(a,b,out=out) if out is not None else torch.nn.functional.linear(a,weight,bias=None)
        row=dict(shape.record(),tile_m=tile_m,providers={},order=providers)
        outputs={}
        for provider in providers:
            begin=time.monotonic(); outputs[provider]=call(provider);torch.cuda.synchronize()
            row['providers'][provider]=dict(cold_call_s=time.monotonic()-begin,
                                            config=configs.get(provider),output_strides=list(outputs[provider].stride()))
        reference=a.float()@b.float()
        ref_rms=reference.square().mean().sqrt().item()
        ref_peak=reference.abs().max().item()
        # CPU FP64 checks a few entries independently of the GPU reference.
        rows=torch.tensor([0,shape.m//2,shape.m-1],device='cuda')
        cols=torch.tensor([0,shape.n//2,shape.n-1],device='cuda')
        ac=a[rows].double().cpu(); bc=weight[cols].double().cpu()
        expected64=ac@bc.t()
        torch.testing.assert_close(reference[rows][:,cols].double().cpu(),expected64,atol=.02,rtol=1e-4)
        for provider,out in outputs.items():
            if out.shape != (shape.m,shape.n) or out.dtype != torch.bfloat16 or out.device != a.device:
                raise RuntimeError(f'{shape.name}/{provider}: invalid output contract')
            if not torch.isfinite(out).all().item(): raise RuntimeError(f'{shape.name}/{provider}: nonfinite output')
            error=(out.float()-reference).abs()
            rms=error.square().mean().sqrt().item();peak=error.max().item()
            nrmse=rms/max(ref_rms,1e-30);scaled_peak=peak/max(ref_peak,1e-30)
            if nrmse>8e-3 or scaled_peak>2e-2:
                raise RuntimeError(f'{shape.name}/{provider}: nrmse={nrmse}, scaled_peak={scaled_peak}')
            row['providers'][provider].update(correctness='passed',max_abs_error=peak,
                rms_error=rms,reference_rms=ref_rms,normalized_rms_error=nrmse,
                scaled_max_error=scaled_peak,tolerance={'nrmse':.008,'scaled_peak':.02})
        del reference,error,ac,bc,expected64
        if args.timing_protocol == 'blocked-v1':
            for provider in providers:
                for _ in range(5): call(provider)
                torch.cuda.synchronize()
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    for _ in range(args.calls): graph_output=call(provider)
                for _ in range(7): graph.replay()
                torch.cuda.synchronize()
                torch.testing.assert_close(graph_output,outputs[provider],atol=0,rtol=0)
                start,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
                samples=[]
                for _ in range(args.rounds):
                    start.record();graph.replay();end.record();end.synchronize()
                    samples.append(start.elapsed_time(end)*1000/args.calls)
                median=statistics.median(samples)
                row['providers'][provider].update(samples_us=samples,median_us=median,
                    useful_tflops=shape.useful_flops/median/1e6,
                    graph_correctness='bitwise equal to validated eager output')
                print(f'{shape.name} {shape.m}x{shape.n}x{shape.k} {provider}: {median:.3f} us',flush=True)
                del graph,graph_output
        else:
            from graph_timing import capture_graph, measure_graphs
            destination=torch.empty((shape.m,shape.n),device=a.device,dtype=a.dtype)
            graphs={}
            for provider in providers:
                graphs[provider]=capture_graph(torch,lambda provider=provider:call(provider,out=destination),
                                               outputs[provider],args.calls)
            samples,measurement_order=measure_graphs(torch,graphs,providers,args.calls,args.rounds)
            row['measurement_order']=measurement_order
            row['graph_output_contract']='common preallocated row-major BF16 C; same address for every provider'
            for provider in providers:
                # Recheck replay after switching between all providers.
                graphs[provider].replay();torch.cuda.synchronize()
                torch.testing.assert_close(destination,outputs[provider],atol=0,rtol=0)
                values=samples[provider];median=statistics.median(values)
                row['providers'][provider].update(samples_us=values,median_us=median,
                    useful_tflops=shape.useful_flops/median/1e6,
                    graph_correctness='bitwise equal to validated eager output before and after interleaved replay')
                print(f'{shape.name} {shape.m}x{shape.n}x{shape.k} {provider}: {median:.3f} us',flush=True)
            control = 'tlx' if 'tlx' in providers else 'tlx-wide-k'
            if control in providers and 'tlx-candidate' in providers:
                ratios=[c/t for c,t in zip(samples['tlx-candidate'],samples[control])]
                row['candidate_control_provider']=control
                row['candidate_control_round_ratios']=ratios
                row['candidate_control_ratio_median']=statistics.median(ratios)
            del graphs,destination
        report['results'].append(row)
        args.output.write_text(json.dumps(report,indent=2)+'\n')
        del a,b,weight,outputs
        torch.cuda.synchronize()


if __name__=='__main__': main()
