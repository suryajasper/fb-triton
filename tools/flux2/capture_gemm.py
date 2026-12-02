#!/usr/bin/env python3
"""Correctness-gated capture of one warmed AITER or TLX GEMM dispatch."""
import argparse
from datetime import datetime,timezone
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',choices=['single_input','single_output'],required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--mode',choices=['symbol','att'],default='att')
    parser.add_argument('--provider',choices=['tdm','tlx','tlx-candidate'],default='tdm')
    parser.add_argument('--manifest',type=Path,required=True)
    args=parser.parse_args()
    if Path('/home/sujasper/triton-optimization/fb-triton').exists():
        raise RuntimeError('GPU capture belongs on the authorized MI450 host.')
    import torch
    import triton
    from aiter.ops.flydsl.gemm_a16w16_tdm import gemm_a16w16_tdm
    torch.set_num_threads(1);torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.set_device(0)
    props=torch.cuda.get_device_properties(0)
    bdf=f'{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0'
    if bdf.lower()!=os.environ['BENCHMARK_EXPECTED_BDF'].lower():
        raise RuntimeError(f'Unexpected physical device {bdf}')
    target=triton.runtime.driver.active.get_current_target()
    if target.arch!='gfx1250':raise RuntimeError(str(target))
    m,n,k=(4112,55296,6144) if args.case=='single_input' else (4112,6144,24576)
    torch.manual_seed(42)
    a=torch.randn((m,k),device='cuda',dtype=torch.bfloat16)
    w=torch.randn((n,k),device='cuda',dtype=torch.bfloat16)
    b=w.t()
    config=dict(block_m=256,block_n=256,block_k=128,stages=2,m_waves=2,n_waves=4,
                group_m=4,interleave=True,split_k=1,layout='nt')
    from dataclasses import replace
    from triton.tlx.ops.kernels.mm import gfx1250
    from triton.tlx.ops import mm as tlx_mm
    def call():
        if args.provider=='tlx-candidate': return gfx1250.launch_register(a,b,plan=replace(gfx1250.BASELINE_PLAN,num_stages=2))
        if args.provider=='tlx': return tlx_mm(a,b,space='heuristic')
        return gemm_a16w16_tdm(a,b,bias=None,**config)
    out=call();torch.cuda.synchronize()
    ref=a.float()@b.float()
    err=(out.float()-ref).abs()
    rms=err.square().mean().sqrt().item()/max(ref.square().mean().sqrt().item(),1e-30)
    peak=err.max().item()/max(ref.abs().max().item(),1e-30)
    if not torch.isfinite(out).all().item() or rms>.008 or peak>.02:
        raise RuntimeError(f'Correctness failed: normalized RMS={rms}, scaled peak={peak}')
    rows=torch.tensor([0,m//2,m-1],device='cuda')
    cols=torch.tensor([0,n//2,n-1],device='cuda')
    expected64=a[rows].double().cpu()@w[cols].double().cpu().t()
    torch.testing.assert_close(ref[rows][:,cols].double().cpu(),expected64,atol=.02,rtol=1e-4)
    correctness=dict(status='passed',independent_fp64_spots=True,normalized_rms_error=rms,scaled_max_error=peak,
                     full_fp32_reference=True,tf32=False,tolerance={'nrmse':.008,'scaled_peak':.02})
    del ref,err
    for _ in range(5):call()
    torch.cuda.synchronize()
    if args.mode=='symbol':
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA]) as profile:
            final=call();torch.cuda.synchronize()
        profile.export_chrome_trace(str(args.output.with_suffix('.trace.json')))
    else:
        final=call();torch.cuda.synchronize()
    torch.testing.assert_close(final,out,atol=0,rtol=0)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(dict(case=args.case,shape=[m,n,k],dtype='bfloat16',
        correctness=correctness,eager_repeat='bitwise equal',matching_kernel_calls=7,
        provider=args.provider,config=config if args.provider=='tdm' else None,
        source_manifest=json.loads(args.manifest.read_text()),triton_module=triton.__file__,
        gpu=str(props),pci_bdf=bdf,compute_units=props.multi_processor_count,
        torch=torch.__version__,hip=torch.version.hip,triton=triton.__version__,
        flydsl=metadata.version('flydsl'),timestamp_utc=datetime.now(timezone.utc).isoformat(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2)+'\n')

if __name__=='__main__':main()
