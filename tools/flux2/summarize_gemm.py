#!/usr/bin/env python3
"""Summarize completed FLUX.2 AITER/TLX GEMM benchmark process passes."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    args=parser.parse_args()
    groups=defaultdict(lambda:defaultdict(list));shapes={};paired=defaultdict(list);identity=None
    for path in sorted((args.root/'results').glob('*-pass*.json')):
        health=args.root/'health'/path.name.replace('.json','-after.json')
        if not health.exists() or not json.loads(health.read_text())['idle']:
            raise RuntimeError(f'Missing/failed postcheck: {path}')
        result=json.loads(path.read_text())
        current=json.dumps({key:result.get(key) for key in
                            ('timing_protocol','calls_per_graph','rounds','seed','torch','hip','triton','script_sha256','source_manifest')},sort_keys=True)
        if identity is None: identity=current
        elif identity != current: raise RuntimeError(f'Mixed protocol/source/runtime identities: {path}')
        for row in result['results']:
            if 'candidate_control_round_ratios' in row:
                paired[row['name']].append(row['candidate_control_ratio_median'])
            shapes[row['name']]={key:row[key] for key in ('name','m','n','k','scope','calls_per_forward','tile_m','useful_flops','minimum_io_bytes')}
            for provider,values in row['providers'].items():
                if values['correctness']!='passed' or 'bitwise' not in values['graph_correctness']:
                    raise RuntimeError(f'Correctness failure: {path}/{row["name"]}/{provider}')
                groups[row['name']][provider].append(values)
    summary=[]
    for name,providers in groups.items():
        row=dict(shapes[name],providers={})
        for provider,runs in providers.items():
            medians=[run['median_us'] for run in runs]
            median=statistics.median(medians)
            row['providers'][provider]=dict(processes=len(runs),median_us=median,
                process_min_us=min(medians),process_max_us=max(medians),process_medians_us=medians,
                useful_tflops=row['useful_flops']/median/1e6,
                max_normalized_rms_error=max(run['normalized_rms_error'] for run in runs))
        if name in paired:
            ratios=paired[name]
            row['paired_candidate_control']=dict(process_median_ratios=ratios,
                median_ratio=statistics.median(ratios),
                median_latency_reduction_pct=100*(1-statistics.median(ratios)))
        if 'tdm' in providers and 'flydsl' in providers:
            t,f=[row['providers'][provider]['median_us'] for provider in ('tdm','flydsl')]
            row.update(tdm_speedup=f/t,tdm_latency_reduction_pct=100*(1-t/f))
        summary.append(row)
    if not summary:
        raise RuntimeError('No correctness-verified benchmark passes found')
    output=dict(results=summary,timing='Median of independent process medians; protocol recorded in source JSON',
                measurement_identity=json.loads(identity))
    output['multiplicity_weighted_trunk_us']={provider:sum(row['calls_per_forward']*row['providers'][provider]['median_us'] for row in summary if row['scope']=='trunk') for provider in set.intersection(*(set(row['providers']) for row in summary))}
    output['weighted_sum_caveat']='Sum of isolated operator medians weighted by call count; not measured DiT or request latency.'
    (args.root/'summary.json').write_text(json.dumps(output,indent=2)+'\n')
    with (args.root/'summary.csv').open('w',newline='') as file:
        writer=csv.writer(file);writer.writerow(['name','M','N','K','calls','provider','processes','median_us','min_us','max_us','TFLOP/s'])
        for row in summary:
            for provider,values in row['providers'].items():
                writer.writerow([row['name'],row['m'],row['n'],row['k'],row['calls_per_forward'],provider,*[values[key] for key in ('processes','median_us','process_min_us','process_max_us','useful_tflops')]])
    for row in summary:
        print(row['name'],f"{row['m']}x{row['n']}x{row['k']}",
              {provider:round(values['median_us'],2) for provider,values in row['providers'].items()})


if __name__=='__main__':main()
