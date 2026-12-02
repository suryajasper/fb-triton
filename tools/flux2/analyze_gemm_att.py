#!/usr/bin/env python3
"""Normalize decoded GEMM ATT statistics and interior WMMA issue spacing.

Values describe sampled waves in trace cycles, not device utilization or
operator wall-time fractions. Tensor waits remain separated by immediate so
cheap hazard waits are not mistaken for descriptor completion waits.
"""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics


def summarize(path, panel_wmma):
    files = list(path.glob('stats*.csv'))
    if len(files) != 1:
        raise ValueError(f'Expected one decoded statistics file: {path}')
    classes = defaultdict(lambda: dict(hits=0, latency=0, stall=0))
    rows = list(csv.DictReader(files[0].open()))
    for row in rows:
        instruction = row['Instruction'].strip()
        if not instruction or instruction.startswith(';'):
            continue
        name = instruction.split()[0]
        key = instruction if name == 's_wait_tensorcnt' else name
        for source, field in [('Hitcount', 'hits'), ('Latency', 'latency'), ('Stall', 'stall')]:
            classes[key][field] += int(row[source])
    for values in classes.values():
        values['latency_per_hit'] = values['latency'] / max(values['hits'], 1)
        values['stall_per_hit'] = values['stall'] / max(values['hits'], 1)

    ui = next(path.glob('ui_output*'))
    code = json.loads((ui / 'code.json').read_text())['code']
    instructions = {row[2]: row[0] for row in code}
    waves, gaps = [], []
    for file in sorted(ui.glob('se*_sm*_sl*_wv*.json')):
        wave = json.loads(file.read_text())['wave']
        mma = [v for v in wave['instructions'] if instructions[v[4]].startswith('v_wmma_')]
        interior = mma[panel_wmma:-panel_wmma]
        if len(interior) < 128:
            continue
        wave_gaps = [b[0] - a[0] for a, b in zip(interior, interior[1:])]
        gaps.extend(wave_gaps)
        waves.append(dict(file=file.name, cu=wave['cu'], simd=wave['simd'],
                          wmma_hits=len(mma),
                          mean_cycles_per_wmma=(interior[-1][0] - interior[0][0]) / (len(interior) - 1)))
    if not waves:
        raise ValueError(f'No sufficiently long decoded WMMA waves: {path}')
    ordered = sorted(gaps)
    return dict(stats_file=str(files[0]), instruction_rows=len(rows), classes=dict(classes),
                sampled_waves=len(waves), wave_details=waves, excluded_wmma_each_end=panel_wmma,
                median_wmma_gap=statistics.median(gaps),
                p99_wmma_gap=ordered[round((len(ordered) - 1) * .99)],
                mean_cycles_per_wmma=statistics.mean(w['mean_cycles_per_wmma'] for w in waves))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directories', type=Path, nargs='+')
    parser.add_argument('--panel-wmma', type=int, default=64)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.panel_wmma < 1:
        parser.error('--panel-wmma must be positive')
    result = {p.name: summarize(p, args.panel_wmma) for p in args.directories}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    for name, record in result.items():
        print(name, {key: record[key] for key in ('sampled_waves', 'median_wmma_gap',
                                                 'p99_wmma_gap', 'mean_cycles_per_wmma')})


if __name__ == '__main__':
    main()
