#!/usr/bin/env python3
"""Render useful-throughput bars only for proven ladder stages."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ledger = json.loads(args.ledger.read_text())
    stages = ledger["accepted_stages"]
    for stage in stages:
        if (stage.get("correctness") != "passed" or not stage.get("att_report") or
                not stage.get("benchmark_evidence") or not stage.get("commit")):
            raise ValueError(f"Stage {stage.get('name')} lacks promotion evidence")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    args.output.mkdir(parents=True, exist_ok=True)
    for case, shape in zip(("single_input", "single_output"), ledger["focus_shapes"]):
        target = ledger["reference"][case]["useful_tflops"]
        fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
        values = [s["results"][case]["useful_tflops"] for s in stages]
        labels = [s["name"] for s in stages]
        ax.bar(range(len(values)), values, color="#377eb8")
        for i, value in enumerate(values):
            ax.text(i, value, f"{value:.0f}", ha="center", va="bottom")
        reference_label = ledger.get("reference_label", "AITER TDM historical target")
        ax.axhline(target, color="#d62728", linestyle="--",
                   label=f"{reference_label}: {target:.0f} TFLOP/s")
        if values:
            ax.set_xticks(range(len(labels)), labels, rotation=20, ha="right")
        else:
            ax.set_xticks([])
            ax.text(.5, .35, "TLX baseline validation pending", transform=ax.transAxes, ha="center")
        ax.set_ylim(0, max([target, *values]) * 1.2)
        ax.set_ylabel("Useful BF16 TFLOP/s (2MNK / latency)")
        ax.set_title(f"FLUX.2 {case.replace('_', ' ')} — {' × '.join(map(str, shape))}")
        if ledger.get("measurement_label"):
            fig.suptitle(ledger["measurement_label"], fontsize=10)
        ax.legend(loc="upper left")
        ax.grid(axis="y", alpha=.2)
        for ext in ("png", "svg"):
            destination = args.output / f"{case}.{ext}"
            fig.savefig(destination, dpi=180)
            if ext == "svg":
                # Matplotlib emits trailing spaces inside multiline paths.
                # Keep exported vector artifacts clean for repository checks.
                destination.write_text("\n".join(line.rstrip() for line in destination.read_text().splitlines()) + "\n")
        plt.close(fig)


if __name__ == "__main__":
    main()
