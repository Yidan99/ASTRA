"""Plot a completed run's epoch metrics without importing model code."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    rows = [
        json.loads(line)
        for line in (args.run / "epochs.jsonl").read_text().splitlines()
        if line
    ]
    if not rows:
        raise ValueError("No completed epochs")
    epochs = [r["epoch"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for split in ("train", "val"):
        axes[0].plot(epochs, [r[split]["ce_loss"] for r in rows], label=split)
        axes[1].plot(epochs, [100 * r[split]["miou"] for r in rows], label=split)
    for ax, ylabel in zip(axes, ("Cross entropy", "mIoU (%)")):
        ax.set(xlabel="Epoch", ylabel=ylabel)
        ax.legend()
        ax.grid(alpha=0.2)
    fig.suptitle("Online training metrics and fixed-checkpoint validation")
    fig.tight_layout()
    fig.savefig(args.output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
