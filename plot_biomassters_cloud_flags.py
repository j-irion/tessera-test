"""Replot saved monthly availability with an accurate cloud-flag label."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path.home() / "tessera-test"
SOURCE = ROOT / "results/biomassters_setup_01/summary.json"
OUTPUT = ROOT / "data/biomassters_cloud_flags_01"


def main():
    if OUTPUT.exists(): raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    data = json.loads(SOURCE.read_text()); x = np.arange(12)
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.3), sharex=True, constrained_layout=True)
    for split, color in zip(("train", "val", "test"), ("#0072b2", "#e69f00", "#009e73")):
        row = data["splits"][split]; counts = np.asarray(row["monthly_images"]); flagged = np.asarray(row["monthly_cloud_ge_95"])
        if counts.shape != (12,) or np.any(counts <= 0) or np.any(flagged > counts): raise ValueError(f"Invalid counts: {split}")
        label = f"{split.title()} (n={row['chips']:,} chips)"
        axes[0].plot(x, counts * 100 / row["chips"], "o-", label=label, color=color, lw=1.8, ms=4)
        axes[1].plot(x, flagged * 100 / counts, "o-", color=color, lw=1.8, ms=4)
    for ax in axes:
        ax.grid(axis="y", alpha=.25)
        for boundary in (2.5, 5.5, 8.5): ax.axvline(boundary, color=".8", lw=.8, ls="--")
        ax.set_xlim(-.3, 11.3)
    axes[0].set_ylabel("Chips with image file (%)"); axes[0].set_ylim(0, 105); axes[0].legend(ncol=3, fontsize=8, loc="lower right")
    axes[1].set_ylabel("Images $\\geq$95% flagged (%)"); axes[1].set_ylim(bottom=0); axes[1].set_xticks(x, data["months"])
    axes[1].set_xlabel("Monthly image (Sep–Dec precede the biomass reference year)")
    OUTPUT.mkdir(parents=True, exist_ok=False)
    fig.savefig(OUTPUT / "biomassters_setup_monthly_flags.pdf"); plt.close(fig)
    print(f"Saved {OUTPUT}", flush=True)


if __name__ == "__main__": main()
