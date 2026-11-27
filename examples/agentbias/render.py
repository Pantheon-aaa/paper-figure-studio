"""Render the original four panels from the values displayed in the paper."""
import argparse
from pathlib import Path

import pandas as pd
import plot_figure4 as original


def render(data, out):
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = original.plt.subplots(2, 2, figsize=(7.12, 5.35))
    fig.subplots_adjust(left=.083, right=.985, top=.94, bottom=.13, wspace=.34, hspace=.75)
    original.mechanism(axes[0, 0], data)
    original.certification_gain(axes[0, 1], data)
    original.audit_savings(axes[1, 0], pd.read_csv(data / "savings.csv"))
    original.cached_verification(axes[1, 1], data)
    for ax in axes.flat:
        original.clean(ax)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out / f"agentbias.{ext}", dpi=220)
    original.plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("build"))
    args = parser.parse_args()
    render(Path(__file__).resolve().parent / "data", args.out)
