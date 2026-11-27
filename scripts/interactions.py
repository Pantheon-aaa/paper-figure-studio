"""Draw a ring of feature contributions with weighted pairwise SHAP interactions."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import colors, ticker
from matplotlib.cm import ScalarMappable

from paper_style import canvas, export, panel, paper_style, plt, pt


def scale_bar(fig, left, width, cmap, maximum, label, extend):
    ax = panel(fig, left, 1280, width, 26)
    if maximum == 0:
        ax.set_facecolor(cmap(0.))
        ax.set(xticks=[0], yticks=[], xlim=(0, 1))
    else:
        bar = fig.colorbar(ScalarMappable(norm=colors.Normalize(0, maximum), cmap=cmap),
                           cax=ax, orientation="horizontal", extend=extend, extendfrac=.045)
        bar.locator = ticker.MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10])
        bar.update_ticks()
        bar.outline.set_linewidth(.65)
    ax.tick_params(labelsize=pt(17), width=.6, length=2.6, pad=1.8)
    ax.set_xlabel(label, fontsize=pt(17.3), labelpad=5)


def draw(features, edges, output, *, unit, title="Feature impact and interaction network"):
    names = features["feature"]
    if len(names) < 2 or not names.is_unique or features[["feature", "label"]].isna().any().any():
        raise ValueError("Supply two or more uniquely identified, labelled features")
    importance = features["mean_abs_shap"].to_numpy(dtype=float)
    intensity = edges["mean_abs_interaction"].to_numpy(dtype=float)
    magnitudes = np.concatenate((importance, intensity))
    if not np.isfinite(magnitudes).all() or magnitudes.min() < 0:
        raise ValueError("SHAP magnitudes must be finite and nonnegative")
    angles = (features["angle"].to_numpy(dtype=float) if "angle" in features
              else np.linspace(0, 360, len(names), endpoint=False))
    if not np.isfinite(angles).all() or np.unique(angles % 360).size != len(names):
        raise ValueError("Each feature needs a distinct finite angle on the circle")
    indices = dict(zip(names, range(len(names))))
    pairs = []
    seen = set()
    for first, second, magnitude in zip(edges["first"], edges["second"], intensity):
        if first not in indices or second not in indices or first == second:
            raise ValueError(f"Unknown or repeated endpoint in {first}, {second}")
        pair = tuple(sorted((indices[first], indices[second])))
        if pair in seen:
            raise ValueError(f"Duplicate pair {first}, {second}")
        seen.add(pair)
        pairs.append((magnitude, *pair))
    max_node = importance.max()
    max_edge = intensity.max(initial=0)
    teal = colors.LinearSegmentedColormap.from_list("teal", ["#e2f0ef", "#94c9c3", "#46a498"])
    red = colors.LinearSegmentedColormap.from_list("red", ["#f4e0e5", "#cb898e", "#99191f"])
    center = np.array([630, 615])
    radians = np.deg2rad(angles)
    directions = np.column_stack((np.cos(radians), -np.sin(radians)))
    positions = center + 415 * directions
    with paper_style():
        fig = canvas(1260, 1380)
        ax = fig.add_axes([0, 0, 1, 1], frameon=False)
        ax.set(xlim=(0, 1260), ylim=(1380, 0), aspect="equal")
        ax.set_axis_off()
        ax.text(630, 4, title, ha="center", va="top", weight="bold", fontsize=pt(31))
        for magnitude, first, second in sorted(pairs):
            if magnitude == 0:
                continue
            strength = magnitude / max_edge
            segment = positions[[first, second]]
            ax.plot(segment[:, 0], segment[:, 1], c=red(strength),
                    lw=pt(.65 + 8.35 * np.sqrt(strength)), alpha=.12 + .77 * np.sqrt(strength),
                    zorder=1, solid_capstyle="round")
        for i, label in enumerate(features["label"]):
            strength = importance[i] / max_node if max_node else 0.
            radius = np.sqrt(17**2 + (50**2 - 17**2) * strength)
            ax.add_patch(plt.Circle(positions[i], radius, facecolor=teal(strength),
                                    edgecolor="#646967", lw=.8, zorder=2))
            dx, dy = directions[i]
            loc = positions[i] + directions[i] * (radius + 17)
            ha = "left" if dx > .32 else "right" if dx < -.32 else "center"
            va = "top" if dy > .35 else "bottom" if dy < -.35 else "center"
            ax.text(*loc, label, ha=ha, va=va, fontsize=pt(22.5), color="#151515")
        scale_bar(fig, 20, 515, teal, max_node, f"Feature importance (mean |SHAP|, {unit})", "neither")
        scale_bar(fig, 728, 516, red, max_edge,
                  f"Interaction intensity (mean |SHAP interaction|, {unit})", "max")
        export(fig, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--edges", type=Path, required=True)
    parser.add_argument("--unit", required=True, help="Unit of the model output")
    parser.add_argument("--out", type=Path, required=True, help="Output file stem")
    parser.add_argument("--title", default="Feature impact and interaction network")
    args = parser.parse_args()
    draw(pd.read_csv(args.features), pd.read_csv(args.edges), args.out, unit=args.unit, title=args.title)
