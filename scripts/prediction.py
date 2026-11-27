"""Observed versus predicted, with marginal distributions and signed residuals."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import ticker
from scipy.stats import gaussian_kde

from paper_style import TRAIN, TEST, canvas, export, panel, paper_style, pt


def distributions(ax, groups, limits, horizontal=False):
    grid = np.linspace(*limits, 350)
    edges = np.linspace(*limits, 36)
    for values, color in zip(groups, (TRAIN, TEST)):
        ax.hist(values, bins=edges, density=True, rwidth=.91, color=color, alpha=.44,
                orientation="horizontal" if horizontal else "vertical")
        if np.ptp(values) == 0:
            continue
        density = gaussian_kde(values)(grid)
        if horizontal:
            ax.plot(density, grid, color=color, lw=1.14)
        else:
            ax.plot(grid, density, color=color, lw=1.14)
    if horizontal:
        ax.set(ylim=limits, xlim=(0, None))
    else:
        ax.set(xlim=limits, ylim=(0, None))
    ax.set_axis_off()


def metrics(y, pred):
    delta = y - pred
    slope, intercept = np.polyfit(y, pred, 1)
    return dict(r2=1 - delta @ delta / np.sum((y - y.mean()) ** 2),
                rmse=np.sqrt(np.mean(delta ** 2)), mae=np.mean(np.abs(delta)),
                slope=slope, intercept=intercept, sd_ratio=pred.std() / y.std())


def draw(data, output, *, title, target, train_label="Train", test_label="Test",
         footer="", tick_step=None, digits=2):
    if set(data["split"].unique()) != {"train", "test"}:
        raise ValueError("split must contain both train and test, with no other values")
    if tick_step is not None and (not np.isfinite(tick_step) or tick_step <= 0):
        raise ValueError("tick-step must be finite and positive")
    if digits < 0:
        raise ValueError("digits must be nonnegative")
    observed, predicted = [], []
    for split in ("train", "test"):
        values = data.loc[data["split"] == split, ["observed", "predicted"]].to_numpy(dtype=float)
        if not np.isfinite(values).all() or np.unique(values[:, 0]).size < 2:
            raise ValueError(f"{split} needs finite pairs and at least two distinct observations")
        observed.append(values[:, 0])
        predicted.append(values[:, 1])
    train, test = [metrics(y, p) for y, p in zip(observed, predicted)]
    with paper_style():
        fig = canvas(1260, 1560)
        main = panel(fig, 148, 227, 854, 810)
        top = panel(fig, 148, 12, 854, 193)
        right = panel(fig, 1029, 227, 202, 810)
        bottom = panel(fig, 148, 1059, 854, 303)
        low = min(z.min() for z in observed + predicted)
        high = max(z.max() for z in observed + predicted)
        pad = (high - low) * .06
        limits = (low - pad, high + pad)
        distributions(top, observed, limits)
        distributions(right, predicted, limits, horizontal=True)
        for ax in (main, bottom):
            ax.tick_params(length=4.8, width=.9, colors="#222222", labelsize=pt(23))
            ax.set_axisbelow(True)
            ax.grid(color="#ebebeb", linestyle="--", linewidth=.7, alpha=.8)
            for spine in ax.spines.values():
                spine.set_color("#252525")
                spine.set_linewidth(1.05)
        for y, pred, color, label in zip(observed, predicted, (TRAIN, TEST),
                                          (train_label, test_label)):
            style = dict(s=pt(12)**2, c=color, edgecolors="white", linewidths=.23, alpha=.70)
            main.scatter(y, pred, label=label, **style)
            bottom.scatter(y, y - pred, **style)
        main.plot(limits, limits, ls="--", c="#222222", lw=1)
        main.plot(limits, np.array(limits) * test["slope"] + test["intercept"],
                  c="black", lw=1.5, label="Fitted line (test)")
        main.set(xlim=limits, ylim=limits, ylabel=f"Predicted {target}")
        main.tick_params(axis="x", labelbottom=False)
        for axis in (main.yaxis, main.xaxis, bottom.xaxis):
            locator = ticker.MaxNLocator(nbins=5) if tick_step is None else ticker.MultipleLocator(tick_step)
            axis.set_major_locator(locator)
        main.text(.5, .965, title, transform=main.transAxes, ha="center", va="top",
                  weight="bold", fontsize=pt(31.5))
        note = (f"Train  $R^2$ = {train['r2']:.3f},  RMSE = {train['rmse']:.{digits}f}\n"
                f"Test   $R^2$ = {test['r2']:.3f},  RMSE = {test['rmse']:.{digits}f}\n"
                f"Test slope = {test['slope']:.3f},  SD ratio = {test['sd_ratio']:.3f}")
        main.text(.041, .868, note, transform=main.transAxes, ha="left", va="top",
                  color="#903235", fontsize=pt(22.5), linespacing=1.16)
        main.legend(loc="lower right", frameon=False, fontsize=pt(21), handlelength=2.1,
                    borderpad=.3, labelspacing=.35)
        bottom.axhline(0, c="#202020", ls="--", lw=.95)
        bottom.set(xlim=limits, xlabel=f"Observed {target}", ylabel="Residual")
        bottom.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        bottom.text(.975, .95,
                    f"MAE train = {train['mae']:.{digits}f}\nMAE test  = {test['mae']:.{digits}f}",
                    transform=bottom.transAxes, ha="right", va="top", fontsize=pt(21),
                    linespacing=1.1, bbox=dict(facecolor="white", edgecolor="none", pad=1, alpha=.86))
        counts = f"train n = {len(observed[0]):,}, test n = {len(observed[1]):,}"
        fig.text(.52, .014, f"{footer}; {counts}" if footer else counts, ha="center", va="center",
                 fontsize=pt(18.5), color="#626262")
        export(fig, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Output file stem")
    parser.add_argument("--title", required=True)
    parser.add_argument("--target", required=True, help="Axis label, including units if relevant")
    parser.add_argument("--train-label", default="Train")
    parser.add_argument("--test-label", default="Test")
    parser.add_argument("--footer", default="")
    parser.add_argument("--tick-step", type=float)
    parser.add_argument("--digits", type=int, default=2, help="Decimal places for RMSE and MAE")
    args = parser.parse_args()
    draw(pd.read_csv(args.data), args.out, title=args.title, target=args.target,
         train_label=args.train_label, test_label=args.test_label, footer=args.footer,
         tick_step=args.tick_step, digits=args.digits)
