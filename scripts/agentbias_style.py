"""Reusable layout and series styles from the AgentBias four-panel figure."""
from contextlib import contextmanager

from paper_style import BLUE, GRAY, INK, RED, plt


BASELINE = dict(color=BLUE, linestyle="--", marker="s", markerfacecolor="white")
COMPARISON = dict(color=RED, linestyle="-", marker="o", markerfacecolor="white")
CONTROL = dict(color=GRAY, linestyle="none", marker="D", markerfacecolor="white")


@contextmanager
def four_panels():
    """Yield (fig, axes) in paper units; place legends and save inside the context."""
    settings = {
        "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 9,
        "axes.titleweight": "bold", "axes.linewidth": .8, "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.8, "legend.fontsize": 7, "lines.linewidth": 1.6,
        "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "pdf.fonttype": 42, "ps.fonttype": 42, "text.color": INK,
        "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black",
        "savefig.bbox": "tight", "savefig.pad_inches": .035,
        "figure.facecolor": "white", "axes.facecolor": "white",
    }
    with plt.rc_context(settings):
        fig, axes = plt.subplots(2, 2, figsize=(7.12, 5.35))
        fig.subplots_adjust(left=.083, right=.985, top=.94, bottom=.13, wspace=.34, hspace=.75)
        for ax in axes.flat:
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(width=.8, length=3)
        try:
            yield fig, axes
        finally:
            plt.close(fig)


def panel_legend(ax, columns=2, size=6.9, y=-.29):
    return ax.legend(frameon=False, ncol=columns, loc="upper center",
                     bbox_to_anchor=(.5, y), fontsize=size,
                     columnspacing=.8, handlelength=2, handletextpad=.4)
