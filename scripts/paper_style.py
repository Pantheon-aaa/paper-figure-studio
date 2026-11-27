"""Shared type, colours, and sizing for publication figures."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DPI = 200
BLUE, RED, GRAY, INK = "#0F4D92", "#B64342", "#6C757D", "#20242A"
TRAIN, TEST = "#a9a9a9", "#973e40"


def paper_style():
    return plt.rc_context({
        "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
        "text.color": "#191919", "axes.labelcolor": "#222222",
        "axes.labelsize": pt(26), "axes.unicode_minus": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": None,
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })


def pt(pixels):
    return pixels * 72 / DPI


def canvas(width, height):
    return plt.figure(figsize=(width / DPI, height / DPI), dpi=DPI)


def panel(fig, x, y, w, h):
    width, height = fig.get_size_inches() * DPI
    return fig.add_axes([x / width, 1 - (y + h) / height, w / width, h / height])


def export(fig, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(output.parent / (output.name + "." + extension), dpi=DPI, bbox_inches=None)
    plt.close(fig)
