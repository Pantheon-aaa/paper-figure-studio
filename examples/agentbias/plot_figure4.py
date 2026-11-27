"""Figure 4 from archived paired audit runs and frozen verification summaries."""
from pathlib import Path
import argparse
import hashlib
import json

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
BLUE = "#0F4D92"
RED = "#B64342"
GRAY = "#6C757D"
INK = "#20242A"
PALE_RED = "#F8ECEB"
BOOTSTRAP_DRAWS = 8192
BOOTSTRAP_SEED = 2026092604

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 9,
    "axes.titleweight": "bold", "axes.linewidth": .8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.8,
    "legend.fontsize": 7, "lines.linewidth": 1.6,
    "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "svg.hashsalt": "figure4-information-v1",
    "savefig.bbox": "tight", "savefig.pad_inches": .035,
    "text.color": INK, "axes.labelcolor": "black",
    "xtick.color": "black", "ytick.color": "black",
})


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(width=.8, length=3)


def legend(ax, ncol=2, size=6.9, y=-.29):
    return ax.legend(frameon=False, ncol=ncol, loc="upper center",
                     bbox_to_anchor=(.5, y), fontsize=size,
                     columnspacing=.8, handlelength=2, handletextpad=.4)


def audit_cost_statistics(data):
    runs = pd.read_csv(data / "audit_runs.csv")
    summary = pd.read_csv(data / "audit_summary.csv")
    assert not runs.duplicated(["sid", "replicate", "method"]).any()
    rows = []
    # Each scenario retains its original terminal budget and all paired runs.
    for sid in range(7):
        cell = runs[(runs.sid == sid) & runs.method.isin(["gavel", "fixed_pi"])]
        pairs = cell.pivot(index="replicate", columns="method", values="cost").sort_index()
        assert pairs.notna().all().all()
        assert cell.B.nunique() == cell.alpha.nunique() == cell.true_risk.nunique() == 1
        g = pairs.gavel.to_numpy(dtype=float)
        f = pairs.fixed_pi.to_numpy(dtype=float)
        n = len(pairs)
        assert n == (512 if sid in [0, 1, 3, 4] else 256)
        budget = int(cell.B.iloc[0])
        for method, values in [("gavel", g), ("fixed_pi", f)]:
            s = summary[(summary.sid == sid) & (summary.method == method)
                        & (summary.budget == budget)].iloc[0]
            assert np.isclose(values.mean(), s.mean_cost, atol=1e-10)
        rng = np.random.default_rng(np.random.SeedSequence([BOOTSTRAP_SEED, sid]))
        bootstrap = np.empty(BOOTSTRAP_DRAWS)
        # Pairing is retained by resampling the same replicate indices for both methods.
        for start in range(0, BOOTSTRAP_DRAWS, 512):
            count = min(512, BOOTSTRAP_DRAWS - start)
            idx = rng.integers(0, n, size=(count, n))
            bootstrap[start:start + count] = 100 * (1 - g[idx].mean(axis=1) / f[idx].mean(axis=1))
        low, high = np.quantile(bootstrap, [.025, .975])
        rows.append({
            "sid": sid, "scenario": cell.scenario.iloc[0],
            "law": "Canonical" if sid < 3 else "Heterogeneous" if sid < 6 else "Homogeneous",
            "alpha": float(cell.alpha.iloc[0]), "risk": float(cell.true_risk.iloc[0]),
            "budget": budget, "N": n, "gavel_mean_cost": g.mean(),
            "fixed_mean_cost": f.mean(), "savings_percent": 100 * (1 - g.mean() / f.mean()),
            "ci_low_percent": low, "ci_high_percent": high,
            "bootstrap_draws": BOOTSTRAP_DRAWS, "bootstrap_seed": BOOTSTRAP_SEED,
        })
    return pd.DataFrame(rows)


def mechanism(ax, data):
    f = pd.read_csv(data / "mechanism_mmlu.csv")
    f = f[(f.dataset == "MMLU") & (f.split == "validation") & (f.replicas == 5)]
    b = f[(f.model == "deepseek_qwen") & (f.channel == "shared")].sort_values("dose")
    i = f[(f.model == "deepseek_qwen") & (f.channel == "independent")].sort_values("dose")
    g = f[(f.model == "oqwen") & (f.dose == 0) & (f.channel == "shared")].iloc[0]
    cross = b[(b.agreement > g.agreement) & (b.accuracy < g.accuracy)]
    threshold = float(cross.dose.iloc[0])
    assert np.isclose(threshold, .85)
    ax.axvspan(threshold, 1, color=PALE_RED, lw=0, zorder=0)
    ax.axvline(threshold, color=GRAY, ls=(0, (2, 3)), lw=.8, zorder=1)
    ax.plot(b.dose, b.accuracy, color=RED, label=r"$B$ accuracy (both)")
    ax.plot(b.dose, b.agreement, color=BLUE, label=r"$B$ agreement: shared")
    ax.plot(i.dose, i.agreement, color=BLUE, ls="--", label=r"$B$ agreement: independent")
    ax.axhline(g.accuracy, color=RED, ls=":", lw=1.2, label=r"$G$ accuracy")
    ax.axhline(g.agreement, color=BLUE, ls=":", lw=1.2, label=r"$G$ agreement")
    ax.annotate("First reversal on grid\n" + r"$\rho=0.85$", xy=(threshold, g.agreement),
                xytext=(.08, .825), fontsize=6.8,
                arrowprops={"arrowstyle": "-", "color": GRAY, "lw": .7,
                            "connectionstyle": "angle3,angleA=0,angleB=90"})
    ax.annotate("Higher agreement\nlower accuracy", xy=(.945, .75),
                xytext=(.42, .705), fontsize=6.8, color=INK, va="top",
                arrowprops={"arrowstyle": "-", "color": GRAY, "lw": .7})
    ax.set(xlabel=r"shared-mode probability $\rho$", ylabel="conditional-pool probability",
           xlim=(0, 1), ylim=(.44, 1.01))
    ax.set_title("a  Shared-error mechanism", loc="left")
    legend(ax, size=6.3)


def certification_gain(ax, data):
    paired = pd.read_csv(data / "audit_paired.csv")
    summary = pd.read_csv(data / "audit_summary.csv")
    selected = []
    ax.axhline(0, color=GRAY, lw=.8, zorder=0)
    for sid, label, color, ls, marker in [
        (1, "Canonical", BLUE, "--", "s"),
        (4, "Heterogeneous", RED, "-", "o"),
    ]:
        f = paired[(paired.sid == sid) & (paired.quantity == "certified")
                   & (paired.left == "gavel") & (paired.right == "fixed_pi")].sort_values("budget")
        assert list(f.budget) == [200, 500, 1000, 2000, 5000, 10000]
        y = f.mean_difference.to_numpy() * 100
        lo = f.ci_low.to_numpy() * 100
        hi = f.ci_high.to_numpy() * 100
        for budget, gain in zip(f.budget, y):
            s = summary[(summary.sid == sid) & (summary.budget == budget)].set_index("method")
            assert np.isclose(gain, 100 * (s.loc["gavel", "cert_probability"]
                                         - s.loc["fixed_pi", "cert_probability"]), atol=1e-10)
        ax.fill_between(f.budget, lo, hi, color=color, alpha=.09, lw=0)
        ax.plot(f.budget, y, color=color, ls=ls, marker=marker, ms=3.5,
                mfc="white", mew=.9, lw=1.5, label=label)
        selected.append(f.assign(law=label, gain_pp=y, ci_low_pp=lo, ci_high_pp=hi))
    ax.set_xscale("log")
    ax.set_xticks([200, 500, 1000, 2000, 5000, 10000], ["200", "500", "1k", "2k", "5k", "10k"])
    ax.set(xlabel="audit-label budget", ylabel="certification gain (pp)",
           xlim=(175, 11500), ylim=(-2.1, 19))
    ax.set_yticks([0, 5, 10, 15])
    ax.set_title("b  GAVEL certification gain", loc="left")
    ax.text(.025, .95, r"$\alpha=0.08$, vs Fixed $\pi$", transform=ax.transAxes, fontsize=7.2, va="top")
    ax.annotate("+12.1 pp\n80.5% vs 68.4%", xy=(1000, 12.109375), xytext=(1550, 15.6),
                fontsize=6.6, color=RED, va="center",
                arrowprops={"arrowstyle": "-", "color": RED, "lw": .7})
    legend(ax)
    return pd.concat(selected, ignore_index=True)


def audit_savings(ax, stats):
    ax.axhline(0, color=GRAY, lw=.8, zorder=0)
    for law, color, ls, marker in [("Canonical", BLUE, "--", "s"),
                                    ("Heterogeneous", RED, "-", "o")]:
        f = stats[stats.law == law].sort_values("alpha")
        y = f.savings_percent.to_numpy()
        ax.errorbar(f.alpha, y, yerr=[y-f.ci_low_percent, f.ci_high_percent-y],
                    color=color, ls=ls, marker=marker, ms=3.8, mfc="white", mew=.9,
                    lw=1.5, capsize=2, elinewidth=.8, label=law)
        at = f.iloc[0]
        ax.annotate(f"{at.savings_percent:.1f}%", xy=(at.alpha, at.savings_percent),
                    xytext=(6, 4 if law == "Heterogeneous" else 10),
                    textcoords="offset points", fontsize=7.2, fontweight="bold", color=color)
    h = stats[stats.law == "Homogeneous"].iloc[0]
    ax.errorbar([h.alpha], [h.savings_percent],
                yerr=[[h.savings_percent-h.ci_low_percent], [h.ci_high_percent-h.savings_percent]],
                fmt="D", color=GRAY, mfc="white", mew=.8, ms=3.5,
                capsize=2, elinewidth=.8, label="Homogeneous")
    ax.set_xticks([.07, .08, .10], ["0.07", "0.08", "0.10"])
    ax.set(xlabel=r"risk target $\alpha$", ylabel="mean audit cost saved (%)",
           xlim=(.068, .102), ylim=(-4, 54))
    ax.set_yticks([0, 10, 20, 30, 40, 50])
    ax.set_title("c  GAVEL audit savings", loc="left")
    ax.text(.97, .95, r"vs Fixed $\pi$" + "\n" + r"$B=20{,}000$ at $\alpha=0.07$" + "\n" + r"$B=10{,}000$ otherwise",
            transform=ax.transAxes, ha="right", va="top", fontsize=6.4, color=GRAY)
    legend(ax, ncol=3, size=6.0)


def cached_verification(ax, data):
    paired = pd.read_csv(data / "cached_paired.csv")
    tasks = ["helm_mmlu", "routerbench_hellaswag", "routerbench_arc-challenge", "routerbench_winogrande"]
    for j, (base, label, marker) in enumerate([("single", "vs single", "o"),
                                              ("vote_subset", "vs vote subset", "s")]):
        rows = [paired[(paired.benchmark == task) & (paired.candidate == "GAVEL")
                       & (paired.baseline == base)].iloc[0] for task in tasks]
        y = np.array([r.gain*100 for r in rows])
        lo = np.array([r.ci_low*100 for r in rows])
        hi = np.array([r.ci_high*100 for r in rows])
        ax.errorbar(np.arange(4)+(j-.5)*.19, y, yerr=[y-lo, hi-y], fmt=marker,
                    color=RED, mfc="white" if j else RED, ms=4, capsize=2,
                    lw=1.2, label=label)
        if j == 0:
            for i, gain in enumerate(y):
                height = 2.02 if gain > 0 else .26 if gain == 0 else -3.19
                text = f"{gain:+.2f}" if gain else "0.00"
                ax.text(i, height, text, ha="center", va="center", fontsize=7.0,
                        color=RED if gain else GRAY, fontweight="bold")
    ax.axhline(0, color=GRAY, lw=.8)
    ax.set_xticks([0, 1, 2, 3], ["MMLU", "HellaSwag", "ARC-Challenge", "WinoGrande"], fontsize=6.3)
    ax.set(ylabel="GAVEL accuracy gain (pp)", ylim=(-3.5, 2.45), xlim=(-.45, 3.45))
    ax.set_yticks([-3, -2, -1, 0, 1, 2])
    ax.set_title("d  Cached-report verification", loc="left")
    legend(ax)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT.parent / "figures")
    args = parser.parse_args()
    data, out = args.data_dir, args.output_dir
    manifest = json.loads((data / "provenance.json").read_text())["data_sha256"]
    for name, digest in manifest.items():
        assert hashlib.sha256((data / name).read_bytes()).hexdigest() == digest, name
    out.mkdir(parents=True, exist_ok=True)
    stats = audit_cost_statistics(data)
    stats.to_csv(out / "audit_cost_savings_paired_bootstrap.csv", index=False)
    fig, axes = plt.subplots(2, 2, figsize=(7.12, 5.35))
    fig.subplots_adjust(left=.083, right=.985, top=.94, bottom=.13, wspace=.34, hspace=.75)
    mechanism(axes[0, 0], data)
    gains = certification_gain(axes[0, 1], data)
    gains.to_csv(out / "certification_gain_paired.csv", index=False)
    audit_savings(axes[1, 0], stats)
    cached_verification(axes[1, 1], data)
    for ax in axes.flat:
        clean(ax)
    name = "figure4_experimental_results"
    for ext in ["pdf", "png", "svg"]:
        kw = {"metadata": {"Creator": "Matplotlib"}} if ext == "pdf" else {}
        fig.savefig(out / f"{name}.{ext}", dpi=220, **kw)
    plt.close(fig)
    print(stats[["law", "alpha", "savings_percent", "ci_low_percent", "ci_high_percent"]].to_string(index=False))


if __name__ == "__main__":
    main()
