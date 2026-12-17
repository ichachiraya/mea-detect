"""E3b figures: detection metrics vs window size, one panel per dataset, one line per method.

Reads only results/e3b_means.csv (summarize_e3b.py) and, for panel titles, the Part A labels in
experiments/e3_characteristics/results/e3a_summary.csv. Writes figures/e3b_<metric>_vs_window.png for
benign_fpr, 5pct_tpr and 10pct_tpr.

Reading the plots: Xpct_tpr = share of windows flagged when X% of the window's queries come from the
attacker; benign_fpr = share of purely benign windows flagged. Points = mean over seeds, band = ±1
population std. Only (method, window) cells with all 3 seeds are drawn. DATE was run at 1500 and 50
only, so it is drawn as unconnected markers: a line between those two windows would invent the
values in between.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MEANS = HERE / "results" / "e3b_means.csv"
LABELS = ROOT / "experiments" / "e3_characteristics" / "results" / "e3a_summary.csv"
OUT = HERE / "figures"

# Fixed method -> colour/marker mapping (categorical palette slots 1-6, validated for CVD
# separation; three slots are below 3:1 contrast on white, so every method also has its own marker
# shape and the legend is always shown).
STYLE = {
    "MMD": ("#2a78d6", "o"), "Mahalanobis": ("#eb6834", "s"), "PRADA": ("#1baf7a", "^"),
    "SEAT": ("#eda100", "D"), "PseudoEnergy": ("#e87ba4", "v"), "DATE": ("#008300", "P"),
}
WINDOWS = [50, 100, 200, 500, 1000, 1500]
N_SEEDS = 3
FIGS = {  # metric -> (y label, reference line, reference label)
    "10pct_tpr": ("10pct_tpr (%)", 90.0, "90 % (smallest-window criterion)"),
    "5pct_tpr": ("5pct_tpr (%)", None, None),
    "benign_fpr": ("benign_fpr (%)", 5.0, "5 % (smallest-window criterion)"),
}
INK, MUTED, GRID = "#2b2b2a", "#6b6a64", "#e6e5e0"


def read(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def panel(ax, rows: list[dict], metric: str, ref: float | None) -> None:
    for method, (color, marker) in STYLE.items():
        pts = sorted((int(r["batch_size"]), float(r[f"{metric}_mean"]), float(r[f"{metric}_std"]))
                     for r in rows if r["method"] == method and int(r["n_seeds"]) == N_SEEDS)
        if not pts:
            continue
        x, y, s = zip(*pts)
        connected = method != "DATE"
        if connected:
            ax.fill_between(x, [a - b for a, b in zip(y, s)], [a + b for a, b in zip(y, s)],
                            color=color, alpha=0.12, linewidth=0)
        ax.plot(x, y, color=color, marker=marker, markersize=5, linewidth=1.5 if connected else 0,
                markeredgecolor="white", markeredgewidth=0.8, label=method, zorder=3)
        if not connected:
            ax.errorbar(x, y, yerr=s, fmt="none", ecolor=color, elinewidth=1, capsize=2, zorder=2)
    if ref is not None:
        ax.axhline(ref, color=MUTED, linestyle="--", linewidth=0.9, zorder=1)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(WINDOWS))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter(
        ["50", "100", "200", "500", "1k", "1.5k"]))  # 1000/1500 collide on a log axis
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(42, 1800)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.tick_params(colors=MUTED, labelsize=7, length=2)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)


def figure(metric: str, means: list[dict], labels: dict[str, str], datasets: list[str]) -> Path:
    ylab, ref, ref_lab = FIGS[metric]
    ncol = 4
    nrow = -(-len(datasets) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(12, 2.6 * nrow), sharex=True, sharey=True)
    axes = axes.ravel()
    for ax, ds in zip(axes, datasets):
        panel(ax, [r for r in means if r["dataset"] == ds], metric, ref)
        ax.set_title(f"{ds}  [{labels.get(ds, '?')}]", fontsize=8, color=INK, loc="left")
        ax.set_ylim(-3, 103)  # same 0-100 scale on every figure
    for ax in axes[len(datasets):]:
        ax.axis("off")
    for ax in axes[::ncol]:
        ax.set_ylabel(ylab, fontsize=8, color=INK)
    for i, ax in enumerate(axes[:len(datasets)]):
        if i + ncol >= len(datasets):  # nothing drawn below this panel: give it the x axis labels
            ax.set_xlabel("window size (queries, log scale)", fontsize=8, color=INK)
            ax.xaxis.set_tick_params(labelbottom=True)
    handles, names = axes[0].get_legend_handles_labels()
    if ref is not None:
        handles.append(plt.Line2D([], [], color=MUTED, linestyle="--", linewidth=0.9))
        names.append(ref_lab)
    spare = axes[len(datasets)] if len(datasets) < len(axes) else None
    if spare is not None:
        spare.legend(handles, names, loc="center", frameon=False, fontsize=8, title="method",
                     title_fontsize=8)
    else:
        fig.legend(handles, names, loc="lower center", ncol=len(names), frameon=False, fontsize=8)
    fig.suptitle(f"E3b: {metric} vs window size (mean ± std over seeds 1, 20, 42; "
                 "[A/B/mixed] = Part A label)", fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    OUT.mkdir(exist_ok=True)
    path = OUT / f"e3b_{metric}_vs_window.png"
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    return path


def main() -> None:
    means = read(MEANS)
    labels = {r["dataset"]: r["label"] for r in read(LABELS)} if LABELS.exists() else {}
    datasets = list(dict.fromkeys(r["dataset"] for r in means))
    for metric in FIGS:
        print(figure(metric, means, labels, datasets))


if __name__ == "__main__":
    main()
