"""E3a figure: one 2x2 PNG per dataset (seed 42). Called by e3a_characteristics.py.

(a) per-query Mahalanobis distance, benign held-out vs attacker, calibration p95 marked
(b) MMD^2 null (benign vs benign) vs pure-attacker batches at batch sizes 50 / 200 / 1500
(c) PCA to 2-D (fit on benign fit embeddings), benign held-out vs attacker
(d) query length in words, benign held-out vs attacker
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402

BENIGN = "#2a78d6"    # categorical slot 1 (blue)
ATTACKER = "#eb6834"  # categorical slot 2 (orange)
INK = "#52514e"       # secondary text / threshold lines
GRID = "#e4e3df"


def _style(ax) -> None:
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=8, colors=INK)


def _hist_pair(ax, benign, attacker, bins, labels=("benign held-out", "attacker")) -> None:
    """Share of each group's queries per bin (not density: with log-spaced bins a density
    would inflate the narrow left-hand bins)."""
    for values, color, lab in ((benign, BENIGN, labels[0]), (attacker, ATTACKER, labels[1])):
        ax.hist(values, bins=bins, weights=np.full(len(values), 1.0 / len(values)),
                color=color, alpha=0.55, label=lab)


def plot_dataset(dataset: str, raw: dict, path: Path, config: dict) -> None:
    row = raw["row"]
    fig = plt.figure(figsize=(12, 9), dpi=130)
    outer = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.22)

    # (a) Mahalanobis distances. Squared distances span orders of magnitude -> log-spaced bins.
    ax = fig.add_subplot(outer[0, 0])
    d_test, d_att = raw["dist"]["test"], raw["dist"]["att"]
    lo = max(min(d_test.min(), d_att.min()), 1e-9)
    hi = max(d_test.max(), d_att.max())
    bins = np.logspace(np.log10(lo), np.log10(hi), 60)
    _hist_pair(ax, d_test, d_att, bins)
    ax.axvline(raw["cal_p95"], color=INK, linestyle="--", linewidth=1.2, label="calibration p95")
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())  # minor labels overlap
    ax.set_xlabel("squared Mahalanobis distance (per query, log scale)", fontsize=9)
    ax.set_ylabel("share of queries per bin", fontsize=9)
    ax.set_title(f"(a) Mahalanobis per query - AUROC {row['maha_auroc']:.3f}", fontsize=10, loc="left")
    ax.legend(fontsize=8, frameon=False)
    _style(ax)

    # (b) MMD^2 at three batch sizes, one small axis each
    inner = outer[0, 1].subgridspec(1, 3, wspace=0.35)
    for i, bs in enumerate(config["mmd_batch_sizes"]):
        ax = fig.add_subplot(inner[0, i])
        m = raw["mmd"][bs]
        allv = np.r_[m["null"], m["att"]]
        bins = np.linspace(allv.min(), allv.max(), 50)
        ax.hist(m["null"], bins=bins, density=True, color=BENIGN, alpha=0.6, label="null (benign vs benign)")
        ax.hist(m["att"], bins=bins, density=True, color=ATTACKER, alpha=0.6, label="pure attacker batch")
        ax.axvline(m["p95"], color=INK, linestyle="--", linewidth=1.0, label="null p95")
        ax.set_title(f"bs {bs}: att/p95 = {row[f'mmd_ratio_bs{bs}']:.2f}", fontsize=8)
        ax.set_xlabel("MMD²", fontsize=8)
        ax.ticklabel_format(axis="x", style="sci", scilimits=(-2, 2))
        ax.xaxis.get_offset_text().set_fontsize(7)
        _style(ax)
        ax.tick_params(labelsize=7)
        if i == 0:
            ax.set_ylabel("density", fontsize=9)
            ax.text(0.0, 1.16, "(b) MMD², batch sizes 50 / 200 / 1500", transform=ax.transAxes,
                    fontsize=10)
        if i == 2:
            # legend centred below the three small axes so it never covers the bars
            ax.legend(fontsize=7.5, frameon=False, loc="upper center", ncol=3,
                      bbox_to_anchor=(-0.85, -0.2))

    # (c) PCA
    ax = fig.add_subplot(outer[1, 0])
    ax.scatter(raw["pca_test"][:, 0], raw["pca_test"][:, 1], s=8, color=BENIGN, alpha=0.4,
               linewidths=0, label=f"benign held-out (n={len(raw['pca_test'])})")
    ax.scatter(raw["pca_att"][:, 0], raw["pca_att"][:, 1], s=8, color=ATTACKER, alpha=0.4,
               linewidths=0, label=f"attacker (n={len(raw['pca_att'])})")
    v = raw["pca_var"]
    ax.set_xlabel(f"PC1 ({v[0] * 100:.1f}% of benign variance)", fontsize=9)
    ax.set_ylabel(f"PC2 ({v[1] * 100:.1f}%)", fontsize=9)
    ax.set_title("(c) PCA fit on benign fit split", fontsize=10, loc="left")
    ax.legend(fontsize=8, frameon=False, markerscale=2)
    _style(ax)

    # (d) query length; lengths are long-tailed, so log-spaced bins on a log axis
    ax = fig.add_subplot(outer[1, 1])
    lt, la = np.maximum(raw["len_test"], 1), np.maximum(raw["len_att"], 1)
    bins = np.logspace(0, np.log10(max(lt.max(), la.max()) + 1), 50)
    _hist_pair(ax, lt, la, bins)
    ax.set_xscale("log")
    ax.set_xlabel("query length (whitespace words, log scale)", fontsize=9)
    ax.set_ylabel("share of queries per bin", fontsize=9)
    ax.set_title(f"(d) length - mean {row['len_benign_mean']:.1f} vs {row['len_att_mean']:.1f} words, "
                 f"AUROC {row['len_auroc']:.3f}", fontsize=10, loc="left")
    ax.legend(fontsize=8, frameon=False)
    _style(ax)

    fig.suptitle(f"E3a  {dataset}  (seed 42; whitened mean shift {row['mean_shift_whitened']:.2f}, "
                 f"spread ratio {row['spread_ratio']:.2f})", fontsize=12, x=0.07, ha="left")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
