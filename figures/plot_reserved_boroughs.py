"""Shared styling for the notebook and paper's reserved-borough comparison."""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MultipleLocator
import numpy as np


MODEL_STYLES = [
    ("Training mean", "Training mean (no features)", "#8C97A5", "D"),
    ("OLS", "OLS", "#16857B", "o"),
    ("Ridge", "Ridge", "#6C71B5", "^"),
    ("Regression tree", "Regression tree", "#CE8724", "s"),
    ("Random forest", "Random forest", "#2C6FA4", "P"),
]


def plot_reserved_boroughs(borough_mae, borough_counts, pooled_mae):
    """Plot existing MAEs without fitting, rescoring, or estimating intervals."""
    names = sorted(borough_mae.index)
    assert len(names) == 7
    counts = borough_counts.reindex(names)
    assert counts.notna().all() and counts.sum() == 1068
    assert np.isfinite(borough_mae[[s[0] for s in MODEL_STYLES]]).all().all()
    model_names = [s[0] for s in MODEL_STYLES]
    weighted = borough_mae.loc[names, model_names].mul(counts, axis=0).sum() / counts.sum()
    np.testing.assert_allclose(pooled_mae.loc[model_names], weighted, rtol=1e-12)
    plot_mae = borough_mae.copy()
    plot_mae.loc["Pooled", model_names] = pooled_mae.loc[model_names]
    labels = [f"{name.replace(' and ', ' & ')}\n(n={int(counts.loc[name])})"
              for name in names]
    names.append("Pooled")
    labels.append("Pooled overall\n(n=1,068)")

    fig, axes = plt.subplots(2, 1, figsize=(9.4, 13.4))
    fig.subplots_adjust(left=.30, right=.97, bottom=.13, top=.81, hspace=.33)
    fig.text(.025, .97, "Test-set MAE by borough and pooled overall",
             fontsize=16, weight="bold", color="#233344", va="top")
    fig.text(.025, .942,
             "Test-set MAE against published income estimates · lower is better",
             fontsize=10, color="#586778", va="top")
    fig.text(.025, .921,
             "Tuning: grouped three-fold CV on development boroughs (ridge, tree, forest).\n"
             "All models refitted on 26 development boroughs; training mean and OLS require no tuning.",
             fontsize=9.5, color="#586778", va="top", linespacing=1.5)

    for ax, styles, title, limits, step in [
            (axes[0], MODEL_STYLES,
             "(a) All five models, including the no-feature baseline", (0, 18800), 4000),
            (axes[1], MODEL_STYLES[1:],
             "(b) Zoomed comparison of the four predictor-based models", (1700, 9600), 2000)]:
        positions = np.r_[np.arange(7), 7.25]
        for pos in positions:
            if pos == positions[-1]:
                ax.axhspan(pos - .46, pos + .46, color="#E6EFF8", zorder=0)
                ax.axhline(pos - .60, color="#B8C8DA", linewidth=.9)
            elif pos % 2 == 0:
                ax.axhspan(pos - .46, pos + .46, color="#F3F6F9", zorder=0)
        offsets = np.linspace(-.33, .33, len(styles))
        for offset, (model, _, color, marker) in zip(offsets, styles):
            values = plot_mae.loc[names, model].to_numpy()
            ax.scatter(values, positions + offset, c=color, marker=marker,
                       s=40, edgecolors="white", linewidths=.6, zorder=3)
            if ax is axes[1] or model == "Training mean":
                for pos, value in zip(positions, values):
                    ax.annotate(f"{value:,.0f}", (value, pos + offset),
                                xytext=(7, 0), textcoords="offset points",
                                va="center", fontsize=8.5, color=color,
                                weight="bold" if pos == positions[-1] else "normal")
        ax.set(yticks=positions, yticklabels=labels,
               ylim=(positions[-1] + .55, -.55), xlim=limits,
               xlabel="Mean absolute error (£)")
        ax.set_title(title, loc="left", pad=14, fontsize=11, weight="bold")
        ax.xaxis.label.set_fontsize(11)
        ax.tick_params(axis="y", length=0, pad=10, labelsize=10)
        ax.get_yticklabels()[-1].set_weight("bold")
        ax.tick_params(axis="x", length=3, color="#B8B8B8", labelsize=10)
        ax.xaxis.set_major_locator(MultipleLocator(step))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
        ax.grid(axis="x", color="#E1E7ED", linewidth=.7)
        ax.set_axisbelow(True)
        for side in ["top", "right", "left"]:
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#B8B8B8")

    handles = [Line2D([], [], linestyle="none", marker=marker, color=color,
                      markeredgecolor="white", markeredgewidth=.6, markersize=7,
                      label=label) for _, label, color, marker in MODEL_STYLES]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.018, .879),
               ncol=3, frameon=False, fontsize=10, columnspacing=2.3,
               handletextpad=.6, handlelength=1.2)
    fig.text(.30, .033,
             "Points and labels: MAE (£); n: number of LSOAs.\n"
             "Pooled weights all 1,068 test LSOAs equally.\n"
             "Descriptive results; no test-set uncertainty intervals.\n"
             "Training mean predicts the development-set mean for every test LSOA.",
             fontsize=9, color="#586778", linespacing=1.5)
    return fig
