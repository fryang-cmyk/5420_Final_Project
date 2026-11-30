"""Shared development-comparison figure for the notebook and paper exports."""

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator
import numpy as np


SCHEME_STYLES = [
    ("Shuffled", "Shuffled five-fold CV", "#16857B", "o"),
    ("Borough-grouped", "Grouped five-fold CV", "#CE8724", "s"),
    ("LOBO", "Leave-one-borough-out", "#6C71B5", "^"),
]


def plot_cv_comparison(mae_tables, model_order):
    """Plot precomputed development MAEs and borough-bootstrap intervals."""
    for scheme, _, _, _ in SCHEME_STYLES:
        table = mae_tables[scheme].loc[model_order]
        assert set(table.columns) == {"estimate", "lower", "upper"}
        assert np.isfinite(table.to_numpy()).all()
        assert (table["lower"] <= table["estimate"]).all()
        assert (table["estimate"] <= table["upper"]).all()
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 9.4),
                             gridspec_kw={"height_ratios": [5, 4]})
    fig.subplots_adjust(left=.23, right=.97, bottom=.125, top=.815, hspace=.39)
    fig.text(.02, .96, "Five models across three validation schemes",
             fontsize=16, weight="bold", color="#233344", va="top")
    fig.text(.02, .921, "Development-set MAE against published income estimates · lower is better",
             fontsize=10, color="#586778", va="top")

    for ax, models, title, limits, tick_step in [
            (axes[0], model_order, "(a) Full comparison, including the no-feature baseline", (0, 10300), 2500),
            (axes[1], model_order[1:], "(b) Zoomed comparison of the four predictor-based models", (2300, 4700), 500)]:
        positions = np.arange(len(models))
        for pos in positions:
            if pos % 2 == 0:
                ax.axhspan(pos - .43, pos + .43, color="#F3F6F9", zorder=0)
        for offset, (scheme, label, color, marker) in zip(
                [-.23, 0, .23], SCHEME_STYLES):
            table = mae_tables[scheme].loc[models]
            ax.errorbar(table["estimate"], positions + offset,
                        xerr=np.vstack([table["estimate"] - table["lower"],
                                        table["upper"] - table["estimate"]]),
                        fmt=marker, color=color, markeredgecolor="white", markeredgewidth=.6,
                        markersize=6.5, elinewidth=1.25, capsize=2.5,
                        label=label, zorder=3)
            for pos, (model, row) in enumerate(table.iterrows()):
                # All exact point estimates are labelled once across the two panels.
                if ax is axes[1] or model == "Training mean":
                    gap = 45 if ax is axes[1] else 120
                    ax.text(row["upper"] + gap, pos + offset,
                            f"{row['estimate']:,.0f}", va="center", fontsize=10,
                            color=color)
        display_names = ["Training mean\n(no features)" if model == "Training mean" else model
                         for model in models]
        ax.set(yticks=positions, yticklabels=display_names,
               ylim=(len(models) - .53, -.53), xlim=limits,
               xlabel="Mean absolute error (£)")
        ax.set_title(title, loc="left", pad=16, fontsize=11.5, weight="bold")
        ax.tick_params(axis="y", length=0, pad=8, labelsize=10.5)
        ax.tick_params(axis="x", length=3, color="#B8B8B8", labelsize=10)
        ax.xaxis.label.set_fontsize(11)
        ax.xaxis.set_major_locator(MultipleLocator(tick_step))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
        ax.grid(axis="x", color="#E1E7ED", linewidth=.7)
        ax.set_axisbelow(True)
        for side in ["top", "right", "left"]:
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#B8B8B8")

    axes[0].text(5700, 2.3,
                 "Training mean baseline\n"
                 "Predicts the training-fold mean\n"
                 "for every validation LSOA;\n"
                 "uses no input features.",
                 ha="left", va="center", fontsize=9.5, color="#586778",
                 linespacing=1.5,
                 bbox={"boxstyle": "round,pad=.8", "facecolor": "white",
                       "edgecolor": "#DCE3EB", "linewidth": .8})

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.013, .895),
               ncol=3, frameon=False, fontsize=9.5, handlelength=1.8,
               columnspacing=2.4)
    fig.text(.23, .025,
             "Points: MAE; whiskers: 95% borough-bootstrap intervals.\n"
             "Intervals are conditional on fixed out-of-fold predictions.",
             fontsize=9, color="#586778", linespacing=1.5)
    return fig
