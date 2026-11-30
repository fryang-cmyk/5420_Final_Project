"""Export the paper figures from saved notebook predictions, without refitting.

Run from the project root with the project's Python environment:
    python figures/make_paper_figures.py
"""

import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/ese5420-matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator
import numpy as np
import pandas as pd
from plot_reserved_boroughs import plot_reserved_boroughs
from plot_cv_comparison import SCHEME_STYLES, plot_cv_comparison


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
MIME = "application/vnd.income-experiment+json"
MODELS = ["Training mean", "OLS", "Ridge", "Regression tree", "Random forest"]
FILES = ["baseline.ipynb", "ridge_regression.ipynb",
         "regression_tree.ipynb", "random_forest_regression.ipynb"]
BLUE, ORANGE = "#2166AC", "#B35806"


def read_result(filename, kind):
    notebook = json.loads((ROOT / filename).read_text(encoding="utf-8"))
    for cell in reversed(notebook["cells"]):
        for output in reversed(cell.get("outputs", [])):
            value = output.get("data", {}).get(MIME)
            if value and value.get("kind") == kind:
                return value
    raise ValueError(f"Missing saved {kind} result in {filename}")


def export(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.titlesize": 11, "axes.labelsize": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.edgecolor": "#B8B8B8",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

runs = {name: read_result(name, "development") for name in FILES}
base = runs["baseline.ipynb"]
metadata = pd.DataFrame(base["metadata"])
y, groups = metadata["published_income"], metadata["borough"]
assert hashlib.sha256((ROOT / "data/lsoa-data.csv").read_bytes()).hexdigest() == base["design"]["data_sha256"]
errors = {scheme: pd.DataFrame(index=y.index) for scheme in base["predictions"]}
for run in runs.values():
    assert run["data_signature"] == base["data_signature"]
    pd.testing.assert_frame_equal(pd.DataFrame(run["metadata"]), metadata)
    for scheme, repeats in run["predictions"].items():
        assert set(repeats) == (set(map(str, base["design"]["shuffled_seeds"]))
                                if scheme == "Shuffled" else {"42"})
        averaged = sum(pd.DataFrame(p).sub(y, axis=0).abs()
                       for p in repeats.values()) / len(repeats)
        for model in averaged:
            errors[scheme][model] = averaged[model]
errors = {scheme: frame[MODELS] for scheme, frame in errors.items()}

sizes = groups.value_counts().sort_index()
draws = np.random.default_rng(42).integers(0, len(sizes), size=(1000, len(sizes)))


def paired_summary(error):
    totals = error.groupby(groups).sum().reindex(sizes.index).to_numpy()
    samples = totals[draws].sum(axis=1) / sizes.to_numpy()[draws].sum(axis=1)[:, None]
    lower, upper = np.percentile(samples, [2.5, 97.5], axis=0)
    return pd.DataFrame({"estimate": error.mean(), "lower": lower, "upper": upper}).reindex(MODELS)


# Combined comparison: all five models, plus a closer view of the four predictors.
mae_tables = {scheme: paired_summary(errors[scheme])
              for scheme, _, _, _ in SCHEME_STYLES}
pd.concat(mae_tables, names=["validation", "model"]).to_csv(
    OUT / "all_models_cv_source.csv")
fig = plot_cv_comparison(mae_tables, MODELS)
export(fig, "all_models_three_cv_comparison")


# Figure 1: main and robustness comparisons on the same scale.
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.7), sharex=True, sharey=True)
tables = {}
for ax, scheme, title, color in zip(
        axes, ["Borough-grouped", "LOBO"],
        ["(a) Grouped five-fold", "(b) Leave-one-borough-out"], [BLUE, ORANGE]):
    table = paired_summary(errors[scheme] - errors["Shuffled"])
    tables[scheme] = table
    positions = np.arange(len(MODELS))
    ax.axvline(0, color="#777777", linestyle="--", linewidth=1, zorder=1)
    ax.errorbar(table["estimate"], positions,
                xerr=np.vstack([table["estimate"] - table["lower"],
                                table["upper"] - table["estimate"]]),
                fmt="o", color=color, markersize=5.5, elinewidth=1.8,
                capsize=3, zorder=3)
    for pos, row in enumerate(table.itertuples()):
        ax.text(row.upper + 12, pos, f"{row.estimate:,.0f}", va="center", fontsize=9, color=color)
    ax.set(title=title, xlabel="MAE increase over shuffled CV (£)",
           yticks=positions, yticklabels=MODELS, xlim=(-60, 630))
    ax.xaxis.set_major_locator(MultipleLocator(200))
    ax.grid(axis="x", color="#E8E8E8", linewidth=.7)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0, pad=8)
axes[0].invert_yaxis()
axes[0].set_ylim(len(MODELS) - .5, -.5)
fig.tight_layout(w_pad=2)
export(fig, "fig1_borough_holdout_changes")
pd.concat(tables, names=["validation", "model"]).to_csv(OUT / "fig1_source.csv")

# Figure 2: descriptive regional differences from the saved final predictions.
final = read_result("model_comparison.ipynb", "final")
selected = errors["Borough-grouped"].mean().drop("Training mean").idxmin()
signature = hashlib.sha256(json.dumps({
    "runs": {name: run["signature"] for name, run in runs.items()},
    "selected": selected,
}, sort_keys=True).encode()).hexdigest()
assert final["selection_signature"] == signature
predictions = pd.DataFrame(final["predictions"])
assert len(predictions) == 1068
assert set(predictions["borough"]) == set(base["design"]["holdout_boroughs"])
assert set(predictions["borough"]).isdisjoint(groups)
test_errors = predictions[MODELS].sub(predictions["published_income"], axis=0).abs()
borough_mae = test_errors.groupby(predictions["borough"]).mean()
borough_counts = predictions["borough"].value_counts()
test_source = borough_mae.copy()
test_source.insert(0, "LSOAs", borough_counts.reindex(test_source.index))
test_source.loc["Pooled", MODELS] = test_errors[MODELS].mean()
test_source.loc["Pooled", "LSOAs"] = len(test_errors)
test_source.to_csv(OUT / "reserved_boroughs_source.csv")
fig = plot_reserved_boroughs(borough_mae, borough_counts, test_errors[MODELS].mean())
export(fig, "reserved_boroughs_all_models")

delta = (borough_mae["Random forest"] - borough_mae["OLS"]).sort_values()
source = borough_mae.reindex(delta.index).copy()
source["forest_minus_ols"] = delta
source["n"] = predictions["borough"].value_counts().reindex(delta.index)
source.to_csv(OUT / "fig2_source.csv")

fig, ax = plt.subplots(figsize=(8.6, 4.1))
positions = np.arange(len(delta))
ax.axvline(0, color="#777777", linestyle="--", linewidth=1)
for pos, (borough, value) in enumerate(delta.items()):
    color = BLUE if value < 0 else ORANGE
    ax.hlines(pos, min(0, value), max(0, value), color=color, linewidth=2)
    ax.plot(value, pos, "o", color=color, markersize=6, zorder=3)
    ax.annotate(f"{value:+,.0f}", (value, pos),
                xytext=(-9 if value < 0 else 9, 0), textcoords="offset points",
                ha="right" if value < 0 else "left", va="center", fontsize=9, color=color)
labels = [f"{name.replace(' and ', ' & ')}  (n={int(source.loc[name, 'n'])})"
          for name in delta.index]
ax.set(yticks=positions, yticklabels=labels, xlim=(-4400, 1300),
       ylim=(len(delta) - .65, -.85),
       xlabel="Random forest MAE − OLS MAE (£)")
ax.xaxis.set_major_locator(MultipleLocator(1000))
ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
ax.tick_params(axis="y", length=0, pad=8)
ax.grid(axis="x", color="#E8E8E8", linewidth=.7)
ax.set_axisbelow(True)
ax.text(.03, 1.02, "← Lower MAE for forest", color=BLUE, transform=ax.transAxes, fontsize=10)
ax.text(.98, 1.02, "Lower MAE for OLS →", color=ORANGE, transform=ax.transAxes, ha="right", fontsize=10)
fig.tight_layout()
export(fig, "fig2_reserved_forest_vs_ols")
print("Exported all four figures as PDF and 300-dpi PNG, with source CSV files.")
print("Exact reserved-borough forest-minus-OLS MAE differences (£):")
print(delta.round(3).to_string())
