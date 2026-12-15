"""README figures. Data figures use the notebook's cleaning; model numbers are the notebook's printed outputs."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from sklearn.model_selection import train_test_split

from recipe_data import SEED, load_clean, model_frame

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
HIGH = "#2a78d6"
LOW = "#eb6834"

plt.rcParams.update({
    "font.family": "Noto Sans",
    "font.size": 10,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_2,
    "axes.titlecolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelcolor": INK_2,
    "ytick.labelcolor": INK_2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
})


def header(fig, title, subtitle):
    height = fig.get_figheight()
    fig.text(0.012, 1 - 0.14 / height, title, fontsize=14, fontweight="semibold", color=INK, va="top")
    fig.text(0.012, 1 - 0.48 / height, subtitle, fontsize=10, color=INK_2, va="top")


def category_traffic(df, out):
    stats = df.groupby("category")["traffic_encoded"].agg(n="size", high="sum")
    stats["low"] = stats["n"] - stats["high"]
    stats["rate"] = stats["high"] / stats["n"] * 100
    stats = stats.sort_values("rate")

    fig, ax = plt.subplots(figsize=(9, 5.6), dpi=200)
    fig.subplots_adjust(left=0.15, right=0.84, top=0.8, bottom=0.1)
    y = np.arange(len(stats))
    gap = 0.6  # surface gap between stacked segments, in recipes
    ax.barh(y, stats["high"], height=0.62, color=HIGH, zorder=2)
    ax.barh(y, stats["low"] - gap, left=stats["high"] + gap, height=0.62, color=LOW, zorder=2)

    for yi, (_, row) in zip(y, stats.iterrows()):
        ax.annotate(f"{row['rate']:.1f}%", (row["n"], yi), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=10, color=INK, fontweight="semibold")
        ax.annotate(f"{int(row['high'])} of {int(row['n'])}", (row["n"], yi), xytext=(46, 0),
                    textcoords="offset points", va="center", fontsize=9, color=MUTED)

    ax.set_yticks(y, stats.index)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 170)
    ax.set_xlabel("Recipes")
    ax.xaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(handles=[Patch(color=HIGH, label="High traffic"), Patch(color=LOW, label="Low traffic")],
              loc="lower right", frameon=False, ncol=2, bbox_to_anchor=(1.0, 1.0), fontsize=9,
              handlelength=1.2, labelcolor=INK_2)
    header(fig, "High-traffic rate by recipe category",
           f"{len(df)} recipes, sorted by share with high traffic. "
           "The three biggest categories have the three lowest rates.")
    fig.savefig(out)
    plt.close(fig)


def feature_spread(df, out):
    overall = df["traffic_encoded"].mean() * 100
    quarters = ["Q1", "Q2", "Q3", "Q4"]
    rows = [("Category", df["category"])]
    for col, label in [("protein", "Protein"), ("calories", "Calories"),
                       ("carbohydrate", "Carbohydrate"), ("sugar", "Sugar")]:
        rows.append((label, pd.qcut(df[col], 4, labels=quarters)))
    rows.append(("Servings", df["servings"].map(lambda n: f"{n} serving" + ("s" if n > 1 else ""))))

    fig, ax = plt.subplots(figsize=(9, 4.4), dpi=200)
    fig.subplots_adjust(left=0.15, right=0.97, top=0.74, bottom=0.13)
    for yi, (label, groups) in enumerate(rows):
        rate = df.groupby(groups, observed=True)["traffic_encoded"].mean() * 100
        lo, hi = rate.idxmin(), rate.idxmax()
        ax.plot([rate.min(), rate.max()], [yi, yi], color=AXIS, linewidth=2,
                solid_capstyle="round", zorder=2)
        ax.scatter(rate.values, [yi] * len(rate), s=50, color=HIGH, edgecolors=SURFACE,
                   linewidths=2, zorder=3)
        # Category's low end sits near the axis, so its labels go under the dots.
        below = label == "Category"
        ax.annotate(f"{lo} {rate.min():.1f}%", (rate.min(), yi),
                    xytext=(-4, -13) if below else (-9, 0), textcoords="offset points",
                    ha="left" if below else "right", va="center", fontsize=8.5, color=INK_2)
        ax.annotate(f"{hi} {rate.max():.1f}%", (rate.max(), yi),
                    xytext=(4, -13) if below else (9, 0), textcoords="offset points",
                    ha="right" if below else "left", va="center", fontsize=8.5, color=INK_2)
    ax.axvline(overall, color=MUTED, linewidth=1, zorder=1)
    ax.annotate(f"all recipes {overall:.1f}%", (overall, -0.75), xytext=(4, 0),
                textcoords="offset points", va="center", fontsize=8.5, color=MUTED)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_ylim(len(rows) - 0.4, -1.0)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 105)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.set_xlabel("Share of recipes with high traffic")
    ax.xaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)
    header(fig, "Category moves traffic, nutrition barely does",
           "High-traffic share per group. Nutrients split into quarters, Q1 lowest. "
           "Each line spans the lowest to the highest group.")
    fig.savefig(out)
    plt.close(fig)


def correlation(df, out):
    labels = {"calories": "Calories", "carbohydrate": "Carbohydrate", "sugar": "Sugar",
            "protein": "Protein", "servings": "Servings", "traffic_encoded": "High traffic"}
    corr = df[list(labels)].corr().rename(index=labels, columns=labels)
    # Lower triangle only, without the diagonal of ones.
    rows, cols = corr.index[1:], corr.columns[:-1]
    grid = corr.loc[rows, cols].to_numpy()
    mask = np.triu(np.ones_like(grid, dtype=bool), k=1)
    off_diag = corr.to_numpy()[np.tril_indices(len(corr), k=-1)]
    limit = 0.2

    cmap = LinearSegmentedColormap.from_list("diverging", [LOW, SURFACE, HIGH])
    fig, ax = plt.subplots(figsize=(6.6, 5.6), dpi=200)
    fig.subplots_adjust(left=0.19, right=0.97, top=0.83, bottom=0.08)
    ax.set_anchor("W")
    ax.imshow(np.ma.masked_array(grid, mask), cmap=cmap, vmin=-limit, vmax=limit)
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            if not mask[i, j]:
                ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center", fontsize=10, color=INK)
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), rows)
    ax.tick_params(length=0)
    for side in ["left", "bottom"]:
        ax.spines[side].set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=3)
    ax.tick_params(which="minor", length=0)
    ax.legend(handles=[Patch(color=LOW, label="Negative"), Patch(color=HIGH, label="Positive")],
              loc="upper right", frameon=False, fontsize=9, handlelength=1.2, labelcolor=INK_2)
    header(fig, "Nutrition and servings barely correlate with traffic",
           f"Pearson r, {len(df)} recipes. All pairs between {off_diag.min():.2f} and "
           f"{off_diag.max():.2f}, color scale -{limit} to {limit}.")
    fig.savefig(out)
    plt.close(fig)


def model_accuracy(df, out):
    data = model_frame(df)
    y = data["traffic_encoded"]
    _, _, _, y_test = train_test_split(data.drop("traffic_encoded", axis=1), y,
                                       test_size=0.2, random_state=SEED)
    always_high = y_test.mean() * 100

    # Printed by notebook cells 33 (baseline) and 38 (improved).
    models = ["Baseline", "Improved"]
    train = [72.20670387731583, 77.09497206703911]
    test = [62.56983260202674, 72.06703923933999]

    fig, ax = plt.subplots(figsize=(9, 3.4), dpi=200)
    fig.subplots_adjust(left=0.12, right=0.97, top=0.68, bottom=0.17)
    y_pos = np.arange(len(models))
    h = 0.3
    ax.barh(y_pos - h / 2 - 0.01, train, height=h, color=HIGH, zorder=2, label="Train")
    ax.barh(y_pos + h / 2 + 0.01, test, height=h, color=LOW, zorder=2, label="Test")
    for yi, tr, te in zip(y_pos, train, test):
        ax.annotate(f"{tr:.1f}%", (tr, yi - h / 2 - 0.01), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
        ax.annotate(f"{te:.1f}%", (te, yi + h / 2 + 0.01), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
    ax.axvline(always_high, color=INK_2, linewidth=1, zorder=3)
    ax.annotate(f"always predict High, test: {always_high:.1f}%", (always_high, -0.5), xytext=(-5, 0),
                textcoords="offset points", ha="right", va="center", fontsize=8.5, color=INK_2)
    ax.set_yticks(y_pos, models)
    ax.set_ylim(len(models) - 0.45, -0.68)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(50, 82)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.set_xlabel("Accuracy")
    ax.xaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=False, fontsize=9,
              handlelength=1.2, labelcolor=INK_2)
    header(fig, "Baseline vs improved model",
           f"Accuracy as printed in the notebook. Test split is {len(y_test)} recipes. "
           "Axis starts at 50%.")
    fig.savefig(out)
    plt.close(fig)


if __name__ == "__main__":
    repo = Path(__file__).resolve().parents[1]
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else repo / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_clean(repo / "recipe_site_traffic_2212.csv")
    category_traffic(df, out_dir / "category_traffic.png")
    feature_spread(df, out_dir / "feature_spread.png")
    correlation(df, out_dir / "correlation.png")
    model_accuracy(df, out_dir / "model_accuracy.png")
