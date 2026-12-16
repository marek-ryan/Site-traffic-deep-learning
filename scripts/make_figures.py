"""README figures. Data figures use the notebook's cleaning; model numbers are the notebook's printed outputs.

seed_runs.png reads results/seed_spread.csv, written by seed_spread.py.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, to_rgb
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


def blend(color, base, share):
    rgb, base_rgb = np.array(to_rgb(color)), np.array(to_rgb(base))
    return tuple(share * rgb + (1 - share) * base_rgb)


def header(fig, title, subtitle):
    height = fig.get_figheight()
    # Each extra title line pushes the subtitle down by one 14 pt line.
    drop = 0.25 * title.count("\n")
    fig.text(0.012, 1 - 0.14 / height, title, fontsize=14, fontweight="semibold", color=INK, va="top")
    fig.text(0.012, 1 - (0.48 + drop) / height, subtitle, fontsize=10, color=INK_2, va="top")


def test_labels(df):
    data = model_frame(df)
    _, _, _, y_test = train_test_split(data.drop("traffic_encoded", axis=1), data["traffic_encoded"],
                                       test_size=0.2, random_state=SEED)
    return y_test


def category_stats(df):
    stats = df.groupby("category")["traffic_encoded"].agg(n="size", high="sum")
    stats["low"] = stats["n"] - stats["high"]
    stats["rate"] = stats["high"] / stats["n"] * 100
    return stats.sort_values("rate")


def category_title(stats):
    top = stats.nlargest(3, "rate")
    big = stats.nlargest(3, "n")
    names = f"{top.index[0]}, {top.index[1]} and {top.index[2]}"
    return (f"{names} recipes bring high traffic {top['high'].sum() / top['n'].sum() * 100:.0f}% of the time.\n"
            f"The three biggest categories manage {big['high'].sum() / big['n'].sum() * 100:.0f}%.")


def category_traffic(df, out):
    stats = category_stats(df)
    overall = df["traffic_encoded"].mean() * 100
    biggest = set(stats.nlargest(3, "n").index)

    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 5.3), dpi=200, sharey=True,
                                      gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.12})
    fig.subplots_adjust(left=0.15, right=0.97, top=0.71, bottom=0.08)
    y = np.arange(len(stats))
    left.barh(y, stats["rate"], height=0.62, color=HIGH, zorder=2)
    for yi, rate in zip(y, stats["rate"]):
        left.annotate(f"{rate:.1f}%", (rate, yi), xytext=(4, 0), textcoords="offset points",
                      va="center", fontsize=9.5, color=INK, fontweight="semibold")
    left.axvline(overall, color=INK_2, linewidth=0.8, linestyle=(0, (4, 3)), zorder=3)
    left.annotate(f"all {len(df)} recipes {overall:.1f}%", (overall, len(y) - 0.45), xytext=(-4, 0),
                  textcoords="offset points", ha="right", va="bottom", fontsize=9, color=INK_2)
    left.set_xlim(0, 118)
    left.set_xticks([0, 25, 50, 75, 100])
    left.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")

    colors = [LOW if name in biggest else AXIS for name in stats.index]
    right.barh(y, stats["n"], height=0.62, color=colors, zorder=2)
    for yi, (name, n) in zip(y, stats["n"].items()):
        right.annotate(f"{n}", (n, yi), xytext=(4, 0), textcoords="offset points", va="center",
                       fontsize=9.5, color=INK if name in biggest else INK_2,
                       fontweight="semibold" if name in biggest else "normal")
    right.set_xlim(0, stats["n"].max() * 1.18)

    for ax, title in [(left, "Share with high traffic"), (right, "Recipes in the data")]:
        ax.set_title(title, loc="left", fontsize=10.5, fontweight="semibold", color=INK, pad=16)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.xaxis.grid(True, zorder=0)
        ax.set_axisbelow(True)
    left.set_yticks(y, stats.index)
    # The three biggest categories carry the same orange in both panels.
    for tick in left.get_yticklabels():
        if tick.get_text() in biggest:
            tick.set_fontweight("semibold")
            tick.set_color(LOW)
    header(fig, category_title(stats),
           f"{len(df)} recipes by category, sorted by share with high traffic. "
           "The three biggest categories in orange.")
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
    y_test = test_labels(df)
    always_high = y_test.mean() * 100

    # Printed by notebook cells 33 (baseline) and 38 (improved).
    models = ["Baseline", "Improved"]
    train = [72.20670387731583, 77.09497206703911]
    test = [62.56983260202674, 72.06703923933999]

    fig, ax = plt.subplots(figsize=(9, 3.4), dpi=200)
    fig.subplots_adjust(left=0.12, right=0.97, top=0.68, bottom=0.17)
    y_pos = np.arange(len(models))
    h = 0.3
    ax.barh(y_pos - h / 2 - 0.01, train, height=h, color=AXIS, zorder=2, label="Train")
    ax.barh(y_pos + h / 2 + 0.01, test, height=h, color=HIGH, zorder=2, label="Test")
    for yi, tr, te in zip(y_pos, train, test):
        ax.annotate(f"{tr:.1f}%", (tr, yi - h / 2 - 0.01), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
        ax.annotate(f"{te:.1f}%", (te, yi + h / 2 + 0.01), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
    ax.axvline(always_high, color=INK_2, linewidth=0.8, linestyle=(0, (4, 3)), zorder=3)
    ax.annotate(f"always guessing High, test: {always_high:.1f}%", (always_high, -0.5), xytext=(-5, 0),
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
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, frameon=False, fontsize=9,
              handlelength=1.2, labelcolor=INK_2, borderaxespad=0.2)
    header(fig, f"The improved network reaches {test[1]:.1f}% test accuracy, "
           f"{test[1] - always_high:.0f} points above always guessing High.",
           f"Accuracy as printed in the notebook. Test split is {len(y_test)} recipes. "
           "Axis starts at 50%.")
    fig.savefig(out)
    plt.close(fig)


def seed_runs(df, runs, out):
    y_test = test_labels(df)
    always_high = y_test.mean() * 100
    runs = runs.assign(test=runs["test_accuracy"] * 100)
    final = runs.groupby("seed")["test"].last()
    # Same rule as seed_spread.py: no better than always High means the run collapsed.
    collapsed = final <= always_high + 0.05
    good = final[~collapsed]

    # Opaque light blue, so runs that share a path do not stack into a darker line.
    light_high = blend(HIGH, SURFACE, 0.35)

    fig, ax = plt.subplots(figsize=(9, 4.4), dpi=200)
    fig.subplots_adjust(left=0.08, right=0.76, top=0.69, bottom=0.14)
    for seed, run in runs.groupby("seed"):
        color = LOW if collapsed[seed] else light_high
        ax.plot(run["epoch"], run["test"], color=color, linewidth=1.3,
                solid_capstyle="round", zorder=3 if collapsed[seed] else 2)
        ax.scatter(run["epoch"].iloc[-1], run["test"].iloc[-1], s=14,
                   color=LOW if collapsed[seed] else HIGH, linewidths=0, zorder=5)
    ax.axhline(always_high, color=INK_2, linewidth=0.8, linestyle=(0, (4, 3)), zorder=4)

    last_epoch = runs["epoch"].max()
    labels = [
        (good.mean(), HIGH, f"{len(good)} runs end at\n{good.min():.1f} to {good.max():.1f}%"),
        (always_high, LOW, f"{collapsed.sum()} runs end at {always_high:.1f}%,\nthe always-High score"),
    ]
    for y_pos, color, text in labels:
        ax.annotate(text, (last_epoch, y_pos), xytext=(10, 0), textcoords="offset points",
                    va="center", fontsize=9.5, color=color, fontweight="semibold",
                    annotation_clip=False)

    ax.set_xlim(0, last_epoch + 0.5)
    ax.set_ylim(40, 77)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Test accuracy")
    ax.yaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)
    header(fig, f"{len(good)} of {len(final)} training runs end at {good.min():.0f} to {good.max():.0f}% "
           f"test accuracy.\n{collapsed.sum()} end no better than always guessing High.",
           f"Keras 3 port of the improved model, seeds {final.index.min()} to {final.index.max()}. "
           f"Test accuracy on the {len(y_test)} test recipes after each epoch.\n"
           "Dots mark each run's last epoch. Dashed line: always guessing High.")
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
    seed_runs(df, pd.read_csv(repo / "results" / "seed_spread.csv"), out_dir / "seed_runs.png")
