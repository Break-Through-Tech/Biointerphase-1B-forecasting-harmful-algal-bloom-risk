"""Build the figures shown in the README.

Run from the repository root:

    python scripts/make_readme_figures.py

Figures 1-3 are computed from data/final/model_table_weekly_fe_reduced.parquet.
Figures 4-5 plot results reported by notebooks 06-09; the numbers are copied from
Regional_HAB_Boosting_Model_Development_Summary.md and
TabFM_LightGBM_Ensemble_Development_Summary.md.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "data/final/model_table_weekly_fe_reduced.parquet"
OUT = ROOT / "docs/figures"

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
UNLABELED = "#d9d9d9"
CLASS_COLORS = {0: "#84b9f3", 1: "#257de0", 2: "#0f4a96"}
CLASS_NAMES = {0: "Low (<5k cells/L)", 1: "Elevated (5k–99k)", 2: "Severe (≥100k)"}
HIGHLIGHT = "#f47230"

plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": TEXT,
        "axes.labelcolor": TEXT_2,
        "axes.edgecolor": GRID,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    }
)


def title(ax, main, sub):
    ax.set_title(main, loc="left", fontsize=12, fontweight="bold", pad=22)
    ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=9, color=TEXT_2, va="bottom")


def labels_by_year(df):
    counts = pd.crosstab(df["target_year"], df["y_class"].fillna(-1))
    years = counts.index.to_numpy()
    fig, ax = plt.subplots(figsize=(9, 4.2))
    bottom = np.zeros(len(years))
    for cls in (0, 1, 2):
        vals = counts.get(float(cls), 0)
        ax.bar(years, vals, bottom=bottom, color=CLASS_COLORS[cls], width=0.75,
               edgecolor="white", linewidth=1.5, label=CLASS_NAMES[cls])
        bottom += vals
    ax.bar(years, counts.get(-1.0, 0), bottom=bottom, color="white", width=0.75,
           edgecolor=UNLABELED, hatch="////", linewidth=1, label="No sample next week (unlabeled)")
    for x, label in [(2023.5, "validate"), (2024.5, "test"), (2025.5, "holdout")]:
        ax.axvline(x, color=TEXT_2, linewidth=0.8, linestyle=":")
        ax.text(x + 0.5, 56, label, ha="center", fontsize=8, color=TEXT_2)
    ax.text(2016.5, 56, "train (2015–2023)", ha="center", fontsize=8, color=TEXT_2)
    ax.annotate("2021–2023: sparse HABSOS sampling,\n104 of 156 weeks have no label",
                xy=(2022, 52.5), xytext=(2019.2, 63), fontsize=8.5, color=TEXT,
                arrowprops=dict(arrowstyle="-", color=TEXT_2, linewidth=0.8))
    ax.set_xticks(years)
    ax.set_ylim(0, 75)
    ax.set_ylabel("Weeks")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4, fontsize=8.5)
    title(ax, "Next-week red tide class by year",
          "Regional weekly table, 595 weeks; 486 have a next-week label")
    fig.savefig(OUT / "fig1_labels_by_year.png")
    plt.close(fig)


def seasonality(train):
    month = train["target_week"].dt.month
    share = pd.crosstab(month, train["y_class"], normalize="index") * 100
    fig, ax = plt.subplots(figsize=(9, 4))
    bottom = np.zeros(12)
    for cls in (0, 1, 2):
        ax.bar(share.index, share[float(cls)], bottom=bottom, color=CLASS_COLORS[cls],
               width=0.75, edgecolor="white", linewidth=1.5, label=CLASS_NAMES[cls])
        bottom += share[float(cls)].to_numpy()
    severe = share[2.0]
    for m in (10, 11, 12, 1):
        ax.text(m, 100 - severe[m] / 2, f"{severe[m]:.0f}%", ha="center", va="center",
                fontsize=8.5, color="white", fontweight="bold")
    ax.set_xticks(range(1, 13), ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                                 "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_ylabel("Share of labeled weeks (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=8.5)
    title(ax, "Severe blooms cluster from October to January",
          f"Training weeks 2015–2023 (n = {len(train)}), by month of the forecast week")
    fig.savefig(OUT / "fig2_seasonality.png")
    plt.close(fig)


def persistence(train):
    counts = pd.crosstab(train["last_class"], train["y_class"])
    share = counts.div(counts.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    ax.imshow(share.to_numpy(), cmap=plt.matplotlib.colors.LinearSegmentedColormap.from_list(
        "blues", ["#f4f9ff", "#cce3fd", "#519ced", "#1757ac"]), vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            p = share.iat[i, j]
            ax.text(j, i, f"{p:.0%}\nn = {counts.iat[i, j]}", ha="center", va="center",
                    fontsize=9.5, color="white" if p > 0.6 else TEXT)
    names = ["Low", "Elevated", "Severe"]
    ax.set_xticks(range(3), names)
    ax.set_yticks(range(3), names)
    ax.set_xlabel("Class next week (label)")
    ax.set_ylabel("Last observed class (this week)")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    title(ax, "Bloom state persists week to week",
          "Training weeks 2015–2023; rows sum to 100%")
    fig.savefig(OUT / "fig3_persistence.png")
    plt.close(fig)


def backtest():
    # 2020-2024 historical backtest: 156 labeled weeks, 13 onsets, 99 low weeks.
    rows = [
        ("Persistence", 0, 12),
        ("Tuned LightGBM", 2, 23),
        ("LightGBM, thresholded", 6, 53),
        ("CatBoost @ 0.35 (selected)", 6, 33),
        ("TabFM", 0, 9),
        ("TabFM, thresholded (same point)", 6, 33),
        ("TabFM + LightGBM", 1, 14),
        ("TabFM + LightGBM, thresholded", 7, 44),
    ]
    offsets = {
        "Persistence": (6, -12), "Tuned LightGBM": (6, 6), "LightGBM, thresholded": (-6, 8),
        "CatBoost @ 0.35 (selected)": (-10, 12), "TabFM": (6, 6), "TabFM, thresholded (same point)": (8, -14),
        "TabFM + LightGBM": (6, 6), "TabFM + LightGBM, thresholded": (-8, 8),
    }
    fig, ax = plt.subplots(figsize=(8, 4.6))
    rows.sort(key=lambda r: "selected" in r[0])
    for name, caught, fa in rows:
        selected = "selected" in name
        ax.scatter(fa, caught, s=90 if selected else 60, zorder=3,
                   color=HIGHLIGHT if selected else "#257de0", edgecolor="white", linewidth=2)
        dx, dy = offsets[name]
        ax.annotate(name, (fa, caught), xytext=(dx, dy), textcoords="offset points",
                    fontsize=8.5, ha="left" if dx > 0 else "right",
                    fontweight="bold" if selected else "normal")
    ax.set_xlabel("False alarms (low weeks flagged elevated or severe, out of 99)")
    ax.set_ylabel("Onsets caught (out of 13)")
    ax.set_xlim(0, 60)
    ax.set_ylim(-0.8, 8.5)
    ax.text(1, 8.0, "Better: up and to the left", fontsize=8.5, color=TEXT_2)
    title(ax, "Early warning trades false alarms for caught onsets",
          "Historical backtest 2020–2024, 156 labeled weeks, 4-week gap before each fold")
    fig.savefig(OUT / "fig4_backtest_tradeoff.png")
    plt.close(fig)


def importance():
    gain = {
        "last_log_cells": 59.69, "weeks_since_bloom": 12.27, "season_cos": 7.04,
        "last_log_cells_chg1": 6.53, "season_sin": 4.92, "class_run_weeks": 3.12,
        "last_class_prev": 2.80, "n_habsos_samples": 2.38, "pos_weeks_12wk": 1.01,
        "class_max_4wk": 0.24, "last_class": 0.0, "weeks_since_obs": 0.0,
    }
    names = list(gain)[::-1]
    vals = [gain[n] for n in names]
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.barh(names, vals, color="#257de0", height=0.6)
    for n, v in zip(names, vals):
        if v >= 2:
            ax.text(v + 0.8, n, f"{v:.1f}%", va="center", fontsize=8.5, color=TEXT)
    ax.set_xlabel("Share of total gain (%)")
    ax.grid(axis="y", visible=False)
    title(ax, "The latest cell count drives the forecast",
          "Final tuned LightGBM, fit on 2015–2024, gain importance of the 12 core features")
    fig.savefig(OUT / "fig5_feature_importance.png")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(TABLE)
    train = df[(df["split"] == "train") & df["y_class"].notna()]
    labels_by_year(df)
    seasonality(train)
    persistence(train)
    backtest()
    importance()
    print(f"Wrote 5 figures to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
