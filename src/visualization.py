"""
Plots for the forecasting stage.

All functions save a PNG and return its path.
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from config import FIG_DIR

def _save(fig, name, output_dir = None):
    output_dir = FIG_DIR if output_dir is None else output_dir
    output_dir.mkdir(parents = True, exist_ok = True)
    path = output_dir / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi = 140)
    plt.close(fig)
    return path


def forecast_vs_actual(
    bp: pd.DataFrame,
    name = "forecast_vs_actual",
    levels = (0.5, 0.9),
    output_dir = None
):
    d = bp.copy()
    fig, ax = plt.subplots(figsize = (11, 4.5))
    med = np.exp(d["loc"] / 2) * 100

    for lv, a in zip(levels, (0.35, 0.18)):
        q = stats.t.ppf(0.5 + lv / 2, d["df"]) * d["scale"]
        ax.fill_between(
            d.index,
            np.exp((d["loc"] - q) / 2) * 100,
            np.exp((d["loc"] + q) / 2) * 100,
            color = "tab:blue",
            alpha = a,
            lw = 0,
            label = f"{int(lv * 100)}% predictive interval"
        )

    ax.plot(d.index, med, color = "tab:blue", lw = 1, label = "Bayes median forecast")
    ax.plot(d.index, np.exp(d["y"] / 2) * 100, color = "k", lw = 0.8, label = "Realized (forward)")
    ax.plot(d.index, d["iv"] * 100, color = "tab:red", lw = 0.8, alpha = 0.8, label = "Implied vol")

    ax.set_ylabel("annualized vol (%)")
    ax.set_ylim(0, min(100, float(np.max(np.exp(d["y"] / 2) * 100)) * 1.1))
    ax.legend(ncol = 5, fontsize = 8, loc = "upper right")
    ax.set_title("Forward realized vol: forecast vs outcome")

    return _save(fig, name, output_dir)


def calibration(bp: pd.DataFrame, name = "calibration", output_dir = None):
    d = bp.dropna(subset = ["y"])
    z = (d["y"] - d["loc"]) / d["scale"]
    pit = stats.t.cdf(z, d["df"])
    lv = np.linspace(0.05, 0.95, 19)
    cov = [(z.abs() <= stats.t.ppf(0.5 + l / 2, d["df"])).mean() for l in lv]

    fig, ax = plt.subplots(1, 2, figsize = (10, 4))
    ax[0].plot(lv, cov, "o-")
    ax[0].plot([0, 1], [0, 1], "k--", lw = 0.8)
    ax[0].set_xlabel("nominal central interval")
    ax[0].set_ylabel("empirical coverage")
    ax[0].set_title("Interval calibration")

    ax[1].hist(pit, bins = 20, density = True, color = "tab:blue", alpha = 0.7)
    ax[1].axhline(1, color = "k", ls = "--", lw = 0.8)
    ax[1].set_title("PIT histogram (flat = calibrated)")

    return _save(fig, name, output_dir)


def sweep_heatmap(
    df: pd.DataFrame,
    x: str,
    y: str,
    value: str = "sel_qlike",
    name = "sweep_heatmap",
    output_dir = None
):
    piv = df.pivot_table(index = y, columns = x, values = value, aggfunc = "mean")
    fig, ax = plt.subplots(figsize = (1.2 * piv.shape[1] + 3, 0.6 * piv.shape[0] + 2))
    im = ax.imshow(piv.values, aspect = "auto", cmap = "viridis_r")
    ax.set_xticks(range(piv.shape[1]))
    ax.set_xticklabels([str(c) for c in piv.columns], rotation = 30)
    ax.set_yticks(range(piv.shape[0]))
    ax.set_yticklabels([str(c) for c in piv.index])

    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, f"{piv.values[i, j]:.3f}", ha = "center", va = "center", color = "w", fontsize = 8)

    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(value)
    fig.colorbar(im)

    return _save(fig, name, output_dir)