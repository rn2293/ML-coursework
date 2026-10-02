"""
Utility functions used by the Course 1 Week 3 optional labs.

The original Coursera labs ship these helpers beside the notebooks.  This
local copy keeps the notebooks runnable when only the notebook files and
images were copied into the workspace.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


STYLE_PATH = Path(__file__).with_name("deeplearning.mplstyle")
if STYLE_PATH.exists():
    plt.style.use(STYLE_PATH)

dlblue = "#0096ff"
dlorange = "#FF9300"
dldarkred = "#C00000"
dlmagenta = "#FF40FF"
dlpurple = "#7030A0"
dlcolors = [dlblue, dlorange, dldarkred, dlmagenta, dlpurple]
dlc = {
    "dlblue": dlblue,
    "dlorange": dlorange,
    "dldarkred": dldarkred,
    "dlmagenta": dlmagenta,
    "dlpurple": dlpurple,
}


def sigmoid(z):
    """Return the logistic sigmoid for a scalar or NumPy array."""
    z = np.asarray(z)
    return 1 / (1 + np.exp(-z))


def _flat_labels(y):
    return np.asarray(y).reshape(-1)


def plot_data(X, y, ax, pos_label="y=1", neg_label="y=0"):
    """Plot two-feature binary-classification data on ``ax``."""
    X = np.asarray(X)
    y = _flat_labels(y)
    pos = y == 1
    neg = y == 0

    ax.scatter(
        X[pos, 0],
        X[pos, 1],
        marker="x",
        s=80,
        c="red",
        label=pos_label,
    )
    ax.scatter(
        X[neg, 0],
        X[neg, 1],
        marker="o",
        s=100,
        label=neg_label,
        facecolors="none",
        edgecolors=dlblue,
        lw=3,
    )


def draw_vthresh(ax, x):
    """Draw a vertical threshold line at ``x``."""
    ax.axvline(float(x), color=dldarkred, linestyle="--", linewidth=2)


def plt_tumor_data(x, y, ax):
    """Plot a one-feature tumor classification example."""
    x = np.asarray(x).reshape(-1)
    y = _flat_labels(y)
    pos = y == 1
    neg = y == 0

    ax.scatter(x[pos], y[pos], marker="x", s=80, c="red", label="y=1")
    ax.scatter(
        x[neg],
        y[neg],
        marker="o",
        s=100,
        label="y=0",
        facecolors="none",
        edgecolors=dlblue,
        lw=3,
    )
    ax.set_ylim(-0.08, 1.1)
    ax.set_yticks([0, 1])
    ax.set_ylabel("y")
    ax.set_xlabel("x")
    ax.legend()


def compute_cost_logistic(X, y, w, b):
    """Compute average logistic loss for a binary classifier."""
    X = np.asarray(X)
    y = _flat_labels(y)
    w = np.asarray(w)

    z = X @ w + b
    f_wb = np.clip(sigmoid(z), 1e-15, 1 - 1e-15)
    return np.mean(-y * np.log(f_wb) - (1 - y) * np.log(1 - f_wb))
