"""Plot helpers for the gradient-descent optional lab."""

import matplotlib.pyplot as plt
import numpy as np

from lab_utils_common import sigmoid, plt_tumor_data


def _cost_1d(x, y, w, b):
    predictions = np.clip(sigmoid(w * x + b), 1e-12, 1 - 1e-12)
    return np.mean(-y * np.log(predictions) - (1 - y) * np.log(1 - predictions))


def plt_prob(ax, w, b):
    """Draw probability contours for a two-feature logistic model."""
    x0 = np.linspace(0, 4, 80)
    x1 = np.linspace(0, 4, 80)
    X0, X1 = np.meshgrid(x0, x1)
    Z = sigmoid(w[0] * X0 + w[1] * X1 + b)

    contour = ax.contourf(X0, X1, Z, levels=np.linspace(0, 1, 11), cmap="RdBu_r", alpha=0.35)
    ax.contour(X0, X1, Z, levels=[0.5], colors="black", linewidths=1)
    return contour


class plt_quad_logistic:
    """Static cost-surface view for a one-feature logistic model."""

    def __init__(self, x_train, y_train, w_range, b_range):
        self.x_train = np.asarray(x_train, dtype=float)
        self.y_train = np.asarray(y_train, dtype=float)
        self.w_range = np.asarray(w_range, dtype=float)
        self.b_range = np.asarray(b_range, dtype=float)
        self.fig, self.ax = plt.subplots(1, 2, figsize=(9, 3.5))
        self._plot_data()
        self._plot_cost_surface()
        plt.tight_layout()
        plt.show()

    def _plot_data(self):
        plt_tumor_data(self.x_train, self.y_train, self.ax[0])
        self.ax[0].set_title("Training data")

    def _plot_cost_surface(self):
        w_values = np.linspace(np.min(self.w_range), np.max(self.w_range), 80)
        b_values = np.linspace(np.min(self.b_range), np.max(self.b_range), 80)
        W, B = np.meshgrid(w_values, b_values)
        costs = np.empty_like(W)

        for i in range(W.shape[0]):
            for j in range(W.shape[1]):
                costs[i, j] = _cost_1d(self.x_train, self.y_train, W[i, j], B[i, j])

        self.ax[1].contour(W, B, costs, levels=20)
        self.ax[1].set_xlabel("w")
        self.ax[1].set_ylabel("b")
        self.ax[1].set_title("Logistic cost contours")
