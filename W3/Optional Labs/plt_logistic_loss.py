"""Plotting helpers for the logistic-loss optional lab."""

import matplotlib.pyplot as plt
import numpy as np

from lab_utils_common import dlblue, dldarkred, dlorange, sigmoid


def _log_loss(f_wb, y):
    f_wb = np.clip(f_wb, 1e-12, 1 - 1e-12)
    return -y * np.log(f_wb) - (1 - y) * np.log(1 - f_wb)


def soup_bowl():
    """Show a convex bowl-shaped cost surface."""
    w = np.linspace(-2, 2, 60)
    b = np.linspace(-2, 2, 60)
    W, B = np.meshgrid(w, b)
    Z = W**2 + B**2

    fig = plt.figure(figsize=(6, 4))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(W, B, Z, cmap="viridis", alpha=0.85)
    ax.set_xlabel("w")
    ax.set_ylabel("b")
    ax.set_zlabel("J(w,b)")
    ax.set_title("Cost surface")
    plt.show()


def plt_simple_example(x_train, y_train):
    """Plot the 1D data with a representative logistic curve."""
    x_train = np.asarray(x_train, dtype=float)
    y_train = np.asarray(y_train, dtype=float)
    x_line = np.linspace(np.min(x_train) - 1, np.max(x_train) + 1, 300)

    fig, ax = plt.subplots(1, 1, figsize=(5, 3))
    ax.scatter(x_train[y_train == 1], y_train[y_train == 1], marker="x", s=80, c="red", label="y=1")
    ax.scatter(
        x_train[y_train == 0],
        y_train[y_train == 0],
        marker="o",
        s=100,
        facecolors="none",
        edgecolors=dlblue,
        lw=3,
        label="y=0",
    )
    ax.plot(x_line, sigmoid(2.0 * x_line - 5.0), color="black", label="logistic fit")
    ax.set_ylim(-0.1, 1.1)
    ax.set_xlabel("x")
    ax.set_ylabel(r"$f_{w,b}(x)$")
    ax.legend()
    plt.show()


def plt_logistic_squared_error(x_train, y_train):
    """Plot squared-error cost for logistic regression over both w and b."""
    x_train = np.asarray(x_train, dtype=float).reshape(-1)
    y_train = np.asarray(y_train, dtype=float).reshape(-1)
    w_values = np.linspace(-5, 12.5, 100)
    b_values = np.linspace(-20, 0, 100)
    W, B = np.meshgrid(w_values, b_values)

    # The last axis holds the training examples for each (w, b) pair.
    predictions = sigmoid(W[..., None] * x_train + B[..., None])
    cost = np.mean((predictions - y_train) ** 2, axis=-1) / 2

    fig = plt.figure(figsize=(14, 5))
    for position, azimuth in enumerate((-65, 35), start=1):
        # Two viewing angles make the uneven surface easier to see.
        ax = fig.add_subplot(1, 2, position, projection="3d")
        ax.plot_surface(W, B, cost, cmap="jet", linewidth=0, antialiased=True)
        ax.view_init(elev=25, azim=azimuth)
        ax.set_xlabel("w")
        ax.set_ylabel("b")
        ax.set_zlabel("Cost")
    fig.tight_layout(w_pad=8)


def plt_two_logistic_loss_curves():
    """Plot logistic loss for y=1 and y=0 as prediction confidence changes."""
    f = np.linspace(0.01, 0.99, 300)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, y, color in zip(axes, (1, 0), (dldarkred, dlblue)):
        ax.plot(f, _log_loss(f, y), color=color, linewidth=2.5)
        ax.set_title(f"Loss when y={y}")
        ax.set_xlabel(r"$f_{w,b}(x)$")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 5)
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel("loss")
    fig.tight_layout()
    plt.show()


class plt_logistic_cost:
    """Show logistic cost and its logarithm over both model parameters."""

    def __init__(self, x_train, y_train):
        self.x_train = np.asarray(x_train, dtype=float).reshape(-1)
        self.y_train = np.asarray(y_train, dtype=float).reshape(-1)
        self.fig = plt.figure(figsize=(14, 5))
        self.ax = [
            self.fig.add_subplot(1, 2, 1, projection="3d"),
            self.fig.add_subplot(1, 2, 2, projection="3d"),
        ]
        self._plot()
        plt.show()

    def _plot(self):
        w_values = np.linspace(-5, 12.5, 100)
        b_values = np.linspace(-20, 0, 100)
        W, B = np.meshgrid(w_values, b_values)
        predictions = sigmoid(W[..., None] * self.x_train + B[..., None])
        cost = np.mean(_log_loss(predictions, self.y_train), axis=-1)

        for ax, values, title in zip(
            self.ax,
            (cost, np.log(np.maximum(cost, 1e-12))),
            ("Logistic cost", "Log of logistic cost"),
        ):
            ax.plot_surface(W, B, values, cmap="viridis", linewidth=0)
            ax.set_xlabel("w")
            ax.set_ylabel("b")
            ax.set_zlabel("Cost" if title == "Logistic cost" else "log(Cost)")
            ax.set_title(title)
        self.fig.tight_layout(w_pad=8)
