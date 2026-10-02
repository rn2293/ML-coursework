"""Static fallback for the Week 3 overfitting demonstrations."""

import matplotlib.pyplot as plt
import numpy as np


try:
    from ipywidgets import Output
except ImportError:

    class Output:
        """Minimal stand-in so ``display(output)`` does not fail."""

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def clear_output(self, *args, **kwargs):
            return None

        def __repr__(self):
            return "Output()"


output = Output()


class overfit_example:
    """Draw static examples of underfit, fit, and overfit curves."""

    def __init__(self, regularize=False):
        self.regularize = regularize
        self.fig, self.ax = plt.subplots(1, 2, figsize=(9, 3.5))
        self._plot_regression_example()
        self._plot_classification_example()
        plt.tight_layout()
        plt.show()

    def _plot_regression_example(self):
        rng = np.random.default_rng(2)
        x = np.linspace(0, 1, 12)
        y = np.sin(2 * np.pi * x) + rng.normal(0, 0.18, size=x.shape)
        x_line = np.linspace(0, 1, 300)

        degree = 3 if self.regularize else 8
        coeffs = np.polyfit(x, y, degree)
        y_line = np.polyval(coeffs, x_line)

        self.ax[0].scatter(x, y, color="black", label="training data")
        self.ax[0].plot(x_line, y_line, color="red", label=f"degree {degree}")
        self.ax[0].plot(x_line, np.sin(2 * np.pi * x_line), color="gray", linestyle="--", label="target pattern")
        self.ax[0].set_title("Polynomial fit")
        self.ax[0].legend()

    def _plot_classification_example(self):
        x0 = np.array([0.5, 0.8, 1.0, 1.3, 1.7, 2.4, 2.9, 3.2, 3.5])
        x1 = np.array([3.1, 2.6, 3.3, 2.2, 2.8, 1.5, 1.2, 1.7, 0.9])
        y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1])

        neg = y == 0
        pos = y == 1
        self.ax[1].scatter(x0[pos], x1[pos], marker="x", s=80, c="red", label="y=1")
        self.ax[1].scatter(
            x0[neg],
            x1[neg],
            marker="o",
            s=100,
            facecolors="none",
            edgecolors="#0096ff",
            lw=3,
            label="y=0",
        )

        xs = np.linspace(0, 4, 200)
        if self.regularize:
            boundary = 3.7 - xs
        else:
            boundary = 2.3 + 0.7 * np.sin(4 * xs) - 0.35 * xs
        self.ax[1].plot(xs, boundary, color="black")
        self.ax[1].axis([0, 4, 0, 4])
        self.ax[1].set_xlabel(r"$x_0$")
        self.ax[1].set_ylabel(r"$x_1$")
        self.ax[1].set_title("Decision boundary")
        self.ax[1].legend()
