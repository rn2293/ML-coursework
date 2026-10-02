"""Small plotting helper for the Week 3 add-a-point demonstrations."""

import matplotlib.pyplot as plt
import numpy as np

from lab_utils_common import dlblue, sigmoid


class plt_one_addpt_onclick:
    """Display a 1D classification demo and accept clicks when supported."""

    def __init__(self, x, y, w, b, logistic=True):
        self.x = np.asarray(x, dtype=float).reshape(-1)
        self.y = np.asarray(y, dtype=float).reshape(-1)
        self.w = np.asarray(w, dtype=float).reshape(-1)
        self.b = float(b)
        self.logistic = logistic
        self.fig, self.ax = plt.subplots(1, 1, figsize=(5, 3))
        self.cid = self.fig.canvas.mpl_connect("button_press_event", self._on_click)
        self._redraw()
        plt.show()

    def _predict(self, x_values):
        z = self.w[0] * x_values + self.b if self.w.size else self.b
        if self.logistic:
            return sigmoid(z)
        return z

    def _redraw(self):
        self.ax.clear()
        pos = self.y == 1
        neg = self.y == 0
        self.ax.scatter(self.x[pos], self.y[pos], marker="x", s=80, c="red", label="y=1")
        self.ax.scatter(
            self.x[neg],
            self.y[neg],
            marker="o",
            s=100,
            facecolors="none",
            edgecolors=dlblue,
            lw=3,
            label="y=0",
        )

        x_min = min(float(np.min(self.x)) - 0.5, -0.5)
        x_max = max(float(np.max(self.x)) + 0.5, 5.5)
        x_line = np.linspace(x_min, x_max, 200)
        self.ax.plot(x_line, self._predict(x_line), color="black", linewidth=2)
        self.ax.set_ylim(-0.15, 1.15)
        self.ax.set_xlabel("x")
        self.ax.set_ylabel("y")
        self.ax.legend(loc="best")
        self.fig.canvas.draw_idle()

    def _on_click(self, event):
        if event.inaxes is not self.ax or event.xdata is None or event.ydata is None:
            return

        new_y = 1.0 if event.ydata >= 0.5 else 0.0
        self.x = np.append(self.x, float(event.xdata))
        self.y = np.append(self.y, new_y)
        self._redraw()
