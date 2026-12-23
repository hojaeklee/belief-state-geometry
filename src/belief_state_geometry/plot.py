"""Drawing belief states in the probability simplex."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Corners of the simplex: H_0 top, H_1 bottom-right, H_2 bottom-left.
VERTICES = np.array([[0.5, np.sqrt(3) / 2], [1.0, 0.0], [0.0, 0.0]])


def plot_simplex(
    beliefs: np.ndarray, path: str | Path, colors: np.ndarray | None = None
) -> None:
    r"""Scatter three-state beliefs in the simplex and save the figure to `path`.

    Each point is coloured RGB $= (\eta_2, \eta_1, \eta_0)$ of the belief in `colors`,
    which defaults to `beliefs`. Points are drawn where they are, even outside the
    simplex; only their colour is clipped.
    """
    points = beliefs @ VERTICES
    colors = np.clip((beliefs if colors is None else colors)[:, ::-1], 0.0, 1.0)
    fig, ax = plt.subplots(figsize=(6, 5.4))
    ax.fill(*VERTICES.T, facecolor="none", edgecolor="0.6", linewidth=0.8)
    ax.scatter(*points.T, c=colors, s=0.5, linewidths=0)
    for k, (vx, vy) in enumerate(VERTICES):
        ax.annotate(
            f"$H_{k}$",
            (vx, vy),
            xytext=(0, 8) if k == 0 else (8 if k == 1 else -8, -12),
            textcoords="offset points",
            ha="center",
        )
    ax.set_aspect("equal")
    ax.axis("off")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
