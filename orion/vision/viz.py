"""Qualitative visualisation for failure analysis (O2.6)."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def overlay_panel(
    images: list[np.ndarray],
    maps: list[np.ndarray],
    masks: list[np.ndarray],
    titles: list[str],
    out_path: str,
    vmin: float,
    vmax: float,
    boxes: list[list[dict]] | None = None,
) -> None:
    """Grid: row 1 = image + GT contour, row 2 = heat map overlay (+ boxes)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    n = len(images)
    if n == 0:
        return
    fig, axes = plt.subplots(2, n, figsize=(2.3 * n, 4.8), squeeze=False)
    for j in range(n):
        ax0, ax1 = axes[0, j], axes[1, j]
        ax0.imshow(images[j])
        if masks[j].any():
            ax0.contour(masks[j], levels=[0.5], colors="lime", linewidths=0.8)
        ax0.set_title(titles[j], fontsize=7)
        ax1.imshow(images[j])
        ax1.imshow(maps[j], cmap="jet", alpha=0.45, vmin=vmin, vmax=vmax)
        if boxes is not None:
            for b in boxes[j][:5]:
                x0, y0, x1, y1 = b["box"]
                ax1.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="white", lw=0.9))
        for ax in (ax0, ax1):
            ax.set_xticks([])
            ax.set_yticks([])
    axes[0, 0].set_ylabel("image + GT", fontsize=8)
    axes[1, 0].set_ylabel("anomaly map", fontsize=8)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
