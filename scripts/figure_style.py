"""House style of the paper figures: palette, publication rcParams and saving."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PALETTE = {"blue_main": "#0F4D92", "blue_secondary": "#3775BA", "green_1": "#DDF3DE", "green_2": "#AADCA9",
           "green_3": "#8BCF8B", "red_1": "#F6CFCB", "red_2": "#E9A6A1", "red_strong": "#B64342",
           "neutral": "#CFCECE", "gray_dark": "#4D4D4D", "highlight": "#FFD700", "teal": "#42949E", "violet": "#9A4D8E"}
P = PALETTE


def apply_publication_style(font_size: int = 16, axes_linewidth: float = 2.0) -> None:
    plt.rcParams.update({
        "font.family": ["Helvetica", "Arial", "DejaVu Sans", "sans-serif"],
        "font.size": font_size, "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": axes_linewidth, "legend.frameon": False, "svg.fonttype": "none", "pdf.fonttype": 42,
        "xtick.major.width": 1.5, "ytick.major.width": 1.5, "xtick.major.size": 6, "ytick.major.size": 6,
    })


def finalize(fig, out: Path, dpi: int = 300) -> None:
    fig.tight_layout(pad=2)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
