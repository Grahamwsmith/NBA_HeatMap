"""NBA half-court drawing utilities for Matplotlib.

Produces a polished, minimalist court overlay styled after premium
analytics sites (dark background, muted low-opacity lines, no chart
junk).
"""

from __future__ import annotations

from typing import Optional

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure


# ---------------------------------------------------------------------------
# Court geometry (feet) — mirrors the R constants
# ---------------------------------------------------------------------------
WIDTH = 50
HEIGHT = 94 / 2  # half-court
KEY_HEIGHT = 19
INNER_KEY_WIDTH = 12
OUTER_KEY_WIDTH = 16
BACKBOARD_WIDTH = 6
BACKBOARD_OFFSET = 4
NECK_LENGTH = 0.5
HOOP_RADIUS = 0.75
HOOP_CENTER_Y = BACKBOARD_OFFSET + NECK_LENGTH + HOOP_RADIUS
THREE_POINT_RADIUS = 23.75
THREE_POINT_SIDE_RADIUS = 22
THREE_POINT_SIDE_HEIGHT = 14


# ---------------------------------------------------------------------------
# Theme presets
# ---------------------------------------------------------------------------

THEMES = {
    "dark": {
        "court_color": "#1e1e1e",
        "line_color": "#555555",
        "line_alpha": 0.45,
        "bg_color": "#1e1e1e",
    },
    "ppt": {
        "court_color": "#1e1e1e",
        "line_color": "#AAAAAA",
        "line_alpha": 0.35,
        "bg_color": "#1e1e1e",
    },
    "light": {
        "court_color": "#F5F5F5",
        "line_color": "#999999",
        "line_alpha": 0.5,
        "bg_color": "#FFFFFF",
    },
}

# ---------------------------------------------------------------------------
# Typography
# ---------------------------------------------------------------------------

_FONT_FAMILY = ["Inter", "Roboto", "Helvetica Neue", "Helvetica",
                "Arial", "sans-serif"]


def apply_premium_rc() -> None:
    """Set matplotlib rcParams for a clean, modern look."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": _FONT_FAMILY,
        "font.size": 10,
        "axes.titleweight": "bold",
        "axes.titlesize": 13,
        "axes.labelsize": 10,
        "figure.titleweight": "bold",
        "figure.titlesize": 16,
    })


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def draw_court(
    ax: Optional[Axes] = None,
    theme: str = "ppt",
    line_width: float = 0.8,
) -> Axes:
    """Draw an NBA half-court on *ax* and return it.

    Lines are rendered at low opacity to provide spatial context without
    distracting from the data layer.
    """
    t = THEMES.get(theme, THEMES["ppt"])
    lc = t["line_color"]
    la = t.get("line_alpha", 0.35)

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 6.5))
    else:
        fig = ax.figure

    fig.set_facecolor(t["bg_color"])
    ax.set_facecolor(t["court_color"])

    kw = dict(color=lc, lw=line_width, alpha=la, zorder=1)

    # --- perimeter ---------------------------------------------------------
    ax.plot(
        [-WIDTH / 2, -WIDTH / 2, WIDTH / 2, WIDTH / 2, -WIDTH / 2],
        [0, HEIGHT, HEIGHT, 0, 0],
        **kw,
    )

    # --- paint / key -------------------------------------------------------
    ax.plot(
        [
            -OUTER_KEY_WIDTH / 2, -OUTER_KEY_WIDTH / 2,
            OUTER_KEY_WIDTH / 2, OUTER_KEY_WIDTH / 2,
        ],
        [0, KEY_HEIGHT, KEY_HEIGHT, 0],
        **kw,
    )

    # --- backboard & neck --------------------------------------------------
    ax.plot(
        [-BACKBOARD_WIDTH / 2, BACKBOARD_WIDTH / 2],
        [BACKBOARD_OFFSET, BACKBOARD_OFFSET],
        **kw,
    )
    ax.plot([0, 0], [BACKBOARD_OFFSET, BACKBOARD_OFFSET + NECK_LENGTH], **kw)

    # --- hoop --------------------------------------------------------------
    hoop = patches.Circle(
        (0, HOOP_CENTER_Y), HOOP_RADIUS,
        fill=False, edgecolor=lc, lw=line_width, alpha=la, zorder=1,
    )
    ax.add_patch(hoop)

    # --- restricted area ---------------------------------------------------
    restricted = patches.Arc(
        (0, HOOP_CENTER_Y), 8, 8,
        theta1=0, theta2=180,
        color=lc, lw=line_width, alpha=la, zorder=1,
    )
    ax.add_patch(restricted)

    # --- foul circle (top half solid, bottom half dashed) ------------------
    foul_top = patches.Arc(
        (0, KEY_HEIGHT), INNER_KEY_WIDTH, INNER_KEY_WIDTH,
        theta1=0, theta2=180,
        color=lc, lw=line_width, alpha=la, zorder=1,
    )
    foul_bottom = patches.Arc(
        (0, KEY_HEIGHT), INNER_KEY_WIDTH, INNER_KEY_WIDTH,
        theta1=180, theta2=360,
        color=lc, lw=line_width, alpha=la, linestyle="dashed", zorder=1,
    )
    ax.add_patch(foul_top)
    ax.add_patch(foul_bottom)

    # --- three-point line --------------------------------------------------
    ax.plot(
        [-THREE_POINT_SIDE_RADIUS, -THREE_POINT_SIDE_RADIUS],
        [0, THREE_POINT_SIDE_HEIGHT],
        **kw,
    )
    ax.plot(
        [THREE_POINT_SIDE_RADIUS, THREE_POINT_SIDE_RADIUS],
        [0, THREE_POINT_SIDE_HEIGHT],
        **kw,
    )

    three_arc = patches.Arc(
        (0, HOOP_CENTER_Y),
        THREE_POINT_RADIUS * 2, THREE_POINT_RADIUS * 2,
        theta1=np.degrees(np.arccos(THREE_POINT_SIDE_RADIUS / THREE_POINT_RADIUS)),
        theta2=180 - np.degrees(np.arccos(THREE_POINT_SIDE_RADIUS / THREE_POINT_RADIUS)),
        color=lc, lw=line_width, alpha=la, zorder=1,
    )
    ax.add_patch(three_arc)

    # --- remove all chart junk ---------------------------------------------
    ax.set_xlim(-25, 25)
    ax.set_ylim(0, 45)
    ax.set_aspect("equal")
    ax.axis("off")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)

    return ax


def create_court_figure(
    nrows: int = 1,
    ncols: int = 1,
    theme: str = "ppt",
    figsize: Optional[tuple] = None,
) -> tuple[Figure, list[Axes]]:
    """Create a multi-panel figure with courts pre-drawn.

    Automatically applies premium typography settings.
    """
    apply_premium_rc()

    if figsize is None:
        figsize = (6 * ncols, 6.5 * nrows)

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)

    if nrows * ncols == 1:
        axes_flat = [axes]
    else:
        axes_flat = list(np.array(axes).flat)

    for ax in axes_flat:
        draw_court(ax=ax, theme=theme)

    return fig, axes_flat
