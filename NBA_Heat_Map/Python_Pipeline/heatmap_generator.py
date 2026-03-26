"""Hexbin shot-volume heatmap generator -- premium craftedNBA aesthetic.

Bins shots into hexagonal cells and colours them by shooting frequency.
Supports dynamic team-specific color palettes, polished dark-mode styling,
and both static (Matplotlib) and interactive (Plotly) outputs.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.collections import PolyCollection
from matplotlib.figure import Figure

from court import HOOP_CENTER_Y, create_court_figure, draw_court
from nba_data_fetch import ShotData
from team_colors import get_team_colors

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class HeatmapConfig:
    """Tuneable parameters for the hex-bin heatmap."""

    gridsize: int = 25
    """Number of hex columns across the x-axis.  ~1.5 ft per hex on
    a 50 ft wide court when set to ~33; lower values = larger hexes."""

    min_shots: int = 3
    """Minimum shots in a bin to be displayed."""

    extent: tuple = (-25, 25, 0, 45)
    """(xmin, xmax, ymin, ymax) for the hex grid."""

    # --- Default color ramp (overridden by team palette) -------------------
    cmap_low: str = "#2166AC"
    cmap_mid: str = "#FFFFFF"
    cmap_high: str = "#B2182B"

    # --- Team color override -----------------------------------------------
    team_abbr: Optional[str] = None
    """If set, derive cmap_low / cmap_high from team colors."""

    theme: str = "ppt"
    """Court theme name (see ``court.THEMES``)."""

    max_marker_size: float = 250
    """Largest scatter marker (used for the highest-volume bin)."""

    min_marker_size: float = 15
    """Smallest scatter marker."""

    # --- Premium styling ---------------------------------------------------
    hex_edge_color: str = "white"
    """Thin stroke around each hex dot for visual separation."""

    hex_edge_width: float = 0.2
    """Stroke width for hex edges."""

    hex_alpha: float = 0.88
    """Base opacity for hex bins."""

    low_volume_alpha: float = 0.25
    """Reduced opacity for bins with few shots (< 2x min_shots)."""

    low_volume_threshold_factor: float = 2.0
    """Bins with shots < min_shots * this factor get reduced opacity."""

    def __post_init__(self) -> None:
        """Apply team color palette if team_abbr is set."""
        if self.team_abbr:
            colors = get_team_colors(self.team_abbr)
            self.cmap_high = colors["primary"]
            self.cmap_low = colors["secondary"]
            self.cmap_mid = colors["secondary"]  # gradient: secondary → primary


def config_with_team(
    base: HeatmapConfig,
    team_abbr: Optional[str],
) -> HeatmapConfig:
    """Return a copy of *base* with team palette applied (if given)."""
    if not team_abbr:
        return base
    colors = get_team_colors(team_abbr)
    return HeatmapConfig(
        gridsize=base.gridsize,
        min_shots=base.min_shots,
        extent=base.extent,
        cmap_low=colors["secondary"],
        cmap_mid="#FFFFFF",
        cmap_high=colors["primary"],
        team_abbr=team_abbr,
        theme=base.theme,
        max_marker_size=base.max_marker_size,
        min_marker_size=base.min_marker_size,
        hex_edge_color=base.hex_edge_color,
        hex_edge_width=base.hex_edge_width,
        hex_alpha=base.hex_alpha,
        low_volume_alpha=base.low_volume_alpha,
        low_volume_threshold_factor=base.low_volume_threshold_factor,
    )


# ---------------------------------------------------------------------------
# Hex-bin computation
# ---------------------------------------------------------------------------

def _assign_hex_bins(df: pd.DataFrame, config: HeatmapConfig):
    """Assign each shot to a hex-bin centre. Returns (df_with_hex_cols, offsets)."""
    fig_tmp, ax_tmp = plt.subplots()
    hb = ax_tmp.hexbin(
        df["x"], df["y"],
        gridsize=config.gridsize,
        extent=config.extent,
        mincnt=0,
    )
    offsets = hb.get_offsets()  # (N_bins, 2)
    plt.close(fig_tmp)

    from scipy.spatial import cKDTree
    tree = cKDTree(offsets)
    _, bin_idx = tree.query(df[["x", "y"]].values)
    df = df.copy()
    df["hex_id"] = bin_idx
    df["hex_x"] = offsets[bin_idx, 0]
    df["hex_y"] = offsets[bin_idx, 1]
    return df, offsets


def compute_league_avg(
    league_data: ShotData,
    config: HeatmapConfig = HeatmapConfig(),
) -> pd.DataFrame:
    """Compute league-average FG% per hex zone.

    Returns
    -------
    pd.DataFrame
        Columns: ``hex_id, hex_x, hex_y, league_fg_pct``.
    """
    df, _ = _assign_hex_bins(league_data.df, config)
    grouped = (
        df.groupby(["hex_id", "hex_x", "hex_y"])
        .agg(total_shots=("is_made", "size"), makes=("is_made", "sum"))
        .reset_index()
    )
    # Only keep zones with a reasonable sample
    grouped = grouped[grouped["total_shots"] >= config.min_shots].copy()
    grouped["league_fg_pct"] = grouped["makes"] / grouped["total_shots"]
    return grouped[["hex_id", "hex_x", "hex_y", "league_fg_pct"]]


def compute_hex_stats(
    shot_data: ShotData,
    config: HeatmapConfig = HeatmapConfig(),
    group_col: Optional[str] = None,
    league_avg: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Assign shots to hex bins and compute volume / accuracy statistics.

    Parameters
    ----------
    shot_data : ShotData
        Normalised shot data.
    config : HeatmapConfig
        Grid and filtering parameters.
    group_col : str, optional
        Column to facet by (e.g. ``"player_name"`` or ``"season"``).
    league_avg : pd.DataFrame, optional
        Output of ``compute_league_avg()``.  When provided, an extra
        ``fg_pct_vs_avg`` column is added (player FG% minus league avg).

    Returns
    -------
    pd.DataFrame
        One row per (group, hex_bin) with columns:
        ``hex_x, hex_y, total_shots, makes, misses, fg_pct``
        and optionally ``league_fg_pct, fg_pct_vs_avg``.
    """
    df, offsets = _assign_hex_bins(shot_data.df, config)

    # --- per-group stats ---------------------------------------------------
    if group_col is None:
        df["_group"] = "all"
        group_col_internal = "_group"
    else:
        group_col_internal = group_col

    grouped = (
        df.groupby([group_col_internal, "hex_id", "hex_x", "hex_y"])
        .agg(
            total_shots=("is_made", "size"),
            makes=("is_made", "sum"),
        )
        .reset_index()
    )
    grouped["misses"] = grouped["total_shots"] - grouped["makes"]
    grouped["fg_pct"] = grouped["makes"] / grouped["total_shots"]

    # Apply minimum-shot filter
    grouped = grouped[grouped["total_shots"] >= config.min_shots].copy()

    # --- Merge league averages if provided ---------------------------------
    if league_avg is not None:
        grouped = grouped.merge(
            league_avg[["hex_id", "league_fg_pct"]],
            on="hex_id", how="left",
        )
        # For zones without league data, assume 0 diff
        grouped["league_fg_pct"] = grouped["league_fg_pct"].fillna(grouped["fg_pct"])
        grouped["fg_pct_vs_avg"] = grouped["fg_pct"] - grouped["league_fg_pct"]

    if group_col is None:
        grouped.drop(columns="_group", inplace=True)

    return grouped


# ---------------------------------------------------------------------------
# Static Matplotlib renderer
# ---------------------------------------------------------------------------

def plot_hexbin_heatmap(
    hex_stats: pd.DataFrame,
    config: HeatmapConfig = HeatmapConfig(),
    group_col: Optional[str] = None,
    title: str = "Shot Chart",
    subtitle: str = "",
    team_display: Optional[str] = None,
    team_color: Optional[str] = None,
) -> Figure:
    """Render a hex-bin heatmap.

    * **Dot size** encodes shot volume (bigger = more shots).
    * **Dot colour** encodes FG% vs league average (diverging palette).
    """
    has_vs_avg = "fg_pct_vs_avg" in hex_stats.columns
    color_col = "fg_pct_vs_avg" if has_vs_avg else "fg_pct"

    if has_vs_avg:
        # Diverging: secondary (below avg) → white (avg) → primary (above avg)
        cmap = _make_diverging_cmap(config)
        abs_max = max(abs(hex_stats[color_col].min()), abs(hex_stats[color_col].max()), 0.01)
        abs_max = min(abs_max, 0.10)  # cap at ±10% so outliers don't blow up the range
        norm = mcolors.TwoSlopeNorm(vcenter=0.0, vmin=-abs_max, vmax=abs_max)
    else:
        cmap = _make_sequential_cmap(config)
        fg_min = hex_stats[color_col].min() if len(hex_stats) else 0
        fg_max = hex_stats[color_col].max() if len(hex_stats) else 1
        fg_max = fg_max if fg_max > fg_min else fg_min + 0.01
        norm = mcolors.Normalize(vmin=fg_min, vmax=fg_max)

    if group_col and group_col in hex_stats.columns:
        groups = sorted(hex_stats[group_col].unique())
        ncols = min(len(groups), 2)
        nrows = int(np.ceil(len(groups) / ncols))
    else:
        groups = [None]
        ncols, nrows = 1, 1

    fig, axes = create_court_figure(nrows=nrows, ncols=ncols, theme=config.theme)

    for idx, grp in enumerate(groups):
        ax: Axes = axes[idx]
        if grp is not None:
            subset = hex_stats[hex_stats[group_col] == grp]
            panel_title_color = "#1a1a1a" if config.theme == "light" else "white"
            ax.set_title(str(grp), color=panel_title_color, fontsize=13, fontweight="bold",
                         pad=8)
        else:
            subset = hex_stats

        if subset.empty:
            continue

        sizes = _scale_sizes(subset["total_shots"], config)
        alphas = _compute_alphas(subset["total_shots"], config)

        # Scatter with per-point alpha (matplotlib needs a loop for that)
        for i, (_, row) in enumerate(subset.iterrows()):
            ax.scatter(
                row["hex_x"], row["hex_y"],
                c=[row[color_col]],
                s=sizes[i],
                cmap=cmap, norm=norm,
                edgecolors=config.hex_edge_color,
                linewidths=config.hex_edge_width,
                alpha=float(alphas[i]), zorder=3,
            )

    # Hide unused axes
    for idx in range(len(groups), len(axes)):
        axes[idx].set_visible(False)

    # --- Polished horizontal colour bar ------------------------------------
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(
        sm,
        ax=axes[:len(groups)],
        orientation="horizontal",
        fraction=0.035, pad=0.06, shrink=0.5,
        aspect=30,
    )
    cbar.outline.set_visible(False)
    tick_color = "#444444" if config.theme == "light" else "#CCCCCC"
    label_color = "#666666" if config.theme == "light" else "#AAAAAA"
    if has_vs_avg:
        cbar.set_ticks([-abs_max, 0, abs_max])
        cbar.set_ticklabels([f"{-abs_max:+.0%}", "Avg", f"{+abs_max:+.0%}"])
        fig.text(0.5, 0.015, "Colour = FG% vs League Avg  \u00b7  Dot size = Shot Volume",
                 ha="center", fontsize=12, color=label_color)
    else:
        fg_min_v = hex_stats[color_col].min() if len(hex_stats) else 0
        fg_max_v = hex_stats[color_col].max() if len(hex_stats) else 1
        cbar.set_ticks([fg_min_v, fg_max_v])
        cbar.set_ticklabels([f"{fg_min_v:.0%}", f"{fg_max_v:.0%}"])
        fig.text(0.5, 0.015, "Colour = FG%  \u00b7  Dot size = Shot Volume",
                 ha="center", fontsize=12, color=label_color)
    cbar.ax.tick_params(colors=tick_color, labelsize=12, length=0)

    # --- Title & subtitle (top centre) ------------------------------------
    title_color = team_color if team_color else ("#1a1a1a" if config.theme == "light" else "white")
    sub_color = "#666666" if config.theme == "light" else "#888888"
    fig.suptitle(title, color=title_color, fontsize=23, fontweight="bold", fontfamily="serif", y=0.97)
    if subtitle:
        fig.text(0.5, 0.88, subtitle, ha="center", color=sub_color,
                 fontsize=14, fontstyle="italic", fontfamily="serif")

    # --- Team name on the right side (vertical, centered) -----------------
    if team_display and team_color:
        fig.text(0.97, 0.5, team_display, ha="center", va="center",
                 color=team_color, fontsize=24, fontweight="bold", fontfamily="serif",
                 rotation=270, alpha=0.9)

    fig.tight_layout(rect=[0, 0.06, 0.94, 0.92])
    return fig


# ---------------------------------------------------------------------------
# Interactive Plotly renderer
# ---------------------------------------------------------------------------

def plot_hexbin_interactive(
    hex_stats: pd.DataFrame,
    config: HeatmapConfig = HeatmapConfig(),
    group_col: Optional[str] = None,
    title: str = "Shot Chart",
    team_display: Optional[str] = None,
    team_color: Optional[str] = None,
):
    """Return a Plotly figure with premium dark styling and hover tooltips.

    Dot size = shot volume.  Dot colour = FG% vs league avg (if available).
    Tooltip displays: Total Shots, Makes, Misses, FG%, vs Avg.
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    if group_col and group_col in hex_stats.columns:
        groups = sorted(hex_stats[group_col].unique())
    else:
        groups = [None]
        hex_stats = hex_stats.copy()
        hex_stats["_all"] = "all"
        group_col = "_all"

    ncols = min(len(groups), 2)
    nrows = int(np.ceil(len(groups) / ncols))

    fig = make_subplots(
        rows=nrows, cols=ncols,
        subplot_titles=[str(g) for g in groups] if groups[0] is not None else None,
        horizontal_spacing=0.05, vertical_spacing=0.08,
    )

    has_vs_avg = "fg_pct_vs_avg" in hex_stats.columns
    color_col = "fg_pct_vs_avg" if has_vs_avg else "fg_pct"

    if has_vs_avg:
        abs_max = max(abs(hex_stats[color_col].min()), abs(hex_stats[color_col].max()), 0.01)
        abs_max = min(abs_max, 0.10)  # cap at ±10% so outliers don't blow up the range
        c_min, c_max = -abs_max, abs_max
        colorscale = [
            [0, config.cmap_low],    # below avg = secondary
            [0.5, "#FFFFFF"],         # league avg = white
            [1, config.cmap_high],    # above avg = primary
        ]
    else:
        fg_min = hex_stats[color_col].min() if len(hex_stats) else 0
        fg_max = hex_stats[color_col].max() if len(hex_stats) else 1
        fg_max = fg_max if fg_max > fg_min else fg_min + 0.01
        c_min, c_max = fg_min, fg_max
        colorscale = [
            [0, config.cmap_mid],
            [1, config.cmap_high],
        ]

    is_light = config.theme == "light"
    cbar_text_color = "#444444" if is_light else "#CCCCCC"

    for idx, grp in enumerate(groups):
        row = idx // ncols + 1
        col = idx % ncols + 1
        subset = hex_stats[hex_stats[group_col] == grp] if grp is not None else hex_stats

        # Per-point opacity for low-volume filtering
        low_thresh = config.min_shots * config.low_volume_threshold_factor
        opacities = np.where(
            subset["total_shots"].values < low_thresh,
            config.low_volume_alpha,
            config.hex_alpha,
        )

        hover = []
        for r in subset.itertuples():
            h = (f"Shots: {r.total_shots}<br>"
                 f"Makes: {r.makes}<br>"
                 f"Misses: {r.misses}<br>"
                 f"FG%: {r.fg_pct:.1%}")
            if has_vs_avg:
                h += f"<br>vs Avg: {r.fg_pct_vs_avg:+.1%}"
            hover.append(h)

        sizes = _scale_sizes(subset["total_shots"], config)
        sizes_px = np.sqrt(sizes) * 1.5

        fig.add_trace(
            go.Scatter(
                x=subset["hex_x"],
                y=subset["hex_y"],
                mode="markers",
                marker=dict(
                    size=sizes_px,
                    color=subset[color_col],
                    colorscale=colorscale,
                    cmin=c_min,
                    cmax=c_max,
                    opacity=opacities.tolist(),
                    line=dict(
                        width=0.5,
                        color="rgba(255,255,255,0.3)",
                    ),
                    colorbar=dict(
                        title=dict(
                            text="FG% vs Avg" if has_vs_avg else "FG%",
                            font=dict(color=cbar_text_color, size=11),
                        ),
                        tickfont=dict(color=cbar_text_color, size=9),
                        tickvals=([c_min, 0, c_max] if has_vs_avg
                                  else [c_min, (c_min + c_max) / 2, c_max]),
                        ticktext=([f"{c_min:+.0%}", "Avg", f"{c_max:+.0%}"]
                                  if has_vs_avg else [f"{c_min:.0%}", f"{(c_min + c_max) / 2:.0%}", f"{c_max:.0%}"]),
                        outlinewidth=0,
                        len=0.6,
                        thickness=12,
                    ) if idx == 0 else None,
                ),
                text=hover,
                hoverinfo="text",
                showlegend=False,
            ),
            row=row, col=col,
        )

    _font_stack = "Inter, Roboto, Helvetica, Arial, sans-serif"
    bg_color = "#FFFFFF" if is_light else "#1e1e1e"
    text_color = "#1a1a1a" if is_light else "white"

    fig.update_layout(
        title=dict(
            text=title,
            font=dict(color=text_color, size=16, family=_font_stack),
        ),
        paper_bgcolor=bg_color,
        plot_bgcolor="#F5F5F5" if is_light else "#1e1e1e",
        font=dict(color=text_color, family=_font_stack),
        height=450 * nrows,
        width=500 * ncols,
    )

    # Update subplot title styling
    for annotation in fig.layout.annotations:
        annotation.update(font=dict(
            color=text_color, size=13, family=_font_stack,
        ))

    # Team name on the right side (vertical annotation)
    if team_display and team_color:
        fig.add_annotation(
            text=f'<b>{team_display}</b>',
            xref="paper", yref="paper",
            x=1.02, y=0.5,
            showarrow=False,
            textangle=90,
            font=dict(color=team_color, size=20, family=_font_stack),
            opacity=0.9,
        )

    # Lock aspect ratio per subplot & remove all axes
    for i in range(1, nrows * ncols + 1):
        xref = "x" if i == 1 else f"x{i}"
        fig.update_xaxes(
            range=[-25, 25], showgrid=False, zeroline=False,
            visible=False, row=(i - 1) // ncols + 1, col=(i - 1) % ncols + 1,
        )
        fig.update_yaxes(
            range=[0, 45], showgrid=False, zeroline=False,
            visible=False, scaleanchor=xref,
            row=(i - 1) // ncols + 1, col=(i - 1) % ncols + 1,
        )

    return fig


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _make_sequential_cmap(config: HeatmapConfig):
    """Build a sequential LinearSegmentedColormap from secondary to primary."""
    return mcolors.LinearSegmentedColormap.from_list(
        "shot_volume",
        [config.cmap_mid, config.cmap_high],
        N=256,
    )


def _make_diverging_cmap(config: HeatmapConfig):
    """Build a diverging cmap: secondary (cold) → white (avg) → primary (hot)."""
    return mcolors.LinearSegmentedColormap.from_list(
        "fg_vs_avg",
        [config.cmap_low, "#FFFFFF", config.cmap_high],
        N=256,
    )


def _scale_sizes(
    shot_counts: pd.Series,
    config: HeatmapConfig,
) -> np.ndarray:
    """Map shot volume to marker sizes (linear scale)."""
    counts = shot_counts.values  # convert to numpy to avoid index issues
    lo, hi = counts.min(), counts.max()
    if hi == lo:
        return np.full(len(counts), (config.min_marker_size + config.max_marker_size) / 2)
    frac = (counts - lo) / (hi - lo)
    return config.min_marker_size + frac * (config.max_marker_size - config.min_marker_size)


def _compute_alphas(
    shot_counts: pd.Series,
    config: HeatmapConfig,
) -> np.ndarray:
    """Return per-bin alpha values, reducing opacity for low-volume bins."""
    counts = shot_counts.values  # convert to numpy to avoid index issues
    threshold = config.min_shots * config.low_volume_threshold_factor
    return np.where(
        counts < threshold,
        config.low_volume_alpha,
        config.hex_alpha,
    )
