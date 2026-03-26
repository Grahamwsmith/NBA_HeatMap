"""CLI entry-point for the NBA hex-bin PPS heatmap pipeline.

Usage examples
--------------
# Team shot chart (all players, static PNG)
python -m Python_Pipeline.main --team-id 1610612762 --season 2022-23

# Single player, interactive HTML
python -m Python_Pipeline.main --player-id 203507 --season 2022-23 --interactive

# From a local CSV (e.g. OpenCV tracking output)
python -m Python_Pipeline.main --csv shots.csv
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .heatmap_generator import HeatmapConfig, compute_hex_stats, compute_league_avg, config_with_team, plot_hexbin_heatmap, plot_hexbin_interactive
from .nba_data_fetch import ShotData, fetch_league_shots, fetch_player_shots, fetch_team_shots, from_dataframe
from .team_colors import get_team_colors, team_abbr_from_id

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Generate NBA hex-bin PPS heatmaps.",
    )

    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--team-id", type=int, help="NBA team ID (e.g. 1610612762 for Utah Jazz)")
    src.add_argument("--player-id", type=int, help="NBA player ID")
    src.add_argument("--csv", type=str, help="Path to a CSV with shot data (for CV pipeline)")

    p.add_argument("--season", default="2022-23", help="Season string, e.g. '2022-23'")
    p.add_argument("--season-type", default="Regular Season",
                   choices=["Regular Season", "Playoffs"])
    p.add_argument("--players", nargs="*", default=None,
                   help="Filter to specific player names (space-separated)")
    p.add_argument("--facet", default=None,
                   choices=["player_name", "season", "team"],
                   help="Column to facet small-multiples by")
    p.add_argument("--min-shots", type=int, default=3,
                   help="Minimum shots per hex bin to display")
    p.add_argument("--gridsize", type=int, default=25,
                   help="Hex grid resolution (columns across x-axis)")
    p.add_argument("--team-abbr", default=None,
                   help="Team abbreviation for dynamic color palette (e.g. UTA, LAL, BOS). "
                        "Auto-detected from shot data when not provided.")
    p.add_argument("--interactive", action="store_true",
                   help="Output an interactive Plotly HTML instead of static PNG")
    p.add_argument("-o", "--output", default=None,
                   help="Output file path (default: heatmap.png or heatmap.html)")
    p.add_argument("--title", default="Shot Chart")
    p.add_argument("--subtitle", default="")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    # ----- 1. Ingest data --------------------------------------------------
    if args.csv:
        import pandas as pd

        logger.info("Loading shot data from CSV: %s", args.csv)
        df = pd.read_csv(args.csv)
        shot_data = from_dataframe(df)
    elif args.team_id:
        logger.info("Fetching team %d, season %s", args.team_id, args.season)
        shot_data = fetch_team_shots(
            team_id=args.team_id,
            season=args.season,
            season_type=args.season_type,
        )
    else:
        logger.info("Fetching player %d, season %s", args.player_id, args.season)
        shot_data = fetch_player_shots(
            player_id=args.player_id,
            season=args.season,
            season_type=args.season_type,
        )

    logger.info("Loaded %d shots for %d player(s)",
                len(shot_data.df), shot_data.df["player_name"].nunique())

    # Optional player filter
    if args.players:
        shot_data = shot_data.filter_players(args.players)
        logger.info("Filtered to %d shots", len(shot_data.df))

    if shot_data.df.empty:
        logger.error("No shot data after filtering — nothing to plot.")
        sys.exit(1)

    # ----- 2. Resolve team abbreviation & build config ---------------------
    team_abbr = args.team_abbr

    # Auto-detect if no abbreviation was passed via args
    if team_abbr is None:
        # 1. Check for standard NBA API team ID columns
        id_cols_to_check = ["TEAM_ID", "team_id"]
        for id_col in id_cols_to_check:
            if id_col in shot_data.df.columns:
                most_common_id = shot_data.df[id_col].mode()
                if len(most_common_id):
                    # Convert the integer ID into the 3-letter abbreviation
                    team_abbr = team_abbr_from_id(most_common_id.iloc[0])
                    if team_abbr:
                        logger.info("Auto-detected team from ID: %s", team_abbr)
                    break

        # 2. Fallback: check metadata (set by fetch_team_shots / fetch_player_shots)
        if team_abbr is None and "team_id" in shot_data.metadata:
            team_abbr = team_abbr_from_id(shot_data.metadata["team_id"])
            if team_abbr:
                logger.info("Auto-detected team from metadata: %s", team_abbr)

        # 3. Fallback: check for a 'team_abbr' column (e.g. from CSV ingest)
        if team_abbr is None and "team_abbr" in shot_data.df.columns:
            most_common = shot_data.df["team_abbr"].mode()
            if len(most_common) and most_common.iloc[0] != "UNK":
                team_abbr = most_common.iloc[0]
                logger.info("Auto-detected team from abbreviation: %s", team_abbr)

    config = HeatmapConfig(
        gridsize=args.gridsize,
        min_shots=args.min_shots,
        team_abbr=team_abbr,
    )

    # ----- Auto-generate title if user didn't override ---------------------
    team_display = None
    team_primary_color = None
    if team_abbr:
        colors = get_team_colors(team_abbr)
        team_display = team_abbr
        team_primary_color = colors["primary"]

    if args.title == "Shot Chart":
        players = sorted(shot_data.df["player_name"].unique())
        if len(players) == 1:
            args.title = f"{players[0]} — Shot Chart"
        elif team_abbr:
            args.title = f"{team_abbr} — Shot Chart"
        if not args.subtitle and args.season:
            args.subtitle = args.season

    # ----- Fetch league averages for context --------------------------------
    league_avg = None
    if not args.csv:
        try:
            league_data = fetch_league_shots(
                season=args.season, season_type=args.season_type,
            )
            league_avg = compute_league_avg(league_data, config=config)
            logger.info("Computed league avg FG%% for %d zones", len(league_avg))
        except Exception as exc:
            logger.warning("Could not fetch league averages: %s — "
                           "falling back to raw FG%%", exc)

    hex_stats = compute_hex_stats(
        shot_data, config=config, group_col=args.facet,
        league_avg=league_avg,
    )

    if hex_stats.empty:
        logger.error("No hex bins met the min-shots threshold (%d).", args.min_shots)
        sys.exit(1)

    logger.info("Computed stats for %d hex bins", len(hex_stats))

    # ----- 3. Render -------------------------------------------------------
    if args.interactive:
        out_path = Path(args.output or "heatmap.html")
        fig = plot_hexbin_interactive(
            hex_stats, config=config,
            group_col=args.facet,
            title=args.title,
            team_display=team_display,
            team_color=team_primary_color,
        )
        fig.write_html(str(out_path))
        logger.info("Interactive heatmap saved → %s", out_path)
    else:
        out_path = Path(args.output or "heatmap.png")
        fig = plot_hexbin_heatmap(
            hex_stats, config=config,
            group_col=args.facet,
            title=args.title,
            subtitle=args.subtitle,
            team_display=team_display,
            team_color=team_primary_color,
        )
        fig.savefig(str(out_path), dpi=200, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        logger.info("Static heatmap saved → %s", out_path)


if __name__ == "__main__":
    main()
