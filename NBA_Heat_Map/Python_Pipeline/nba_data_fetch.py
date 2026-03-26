"""NBA shot-location data fetcher.

Wraps the ``nba_api`` package to pull player/team shot detail with
basic error handling and rate-limit back-off.  The public interface
is designed so that the same ``ShotData`` container can later be
populated from alternative sources (e.g. OpenCV tracking output).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------

@dataclass
class ShotData:
    """Normalised shot-location data ready for analysis.

    Columns expected in *df*:
        x, y           – half-court coordinates in feet (origin at basket)
        player_name    – shooter name
        is_made        – 1 / 0
        shot_value     – 2 or 3
        points_scored  – shot_value if made, else 0
        season         – e.g. "2022-23"
        team           – team full name
        team_abbr      – team abbreviation (e.g. "UTA")
    """

    df: pd.DataFrame
    metadata: dict = field(default_factory=dict)

    # --- convenience helpers ------------------------------------------------
    @property
    def player_names(self) -> List[str]:
        return sorted(self.df["player_name"].unique().tolist())

    def filter_players(self, names: List[str]) -> "ShotData":
        """Return a new ShotData filtered to the given player names."""
        mask = self.df["player_name"].isin(names)
        return ShotData(df=self.df.loc[mask].copy(), metadata=self.metadata)


# ---------------------------------------------------------------------------
# NBA API helpers
# ---------------------------------------------------------------------------

_DEFAULT_DELAY: float = 0.6  # seconds between API calls


def _safe_api_call(func, *args, retries: int = 3, delay: float = _DEFAULT_DELAY,
                   timeout: int = 30, **kwargs):
    """Call *func* with exponential back-off on failure."""
    for attempt in range(1, retries + 1):
        try:
            result = func(*args, timeout=timeout, **kwargs)
            time.sleep(delay)  # respect rate limit
            return result
        except Exception as exc:
            wait = delay * (2 ** (attempt - 1))
            logger.warning(
                "API call %s attempt %d/%d failed: %s — retrying in %.1fs",
                func.__name__, attempt, retries, exc, wait,
            )
            time.sleep(wait)
    raise RuntimeError(f"API call {func.__name__} failed after {retries} retries")


# ---------------------------------------------------------------------------
# Public fetch functions
# ---------------------------------------------------------------------------

# Court geometry constants (feet) — match the R script
_HOOP_CENTER_Y = 4 + 0.5 + 0.75  # backboard_offset + neck + hoop_radius


def fetch_league_shots(
    season: str = "2022-23",
    season_type: str = "Regular Season",
    *,
    delay: float = _DEFAULT_DELAY,
) -> ShotData:
    """Fetch all shots league-wide for a season (team_id=0, player_id=0).

    Used to compute league-average FG% per spatial zone.
    """
    from nba_api.stats.endpoints import ShotChartDetail

    logger.info("Fetching league-wide shots for %s ...", season)
    resp = _safe_api_call(
        ShotChartDetail,
        team_id=0,
        player_id=0,
        season_nullable=season,
        season_type_all_star=season_type,
        context_measure_simple="FGA",
        delay=delay,
        timeout=120,  # league-wide fetch is large; need longer timeout
    )
    raw = resp.get_data_frames()[0]
    df = _normalise(raw, season)
    logger.info("Loaded %d league-wide shots", len(df))
    return ShotData(df=df, metadata={"season": season})


def fetch_team_shots(
    team_id: int,
    season: str = "2022-23",
    season_type: str = "Regular Season",
    *,
    delay: float = _DEFAULT_DELAY,
) -> ShotData:
    """Fetch every shot for a team-season from the NBA API.

    Parameters
    ----------
    team_id : int
        NBA team ID (e.g. 1610612762 for Utah Jazz).
    season : str
        Season string such as ``"2022-23"``.
    season_type : str
        ``"Regular Season"`` or ``"Playoffs"``.
    delay : float
        Minimum pause between consecutive API requests.

    Returns
    -------
    ShotData
        Normalised shot data.
    """
    from nba_api.stats.endpoints import ShotChartDetail

    resp = _safe_api_call(
        ShotChartDetail,
        team_id=team_id,
        player_id=0,  # 0 → all players
        season_nullable=season,
        season_type_all_star=season_type,
        context_measure_simple="FGA",
        delay=delay,
    )
    raw = resp.get_data_frames()[0]
    df = _normalise(raw, season)
    return ShotData(df=df, metadata={"team_id": team_id, "season": season})


def fetch_player_shots(
    player_id: int,
    season: str = "2022-23",
    season_type: str = "Regular Season",
    *,
    delay: float = _DEFAULT_DELAY,
) -> ShotData:
    """Fetch shots for an individual player-season."""
    from nba_api.stats.endpoints import ShotChartDetail

    resp = _safe_api_call(
        ShotChartDetail,
        team_id=0,
        player_id=player_id,
        season_nullable=season,
        season_type_all_star=season_type,
        context_measure_simple="FGA",
        delay=delay,
    )
    raw = resp.get_data_frames()[0]
    df = _normalise(raw, season)
    return ShotData(df=df, metadata={"player_id": player_id, "season": season})


def _normalise(raw: pd.DataFrame, season: str) -> pd.DataFrame:
    """Convert raw NBA API shot-chart rows into the standard schema."""
    df = raw.copy()
    df["x"] = df["LOC_X"].astype(float) / 10.0
    df["y"] = df["LOC_Y"].astype(float) / 10.0 + _HOOP_CENTER_Y

    # Flip x to match conventional orientation (left = negative)
    df["x"] = df["x"] * -1

    df["player_name"] = df["PLAYER_NAME"]
    df["is_made"] = (df["SHOT_MADE_FLAG"] == 1).astype(int)
    df["shot_value"] = df["SHOT_TYPE"].str.extract(r"(\d)").astype(int)
    df["points_scored"] = df["is_made"] * df["shot_value"]
    df["team"] = df["TEAM_NAME"]
    df["team_abbr"] = df["TEAM_ABBREVIATION"] if "TEAM_ABBREVIATION" in df.columns else "UNK"
    df["season"] = season

    keep_cols = [
        "x", "y", "player_name", "is_made", "shot_value",
        "points_scored", "team", "team_abbr", "season",
    ]
    # Preserve TEAM_ID for downstream auto-detection via team_abbr_from_id()
    if "TEAM_ID" in df.columns:
        keep_cols.append("TEAM_ID")
    df = df[keep_cols].copy()

    # Clip to half-court bounds
    df = df[(df["y"] <= 45) & (df["x"].abs() <= 25)].reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Alternate ingest: from a generic DataFrame / CSV (for OpenCV, etc.)
# ---------------------------------------------------------------------------

def from_dataframe(
    df: pd.DataFrame,
    x_col: str = "x",
    y_col: str = "y",
    player_col: str = "player_name",
    made_col: str = "is_made",
    value_col: str = "shot_value",
) -> ShotData:
    """Create a ``ShotData`` from an arbitrary DataFrame.

    This is the integration point for computer-vision pipelines that
    produce their own coordinate + outcome data.
    """
    out = pd.DataFrame({
        "x": df[x_col].astype(float),
        "y": df[y_col].astype(float),
        "player_name": df[player_col].astype(str),
        "is_made": df[made_col].astype(int),
        "shot_value": df[value_col].astype(int),
    })
    out["points_scored"] = out["is_made"] * out["shot_value"]
    out["team"] = df["team"].values if "team" in df.columns else "Unknown"
    out["team_abbr"] = df["team_abbr"].values if "team_abbr" in df.columns else "UNK"
    out["season"] = df["season"].values if "season" in df.columns else "Unknown"

    # Preserve TEAM_ID if present (enables auto-detection via team_abbr_from_id)
    for id_col in ("TEAM_ID", "team_id"):
        if id_col in df.columns:
            out[id_col] = df[id_col].values
            break

    return ShotData(df=out)
