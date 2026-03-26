"""Flask web application for NBA Shot Chart Generator.

Provides a browser UI with:
- Player name autocomplete search
- Season/year dropdown populated from player career data
- Generate button that creates and displays the heatmap
"""

from __future__ import annotations

import base64
import io
import logging
import time

from flask import Flask, jsonify, render_template, request

logger = logging.getLogger(__name__)

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Cache the full player list at startup (static data, ~5k entries)
# ---------------------------------------------------------------------------
_PLAYER_CACHE: list[dict] | None = None


def _get_players() -> list[dict]:
    global _PLAYER_CACHE
    if _PLAYER_CACHE is None:
        from nba_api.stats.static import players
        _PLAYER_CACHE = players.get_players()
    return _PLAYER_CACHE


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    """Serve the main UI page."""
    return render_template("index.html")


@app.route("/api/players/search")
def search_players():
    """Return players matching a query string (case-insensitive prefix/substring).

    Query params:
        q: search string (min 2 chars)
        active_only: "true" to filter to active players (default: false)

    Returns JSON list of {id, full_name, is_active}.
    """
    q = request.args.get("q", "").strip().lower()
    if len(q) < 2:
        return jsonify([])

    active_only = request.args.get("active_only", "false").lower() == "true"
    all_players = _get_players()

    matches = []
    for p in all_players:
        if active_only and not p["is_active"]:
            continue
        if q in p["full_name"].lower():
            matches.append({
                "id": p["id"],
                "full_name": p["full_name"],
                "is_active": p["is_active"],
            })
        if len(matches) >= 15:
            break

    return jsonify(matches)


@app.route("/api/players/<int:player_id>/seasons")
def player_seasons(player_id: int):
    """Return the seasons a player has played, most recent first.

    Returns JSON list of {season, team_abbr, team_id}.
    """
    from nba_api.stats.endpoints import PlayerCareerStats

    try:
        career = PlayerCareerStats(player_id=player_id, timeout=30)
        time.sleep(0.6)  # rate limit
        df = career.get_data_frames()[0]
    except Exception as exc:
        logger.error("Failed to fetch career for player %d: %s", player_id, exc)
        return jsonify({"error": str(exc)}), 500

    seasons = []
    for _, row in df.iterrows():
        seasons.append({
            "season": row["SEASON_ID"],
            "team_abbr": row["TEAM_ABBREVIATION"],
            "team_id": int(row["TEAM_ID"]),
        })

    # Most recent first
    seasons.reverse()
    return jsonify(seasons)


@app.route("/api/generate", methods=["POST"])
def generate_heatmap():
    """Generate a shot chart heatmap and return it as a base64 PNG.

    JSON body:
        player_id: int
        season: str (e.g. "2024-25")
        player_name: str (optional, for title)
    """
    data = request.get_json()
    if not data:
        return jsonify({"error": "Missing JSON body"}), 400

    player_id = data.get("player_id")
    season = data.get("season", "2024-25")
    player_name = data.get("player_name", "")

    if not player_id:
        return jsonify({"error": "player_id is required"}), 400

    try:
        # Import pipeline modules
        from Python_Pipeline.nba_data_fetch import fetch_player_shots, fetch_league_shots
        from Python_Pipeline.heatmap_generator import (
            HeatmapConfig, compute_hex_stats, compute_league_avg,
            plot_hexbin_heatmap,
        )
        from Python_Pipeline.team_colors import team_abbr_from_id

        # 1. Fetch player shots
        logger.info("Fetching shots for player %d, season %s", player_id, season)
        shot_data = fetch_player_shots(player_id=player_id, season=season)

        if shot_data.df.empty:
            return jsonify({"error": f"No shot data found for player {player_id} in {season}"}), 404

        # 2. Auto-detect team
        team_abbr = None
        for id_col in ("TEAM_ID", "team_id"):
            if id_col in shot_data.df.columns:
                most_common_id = shot_data.df[id_col].mode()
                if len(most_common_id):
                    team_abbr = team_abbr_from_id(most_common_id.iloc[0])
                    break

        if team_abbr is None and "team_abbr" in shot_data.df.columns:
            most_common = shot_data.df["team_abbr"].mode()
            if len(most_common) and most_common.iloc[0] != "UNK":
                team_abbr = most_common.iloc[0]

        config = HeatmapConfig(team_abbr=team_abbr)

        # 3. Fetch league averages (with fallback)
        league_avg = None
        try:
            league_data = fetch_league_shots(season=season)
            league_avg = compute_league_avg(league_data, config=config)
            logger.info("Computed league avg FG%% for %d zones", len(league_avg))
        except Exception as exc:
            logger.warning("Could not fetch league averages: %s — using raw FG%%", exc)

        # 4. Compute hex stats
        hex_stats = compute_hex_stats(shot_data, config=config, league_avg=league_avg)

        if hex_stats.empty:
            return jsonify({"error": "No hex bins with enough shots"}), 404

        # 5. Build title
        title = f"{player_name} — Shot Chart" if player_name else "Shot Chart"

        # 6. Render the heatmap
        from Python_Pipeline.team_colors import get_team_colors
        team_display = team_abbr
        tc = get_team_colors(team_abbr) if team_abbr else None
        team_color = tc["primary"] if tc else None

        fig = plot_hexbin_heatmap(
            hex_stats,
            config=config,
            title=title,
            subtitle=season,
            team_display=team_display,
            team_color=team_color,
        )

        # 7. Convert to base64 PNG (try/finally ensures figure is always closed)
        import matplotlib.pyplot as plt
        try:
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=150, bbox_inches="tight",
                        facecolor=fig.get_facecolor(), edgecolor="none")
            buf.seek(0)
            img_b64 = base64.b64encode(buf.read()).decode("utf-8")
        finally:
            plt.close(fig)

        return jsonify({"image": img_b64, "shots": len(shot_data.df)})

    except Exception as exc:
        logger.exception("Heatmap generation failed")
        return jsonify({"error": str(exc)}), 500


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-8s %(name)s  %(message)s")
    app.run(host="0.0.0.0", port=5000, debug=True)
