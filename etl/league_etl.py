"""
RINK-OS League-Wide ETL
-----------------------
Extends rink_os_etl.py (Toronto-only) to the full NHL: every completed
regular-season game in the season, all 32 teams.

Outputs (in ./rink_os_data):
  league_shot_events.parquet  shot events with the same core columns the
                              metrics engine uses, plus event_team_abbrev
  league_shifts.parquet       shift records for every game
  league_players.parquet      roster spots merged across games
  league_meta.json            game count / team list / timestamp

Fetching is parallel (10 workers). A full fetch at ~450 games takes a few
minutes; it runs nightly in the same GitHub Actions workflow.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

spec = importlib.util.spec_from_file_location("rink_os_etl", Path(__file__).parent / "rink_os_etl.py")
etl = importlib.util.module_from_spec(spec)
sys.modules["rink_os_etl"] = etl
spec.loader.exec_module(etl)

WEB_API_BASE = etl.WEB_API_BASE
STATS_API_BASE = etl.STATS_API_BASE
SEASON_ID = etl.SEASON_ID
OUTPUT_DIR = Path("./rink_os_data")
SHOT_KEYS = etl.SHOT_EVENT_KEYS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("rink_os_league_etl")

HEADERS = {"User-Agent": "RINK-OS league ETL"}


def get_json(url: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    resp = requests.get(url, params=params, headers=HEADERS, timeout=60)
    resp.raise_for_status()
    return resp.json()


def list_teams() -> list[str]:
    data = get_json(f"{WEB_API_BASE}/standings/now")
    return sorted({e["teamAbbrev"]["default"] for e in data.get("standings", [])})


def list_completed_games(teams: list[str]) -> list[dict[str, Any]]:
    games: dict[int, dict[str, Any]] = {}
    for abbrev in teams:
        data = get_json(f"{WEB_API_BASE}/club-schedule-season/{abbrev}/{SEASON_ID}")
        for g in data.get("games", []):
            if g.get("gameType") == 2 and g.get("gameState") in {"OFF", "FINAL"}:
                games[g["id"]] = {
                    "game_id": g["id"],
                    "game_date": g["gameDate"],
                    "home_team": g["homeTeam"]["abbrev"],
                    "away_team": g["awayTeam"]["abbrev"],
                }
    return sorted(games.values(), key=lambda x: x["game_id"])


def fetch_game(game: dict[str, Any]) -> tuple[list[dict], list[dict], list[dict]]:
    gid = game["game_id"]
    shots: list[dict] = []
    players: dict[int, dict] = {}
    try:
        pbp = get_json(f"{WEB_API_BASE}/gamecenter/{gid}/play-by-play")
    except Exception as exc:  # noqa: BLE001
        logger.warning("PBP failed for game %s: %s", gid, exc)
        return [], [], []
    home_id = pbp["homeTeam"]["id"]
    home_abbrev = pbp["homeTeam"]["abbrev"]
    away_abbrev = pbp["awayTeam"]["abbrev"]
    id_to_abbrev = {home_id: home_abbrev, pbp["awayTeam"]["id"]: away_abbrev}
    defending = pbp.get("homeTeamDefendingSide")
    for p in pbp.get("rosterSpots", []):
        players[p["playerId"]] = {
            "player_id": p["playerId"],
            "team_id": p["teamId"],
            "sweater_number": p.get("sweaterNumber"),
            "first_name": p.get("firstName", {}).get("default"),
            "last_name": p.get("lastName", {}).get("default"),
            "position_code": p.get("positionCode"),
        }
    for play in pbp.get("plays", []):
        event_type = play.get("typeDescKey", "")
        if event_type not in SHOT_KEYS:
            continue
        details = play.get("details", {})
        owner = details.get("eventOwnerTeamId")
        if owner is None:
            continue
        pd_desc = play.get("periodDescriptor", {})
        is_home = owner == home_id
        _, _, dist, angle = etl.normalize_shot_coordinates(
            details.get("xCoord"), details.get("yCoord"), is_home, defending)
        shots.append({
            "game_id": gid,
            "game_date": game["game_date"],
            "event_id": play["eventId"],
            "period": pd_desc.get("number", 1),
            "period_type": pd_desc.get("periodType", "REG"),
            "time_in_period": play.get("timeInPeriod", "00:00"),
            "period_seconds": etl.mmss_to_seconds(play.get("timeInPeriod", "00:00")),
            "situation_code": str(play.get("situationCode", "")),
            "strength_state": etl.parse_situation_code(str(play.get("situationCode", "")), is_home),
            "event_type": event_type,
            "is_goal": event_type == "goal",
            "is_fenwick": event_type in {"goal", "shot-on-goal", "missed-shot"},
            "is_corsi": True,
            "event_owner_team_id": owner,
            "event_team_abbrev": id_to_abbrev.get(owner),
            "is_home_event": is_home,
            "shooter_id": details.get("scoringPlayerId") or details.get("shootingPlayerId"),
            "goalie_id": details.get("goalieInNetId"),
            "shot_type": details.get("shotType"),
            "shot_distance_ft": dist,
            "shot_angle_deg": angle,
        })
    shifts: list[dict] = []
    try:
        data = get_json(f"{STATS_API_BASE}/shiftcharts", params={"cayenneExp": f"gameId={gid}"})
        for row in data.get("data", []):
            if row.get("detailCode", 0) != 0:
                continue
            shifts.append({
                "game_id": gid,
                "shift_id": row["id"],
                "player_id": row["playerId"],
                "player_name": f"{row.get('firstName', '')} {row.get('lastName', '')}".strip(),
                "team_id": row["teamId"],
                "team_abbrev": row.get("teamAbbrev", ""),
                "period": row.get("period", 1),
                "shift_number": row.get("shiftNumber", 0),
                "start_time": row.get("startTime", "00:00"),
                "end_time": row.get("endTime", "00:00"),
                "duration_str": row.get("duration", "00:00"),
                "start_seconds": etl.mmss_to_seconds(row.get("startTime")),
                "end_seconds": etl.mmss_to_seconds(row.get("endTime")),
                "duration_seconds": etl.mmss_to_seconds(row.get("duration")),
            })
    except Exception as exc:  # noqa: BLE001
        logger.warning("Shifts failed for game %s: %s", gid, exc)
    return shots, shifts, list(players.values())


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    teams = list_teams()
    games = list_completed_games(teams)
    logger.info("League fetch: %d teams, %d completed games", len(teams), len(games))

    all_shots: list[dict] = []
    all_shifts: list[dict] = []
    roster: dict[int, dict] = {}
    with ThreadPoolExecutor(max_workers=10) as ex:
        for i, (shots, shifts, players) in enumerate(ex.map(fetch_game, games), start=1):
            all_shots.extend(shots)
            all_shifts.extend(shifts)
            for p in players:
                roster[p["player_id"]] = p
            if i % 100 == 0:
                logger.info("  %d/%d games (%d shots, %d shifts)", i, len(games), len(all_shots), len(all_shifts))

    pd.DataFrame(all_shots).to_parquet(OUTPUT_DIR / "league_shot_events.parquet", index=False)
    pd.DataFrame(all_shifts).to_parquet(OUTPUT_DIR / "league_shifts.parquet", index=False)
    pd.DataFrame(list(roster.values())).to_parquet(OUTPUT_DIR / "league_players.parquet", index=False)
    meta = {"season": SEASON_ID, "teams": teams, "games": len(games),
            "shot_events": len(all_shots), "shift_records": len(all_shifts),
            "generated_at_utc": datetime.now(timezone.utc).isoformat()}
    (OUTPUT_DIR / "league_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info("League ETL complete: %s", meta)


if __name__ == "__main__":
    main()
