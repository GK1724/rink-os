"""RINK-OS live game feed (upgrade #6).

Polls the NHL API for the Leafs' current game and writes
``rink_os_data/live.json``: score/clock, live expected goals (the same v2
model the nightly pipeline uses), win probability, and recent events.
The dashboard's live panel polls that JSON; the NHL API itself cannot be
called from the browser (it sends no CORS headers), so this script runs
server-side via .github/workflows/live_game.yml every ~5 minutes.

Win probability: logistic model fit on all 414 completed 2026-27 league
games (goal timelines sampled every 60 s of regulation; home perspective;
holdout Brier 0.190). Features: goal diff, time-left fraction, interactions.
Overtime/shootout: sudden death, reported as 50%.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from build_metrics import add_shot_features, compute_xg
from rink_os_etl import WEB_API_BASE, RinkOSCollector

ET = ZoneInfo("America/Toronto")
DATA_DIR = Path(__file__).resolve().parent.parent / "rink_os_data"
TEAM = "TOR"

WP = {"intercept": 0.09960274625715078, "diff": 1.8095675435916656,
      "tl": -0.15978755575912984, "diff_tl": -2.4329805335099484,
      "diff_tl2": 1.2278516937098705, "tl2": 0.13991199127047899}


def wp_home(diff: int, seconds_left_reg: float) -> float:
    """P(home team wins) from goal diff and regulation seconds remaining."""
    tl = max(0.0, min(1.0, seconds_left_reg / 3600.0))
    d = max(-4, min(4, diff))
    z = (WP["intercept"] + WP["diff"] * d + WP["tl"] * tl
         + WP["diff_tl"] * d * tl + WP["diff_tl2"] * d * tl * tl
         + WP["tl2"] * tl * tl)
    return 1.0 / (1.0 + math.exp(-z))


def pick_game(games: list[dict[str, Any]], now: datetime) -> tuple[str, dict | None, dict | None]:
    """Return (mode, game, next_game): mode is LIVE / FINAL / PREGAME / IDLE."""
    def start(g: dict[str, Any]) -> datetime:
        return datetime.fromisoformat(g["startTimeUTC"].replace("Z", "+00:00"))

    for g in games:
        if g.get("gameState") in ("LIVE", "CRIT"):
            return "LIVE", g, None
    finished = [g for g in games if g.get("gameState") in ("OFF", "FINAL")
                and start(g) <= now and now - start(g) <= timedelta(hours=6)]
    if finished:
        return "FINAL", max(finished, key=start), None
    upcoming = sorted((g for g in games if g.get("gameState") in ("FUT", "PRE")),
                      key=start)
    for g in upcoming:
        if start(g) - now <= timedelta(minutes=45):
            return "PREGAME", g, None
    nxt = upcoming[0] if upcoming else None
    return "IDLE", None, nxt


def next_game_label(g: dict[str, Any]) -> dict[str, Any]:
    start = datetime.fromisoformat(g["startTimeUTC"].replace("Z", "+00:00"))
    local = start.astimezone(ET)
    home = g["homeTeam"]["abbrev"] == TEAM
    opp = g["awayTeam"]["abbrev"] if home else g["homeTeam"]["abbrev"]
    return {
        "opponent": opp,
        "tor_home": home,
        "start_utc": g["startTimeUTC"],
        "label": local.strftime("%a, %b %-d · %-I:%M %p ET"),
        "matchup": f"{g['awayTeam']['abbrev']} @ {g['homeTeam']['abbrev']}",
    }


def build_game_payload(collector: RinkOSCollector, mode: str,
                       g: dict[str, Any]) -> dict[str, Any]:
    gid = g["id"]
    landing = collector._get_json(f"{WEB_API_BASE}/gamecenter/{gid}/landing")
    pbp = collector._get_json(f"{WEB_API_BASE}/gamecenter/{gid}/play-by-play")
    home_ab = landing["homeTeam"]["abbrev"]
    away_ab = landing["awayTeam"]["abbrev"]
    tor_home = home_ab == TEAM
    home_id = landing["homeTeam"]["id"]

    names = {p["playerId"]: f"{p['firstName']['default']} {p['lastName']['default']}"
             for p in pbp.get("rosterSpots", [])}

    # --- live xG from the v2 model, reusing the nightly feature pipeline ---
    shots, _ = collector.fetch_game_shots(
        {"game_id": gid, "game_date": g["gameDate"]}, [])
    xg_series: list[list[float]] = [[0, 0.0, 0.0]]
    tor_xg = opp_xg = 0.0
    if shots:
        df = pd.DataFrame([asdict(s) for s in shots])
        df = add_shot_features(df)
        df["xg"] = compute_xg(df)
        fen = df[df["is_fenwick"]].sort_values("abs_seconds")
        for r in fen.itertuples():
            if r.is_tor_event:
                tor_xg += float(r.xg)
            else:
                opp_xg += float(r.xg)
            xg_series.append([int(r.abs_seconds), round(tor_xg, 2), round(opp_xg, 2)])

    # --- goal timeline + win probability ---
    goal_events = sorted(
        (int((p["periodDescriptor"]["number"] - 1) * 1200
             + sum(int(x) * 60 ** i for i, x in enumerate(
                 reversed(p["timeInPeriod"].split(":"))))),
         1 if p["details"].get("eventOwnerTeamId") == home_id else -1)
        for p in pbp.get("plays", []) if p.get("typeDescKey") == "goal")

    def diff_home_at(t: float) -> int:
        return sum(d for sec, d in goal_events if sec <= t)

    period_desc = landing.get("periodDescriptor", {})
    period = period_desc.get("number", 1)
    period_type = period_desc.get("periodType", "REG")
    clock = landing.get("clock", {})
    if mode == "FINAL":
        elapsed = max([s for s, _ in goal_events], default=3600)
    elif period <= 3:
        elapsed = (period - 1) * 1200 + (1200 - int(clock.get("secondsRemaining", 1200)))
    else:
        elapsed = 3600 + (300 - int(clock.get("secondsRemaining", 300))) \
            if period_type == "OT" else 3600

    wp_series: list[list[float]] = []
    for t in range(0, min(int(elapsed), 3600) + 1, 60):
        p_home = wp_home(diff_home_at(t), 3600 - t)
        wp_series.append([t, round(p_home if tor_home else 1 - p_home, 3)])
    if mode == "FINAL":
        hs, as_ = landing["homeTeam"].get("score", 0), landing["awayTeam"].get("score", 0)
        tor_won = (hs > as_) == tor_home
        wp_now = 1.0 if tor_won else 0.0
        wp_series.append([int(elapsed), wp_now])
    elif period_type in ("OT", "SO") or period > 3:
        wp_now = 0.5
    else:
        p_home = wp_home(diff_home_at(elapsed), max(0, 3600 - elapsed))
        wp_now = p_home if tor_home else 1 - p_home

    # --- shots on goal + recent events ---
    sog = {home_ab: 0, away_ab: 0}
    events: list[dict[str, Any]] = []
    for p in pbp.get("plays", []):
        kind = p.get("typeDescKey")
        det = p.get("details", {})
        if kind in ("shot-on-goal", "goal"):
            team_ab = home_ab if det.get("eventOwnerTeamId") == home_id else away_ab
            sog[team_ab] = sog.get(team_ab, 0) + 1
        if kind not in ("goal", "penalty"):
            continue
        team_ab = home_ab if det.get("eventOwnerTeamId") == home_id else away_ab
        if kind == "goal":
            scorer = names.get(det.get("scoringPlayerId"), "Unknown")
            text = f"Goal — {scorer} ({team_ab})"
        else:
            who = names.get(det.get("committedByPlayerId"), "Unknown")
            text = f"Penalty — {who} ({team_ab}), {det.get('desc', 'penalty')}"
        events.append({
            "period": p["periodDescriptor"]["number"],
            "clock": p.get("timeInPeriod", ""),
            "type": kind, "team": team_ab, "text": text,
        })
    events = events[-6:][::-1]

    return {
        "state": mode,
        "game_id": gid,
        "matchup": f"{away_ab} @ {home_ab}",
        "tor_home": tor_home,
        "home": {"abbrev": home_ab, "score": landing["homeTeam"].get("score", 0),
                 "sog": sog.get(home_ab, 0)},
        "away": {"abbrev": away_ab, "score": landing["awayTeam"].get("score", 0),
                 "sog": sog.get(away_ab, 0)},
        "period": period,
        "period_type": period_type,
        "clock": clock.get("timeRemaining", ""),
        "in_intermission": bool(clock.get("inIntermission")),
        "xg": {"tor": round(tor_xg, 2), "opp": round(opp_xg, 2)},
        "xg_series": xg_series,
        "wp_tor": round(wp_now, 3),
        "wp_series": wp_series,
        "events": events,
    }


def main() -> None:
    now = datetime.now(timezone.utc)
    collector = RinkOSCollector()
    sched = collector._get_json(f"{WEB_API_BASE}/club-schedule/{TEAM}/week/now")
    mode, game, nxt = pick_game(sched.get("games", []), now)

    payload: dict[str, Any] = {
        "updated_utc": now.isoformat(timespec="seconds"),
        "state": mode,
        "team": TEAM,
    }
    if game is not None:
        payload.update(build_game_payload(collector, mode, game))
    if nxt is not None:
        payload["next_game"] = next_game_label(nxt)
    elif mode in ("LIVE", "FINAL", "PREGAME"):
        future = [g for g in sched.get("games", [])
                  if g.get("gameState") in ("FUT", "PRE") and g["id"] != game["id"]]
        if future:
            payload["next_game"] = next_game_label(
                min(future, key=lambda g: g["startTimeUTC"]))

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out = DATA_DIR / "live.json"
    out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"live.json written: state={mode}")


if __name__ == "__main__":
    main()
