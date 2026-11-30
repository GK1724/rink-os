"""RINK-OS upgrade #10 — published forecast backtesting.

Scores the production models against reality, nightly, from the league
play-by-play the pipeline already collects:

- Win probability: (a) a chronological holdout — the WP model refit on the
  first 70% of games and graded on the last 30%; (b) the production
  coefficients (fit Nov 29, 2026 on games through Nov 28) graded on games
  played after Nov 28, 2026 — true out-of-sample, accumulating all season.
- xG models: trained on 2023-24 + 2024-25, so every 2026-27 shot is
  out-of-sample. Calibration by xG band, totals, log loss, AUC.
- Goalie-pull outcomes: what actually happened in games where a team
  trailed by 1 late and pulled the goalie.

Writes rink_os_data/backtest.json. Never fails the pipeline: on error it
writes what it has and exits 0 (validation flags a missing/stale file).
"""
from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_metrics import add_shot_features, compute_xg, compute_xg_sog  # noqa: E402

DATA_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("./rink_os_data")
PROD_FIT_THROUGH = "2026-11-28"
# Production WP coefficients — must match etl/live_feed.py (fit Nov 29, 2026).
WP = {"intercept": 0.09960274625715078, "diff": 1.8095675435916656,
      "tl": -0.15978755575912984, "diff_tl": -2.4329805335099484,
      "diff_tl2": 1.2278516937098705, "tl2": 0.13991199127047899}
CHECKPOINTS = {"puck_drop": 0, "end_p1": 1200, "end_p2": 2400, "last_5min": 3300}


def wp_from_coefs(c: dict, diff: float, seconds_left: float) -> float:
    tl = max(0.0, min(1.0, seconds_left / 3600.0))
    d = max(-4.0, min(4.0, float(diff)))
    z = (c["intercept"] + c["diff"] * d + c["tl"] * tl
         + c["diff_tl"] * d * tl + c["diff_tl2"] * d * tl * tl
         + c["tl2"] * tl * tl)
    return 1.0 / (1.0 + math.exp(-z))


def game_timelines(goals: pd.DataFrame, all_events: pd.DataFrame) -> dict:
    """game_id -> {home, teams, timeline[(abs_sec, team)], winner or None}"""
    out = {}
    home_map = {}
    home_rows = all_events[all_events["is_home_event"]]
    for gid, g in home_rows.groupby("game_id"):
        home_map[gid] = g["event_team_abbrev"].iloc[0]
    for gid, g in goals.groupby("game_id"):
        if gid not in home_map:
            continue
        home = home_map[gid]
        teams = g["event_team_abbrev"].drop_duplicates().tolist()
        if len(teams) != 2:
            continue
        away = teams[0] if teams[1] == home else teams[1]
        timeline = sorted((int((r.period - 1) * 1200 + r.period_seconds), r.event_team_abbrev)
                          for r in g.itertuples())
        final = {home: 0, away: 0}
        for _, tm in timeline:
            final[tm] += 1
        winner = home if final[home] > final[away] else away if final[away] > final[home] else None
        out[gid] = {"home": home, "away": away, "timeline": timeline, "winner": winner}
    return out


def diff_at(timeline: list, home: str, elapsed: int) -> int:
    d = 0
    for sec, tm in timeline:
        if sec <= elapsed:
            d += 1 if tm == home else -1
    return d


def score_wp(games: dict, gids: list, predict) -> dict:
    """predict(diff, seconds_left) -> P(home win). Returns per-checkpoint scores."""
    rows = {k: [] for k in CHECKPOINTS}
    calib = []
    for gid in gids:
        g = games[gid]
        if g["winner"] is None:
            continue
        y = 1.0 if g["winner"] == g["home"] else 0.0
        for name, elapsed in CHECKPOINTS.items():
            p = predict(diff_at(g["timeline"], g["home"], elapsed), 3600 - elapsed)
            rows[name].append((p, y))
            if name == "end_p2":
                calib.append((p, y))
    def agg(pairs):
        if not pairs:
            return {"n": 0, "brier": None, "logloss": None}
        ps = np.array([p for p, _ in pairs]); ys = np.array([y for _, y in pairs])
        brier = float(np.mean((ps - ys) ** 2))
        pc = np.clip(ps, 1e-6, 1 - 1e-6)
        ll = float(-np.mean(ys * np.log(pc) + (1 - ys) * np.log(1 - pc)))
        return {"n": len(pairs), "brier": round(brier, 4), "logloss": round(ll, 4)}
    buckets = []
    for lo in range(0, 100, 10):
        sel = [(p, y) for p, y in calib if lo / 100 <= p < (lo + 10) / 100]
        if sel:
            buckets.append({"bucket": f"{lo}-{lo + 10}%",
                            "n": len(sel),
                            "predicted": round(float(np.mean([p for p, _ in sel])), 3),
                            "actual": round(float(np.mean([y for _, y in sel])), 3)})
    return {"checkpoints": {k: agg(v) for k, v in rows.items()}, "calibration_end_p2": buckets}


def wp_holdout(games: dict, dates: dict) -> dict:
    from sklearn.linear_model import LogisticRegression
    gids = sorted(games, key=lambda g: (dates.get(g, ""), g))
    decided = [g for g in gids if games[g]["winner"] is not None]
    cut = int(len(decided) * 0.7)
    train_ids, test_ids = decided[:cut], decided[cut:]
    X, y = [], []
    for gid in train_ids:
        g = games[gid]
        label = 1.0 if g["winner"] == g["home"] else 0.0
        for elapsed in range(0, 3600, 60):
            d = diff_at(g["timeline"], g["home"], elapsed)
            tl = (3600 - elapsed) / 3600.0
            dc = max(-4, min(4, d))
            X.append([dc, tl, dc * tl, dc * tl * tl, tl * tl])
            y.append(label)
    clf = LogisticRegression(max_iter=1000, C=1e6)
    clf.fit(np.array(X), np.array(y))
    coefs = {"intercept": float(clf.intercept_[0]), "diff": float(clf.coef_[0][0]),
             "tl": float(clf.coef_[0][1]), "diff_tl": float(clf.coef_[0][2]),
             "diff_tl2": float(clf.coef_[0][3]), "tl2": float(clf.coef_[0][4])}
    res = score_wp(games, test_ids, lambda d, left: wp_from_coefs(coefs, d, left))
    res["train_games"] = len(train_ids)
    res["test_games"] = len(test_ids)
    return res


def xg_block(shots: pd.DataFrame, col: str) -> dict:
    from sklearn.metrics import log_loss, roc_auc_score
    d = shots[shots[col] > 0].copy() if col == "xg" else shots.copy()
    if col == "xg":
        d = shots[shots["is_fenwick"]].copy()
    p = d[col].clip(1e-6, 1 - 1e-6)
    y = d["is_goal"].astype(float)
    bands = []
    edges = [(0.0, 0.02), (0.02, 0.05), (0.05, 0.10), (0.10, 0.20), (0.20, 0.35), (0.35, 1.01)]
    for lo, hi in edges:
        sel = d[(d[col] >= lo) & (d[col] < hi)]
        if len(sel):
            bands.append({"band": f"{lo:.2f}-{min(hi, 1.0):.2f}", "n": int(len(sel)),
                          "predicted": round(float(sel[col].mean()), 3),
                          "actual": round(float(sel["is_goal"].mean()), 3)})
    return {"n": int(len(d)), "pred_goals": round(float(d[col].sum()), 1),
            "actual_goals": int(y.sum()),
            "logloss": round(float(log_loss(y, p)), 4),
            "auc": round(float(roc_auc_score(y, p)), 4) if y.nunique() > 1 else None,
            "bands": bands}


def pull_outcomes(lshots: pd.DataFrame, lshifts: pd.DataFrame, lplayers: pd.DataFrame,
                  games: dict) -> dict:
    en_flags = {}
    gl = lshots[lshots["is_goal"] & lshots["goalie_id"].isna()]
    for r in gl.itertuples():
        en_flags[(r.game_id, int((r.period - 1) * 1200 + r.period_seconds),
                  r.event_team_abbrev)] = True
    goalie_ids = set(lplayers.loc[lplayers["position_code"] == "G", "player_id"])
    gsh = lshifts[lshifts["player_id"].isin(goalie_ids) & (lshifts["period"] == 3)]
    coverage = {}
    for (gid, team), grp in gsh.groupby(["game_id", "team_abbrev"]):
        coverage[(gid, team)] = sorted((2400 + int(r.start_seconds), 2400 + int(r.end_seconds))
                                       for r in grp.itertuples())
    def covered(gid, team, t):
        return any(a <= t < b for a, b in coverage.get((gid, team), []))
    pulled_games = tied = won = en_against = 0
    for gid, g in games.items():
        timeline = g["timeline"]
        for team, opp in ((g["home"], g["away"]), (g["away"], g["home"])):
            def score_at(t):
                s = {g["home"]: 0, g["away"]: 0}
                for sec, tm in timeline:
                    if sec <= t:
                        s[tm] += 1
                return s
            pulled = False
            for t in range(3300, 3600, 15):
                s = score_at(t)
                if s[opp] - s[team] == 1 and not covered(gid, team, t):
                    pulled = True
                    break
            if not pulled:
                continue
            pulled_games += 1
            s_end = score_at(3599)
            if s_end[team] == s_end[opp]:
                tied += 1
            elif g["winner"] == team:
                won += 1
            for sec, tm in timeline:
                if tm == opp and sec >= 3300 and en_flags.get((gid, sec, tm)):
                    s_b = score_at(sec - 1)
                    if s_b[opp] - s_b[team] in (1, 2):
                        en_against += 1
    if not pulled_games:
        return {"games": 0}
    return {"games": pulled_games,
            "tied_pct": round(tied / pulled_games, 3),
            "won_pct": round(won / pulled_games, 3),
            "en_goals_against": en_against,
            "en_per_game": round(en_against / pulled_games, 2)}


def main() -> int:
    report: dict = {"as_of": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")}
    try:
        lshots = pd.read_parquet(DATA_DIR / "league_shot_events.parquet")
        lshifts = pd.read_parquet(DATA_DIR / "league_shifts.parquet")
        lplayers = pd.read_parquet(DATA_DIR / "league_players.parquet")
        lshots = add_shot_features(lshots)
        lshots["xg"] = compute_xg(lshots)
        lshots["xg_sog"] = compute_xg_sog(lshots)
        goals = lshots[lshots["is_goal"]].copy()
        games = game_timelines(goals, lshots)
        dates = (lshots.groupby("game_id")["game_date"].first().to_dict())
        report["games_in_sample"] = int(lshots["game_id"].nunique())

        report["wp_holdout"] = wp_holdout(games, dates)

        oos_ids = [g for g in games if str(dates.get(g, "")) > PROD_FIT_THROUGH]
        oos = score_wp(games, oos_ids, lambda d, left: wp_from_coefs(WP, d, left))
        oos["note"] = (f"Production WP coefficients (fit through {PROD_FIT_THROUGH}) "
                       "graded on later games only — true out-of-sample.")
        report["wp_production_oos"] = oos

        report["xg_fenwick"] = xg_block(lshots, "xg")
        sog = lshots[lshots["event_type"].isin({"goal", "shot-on-goal"})]
        report["xg_sog"] = xg_block(sog, "xg_sog")

        report["pull_outcomes"] = pull_outcomes(lshots, lshifts, lplayers, games)
    except Exception as exc:  # noqa: BLE001
        report["error"] = str(exc)
        print(f"backtest failed: {exc}")
    (DATA_DIR / "backtest.json").write_text(json.dumps(report, indent=1))
    print(f"backtest written: games={report.get('games_in_sample')} "
          f"oos={report.get('wp_production_oos', {}).get('checkpoints', {}).get('end_p2', {})}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
