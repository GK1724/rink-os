"""RINK-OS upgrade #9 — nightly self-validation.

Runs after build_metrics.py and build_summary.py in the nightly workflow.
Checks the produced JSON feeds for internal consistency, sanity ranges and
cross-file agreement, writes rink_os_data/validation.json, and exits 1 when
any check FAILs (which fails the workflow step and blocks the data commit,
so broken numbers never reach the page). WARNs are reported but still ship.
"""
from __future__ import annotations

import json
import math
import sys
from datetime import date, datetime, timezone
from pathlib import Path

DATA_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("./rink_os_data")

checks: list[dict] = []


def check(name: str, status: str, detail: str) -> None:
    checks.append({"name": name, "status": status, "detail": detail})
    print(f"[{status}] {name}: {detail}")


def close(a: float, b: float, tol: float) -> bool:
    return abs(float(a) - float(b)) <= tol


def main() -> int:
    metrics_path = DATA_DIR / "rink_os_metrics.json"
    summary_path = DATA_DIR / "rink_os_summary.json"
    try:
        metrics = json.loads(metrics_path.read_text())
        summary = json.loads(summary_path.read_text())
    except Exception as exc:  # noqa: BLE001
        check("files_parse", "FAIL", f"metrics/summary unreadable: {exc}")
        write_report()
        return 1
    check("files_parse", "PASS", "metrics and summary JSON parse")

    model = summary.get("model") or {}
    t5 = metrics.get("team_5v5_summary") or {}
    goalies = metrics.get("goaltenders") or []

    # --- goalie danger bands must sum to total GSAx ---
    bad = []
    for g in goalies:
        if g.get("gsax_low") is None:
            continue
        s = g["gsax_low"] + g["gsax_mid"] + g["gsax_high"]
        if not close(s, g["gsax"], 0.06):
            bad.append(f"{g['goalie_name']}: bands sum {s:.2f} vs total {g['gsax']}")
    check("goalie_band_sums", "FAIL" if bad else "PASS",
          "; ".join(bad) if bad else f"bands reconcile for {len(goalies)} goalies")

    # --- WAR arithmetic ---
    tw = metrics.get("team_war") or {}
    if tw:
        tot = tw["skaters"] + tw["goalies"]
        ok = close(tot, tw["total_to_date"], 0.06)
        check("war_arithmetic", "PASS" if ok else "FAIL",
              f"skaters {tw['skaters']} + goalies {tw['goalies']} = {tot:.2f} vs total {tw['total_to_date']}")
    else:
        check("war_arithmetic", "FAIL", "team_war missing")

    # --- CF% / xGF% recompute ---
    prob = []
    if t5.get("cf") is not None and (t5["cf"] + t5["ca"]):
        if not close(t5["cf"] / (t5["cf"] + t5["ca"]) * 100, t5["cf_pct"], 0.15):
            prob.append("cf_pct")
    if t5.get("xgf") is not None and (t5["xgf"] + t5["xga"]):
        if not close(t5["xgf"] / (t5["xgf"] + t5["xga"]) * 100, t5["xgf_pct"], 0.15):
            prob.append("xgf_pct")
    check("rate_recompute", "FAIL" if prob else "PASS",
          f"mismatch: {', '.join(prob)}" if prob else "cf_pct and xgf_pct recompute cleanly")

    # --- league table shape ---
    table = metrics.get("league_table_5v5") or []
    ranks = metrics.get("league_ranks") or {}
    ok = len(table) == 32 and any(r.get("team") == "TOR" for r in table)
    def rank_num(v) -> int:
        digits = "".join(ch for ch in str(v) if ch.isdigit())
        return int(digits) if digits else 0
    rank_ok = all(1 <= rank_num(v) <= 32 for v in ranks.values()) if ranks else False
    check("league_table_shape", "PASS" if (ok and rank_ok) else "FAIL",
          f"{len(table)} teams, TOR ranks {ranks}")

    # --- player impact sanity ---
    impact = metrics.get("player_impact") or []
    nan_bad = [p["name"] for p in impact
               if not all(math.isfinite(float(p.get(k, 0))) for k in ("war", "xgf60", "xga60"))]
    if not impact or nan_bad:
        check("impact_sanity", "FAIL", f"{len(impact)} players, non-finite: {nan_bad[:3]}")
    elif len(impact) < 20:
        check("impact_sanity", "WARN", f"only {len(impact)} players in impact table")
    else:
        check("impact_sanity", "PASS", f"{len(impact)} players, all values finite")

    # --- goalie ranges ---
    prob = []
    for g in goalies:
        if not (0.75 <= float(g.get("sv_pct", 0)) <= 1.0):
            prob.append(f"{g['goalie_name']} sv_pct {g.get('sv_pct')}")
        if abs(float(g.get("gsax", 0))) > 45:
            prob.append(f"{g['goalie_name']} gsax {g.get('gsax')}")
        if not (0.0 <= float(g.get("reb_rate", 0)) <= 0.25):
            prob.append(f"{g['goalie_name']} reb_rate {g.get('reb_rate')}")
    check("goalie_ranges", "FAIL" if prob else "PASS",
          "; ".join(prob) if prob else "sv_pct / gsax / rebound rate in range")

    # --- SOG model calibration (expected vs actual goals against) ---
    if goalies:
        xga = sum(float(g.get("xga", 0)) for g in goalies)
        ga = sum(int(g.get("goals_against", 0)) for g in goalies)
        ratio = (xga / ga) if ga else 0.0
        status = "PASS" if 0.85 <= ratio <= 1.18 else "WARN"
        check("xg_calibration", status, f"SOG model expected {xga:.1f} goals vs {ga} actual (ratio {ratio:.2f})")
    else:
        check("xg_calibration", "FAIL", "no goaltenders in metrics")

    # --- pull EV sanity ---
    lab = metrics.get("goalie_lab") or {}
    ev = lab.get("pull_ev") or {}
    vals = [v for row in ev.values() for v in row.values()]
    if not vals or not all(0.0 <= float(v) <= 1.0 for v in vals):
        check("pull_ev_sanity", "FAIL", "pull_ev missing or out of [0,1]")
    else:
        d1 = ev.get("down1") or {}
        mono = d1.get("pull_150", 0) >= d1.get("never", 0) - 0.005
        rates = lab.get("pull_rates_per_60") or {}
        rate_ok = rates.get("trail_pull", 0) > rates.get("trail_in", 0)
        status = "PASS" if (mono and rate_ok) else "WARN"
        check("pull_ev_sanity", status,
              f"down1 never {d1.get('never')} vs pull@150 {d1.get('pull_150')}; "
              f"trail rate in {rates.get('trail_in')} -> pulled {rates.get('trail_pull')}")

    # --- summary agrees with metrics ---
    prob = []
    if model.get("xgf") is not None and not close(model["xgf"], t5.get("xgf", -999), 0.05):
        prob.append("xgf")
    if model.get("cf_pct") is not None and not close(model["cf_pct"], t5.get("cf_pct", -999), 0.15):
        prob.append("cf_pct")
    s_goalies = {g.get("goalie_name"): g for g in (model.get("goaltenders") or [])}
    for g in goalies:
        sg = s_goalies.get(g["goalie_name"])
        if sg is not None and not close(sg.get("gsax", -999), g["gsax"], 0.05):
            prob.append(f"gsax {g['goalie_name']}")
    check("summary_agreement", "FAIL" if prob else "PASS",
          f"mismatch: {', '.join(prob)}" if prob else "summary matches metrics on xgf, cf_pct, GSAx")

    # --- roster WAR coverage ---
    rw = model.get("roster_war") or {}
    check("roster_war_coverage", "PASS" if len(rw) >= 20 else "WARN",
          f"{len(rw)} players with model WAR in summary")

    # --- stamped manual files freshness ---
    for fname in ("contracts.json", "prospects.json"):
        p = DATA_DIR / fname
        try:
            as_of = date.fromisoformat(json.loads(p.read_text())["as_of"])
            age = (datetime.now(timezone.utc).date() - as_of).days
            check(f"freshness_{fname}", "PASS" if age <= 45 else "WARN",
                  f"as_of {as_of} ({age} days old)")
        except Exception as exc:  # noqa: BLE001
            check(f"freshness_{fname}", "WARN", f"unreadable: {exc}")

    # --- backtest file (upgrade #10; WARN only) ---
    bt_path = DATA_DIR / "backtest.json"
    if bt_path.exists():
        try:
            bt = json.loads(bt_path.read_text())
            ok = not bt.get("error") and bt.get("games_in_sample", 0) > 0
            check("backtest_file", "PASS" if ok else "WARN",
                  f"{bt.get('games_in_sample')} games, error={bt.get('error')}")
        except Exception as exc:  # noqa: BLE001
            check("backtest_file", "WARN", f"unreadable: {exc}")
    else:
        check("backtest_file", "WARN", "backtest.json missing")

    # --- live file (written by the live workflow; never FAIL on it) ---
    live_path = DATA_DIR / "live.json"
    if live_path.exists():
        try:
            payload = json.loads(live_path.read_text())
            mode = payload.get("state") or payload.get("mode")
            ok = mode in {"IDLE", "PREGAME", "LIVE", "FINAL"}
            check("live_file", "PASS" if ok else "WARN", f"mode {mode}")
        except Exception as exc:  # noqa: BLE001
            check("live_file", "WARN", f"unreadable: {exc}")

    write_report()
    return 1 if any(c["status"] == "FAIL" for c in checks) else 0


def write_report() -> None:
    status = ("FAIL" if any(c["status"] == "FAIL" for c in checks)
              else "WARN" if any(c["status"] == "WARN" for c in checks) else "PASS")
    report = {
        "as_of": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "status": status,
        "passed": sum(1 for c in checks if c["status"] == "PASS"),
        "total": len(checks),
        "checks": checks,
    }
    (DATA_DIR / "validation.json").write_text(json.dumps(report, indent=1))
    print(f"validation: {status} ({report['passed']}/{report['total']} passed)")


if __name__ == "__main__":
    raise SystemExit(main())
