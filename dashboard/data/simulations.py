"""Simulation read-outs for the dashboard.

Delegates to ``simulation/analysis.py`` (P2.5) rather than querying
``sim_decision_log`` directly. That module is the season's read-out and
already handles two things this page previously got wrong:

- **Re-decided gameweeks.** A gameweek can be decided more than once (a
  rerun, refining the squad as news lands), which appends another lineup
  row. Summing them double-counted that week.
- **The paired comparison.** Personas share a season, so the difference
  against the baseline control carries far less variance than any absolute
  total. Ranking on ``total_actual`` alone reads a season of shared luck as
  if it were signal.
"""

from __future__ import annotations

import pandas as pd
from sqlalchemy import text
from sqlalchemy.orm import Session

from simulation.analysis import axis_effect, calibration, persona_season_summary


def get_leaderboard(db: Session, season: str) -> pd.DataFrame:
    """One row per persona that has scored a gameweek, best first.

    Reuses the caller's session so the whole page runs on one connection.
    """
    summary = persona_season_summary(season, db)
    if summary.empty:
        return summary
    return summary.rename(columns={"sim_manager_id": "id"})


def get_axis_effects(season: str, db: Session | None = None) -> pd.DataFrame:
    """Per swept parameter, the value tried against what it scored."""
    return axis_effect(season, db)


def get_calibration(season: str, db: Session | None = None) -> pd.DataFrame:
    """Per-gameweek predicted vs actual across the cohort."""
    return calibration(season, db)


def get_real_squad_cumulative_actual(
    db: Session, season: str | None = None, entry_id: int | None = None,
) -> float:
    """The real bot's own cumulative scored points.

    FPL's entry history when it is available (audit 2026-12-04): summing the
    decision log left out GW12, which had no logged decision, and showed 640
    against a real 697. Net of transfer costs, as FPL's own total is.

    Otherwise, the decision log deduplicated per gameweek for the same reason
    as above -- the real squad's log is re-written whenever a gameweek's
    decision is re-run, and pre-season it was re-run several times.
    """
    if season and entry_id:
        total = _entry_points(db, season, entry_id)
        if total is not None:
            return total
    rows = db.execute(
        text(
            "SELECT gameweek, actual_outcome, created_at FROM decision_log "
            "WHERE decision_type = 'lineup' AND actual_outcome IS NOT NULL "
            "ORDER BY gameweek, created_at"
        )
    ).fetchall()
    if not rows:
        return 0.0
    latest_per_gw = {int(gw): float(outcome) for gw, outcome, _ in rows}
    return float(sum(latest_per_gw.values()))


def _entry_points(
    db: Session, season: str, entry_id: int, gameweeks: list[int] | None = None,
) -> float | None:
    """FPL's net points for the entry over finished gameweeks (optionally only
    ``gameweeks``); None when FPL's history has none of them. The gameweek in
    progress is excluded: its points are provisional and still move."""
    gw_filter = ""
    params: dict = {"s": season, "e": entry_id}
    if gameweeks is not None:
        if not gameweeks:
            return None
        gw_filter = f" AND e.gameweek IN ({','.join(str(int(g)) for g in gameweeks)})"
    total = db.execute(
        text(
            "SELECT SUM(e.points - COALESCE(e.transfers_cost, 0)), COUNT(*) "
            "FROM entry_gameweek e JOIN gameweeks g ON g.season = e.season AND g.id = e.gameweek "
            f"WHERE e.season = :s AND e.entry_id = :e AND g.finished = 1{gw_filter}"
        ),
        params,
    ).fetchone()
    if not total or not total[1]:
        return None
    return float(total[0] or 0.0)


def get_real_squad_on_cohort_basis(
    db: Session, season: str, entry_id: int | None,
) -> tuple[float | None, int]:
    """The real entry's FPL points over exactly the gameweeks the persona
    cohort has been scored on, and how many that is -- the number that can
    sit next to the leaderboard. The FPL total covers gameweeks the personas
    never logged (GW12) and so is not comparable to it."""
    gws = [
        int(r[0]) for r in db.execute(
            text(
                "SELECT DISTINCT d.gameweek FROM sim_decision_log d "
                "JOIN sim_managers m ON m.id = d.sim_manager_id "
                "WHERE m.season = :s AND d.decision_type = 'lineup' "
                "AND d.actual_outcome IS NOT NULL"
            ),
            {"s": season},
        ).fetchall()
    ]
    if not entry_id:
        return None, len(gws)
    return _entry_points(db, season, entry_id, gws), len(gws)
