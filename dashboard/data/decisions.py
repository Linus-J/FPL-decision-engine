"""Decision history queries for the dashboard: past logged decisions with
projected vs (once backfilled) actual outcomes, and the latest chip/transfer
plan for display-only surfacing."""

from __future__ import annotations

import json

import pandas as pd
from sqlalchemy import bindparam, text
from sqlalchemy.orm import Session

from config.strategy import POSITION_ORDER


def get_decision_history(
    db: Session, limit_gws: int = 20, sim_manager_id: int | None = None
) -> pd.DataFrame:
    """One row per decision entry within the last ``limit_gws`` gameweeks,
    most recent first, with ``details`` parsed from JSON. ``sim_manager_id``
    (optional): ``None`` (default, every existing call site) reads the real
    ``decision_log`` unchanged; a value reads that persona's own
    ``sim_decision_log`` rows instead. ``sim_decision_log`` has no
    ``dry_run`` column (every sim decision is inherently simulated) --
    reported as a constant ``True`` so the page's rendering stays
    unchanged either way."""
    table = "sim_decision_log" if sim_manager_id is not None else "decision_log"
    sim_filter = " AND sim_manager_id = :sim_manager_id" if sim_manager_id is not None else ""
    dry_run_col = "1 AS dry_run" if sim_manager_id is not None else "dry_run"
    params: dict = {"sim_manager_id": sim_manager_id} if sim_manager_id is not None else {}

    max_gw_row = db.execute(
        text(f"SELECT MAX(gameweek) FROM {table} WHERE 1=1{sim_filter}"), params
    ).fetchone()
    max_gw = max_gw_row[0] if max_gw_row and max_gw_row[0] is not None else 0

    query = text(f"""
        SELECT id, gameweek, decision_type, details, projected_gain,
               actual_outcome, {dry_run_col}, created_at
        FROM {table}
        WHERE gameweek >= :min_gw{sim_filter}
        ORDER BY gameweek DESC, created_at DESC
    """)
    df = pd.read_sql(query, db.bind, params={**params, "min_gw": max_gw - limit_gws + 1})
    if not df.empty:
        df["details"] = df["details"].apply(json.loads)
        df["dry_run"] = df["dry_run"].astype(bool)
    return df


def _latest_lineup(db: Session) -> tuple[int, dict] | None:
    """(gameweek, details) of the decision that stands for the newest gameweek."""
    row = db.execute(
        text(
            "SELECT gameweek, details FROM decision_log WHERE decision_type = 'lineup' "
            "ORDER BY gameweek DESC, created_at DESC LIMIT 1"
        )
    ).fetchone()
    return (int(row[0]), json.loads(row[1])) if row else None


def get_latest_chip_plan(db: Session) -> dict | None:
    """The chip decision for the newest decided gameweek.

    Read off that gameweek's lineup row, which records the chip verdict every
    week -- including "no chip". A ``chip`` row is written only when a chip IS
    recommended, so the newest one was GW7's wildcard, shown as the "next
    chip" every week since (audit 2026-12-04). The chip rows are the fallback
    for a log that predates the lineup fields."""
    lineup = _latest_lineup(db)
    if lineup is not None and "chip_reason" in lineup[1]:
        gw, details = lineup
        return {
            "gameweek": gw,
            "chip": details.get("chip_considered"),
            "reason": details.get("chip_reason"),
            "expected_gain": details.get("chip_expected_gain") or 0.0,
        }
    row = db.execute(
        text(
            "SELECT details, projected_gain, gameweek FROM decision_log "
            "WHERE decision_type = 'chip' ORDER BY created_at DESC LIMIT 1"
        )
    ).fetchone()
    if not row:
        return None
    details = json.loads(row[0])
    return {
        "gameweek": row[2],
        "chip": details.get("chip"),
        "reason": details.get("reason"),
        "expected_gain": row[1],
    }


def get_latest_transfer_plan(db: Session) -> dict | None:
    """The transfers for the newest decided gameweek, or None if it has none.

    Scoped to the newest lineup's gameweek so an older week's transfers are
    never shown as the current plan."""
    lineup = _latest_lineup(db)
    scope = " AND gameweek = :gw" if lineup is not None else ""
    row = db.execute(
        text(
            "SELECT details, projected_gain, gameweek FROM decision_log "
            f"WHERE decision_type = 'transfers'{scope} ORDER BY created_at DESC LIMIT 1"
        ),
        {"gw": lineup[0]} if lineup is not None else {},
    ).fetchone()
    if not row:
        return None
    details = json.loads(row[0])
    incoming = details.get("transfers_in", [])
    outgoing = details.get("transfers_out", [])
    positions = positions_for(db, incoming + outgoing)
    return {
        "gameweek": row[2],
        "transfers_in": paired_order(incoming, positions),
        "transfers_out": paired_order(outgoing, positions),
        "hits_taken": details.get("hits_taken", 0),
        "net_xpts_gain": row[1],
    }


def positions_for(db: Session, transfers: list[dict]) -> dict[int, str]:
    """Map player id -> position for every player named in ``transfers``.
    Shared with the site export, which publishes the same pairs."""
    ids = {t["player_id"] for t in transfers if t.get("player_id") is not None}
    if not ids:
        return {}
    rows = db.execute(
        text("SELECT id, position FROM players WHERE id IN :ids").bindparams(
            bindparam("ids", expanding=True)
        ),
        {"ids": sorted(ids)},
    ).fetchall()
    return {r[0]: r[1] for r in rows}


def paired_order(transfers: list[dict], positions: dict[int, str]) -> list[dict]:
    """Order a transfer list by position so that zipping the in-list against
    the out-list pairs each arriving player with the departing one they
    actually replace.

    The optimiser now emits both lists in this order, but rows logged before
    that fix are stored crossed AND carry no ``position`` key, so sorting what
    is stored would not be enough -- the position is looked up and attached
    here. That repairs history as well as anything written since, and keeps the
    invariant a property of the read path rather than of whichever writer
    happened to produce the row.

    A player who has left the game entirely may no longer have a row in
    ``players``; he keeps an empty position and sorts to the end rather than
    disappearing from a plan that really did transfer him.
    """
    enriched = [
        {**t, "position": t.get("position") or positions.get(t.get("player_id"), "")}
        for t in transfers
    ]
    # Position only, and nothing else: the sort is stable, so players who
    # share a position -- or whose position could not be resolved at all --
    # keep the order they were stored in. Any pairing among same-position
    # swaps is equally true, so there is no second key worth imposing, and
    # adding one would reshuffle rows the fix has no business touching.
    return sorted(
        enriched,
        key=lambda t: POSITION_ORDER.get(t["position"], len(POSITION_ORDER)),
    )


def get_projected_vs_actual(
    db: Session, season: str, entry_id: int | None, hit_cost: float,
) -> pd.DataFrame:
    """One row per gameweek, both series on the same basis (audit 2026-12-04).

    The old chart plotted every lineup row, so each re-run of a gameweek drew
    a vertical jump, and the actual line only appeared where a scored row sat
    next to another. It also compared projected points before hits against
    actual points after them.

    - ``projected``: the decision that stood at the deadline (newest lineup
      row for the gameweek, the scorer's rule), minus its hits.
    - ``actual``: FPL's own record for the entry -- gameweek points minus
      transfer cost -- so a gameweek the bot did not log (GW12) still has
      one, once FPL marks it finished. Falls back to the backfilled
      ``actual_outcome``.
    - ``chip``: what FPL says was played. A Triple Captain or Bench Boost
      week's actual includes points the projection does not, so those
      weeks are flagged rather than compared.
    """
    lineups = db.execute(
        text(
            "SELECT t1.gameweek, t1.details, t1.projected_gain, t1.actual_outcome "
            "FROM decision_log t1 WHERE t1.decision_type = 'lineup' AND t1.created_at = ("
            "  SELECT MAX(t2.created_at) FROM decision_log t2 "
            "  WHERE t2.decision_type = 'lineup' AND t2.gameweek = t1.gameweek)"
        )
    ).fetchall()
    rows: dict[int, dict] = {}
    for gw, details_json, projected, outcome in lineups:
        hits = int(json.loads(details_json).get("hits_taken") or 0)
        rows[int(gw)] = {
            "projected": None if projected is None else float(projected) - hits * hit_cost,
            "actual": None if outcome is None else float(outcome),
            "chip": None,
        }
    if entry_id:
        # Finished gameweeks only: FPL's row for the gameweek in progress
        # holds provisional points that still move (review of 2026-12-04).
        for gw, points, cost in db.execute(
            text(
                "SELECT e.gameweek, e.points, e.transfers_cost FROM entry_gameweek e "
                "JOIN gameweeks g ON g.season = e.season AND g.id = e.gameweek "
                "WHERE e.season = :s AND e.entry_id = :e AND g.finished = 1"
            ),
            {"s": season, "e": entry_id},
        ).fetchall():
            row = rows.setdefault(int(gw), {"projected": None, "actual": None, "chip": None})
            row["actual"] = float(points) - float(cost or 0)
        for gw, chip in db.execute(
            text("SELECT gameweek, chip FROM chip_usage WHERE season = :s AND entry_id = :e"),
            {"s": season, "e": entry_id},
        ).fetchall():
            if int(gw) in rows:
                rows[int(gw)]["chip"] = chip
    columns = ["gameweek", "projected", "actual", "chip"]
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(
        [{"gameweek": gw, **v} for gw, v in sorted(rows.items())], columns=columns,
    )
