"""xg_fallback.py — fill Understat's missing gameweeks with rescaled FPL xG.

Understat went into maintenance ("We will come back soon") around
2026-10-31 and stayed there for weeks. ``scrape_understat_xg.py`` wrote
nothing, FBref's shots-only rows kept landing, and GW9/GW10 of 2026-27 ended
up with ~300 rows each carrying shots and xg = 0. ``projection/assemble.py``
LEFT JOINs ``player_xg_stats`` and COALESCEs to 0, so those read as genuine
zeros and dragged every rolling attacking rate down.

FPL's own element-summary history carries Opta ``expected_goals`` and
``expected_assists`` per fixture (stored on ``player_gw_stats`` by the live
ingest). It is the same idea measured by a different provider: on the
2026-27 overlap (top-40 xG players, GW1-8, n=294) per-gameweek xG correlated
0.91 with Understat but totalled ~9% lower, xA 0.76 and ~33% lower. The model
was fitted on Understat's scale, so FPL values are rescaled by ratios fitted
on this season's overlap before they are written.

Rules, all deliberate:

* Every gameweek with PLAYED FPL rows and no Understat xG at all is filled --
  including one still in progress. A gameweek any Understat row covers is
  left alone, so this never competes with the real source. Only players
  whose match has been played (``minutes > 0``) get a row, so nothing is
  invented for a match not yet kicked off.

  This was "finished gameweeks only" until 2026-12-04. FPL flips
  ``finished`` well after the last match and the bot runs before it does,
  so the newest gameweek always read as zero xG at decision time: GW13 had
  134 players with shots and no row with xg > 0 when GW14 was decided. A
  later run re-fills the gameweek as more of its matches are played.
* Rows are written with ``source = 'fpl_fallback'``. The Understat writer
  stamps ``source = 'understat'`` and overwrites them when it comes back.
* Fallback rows never feed the scale or npxg fits -- the fit would otherwise
  drift toward its own output.
* ``npxg`` uses each player's own season npxg/xg ratio (penalty takers sit
  well below 1). FPL publishes no non-penalty split, and npxg = xg would
  double-count a taker's penalties alongside the penalty-duty channel.
* ``shots``/``key_passes`` are not touched: FBref's shots stay as written.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from sqlalchemy import text

from data.db import get_session
from data.ingestors.fbref import _write_xg_rows

logger = logging.getLogger(__name__)

FALLBACK_SOURCE = "fpl_fallback"

# Below this much FPL xG/xA mass in the overlap the ratio is noise; use 1.0.
_MIN_XG_MASS = 3.0
_MIN_XA_MASS = 1.0
# A provider-to-provider scale outside this band is a data problem, not a
# calibration -- clamp it rather than letting it multiply every projection.
_SCALE_BOUNDS = (0.5, 2.0)
# A player needs this much season xG before his own npxg/xg ratio is trusted.
_MIN_PLAYER_XG_FOR_NPXG = 1.0


@dataclass(frozen=True)
class XgScales:
    xg: float
    xa: float
    fitted: bool


@dataclass(frozen=True)
class FallbackReport:
    gameweeks: list[int]
    rows_written: int
    scales: XgScales
    skipped_gameweeks: list[int] = field(default_factory=list)


def _clamp(value: float) -> float:
    low, high = _SCALE_BOUNDS
    return min(max(value, low), high)


def fit_scales(pairs: list[tuple[float, float, float, float]]) -> XgScales:
    """Understat/FPL ratio of totals from ``(fpl_xg, fpl_xa, us_xg, us_xa)``.

    Ratio of totals rather than a per-row regression: it is what preserves a
    season's total attacking mass, which is what rolling rates are built on.
    """
    fpl_xg = sum(p[0] for p in pairs)
    fpl_xa = sum(p[1] for p in pairs)
    us_xg = sum(p[2] for p in pairs)
    us_xa = sum(p[3] for p in pairs)
    if fpl_xg < _MIN_XG_MASS or fpl_xa < _MIN_XA_MASS:
        return XgScales(xg=1.0, xa=1.0, fitted=False)
    return XgScales(xg=_clamp(us_xg / fpl_xg), xa=_clamp(us_xa / fpl_xa), fitted=True)


def npxg_ratios(rows: list[tuple[int, float, float]]) -> dict[int, float]:
    """``{player_id: npxg / xg}`` from ``(player_id, xg, npxg)`` rows."""
    totals: dict[int, list[float]] = {}
    for player_id, xg, npxg in rows:
        acc = totals.setdefault(player_id, [0.0, 0.0])
        acc[0] += xg
        acc[1] += npxg
    return {
        pid: min(npxg / xg, 1.0)
        for pid, (xg, npxg) in totals.items()
        if xg >= _MIN_PLAYER_XG_FOR_NPXG
    }


def build_fallback_rows(
    fpl: dict[tuple[int, int], tuple[float, float]],
    scales: XgScales,
    npxg_ratio: dict[int, float],
) -> dict[tuple[int, int], dict]:
    """``{(player_id, gw): player_xg_stats fields}`` from FPL ``(xg, xa)``."""
    out: dict[tuple[int, int], dict] = {}
    for (player_id, gw), (fpl_xg, fpl_xa) in fpl.items():
        xg = round(fpl_xg * scales.xg, 4)
        xa = round(fpl_xa * scales.xa, 4)
        out[(player_id, gw)] = {
            "xg": xg,
            "xa": xa,
            "npxg": round(xg * npxg_ratio.get(player_id, 1.0), 4),
            "xgi": round(xg + xa, 4),
        }
    return out


# A row is real (not ours) if it carries xG and is not a fallback row. NULL
# source covers every row written before the column existed.
_REAL_ROW = "x.xg > 0 AND (x.source IS NULL OR x.source != :fb)"


def _covered(db, season: str) -> set[int]:
    """Gameweeks Understat has delivered real xG for."""
    return {
        r[0] for r in db.execute(text(
            f"SELECT DISTINCT x.gameweek FROM player_xg_stats x "
            f"WHERE x.season = :s AND {_REAL_ROW}"
        ), {"s": season, "fb": FALLBACK_SOURCE})
    }


def _fpl_by_player_gw(db, season: str) -> dict[tuple[int, int], tuple[float, float]]:
    """FPL xG/xA summed per (player, gw) -- a DGW's two fixtures combine."""
    rows = db.execute(text(
        "SELECT player_id, gameweek, SUM(expected_goals), SUM(COALESCE(expected_assists, 0)) "
        "FROM player_gw_stats "
        "WHERE season = :s AND expected_goals IS NOT NULL AND minutes > 0 "
        "GROUP BY player_id, gameweek"
    ), {"s": season})
    return {(int(p), int(gw)): (float(xg), float(xa)) for p, gw, xg, xa in rows}


def fill_xg_from_fpl(season: str) -> FallbackReport:
    """Fill every Understat-less gameweek of ``season`` that has played FPL
    rows -- finished or still in progress -- from FPL xG."""
    db = get_session()
    try:
        covered = _covered(db, season)
        finished = [
            r[0] for r in db.execute(text(
                "SELECT id FROM gameweeks WHERE season = :s AND finished = 1 ORDER BY id"
            ), {"s": season})
        ]
        fpl = _fpl_by_player_gw(db, season)
        real = db.execute(text(
            "SELECT x.player_id, x.gameweek, x.xg, x.xa, x.npxg "
            "FROM player_xg_stats x WHERE x.season = :s AND "
            "(x.source IS NULL OR x.source != :fb)"
        ), {"s": season, "fb": FALLBACK_SOURCE}).fetchall()
    finally:
        db.close()

    real_in_covered = [r for r in real if r[1] in covered]
    pairs = [
        (*fpl[(r[0], r[1])], float(r[2]), float(r[3]))
        for r in real_in_covered if (r[0], r[1]) in fpl
    ]
    scales = fit_scales(pairs)
    ratios = npxg_ratios([(r[0], float(r[2]), float(r[4])) for r in real_in_covered])

    fpl_gws = {gw for (_p, gw) in fpl}
    fill_gws = sorted(gw for gw in fpl_gws if gw not in covered)
    # Finished gameweeks with neither source: the attacking signal is zero there.
    skipped = [gw for gw in finished if gw not in covered and gw not in fpl_gws]
    if not fill_gws:
        if skipped:
            logger.warning(
                "xG fallback %s: GW%s have no xG from Understat OR FPL -- the "
                "attacking signal reads as zero there", season, skipped,
            )
        return FallbackReport([], 0, scales, skipped)

    rows = build_fallback_rows(
        {k: v for k, v in fpl.items() if k[1] in fill_gws}, scales, ratios
    )
    written = _write_xg_rows(season, rows, source=FALLBACK_SOURCE)
    level = logging.WARNING if not scales.fitted else logging.INFO
    logger.log(
        level,
        "xG fallback %s: Understat has no xG for GW%s -- wrote %d player-GW "
        "rows from FPL's Opta xG, scaled xg x%.3f / xa x%.3f (%s). Understat "
        "overwrites these when it publishes the gameweek.",
        season, fill_gws, written, scales.xg, scales.xa,
        "fitted on this season's overlap" if scales.fitted
        else "UNFITTED: not enough overlap, raw FPL scale",
    )
    return FallbackReport(fill_gws, written, scales, skipped)
