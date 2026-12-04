"""FPL-sourced xG fallback for gameweeks Understat never delivered.

Understat served a "We will come back soon" page from ~2026-10-31 onward.
``scrape_understat_xg.py`` wrote nothing, while FBref's shots-only rows kept
landing, so GW9/GW10 of 2026-27 held ~300 rows each with shots and xg = 0 --
read by ``projection/assemble.py`` as genuine zeros, dragging every rolling
attacking rate down. FPL's own element-summary history carries Opta
``expected_goals``/``expected_assists`` per fixture; on the 2026-27 overlap
(top-40 xG players, GW1-8, n=294) FPL xG correlates 0.91 with Understat but
runs ~9% lower, and xA ~33% lower -- so it is rescaled, not used raw.
"""

from __future__ import annotations

import pytest
from sqlalchemy import text

from data.db import get_session
from data.ingestors.fpl_api import _history_rows
from data.ingestors.xg_fallback import (
    FALLBACK_SOURCE,
    XgScales,
    build_fallback_rows,
    fill_xg_from_fpl,
    fit_scales,
    npxg_ratios,
)
from data.models import Gameweek, Player, PlayerGameweekStats, Team

# -- _history_rows carries FPL xG -------------------------------------------


def test_history_rows_parse_fpl_expected_stats():
    rows = _history_rows([{
        "round": 9, "fixture": 81, "opponent_team": 4, "was_home": True,
        "minutes": 90, "expected_goals": "0.41", "expected_assists": "0.07",
    }])
    assert rows[(9, 4)]["expected_goals"] == pytest.approx(0.41)
    assert rows[(9, 4)]["expected_assists"] == pytest.approx(0.07)


def test_history_rows_leave_expected_stats_null_when_fpl_omits_them():
    """Absent is not zero: a NULL tells the fallback FPL had nothing to say."""
    rows = _history_rows([{"round": 9, "opponent_team": 4, "minutes": 90}])
    assert rows[(9, 4)]["expected_goals"] is None
    assert rows[(9, 4)]["expected_assists"] is None


# -- pure fitting ------------------------------------------------------------


def test_fit_scales_is_the_ratio_of_totals():
    # (fpl_xg, fpl_xa, understat_xg, understat_xa)
    pairs = [(5.0, 2.0, 5.5, 3.0)] * 4
    scales = fit_scales(pairs)
    assert scales.xg == pytest.approx(1.1)
    assert scales.xa == pytest.approx(1.5)
    assert scales.fitted


def test_fit_scales_falls_back_to_identity_without_enough_overlap():
    scales = fit_scales([(0.3, 0.1, 0.4, 0.2)])
    assert scales == XgScales(xg=1.0, xa=1.0, fitted=False)


def test_fit_scales_clamps_an_implausible_ratio():
    scales = fit_scales([(20.0, 10.0, 200.0, 1.0)])
    assert scales.xg == 2.0
    assert scales.xa == 0.5


def test_npxg_ratio_only_for_players_with_enough_xg():
    # (player_id, xg, npxg): 7 is a penalty taker, 8 has too little xG to say
    ratios = npxg_ratios([(7, 2.0, 1.2), (7, 1.0, 0.6), (8, 0.3, 0.1)])
    assert ratios == {7: pytest.approx(0.6)}


def test_build_fallback_rows_scales_and_splits_npxg():
    fpl = {(7, 9): (0.5, 0.2), (9, 9): (0.4, 0.0)}
    rows = build_fallback_rows(fpl, XgScales(xg=1.1, xa=1.5, fitted=True), {7: 0.6})
    assert rows[(7, 9)] == {
        "xg": pytest.approx(0.55), "xa": pytest.approx(0.3),
        "npxg": pytest.approx(0.33), "xgi": pytest.approx(0.85),
    }
    # no penalty history -> npxg is all of xg
    assert rows[(9, 9)]["npxg"] == pytest.approx(rows[(9, 9)]["xg"])


# -- DB orchestration ----------------------------------------------------------

_SEASON = "2098-99"


def _seed():
    db = get_session()
    try:
        for t in ("player_xg_stats", "player_gw_stats", "gameweeks"):
            db.execute(text(f"DELETE FROM {t} WHERE season = :s"), {"s": _SEASON})
        if not db.execute(text("SELECT 1 FROM teams WHERE id = 1")).fetchone():
            db.add(Team(id=1, name="XG Test FC", short_name="XGT"))
            db.flush()
        existing = {r[0] for r in db.execute(text("SELECT id FROM players")).fetchall()}
        for pid in (9101, 9102):
            if pid not in existing:
                db.add(Player(
                    id=pid, fpl_id=pid, code=pid, first_name="fb",
                    second_name=f"p{pid}", web_name=f"fb-{pid}", team_id=1,
                    position="FWD", now_cost=7.0, cost_change_start=0.0,
                    status="a", news="",
                ))
        from datetime import datetime
        for gw, finished in ((1, True), (2, True), (3, False)):
            db.add(Gameweek(id=gw, season=_SEASON, name=f"GW{gw}",
                            deadline_time=datetime(2098, 8, gw), finished=finished))
        db.flush()
        # FPL xG: 2 players x 3 gws
        for pid, gw, xg, xa in [
            (9101, 1, 6.0, 3.0), (9102, 1, 4.0, 1.0),
            (9101, 2, 0.8, 0.2), (9102, 2, 0.5, 0.0),
            (9101, 3, 0.9, 0.1),
        ]:
            db.add(PlayerGameweekStats(
                player_id=pid, gameweek=gw, season=_SEASON, minutes=90,
                opponent_team_id=2, expected_goals=xg, expected_assists=xa,
            ))
        # Understat covered GW1 only; GW2 and the in-progress GW3 have FBref's
        # shots-only zero rows. 9102's GW3 match has not been played: no FPL
        # stats row, no FBref row.
        for pid, gw, xg, xa, npxg, shots, src in [
            (9101, 1, 6.6, 4.5, 3.96, 20, "understat"),
            (9102, 1, 4.4, 1.5, 4.4, 10, None),   # legacy row, pre-source column
            (9101, 2, 0.0, 0.0, 0.0, 3, None),
            (9101, 3, 0.0, 0.0, 0.0, 2, None),
        ]:
            db.execute(text(
                "INSERT INTO player_xg_stats (player_id, gameweek, season, xg, xa, "
                "xgi, npxg, shots, key_passes, source) "
                "VALUES (:p, :gw, :s, :xg, :xa, :xg + :xa, :npxg, :shots, 0, :src)"
            ), {"p": pid, "gw": gw, "s": _SEASON, "xg": xg, "xa": xa,
                "npxg": npxg, "shots": shots, "src": src})
        db.commit()
    finally:
        db.close()


def _xg_rows():
    db = get_session()
    try:
        return {
            (r.player_id, r.gameweek): r
            for r in db.execute(text(
                "SELECT player_id, gameweek, xg, xa, npxg, shots, source "
                "FROM player_xg_stats WHERE season = :s"
            ), {"s": _SEASON})
        }
    finally:
        db.close()


def test_fill_writes_every_uncovered_gameweek_with_played_fpl_rows():
    _seed()
    report = fill_xg_from_fpl(_SEASON)

    # GW1 covered by Understat. GW3 is in progress (finished = 0) and is filled
    # anyway -- see test_an_in_progress_gameweek_is_filled_for_players_who_played.
    assert report.gameweeks == [2, 3]
    assert report.scales.xg == pytest.approx(1.1)   # 11.0 / 10.0
    assert report.scales.xa == pytest.approx(1.5)   # 6.0 / 4.0
    rows = _xg_rows()
    # Understat's GW1 untouched
    assert rows[(9101, 1)].xg == pytest.approx(6.6)
    assert rows[(9101, 1)].source == "understat"
    # GW2 filled, FBref's shots kept, player 9101's npxg ratio (0.6) applied
    assert rows[(9101, 2)].xg == pytest.approx(0.88)
    assert rows[(9101, 2)].npxg == pytest.approx(0.528)
    assert rows[(9101, 2)].shots == 3
    assert rows[(9101, 2)].source == FALLBACK_SOURCE
    assert rows[(9102, 2)].xg == pytest.approx(0.55)


def test_fill_is_idempotent_and_does_not_fit_on_its_own_output():
    _seed()
    first = fill_xg_from_fpl(_SEASON)
    second = fill_xg_from_fpl(_SEASON)
    assert second.gameweeks == first.gameweeks == [2, 3]
    assert second.scales == first.scales
    assert _xg_rows()[(9101, 2)].xg == pytest.approx(0.88)


def test_an_in_progress_gameweek_is_filled_for_players_who_played():
    """Audit 2026-12-04. FPL flips ``finished`` well after the last match, and
    the bot runs before it does, so gating on ``finished`` meant the newest
    gameweek ALWAYS read as zero xG at decision time: GW13 had 134 players
    with shots and not one row with xg > 0 when the GW14 decision was made.
    FPL publishes a player's xG as soon as his own match is played."""
    _seed()
    fill_xg_from_fpl(_SEASON)
    rows = _xg_rows()

    assert rows[(9101, 3)].xg == pytest.approx(0.99)  # 0.9 x 1.1
    assert rows[(9101, 3)].source == FALLBACK_SOURCE
    assert rows[(9101, 3)].shots == 2
    # Not played yet: nothing invented.
    assert (9102, 3) not in rows
