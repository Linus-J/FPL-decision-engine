"""Opta xG/xA and FPL's own DefCon counts as the rate sources (2026-12-12).

The measurement behind the switch is in config/strategy.py (DataSourceRules).
These tests pin the plumbing: NULL means "not published", never zero; npxG
takes penalties out at Opta's price; FPL's defensive counts win over the
scraped events where both exist and the events fill in where FPL is silent.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from config.strategy import DATA_SOURCES
from data.ingestors.fbref import map_summary_row
from data.ingestors.fpl_api import _history_rows
from projection.assemble import apply_opta_xg, defcon_counts, merge_fpl_defcon

_spec = importlib.util.spec_from_file_location(
    "backfill_history", Path(__file__).resolve().parents[1] / "scripts" / "backfill_history.py"
)
backfill_history = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(backfill_history)


def test_the_live_sources_are_opta_and_fpl():
    assert DATA_SOURCES.xg_source == "opta"
    assert DATA_SOURCES.defcon_source == "fpl"
    assert DATA_SOURCES.opta_penalty_xg == pytest.approx(0.79)


# --- archive backfill --------------------------------------------------------

def _archive(rows):
    cols = ["element", "GW", "opponent_team", "expected_goals", "expected_assists"]
    return pd.DataFrame(rows, columns=cols)


def test_a_gameweek_of_all_zero_xg_is_unpublished_not_zero():
    """2022-23 GW1-15 carry expected_goals = 0 for everyone: FPL had no Opta
    xG yet. Stored as 0 it would read as a season of nobody shooting."""
    df = _archive([
        (1, 1, 5, 0.0, 0.0), (2, 1, 6, 0.0, 0.0),   # unpublished gameweek
        (1, 2, 7, 0.4, 0.1), (2, 2, 8, 0.0, 0.0),   # real; player 2 just had none
    ])
    rows = {(r["element"], r["GW"]): r for r in backfill_history.opta_update_rows(df)}
    assert rows[(1, 1)]["expected_goals"] is None
    assert rows[(2, 1)]["expected_assists"] is None
    assert rows[(1, 2)]["expected_goals"] == pytest.approx(0.4)
    assert rows[(2, 2)]["expected_goals"] == 0.0  # a real zero survives


def test_defcon_columns_are_ints_and_absent_ones_are_skipped():
    df = _archive([(1, 3, 4, 0.2, 0.0)])
    df["tackles"] = [3.0]
    df["clearances_blocks_interceptions"] = [7.0]
    (row,) = backfill_history.opta_update_rows(df)
    assert row["tackles"] == 3 and isinstance(row["tackles"], int)
    assert row["clearances_blocks_interceptions"] == 7
    assert "recoveries" not in row  # this archive season has no such column
    assert row["opponent_team_id"] == 4


def test_an_archive_without_any_opta_column_yields_nothing():
    df = pd.DataFrame({"element": [1], "GW": [1], "opponent_team": [2], "minutes": [90]})
    assert backfill_history.opta_update_rows(df) == []


# --- live FPL history --------------------------------------------------------

def test_history_rows_carry_fpl_defcon_counts_and_keep_null_when_absent():
    rows = _history_rows([
        {"round": 5, "opponent_team": 3, "fixture": 41, "was_home": True,
         "tackles": 2, "clearances_blocks_interceptions": 6, "recoveries": 4,
         "defensive_contribution": 8, "expected_goals": "0.10"},
        {"round": 6, "opponent_team": 9, "fixture": 52, "was_home": False},
    ])
    assert rows[(5, 3)]["clearances_blocks_interceptions"] == 6
    assert rows[(5, 3)]["defensive_contribution"] == 8
    assert rows[(6, 9)]["tackles"] is None  # FPL said nothing: not zero


def test_history_rows_carry_fpl_penalty_counts_and_keep_null_when_absent():
    rows = _history_rows([
        {"round": 5, "opponent_team": 3, "penalties_missed": 1, "penalties_saved": 0},
        {"round": 6, "opponent_team": 9},
    ])
    assert rows[(5, 3)]["penalties_missed"] == 1
    assert rows[(5, 3)]["penalties_saved"] == 0  # a real zero
    assert rows[(6, 9)]["penalties_saved"] is None  # FPL said nothing


# --- FBref penalty attempts -------------------------------------------------

def test_fbref_records_penalty_attempts_including_a_real_zero():
    taker = map_summary_row({"Performance PK": 1, "Performance PKatt": 2})
    assert taker["penalties_attempted"] == 2
    assert taker["penalties_missed"] == 1
    none_taken = map_summary_row({"Performance PK": 0, "Performance PKatt": 0})
    assert none_taken["penalties_attempted"] == 0
    assert "penalties_attempted" not in map_summary_row({"Performance Gls": 1})


# --- Opta read path ------------------------------------------------------------

def _stats(rows):
    cols = ["player_id", "gameweek", "season", "xg", "xa", "xgi", "npxg", "opta_xg", "opta_xa"]
    return pd.DataFrame(rows, columns=cols)


def test_opta_replaces_understat_and_takes_penalties_out_of_npxg():
    df = _stats([
        # Understat said 1.0; Opta says 1.29 including one penalty at 0.79.
        (1, 4, "2026-27", 1.0, 0.2, 1.2, 0.24, 1.29, 0.3),
    ])
    pens = pd.DataFrame({"player_id": [1], "gameweek": [4], "pens": [1.0]})
    out = apply_opta_xg(df, pens, penalty_xg=0.79)
    row = out.iloc[0]
    assert row["xg"] == pytest.approx(1.29)
    assert row["xa"] == pytest.approx(0.3)
    assert row["npxg"] == pytest.approx(0.50)
    assert row["xgi"] == pytest.approx(1.59)
    assert "opta_xg" not in out.columns


def test_object_dtype_inputs_and_a_zero_xg_gameweek_do_not_divide_by_zero():
    # The live 2026-12-12 run: the UNION in load_penalty_attempts returned
    # `pens` as object dtype, so a player-GW with 0.0 Opta xG raised a
    # Python ZeroDivisionError instead of a masked NaN.
    df = _stats([
        (1, 5, "2025-26", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        (2, 5, "2025-26", 0.5, 0.1, 0.6, 0.5, 0.9, 0.1),
    ]).astype({"opta_xg": object, "opta_xa": object})
    pens = pd.DataFrame(
        {"player_id": [1, 2], "gameweek": [5, 5], "pens": pd.Series([0, 1], dtype=object)}
    )
    out = apply_opta_xg(df, pens, penalty_xg=0.79)
    assert out["npxg"].iloc[0] == 0.0
    assert out["npxg"].iloc[1] == pytest.approx(0.9 - 0.79)
    assert out["npxg"].dtype == float


def test_a_double_gameweek_penalty_is_spread_over_both_fixtures_by_xg():
    df = _stats([
        (1, 7, "2026-27", 0, 0, 0, 0, 0.99, 0.0),   # took the penalty here
        (1, 7, "2026-27", 0, 0, 0, 0, 0.33, 0.0),
    ])
    pens = pd.DataFrame({"player_id": [1], "gameweek": [7], "pens": [1.0]})
    out = apply_opta_xg(df, pens, penalty_xg=0.79)
    assert out["npxg"].sum() == pytest.approx(1.32 - 0.79)
    assert out["npxg"].iloc[0] == pytest.approx(0.53 * 0.75)


def test_rows_without_opta_keep_understat_untouched():
    df = _stats([(1, 3, "2022-23", 0.6, 0.1, 0.7, 0.6, np.nan, np.nan)])
    out = apply_opta_xg(df, pd.DataFrame(columns=["player_id", "gameweek", "pens"]), 0.79)
    assert out.iloc[0][["xg", "xa", "npxg"]].tolist() == [0.6, 0.1, 0.6]


def test_npxg_never_goes_negative_and_a_blind_gameweek_is_reported(caplog):
    df = _stats([
        (1, 2, "2026-27", 0, 0, 0, 0, 0.5, 0.0),   # missed pen, little else
        (2, 9, "2026-27", 0, 0, 0, 0, 0.8, 0.0),   # GW9: no penalty record
    ])
    pens = pd.DataFrame({"player_id": [1], "gameweek": [2], "pens": [1.0]})
    with caplog.at_level("WARNING"):
        out = apply_opta_xg(df, pens, penalty_xg=0.79)
    assert out["npxg"].iloc[0] == 0.0
    assert out["npxg"].iloc[1] == pytest.approx(0.8)
    assert "GW[9]" in caplog.text


# --- FPL DefCon read path ---------------------------------------------------

def _events(rows):
    cols = ["player_id", "gameweek", "season", "clearances", "blocks", "interceptions",
            "tackles", "recoveries", "dribbles"]
    return pd.DataFrame(rows, columns=cols)


def test_fpl_counts_win_and_events_fill_where_fpl_is_silent():
    events = _events([
        (1, 1, "s", 3, 1, 1, 2, 4, 1),   # FPL has this one too
        (2, 1, "s", 2, 0, 1, 1, 3, 0),   # FPL silent: events stand
    ])
    fpl = pd.DataFrame({
        "player_id": [1, 3], "gameweek": [1, 1], "season": ["s", "s"],
        "fpl_cbi": [9, 5], "fpl_tackles": [3, 1], "fpl_recoveries": [6, 2],
    })
    c = defcon_counts(merge_fpl_defcon(events, fpl)).set_index("player_id")
    assert c.loc[1, "cbit"] == 12 and c.loc[1, "cbirt"] == 18
    assert c.loc[2, "cbit"] == 4 and c.loc[2, "cbirt"] == 7
    # Player 3 no scraper matched: FPL still credits him, dribbles default 0.
    assert c.loc[3, "cbit"] == 6 and c.loc[3, "dribbles"] == 0


def test_without_fpl_counts_the_events_basis_is_unchanged():
    events = _events([(1, 1, "s", 3, 1, 1, 2, 4, 1)])
    c = defcon_counts(merge_fpl_defcon(events, pd.DataFrame()))
    assert c["cbit"].iat[0] == 7 and c["cbirt"].iat[0] == 11


# --- weekly run: Understat is advisory once nothing reads it ------------------

def test_an_advisory_failure_is_recorded_but_does_not_degrade_the_run():
    from scripts.weekly_run_log import RunRecord, StepRecord

    understat = StepRecord(name="scripts/scrape_understat_xg.py", exit_code=1, advisory=True)
    fbref = StepRecord(name="scripts/scrape_fbref.py", exit_code=0)
    assert understat.failed and not understat.problem and not understat.noisy
    run = RunRecord(started_at="t", argv=[], season="s", log_file="l", steps=[understat, fbref])
    run.finalise(0.0)
    assert run.status == "ok"
    fbref.exit_code = 1
    run.finalise(0.0)
    assert run.status == "degraded"


def test_an_advisory_outage_still_shows_as_a_recurring_problem():
    from scripts.weekly_history import recurring_problems

    step = {"name": "scripts/scrape_understat_xg.py", "exit_code": 1, "advisory": True}
    runs = [{"started_at": f"r{i}", "steps": [step]} for i in range(3)]
    assert recurring_problems(runs) == [("scripts/scrape_understat_xg.py", 3, "r0")]


# --- quality gate: FPL still sending what the model reads ---------------------

def _seed_gw_stats(season, rows):
    """(player_id, minutes, expected_goals, cbi) -> player_gw_stats, GW1."""
    from sqlalchemy import text

    from data.db import get_session
    from data.models import Player, Team

    db = get_session()
    try:
        db.execute(text("DELETE FROM player_gw_stats WHERE season = :s"), {"s": season})
        if not db.execute(text("SELECT 1 FROM teams WHERE id = 1")).fetchone():
            db.add(Team(id=1, name="Opta Test FC", short_name="OTF"))
            db.flush()
        existing = {r[0] for r in db.execute(text("SELECT id FROM players")).fetchall()}
        for pid, *_ in rows:
            if pid not in existing:
                db.add(Player(
                    id=pid, fpl_id=pid, code=pid, first_name="o", second_name=f"t{pid}",
                    web_name=f"opta-{pid}", team_id=1, position="DEF", now_cost=4.5,
                    cost_change_start=0.0, status="a", news="",
                ))
        db.flush()
        for pid, minutes, xg, cbi in rows:
            db.execute(text(
                "INSERT INTO player_gw_stats (player_id, gameweek, season, minutes, "
                "total_points, goals_scored, assists, clean_sheets, goals_conceded, "
                "saves, yellow_cards, red_cards, bonus, bps, selected, transfers_in, "
                "transfers_out, value, opponent_team_id, expected_goals, "
                "clearances_blocks_interceptions) "
                "VALUES (:p, 1, :s, :m, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4.5, 2, "
                ":xg, :cbi)"
            ), {"p": pid, "s": season, "m": minutes, "xg": xg, "cbi": cbi})
        db.commit()
    finally:
        db.close()


def test_the_gate_flags_fpl_dropping_the_defensive_counts():
    from scripts.data_quality_gate import run_fpl_source_coverage_check

    season = "2098-99"
    _seed_gw_stats(season, [(9001 + i, 90, 0.1, None) for i in range(10)])
    issues = [i for i in run_fpl_source_coverage_check(season) if "penalty" not in i.message]
    assert [i.check for i in issues] == ["fpl_source_coverage"]
    assert "clearances_blocks_interceptions" in issues[0].message

    _seed_gw_stats(season, [(9001 + i, 90, 0.1, 5) for i in range(10)]
                   + [(9050, 0, None, None)])  # an unused sub owes nothing
    assert [i for i in run_fpl_source_coverage_check(season) if "penalty" not in i.message] == []


def test_the_gate_flags_a_gameweek_with_no_penalty_record():
    """With Understat down, FBref's PKatt is the only penalty source."""
    from sqlalchemy import text

    from data.db import get_session
    from scripts.data_quality_gate import run_fpl_source_coverage_check

    season = "2097-98"
    _seed_gw_stats(season, [(9101 + i, 90, 0.1, 5) for i in range(10)])
    db = get_session()
    try:
        db.execute(text("DELETE FROM player_match_events WHERE season = :s"), {"s": season})
        db.execute(text("DELETE FROM player_xg_stats WHERE season = :s"), {"s": season})
        db.commit()
    finally:
        db.close()
    issues = run_fpl_source_coverage_check(season)
    assert len(issues) == 1 and "penalty record" in issues[0].message


# --- double gameweeks ----------------------------------------------------------

def test_a_double_gameweek_keeps_its_rows_and_a_per_match_defcon():
    """Review of the source switch (High): a gameweek total on both fixture
    rows read as a doubled rate; events doubled the rows too (2 x 2)."""
    from projection.assemble import attach_defcon

    df = pd.DataFrame({
        "player_id": [1, 1, 1], "gameweek": [7, 7, 8], "season": "s",
        "minutes": [90, 90, 90],
    })
    events = _events([
        (1, 7, "s", 6, 0, 2, 4, 3, 1),   # match A: CBIT 12
        (1, 7, "s", 5, 1, 2, 2, 2, 0),   # match B: CBIT 10
        (1, 8, "s", 4, 0, 1, 2, 1, 0),   # single match: CBIT 7
    ])
    out = attach_defcon(df, events)
    assert len(out) == 3
    assert out.loc[out.gameweek == 7, "cbit"].tolist() == [11.0, 11.0]
    assert out.loc[out.gameweek == 8, "cbit"].iat[0] == 7.0

    fpl = pd.DataFrame({"player_id": [1], "gameweek": [7], "season": ["s"],
                        "fpl_cbi": [16], "fpl_tackles": [6], "fpl_recoveries": [5]})
    out = attach_defcon(df, merge_fpl_defcon(events, fpl))
    assert len(out) == 3
    assert out.loc[out.gameweek == 7, "cbit"].tolist() == [11.0, 11.0]  # (16+6)/2
    assert out.loc[out.gameweek == 7, "cbirt"].tolist() == [13.5, 13.5]


def test_the_larger_penalty_count_wins_when_sources_disagree(monkeypatch):
    import projection.assemble as a

    frames = iter([
        pd.DataFrame({"player_id": [1, 2], "gameweek": [8, 8], "pens": [0.0, 1.0]}),  # Understat
        pd.DataFrame({"player_id": [1, 3], "gameweek": [8, 8], "pens": [1.0, 2.0]}),  # FBref
        pd.DataFrame({"player_id": [], "gameweek": [], "pens": []}),  # FPL missed
    ])
    monkeypatch.setattr(a.pd, "read_sql", lambda *args, **kw: next(frames))
    got = a.load_penalty_attempts("s").set_index("player_id")["pens"].to_dict()
    assert got == {1: 1.0, 2: 1.0, 3: 2.0}


def test_fpl_missed_penalties_floor_the_attempt_count(monkeypatch):
    """2026-12-19: a failed scrape must not erase an attempt FPL recorded
    as missed; and FPL's count never lowers a larger scraped one."""
    import projection.assemble as a

    frames = iter([
        pd.DataFrame({"player_id": [], "gameweek": [], "pens": []}),  # Understat (offline)
        pd.DataFrame({"player_id": [3], "gameweek": [8], "pens": [2.0]}),  # FBref
        pd.DataFrame({"player_id": [3, 4], "gameweek": [8, 9], "pens": [1.0, 1.0]}),  # FPL
    ])
    monkeypatch.setattr(a.pd, "read_sql", lambda *args, **kw: next(frames))
    got = a.load_penalty_attempts("s").set_index("player_id")["pens"].to_dict()
    assert got == {3: 2.0, 4: 1.0}


def test_penalty_floor_survives_a_database_without_the_column(monkeypatch):
    """A DB init_db() has not migrated must not crash the projection."""
    from sqlalchemy.exc import OperationalError

    import projection.assemble as a

    frames = iter([
        pd.DataFrame({"player_id": [1], "gameweek": [8], "pens": [1.0]}),
        pd.DataFrame({"player_id": [], "gameweek": [], "pens": []}),
    ])

    def read_sql(*args, **kw):
        try:
            return next(frames)
        except StopIteration:
            raise OperationalError("SELECT", {}, Exception("no such column")) from None

    monkeypatch.setattr(a.pd, "read_sql", read_sql)
    got = a.load_penalty_attempts("s").set_index("player_id")["pens"].to_dict()
    assert got == {1: 1.0}
