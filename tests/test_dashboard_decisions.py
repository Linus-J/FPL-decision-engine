"""dashboard/data/decisions.py"""

from __future__ import annotations

import json

import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from dashboard.data.decisions import (
    get_decision_history,
    get_latest_chip_plan,
    get_latest_transfer_plan,
)
from data.models import Base, DecisionLog, Player, SimDecisionLog, SimManager


@pytest.fixture
def session(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'decisions.db'}")
    Base.metadata.create_all(bind=engine)
    Local = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    s = Local()
    yield s
    s.close()


def _log(session, gw: int, decision_type: str, details: dict, projected_gain: float = 0.0,
          actual_outcome: float | None = None) -> None:
    session.add(DecisionLog(
        gameweek=gw, decision_type=decision_type, details=json.dumps(details),
        projected_gain=projected_gain, actual_outcome=actual_outcome, dry_run=True,
    ))
    session.commit()


def test_empty_log_returns_empty_frame(session):
    df = get_decision_history(session)
    assert df.empty


def test_history_parses_details_and_respects_gw_window(session):
    _log(session, 1, "lineup", {"squad_ids": [1, 2]}, projected_gain=50.0, actual_outcome=48)
    _log(session, 25, "lineup", {"squad_ids": [3, 4]}, projected_gain=55.0)
    df = get_decision_history(session, limit_gws=5)
    assert set(df["gameweek"]) == {25}
    assert df.iloc[0]["details"] == {"squad_ids": [3, 4]}


def test_decision_history_sim_manager_id_reads_sim_table_isolated(session):
    session.add(SimManager(
        id=1, season="2026-27", label="sim-001", risk_level=0.0,
        max_ownership_differential=0.5, chip_aggressiveness=1.0,
    ))
    session.add(SimManager(
        id=2, season="2026-27", label="sim-002", risk_level=1.0,
        max_ownership_differential=0.8, chip_aggressiveness=1.2,
    ))
    session.add_all([
        SimDecisionLog(sim_manager_id=1, gameweek=5, decision_type="lineup",
                        details=json.dumps({"squad_ids": [1]}), projected_gain=20.0),
        SimDecisionLog(sim_manager_id=2, gameweek=5, decision_type="lineup",
                        details=json.dumps({"squad_ids": [2]}), projected_gain=30.0),
    ])
    _log(session, 5, "lineup", {"squad_ids": [99]}, projected_gain=99.0)
    session.commit()

    df1 = get_decision_history(session, sim_manager_id=1)
    df2 = get_decision_history(session, sim_manager_id=2)
    df_real = get_decision_history(session)

    assert len(df1) == 1 and df1.iloc[0]["details"] == {"squad_ids": [1]}
    assert len(df2) == 1 and df2.iloc[0]["details"] == {"squad_ids": [2]}
    assert len(df_real) == 1 and df_real.iloc[0]["details"] == {"squad_ids": [99]}
    assert bool(df1.iloc[0]["dry_run"]) is True  # constant True for sim rows


def test_latest_chip_plan_returns_none_when_absent(session):
    assert get_latest_chip_plan(session) is None


def test_latest_chip_plan_returns_most_recent(session):
    _log(session, 10, "chip", {"chip": "wildcard", "reason": "old"}, projected_gain=10.0)
    _log(session, 11, "chip", {"chip": "3xc", "reason": "DGW incoming"}, projected_gain=15.0)
    plan = get_latest_chip_plan(session)
    assert plan == {"gameweek": 11, "chip": "3xc", "reason": "DGW incoming", "expected_gain": 15.0}


def test_latest_transfer_plan_returns_most_recent(session):
    _log(session, 10, "transfers", {
        "transfers_in": [{"player_id": 1, "web_name": "A", "cost": 5.0}],
        "transfers_out": [{"player_id": 2, "web_name": "B", "cost": 5.5}],
        "hits_taken": 0,
    }, projected_gain=3.2)
    plan = get_latest_transfer_plan(session)
    assert plan["gameweek"] == 10
    assert plan["hits_taken"] == 0
    assert plan["net_xpts_gain"] == 3.2
    assert plan["transfers_in"][0]["web_name"] == "A"


def _player(session, pid: int, name: str, position: str) -> None:
    session.add(Player(
        id=pid, fpl_id=pid, code=pid, first_name="f", second_name="s",
        web_name=name, team_id=1, position=position, now_cost=5.0,
    ))
    session.commit()


def test_transfer_plan_pairs_in_and_out_by_position(session):
    """Historical rows have to be repaired on read, not just on write.

    The optimiser now orders both lists by position, but rows written before
    that fix are still stored crossed, and they carry no ``position`` key at
    all -- so the loader cannot simply sort what it is given. It looks the
    positions up and sorts on those, which fixes the GW4 2026-27 row that
    prompted the report as well as everything written since.
    """
    _player(session, 1, "in_def", "DEF")
    _player(session, 2, "in_fwd", "FWD")
    _player(session, 3, "out_fwd", "FWD")
    _player(session, 4, "out_def", "DEF")
    # stored crossed, and with no "position" key, exactly as GW4 2026-27 was
    _log(session, 10, "transfers", {
        "transfers_in": [
            {"player_id": 2, "web_name": "in_fwd", "cost": 8.0},
            {"player_id": 1, "web_name": "in_def", "cost": 5.0},
        ],
        "transfers_out": [
            {"player_id": 4, "web_name": "out_def", "cost": 5.0},
            {"player_id": 3, "web_name": "out_fwd", "cost": 8.0},
        ],
        "hits_taken": 1,
    }, projected_gain=2.0)

    plan = get_latest_transfer_plan(session)
    pairs = list(zip(plan["transfers_in"], plan["transfers_out"], strict=True))
    assert [(i["web_name"], o["web_name"]) for i, o in pairs] == [
        ("in_def", "out_def"), ("in_fwd", "out_fwd")
    ]
    assert all(i["position"] == o["position"] for i, o in pairs)


def test_transfer_plan_survives_players_missing_from_the_table(session):
    """A departed player can leave the table; that must not drop the row."""
    _log(session, 10, "transfers", {
        "transfers_in": [{"player_id": 99, "web_name": "ghost", "cost": 5.0}],
        "transfers_out": [{"player_id": 98, "web_name": "gone", "cost": 5.0}],
        "hits_taken": 0,
    }, projected_gain=1.0)

    plan = get_latest_transfer_plan(session)
    assert plan["transfers_in"][0]["web_name"] == "ghost"
    assert plan["transfers_in"][0]["position"] == ""


# --- audit 2026-12-04: Chip Plan and the projected-vs-actual chart ----------


def test_chip_plan_reads_the_newest_gameweeks_verdict_not_the_last_chip_row(session):
    """A chip row exists only when a chip is recommended, so GW7's wildcard
    was shown as the next chip every week after it."""
    _log(session, 7, "chip", {"chip": "wildcard", "reason": "rebuild"}, projected_gain=12.0)
    _log(session, 14, "lineup", {
        "chip_considered": None, "chip_reason": "No chip threshold met",
        "chip_expected_gain": 0.0,
    })
    plan = get_latest_chip_plan(session)
    assert plan == {"gameweek": 14, "chip": None, "reason": "No chip threshold met",
                    "expected_gain": 0.0}


def test_transfer_plan_is_scoped_to_the_newest_gameweek(session):
    _log(session, 13, "transfers", {
        "transfers_in": [{"player_id": 1, "web_name": "A", "cost": 5.0}],
        "transfers_out": [{"player_id": 2, "web_name": "B", "cost": 5.5}],
    })
    _log(session, 14, "lineup", {"chip_reason": "none"})
    assert get_latest_transfer_plan(session) is None


def test_projected_vs_actual_is_one_row_per_gameweek_on_one_basis(session):
    from datetime import datetime

    from dashboard.data.decisions import get_projected_vs_actual
    from data.models import ChipUsage, EntryGameweek, Gameweek

    # GW4 decided twice; only the later row stands. It took two hits.
    _log(session, 4, "lineup", {"hits_taken": 0}, projected_gain=50.0)
    _log(session, 4, "lineup", {"hits_taken": 2}, projected_gain=70.0, actual_outcome=69.0)
    _log(session, 2, "lineup", {"hits_taken": 0}, projected_gain=60.0)
    now = datetime(2026, 12, 4)
    session.add_all([
        EntryGameweek(season="2026-27", entry_id=7, gameweek=4, transfers_made=3,
                      transfers_cost=8, points=77, synced_at=now),
        # GW12: FPL scored it, the bot logged nothing.
        EntryGameweek(season="2026-27", entry_id=7, gameweek=12, transfers_made=0,
                      transfers_cost=0, points=57, synced_at=now),
        EntryGameweek(season="2026-27", entry_id=7, gameweek=2, transfers_made=1,
                      transfers_cost=4, points=117, synced_at=now),
        ChipUsage(season="2026-27", entry_id=7, chip="3xc", gameweek=2,
                  played_at=now, synced_at=now),
        # GW13: in progress, so FPL's 78 is provisional and is not plotted.
        EntryGameweek(season="2026-27", entry_id=7, gameweek=13, transfers_made=0,
                      transfers_cost=0, points=78, synced_at=now),
        *[Gameweek(id=gw, season="2026-27", name=f"GW{gw}", deadline_time=now,
                   finished=gw != 13) for gw in (2, 4, 12, 13)],
    ])
    session.commit()

    df = get_projected_vs_actual(session, "2026-27", entry_id=7, hit_cost=4.0)
    assert df["gameweek"].tolist() == [2, 4, 12]
    rows = df.set_index("gameweek")
    assert rows.loc[4, "projected"] == 62.0  # 70 minus two 4-point hits
    assert rows.loc[4, "actual"] == 69.0     # 77 minus 8, FPL's own net
    assert rows.loc[12, "actual"] == 57.0 and pd.isna(rows.loc[12, "projected"])
    assert rows.loc[2, "chip"] == "3xc"
