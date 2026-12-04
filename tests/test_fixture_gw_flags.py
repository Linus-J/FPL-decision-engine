"""Double/blank gameweek flags follow the CURRENT fixture list (audit 2026-12-04).

They were only ever switched on, so a gameweek stayed a "double" after its
extra fixture moved, and a gameweek emptied of every fixture -- absent from
the per-gameweek counts -- was never marked blank.
"""

from __future__ import annotations

from datetime import datetime

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import data.ingestors.fpl_api as fpl_api
from data.models import Base, Gameweek, Team


@pytest.fixture
def db(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 'f.db'}")
    Base.metadata.create_all(bind=engine)
    Local = sessionmaker(bind=engine)
    monkeypatch.setattr(fpl_api, "get_session", lambda: Local())
    s = Local()
    s.add_all([Team(id=t, name=f"T{t}", short_name=f"T{t}") for t in range(1, 21)])
    s.add_all([Gameweek(id=gw, season="2026-27", name=f"GW{gw}",
                        deadline_time=datetime(2026, 9, gw)) for gw in (1, 2, 3)])
    s.commit()
    return Local


def _fixtures(per_gw: dict[int, int]) -> list[dict]:
    """``per_gw`` for the gameweeks under test; the rest of a 38-week season
    is filled with ordinary 10-fixture weeks so the feed reads as complete."""
    out, fid = [], 0
    full = {gw: 10 for gw in range(4, 39)} | per_gw
    for gw, n in full.items():
        for k in range(n):
            fid += 1
            home, away = k % 20 + 1, (k + 10) % 20 + 1
            out.append({"id": fid, "event": gw, "team_h": home, "team_a": away})
    return out


def _flags(Local) -> dict[int, tuple[bool, bool]]:
    s = Local()
    try:
        return {g.id: (bool(g.is_dgw), bool(g.is_bgw)) for g in s.query(Gameweek)}
    finally:
        s.close()


def test_flags_are_reset_when_the_fixture_list_changes(db):
    fpl_api.upsert_fixtures(_fixtures({1: 12, 2: 8, 3: 10}), "2026-27")
    assert _flags(db) == {1: (True, False), 2: (False, True), 3: (False, False)}

    # The extra GW1 games and the missing GW2 games are rescheduled back.
    fpl_api.upsert_fixtures(_fixtures({1: 10, 2: 10, 3: 10}), "2026-27")
    assert _flags(db) == {1: (False, False), 2: (False, False), 3: (False, False)}


def test_a_gameweek_with_no_fixtures_is_blank(db):
    fpl_api.upsert_fixtures(_fixtures({1: 10, 2: 10, 3: 0}), "2026-27")
    assert _flags(db)[3] == (False, True)


def test_a_double_and_a_blank_in_one_ten_fixture_week_are_both_flagged(db):
    """Review L3: counting fixtures saw 10 and flagged neither."""
    feed = _fixtures({1: 10, 2: 10, 3: 10})
    gw1 = [f for f in feed if f["event"] == 1]
    gw1[0]["team_a"] = gw1[1]["team_h"]  # team 2 plays twice; team 11 not at all
    fpl_api.upsert_fixtures(feed, "2026-27")
    assert _flags(db)[1] == (True, True)


def test_an_empty_or_truncated_feed_leaves_the_flags_alone(db, caplog):
    """Review M2: an empty /fixtures/ response marked every gameweek blank."""
    fpl_api.upsert_fixtures(_fixtures({1: 12, 2: 10, 3: 10}), "2026-27")
    before = _flags(db)
    fpl_api.upsert_fixtures([], "2026-27")
    fpl_api.upsert_fixtures(_fixtures({1: 10})[:40], "2026-27")
    assert _flags(db) == before
    assert "incomplete" in caplog.text
