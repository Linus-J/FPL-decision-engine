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
    out, fid = [], 0
    for gw, n in per_gw.items():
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
    fpl_api.upsert_fixtures(_fixtures({1: 10, 2: 10}), "2026-27")
    assert _flags(db)[3] == (False, True)
