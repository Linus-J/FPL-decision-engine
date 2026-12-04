"""The live decision no longer writes Understat season AVERAGES as per-GW xG
(audit 2026-12-04): inserted into any gameweek without a row, they gave a
player xG in gameweeks he did not play, with no source to tell them apart."""

from __future__ import annotations

import asyncio

import pytest

import data.ingestors.understat as understat


@pytest.fixture
def ingest(monkeypatch):
    executed: list = []
    roles_written: list = []

    class _Session:
        def execute(self, stmt):
            executed.append(stmt)

        def commit(self):
            pass

        def close(self):
            pass

    async def fake_fetch(session, season):
        return [{"player_name": "A Player", "games": 10, "xG": 4.0, "xA": 2.0,
                 "npxG": 3.0, "shots": 30, "key_passes": 20}]

    monkeypatch.setattr(understat, "_fetch_season_players", fake_fetch)
    monkeypatch.setattr(understat, "_build_fpl_name_map", lambda: {"a player": 7})
    monkeypatch.setattr(understat, "_match_player", lambda name, nm: 7)
    monkeypatch.setattr(understat, "get_session", lambda: _Session())
    monkeypatch.setattr(understat, "players_with_published_roles", lambda season: set())
    monkeypatch.setattr(understat, "write_setpiece_roles",
                        lambda season, roles: roles_written.extend(roles) or len(roles))

    def run(**kwargs):
        asyncio.run(understat.ingest_understat_season("2026", "2026-27", **kwargs))
        return executed, roles_written

    return run


def test_roles_only_writes_no_xg_rows(ingest):
    executed, roles = ingest(xg_rows=False)
    assert executed == []
    assert [r["player_id"] for r in roles] == [7]


def test_the_backfill_default_still_writes_them(ingest):
    executed, _ = ingest()
    assert len(executed) == 5  # gameweeks 1..games//2
