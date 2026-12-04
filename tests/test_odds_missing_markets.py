"""A market the provider did not price must not be stored as a real number.

Audit 2026-12-04: when an event came back without a totals market,
``_extract_over25`` returned 0.0 and it was stored as ``over25_prob = 0.0``.
That row is the newest snapshot, so it replaced the fixture's earlier real
price (about 0.6) in every as-of read, and ``COALESCE(over25_prob, ..., 0.5)``
does not catch 0.0. It hit 4 of the 10 GW14 fixtures. Across the whole table
real values run 0.42-0.71; 0.0 is impossible.

The h2h market had the same shape: missing team names fell back to a flat
0.33/0.33/0.33, stored as if a bookmaker had priced it.
"""

from __future__ import annotations

import asyncio
from datetime import datetime

import pytest

from data.ingestors.odds_api import _extract_h2h, _extract_over25

H2H = {"key": "h2h", "outcomes": [
    {"name": "Wolves", "price": 2.0}, {"name": "Arsenal", "price": 4.0},
    {"name": "Draw", "price": 3.5},
]}
TOTALS = {"key": "totals", "outcomes": [
    {"name": "Over", "price": 1.8, "point": 2.5}, {"name": "Under", "price": 2.0, "point": 2.5},
]}


def test_missing_totals_market_is_none_not_zero():
    assert _extract_over25([{"markets": [H2H]}]) is None


def test_missing_h2h_market_is_none_not_a_flat_prior():
    assert _extract_h2h([{"markets": [TOTALS]}], "Wolves", "Arsenal") is None
    draw_only = {"key": "h2h", "outcomes": [{"name": "Draw", "price": 4.0}]}
    assert _extract_h2h([{"markets": [draw_only]}], "Wolves", "Arsenal") is None


def test_priced_totals_still_parse():
    assert 0.5 < _extract_over25([{"markets": [TOTALS]}]) < 0.55


@pytest.fixture
def odds_db(tmp_path, monkeypatch):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    import data.ingestors.odds_api as odds_module
    from data.models import Base, Fixture, Team

    engine = create_engine(f"sqlite:///{tmp_path / 'odds.db'}")
    Base.metadata.create_all(bind=engine)
    Local = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    s = Local()
    s.add_all([
        Team(id=1, name="Wolves", short_name="WOL"),
        Team(id=2, name="Arsenal", short_name="ARS"),
        Fixture(id=1, fpl_id=1, season="2026-27", gameweek=14,
                team_h_id=1, team_a_id=2, finished=False),
    ])
    s.commit()
    s.close()
    monkeypatch.setattr(odds_module, "get_session", lambda: Local())
    monkeypatch.setattr(odds_module.settings, "the_odds_api_key", "test-key")

    def ingest(markets: list[dict]) -> None:
        event = {
            "home_team": "Wolves", "away_team": "Arsenal",
            "commence_time": "2026-12-06T15:00:00Z",
            "bookmakers": [{"markets": markets}],
        }

        async def fake_fetch(_session):
            return [event]

        monkeypatch.setattr(odds_module, "_fetch_odds", fake_fetch)
        asyncio.run(odds_module.ingest_odds())

    def rows() -> list[tuple]:
        from data.models import FixtureOdds

        s = Local()
        try:
            return [
                (r.home_win_prob, r.over25_prob)
                for r in s.query(FixtureOdds).order_by(FixtureOdds.fetched_at)
            ]
        finally:
            s.close()

    def seed(over25: float | None) -> None:
        from data.models import FixtureOdds

        s = Local()
        s.add(FixtureOdds(
            fixture_id=1, home_win_prob=0.5, draw_prob=0.3, away_win_prob=0.2,
            over25_prob=over25, fetched_at=datetime(2026, 12, 1, 1, 3),
        ))
        s.commit()
        s.close()

    return ingest, rows, seed


def test_missing_totals_carries_forward_the_last_real_price(odds_db):
    ingest, rows, seed = odds_db
    seed(0.606)
    ingest([H2H])
    latest = rows()[-1]
    assert latest[1] == pytest.approx(0.606)
    # The fresh h2h price still lands.
    assert latest[0] != 0.5


def test_missing_totals_with_no_history_stores_the_not_offered_sentinel(odds_db):
    """over25_prob is NOT NULL in the live schema, so 0.0 is the stored
    "not offered" value; the readers below are what make that safe."""
    ingest, rows, seed = odds_db
    ingest([H2H])
    assert rows()[-1][1] == 0.0


def test_a_zero_from_an_older_bad_fetch_is_not_carried_forward(odds_db):
    ingest, rows, seed = odds_db
    seed(0.0)
    ingest([H2H])
    assert rows()[-1][1] == 0.0
    assert len(rows()) == 2


def test_the_odds_feature_treats_the_sentinel_as_missing():
    import pandas as pd

    from projection.features import add_odds_features

    base = pd.DataFrame({
        "player_id": [1, 2], "gameweek": [14, 14], "season": ["2026-27"] * 2,
        "opponent_team_id": [2, 1],
    })
    odds = base.assign(my_cs_prob=0.3, opp_cs_prob=0.2, over25_prob=[0.0, 0.62])
    out = add_odds_features(base, odds)
    assert out.sort_values("player_id")["over25_prob"].tolist() == [0.5, 0.62]


def test_the_goal_model_ignores_the_sentinel():
    from projection.team_goals import team_goals_from_odds

    assert team_goals_from_odds(0.5, 0.3, 0.2, 0.0) == team_goals_from_odds(0.5, 0.3, 0.2, None)


def test_missing_h2h_writes_no_snapshot(odds_db):
    ingest, rows, seed = odds_db
    seed(0.606)
    ingest([TOTALS])
    assert len(rows()) == 1  # only the seeded, real snapshot
