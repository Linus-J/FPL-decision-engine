"""A gameweek is read from the newest batch that projected it (audit 2026-12-04).

A player with no fixture gets no projection row. Reading the newest row PER
PLAYER therefore fell back to an older run's row when a fixture was
postponed after that run, projecting the player to play in a blank.
"""

from __future__ import annotations

from datetime import datetime

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from data.models import Base, Player, PlayerProjection, Team


@pytest.fixture
def db(tmp_path, monkeypatch):
    import projection.pipeline as pipeline

    engine = create_engine(f"sqlite:///{tmp_path / 'p.db'}")
    Base.metadata.create_all(bind=engine)
    Local = sessionmaker(bind=engine)
    monkeypatch.setattr(pipeline, "get_session", lambda: Local())
    s = Local()
    s.add(Team(id=1, name="A", short_name="AAA"))
    for pid in (1, 2):
        s.add(Player(id=pid, fpl_id=pid, first_name="f", second_name=str(pid),
                     web_name=f"p{pid}", team_id=1, position="MID", now_cost=5.0))
    s.commit()
    return s


def _row(pid, gw, xpts, at):
    return PlayerProjection(player_id=pid, gameweek=gw, xpts=xpts, xpts_mean=xpts,
                            xpts_var=1.0, start_probability=0.9, blank_probability=0.1,
                            cs_probability=0.2, created_at=at)


def test_a_player_dropped_from_the_newest_batch_is_not_projected(db):
    from projection.pipeline import get_latest_projections

    monday, friday = datetime(2026, 12, 1), datetime(2026, 12, 4)
    # Monday: both players have a GW20 fixture.
    db.add_all([_row(1, 20, 5.0, monday), _row(2, 20, 6.0, monday)])
    # Friday: player 2's fixture was postponed, so no row for him.
    db.add_all([_row(1, 20, 5.5, friday)])
    db.commit()

    out = get_latest_projections(gw=20)
    assert out["player_id"].tolist() == [1]
    assert out["xpts"].tolist() == [5.5]


def test_each_gameweek_uses_its_own_newest_batch(db):
    """A later single-gameweek batch must not hide the rest of the horizon.

    This passes on the pre-48edca4 per-player read too: it guards against a
    naive "newest batch overall" rewrite, not the bug that commit fixed."""
    from projection.pipeline import get_latest_projections

    db.add_all([_row(1, 20, 5.0, datetime(2026, 12, 1)), _row(1, 21, 4.0, datetime(2026, 12, 1))])
    db.add_all([_row(1, 20, 5.5, datetime(2026, 12, 4))])
    db.commit()

    out = get_latest_projections(gw=20, horizon=2)
    assert out.sort_values("gameweek")["xpts"].tolist() == [5.5, 4.0]


def test_a_shrunken_batch_is_warned(db, caplog):
    from projection.pipeline import get_latest_projections

    db.add_all([_row(1, 20, 5.0, datetime(2026, 12, 1)), _row(2, 20, 6.0, datetime(2026, 12, 1))])
    db.add_all([_row(1, 20, 5.5, datetime(2026, 12, 4))])
    db.commit()
    get_latest_projections(gw=20)
    assert "newest projection batch has 1 players against 2" in caplog.text
