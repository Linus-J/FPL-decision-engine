"""WhoScored's per-gameweek totals in a double gameweek (audit 2026-12-04).

Written into both match rows they double every defensive action; skipped,
both rows keep FBref's counts, which carry no defensive data in 2026-27, so
the gameweek is lost. They are split across the rows by minutes played."""

from __future__ import annotations

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import data.ingestors.whoscored as whoscored
from data.models import Base, PlayerMatchEvents


@pytest.fixture
def db(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 'w.db'}")
    Base.metadata.create_all(bind=engine)
    Local = sessionmaker(bind=engine)
    monkeypatch.setattr(whoscored, "get_session", lambda: Local())
    s = Local()

    def row(pid, gw, game, minutes=90):
        return PlayerMatchEvents(
            player_id=pid, season="2026-27", gameweek=gw, game_id=game, position="DEF",
            source="fbref", minutes=minutes, goals=0, winning_goals=0, assists=0, clean_sheet=0,
            big_chances_created=0, key_passes=0, open_play_crosses=0, dribbles=0, saves=0,
            saves_in_box=0, big_chances_saved=0, penalties_saved=0, tackles=1, clearances=0,
            blocks=0, interceptions=1, recoveries=0, passes=0, pass_completion_pct=0.0,
            being_tackled=0, penalties_conceded=0, penalties_missed=0, yellow_cards=0,
            red_cards=0, own_goals=0, big_chances_missed=0, errors_leading_to_goal=0,
            errors_leading_to_shot=0, fouls=0, offsides=0, shots_off_target=0,
        )

    s.add_all([row(1, 20, "g1"), row(2, 20, "g2", 90), row(2, 20, "g3", 30)])
    s.commit()
    return Local


def test_a_double_gameweek_total_is_split_by_minutes(db):
    counts = {"tackles": 4, "interceptions": 3, "clearances": 9, "blocks": 2,
              "recoveries": 7, "dribbles": 1}
    written = whoscored._write_defensive_counts("2026-27", {(1, 20): counts, (2, 20): counts})

    assert written == 3
    s = db()
    rows = {r.game_id: r for r in s.query(PlayerMatchEvents)}
    assert rows["g1"].clearances == 9
    # 90 + 30 minutes: three quarters / one quarter, whole numbers, exact sum.
    assert (rows["g2"].clearances, rows["g3"].clearances) == (7, 2)
    for field in counts:
        assert getattr(rows["g2"], field) + getattr(rows["g3"], field) == counts[field]
    assert {r.source for r in rows.values()} == {"fbref+whoscored"}


def test_split_falls_back_to_equal_shares_without_minutes():
    out = whoscored.split_by_minutes({"clearances": 5}, [(1, 0), (2, 0)])
    assert sorted(v["clearances"] for v in out.values()) == [2, 3]
