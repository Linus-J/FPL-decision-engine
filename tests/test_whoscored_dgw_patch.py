"""WhoScored's per-gameweek totals must not be written into each of a double
gameweek's two match rows (audit 2026-12-04): that doubles every defensive
action, and bonus is recomputed per match."""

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

    def row(pid, gw, game):
        return PlayerMatchEvents(
            player_id=pid, season="2026-27", gameweek=gw, game_id=game, position="DEF",
            source="fbref", minutes=90, goals=0, winning_goals=0, assists=0, clean_sheet=0,
            big_chances_created=0, key_passes=0, open_play_crosses=0, dribbles=0, saves=0,
            saves_in_box=0, big_chances_saved=0, penalties_saved=0, tackles=1, clearances=0,
            blocks=0, interceptions=1, recoveries=0, passes=0, pass_completion_pct=0.0,
            being_tackled=0, penalties_conceded=0, penalties_missed=0, yellow_cards=0,
            red_cards=0, own_goals=0, big_chances_missed=0, errors_leading_to_goal=0,
            errors_leading_to_shot=0, fouls=0, offsides=0, shots_off_target=0,
        )

    s.add_all([row(1, 20, "g1"), row(2, 20, "g2"), row(2, 20, "g3")])
    s.commit()
    return Local


def test_a_single_match_is_patched_and_a_double_is_left_alone(db, caplog):
    counts = {"tackles": 4, "interceptions": 3, "clearances": 9, "blocks": 2,
              "recoveries": 7, "dribbles": 1}
    written = whoscored._write_defensive_counts("2026-27", {(1, 20): counts, (2, 20): counts})

    assert written == 1
    s = db()
    by_game = {r.game_id: (r.clearances, r.source) for r in s.query(PlayerMatchEvents)}
    assert by_game == {"g1": (9, "fbref+whoscored"), "g2": (0, "fbref"), "g3": (0, "fbref")}
    assert "double gameweeks" in caplog.text
