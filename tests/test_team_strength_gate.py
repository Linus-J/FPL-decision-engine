"""The team-strength gate separates a handled state from a broken one.

Audit 2026-12-04: FPL has served placeholder strengths (attack/defence 0,
overall 1-5) all of 2026-27. The engine handles that -- features._usable reads
them as NULL and the FDR features fall back -- but the gate reported it as an
error, so the quality gate failed on every weekly run and any new error was
hidden behind a permanent one.
"""

from __future__ import annotations

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from data.models import Base, TeamSeasonStrength


@pytest.fixture
def gate(tmp_path, monkeypatch):
    import data.db as db_module
    import projection.pipeline as pipeline
    from scripts import data_quality_gate

    engine = create_engine(f"sqlite:///{tmp_path / 'g.db'}")
    Base.metadata.create_all(bind=engine)
    Local = sessionmaker(bind=engine)
    monkeypatch.setattr(db_module, "get_session", lambda: Local())
    monkeypatch.setattr(pipeline, "season_has_played_history", lambda _s: True)

    def seed(current: list[tuple[int, int]]) -> list:
        s = Local()
        for team in range(1, 21):
            s.add(TeamSeasonStrength(
                season="2025-26", team_id=team, strength_overall_home=1000 + team * 10,
                strength_attack_home=1100,
            ))
        for team, (overall, attack) in enumerate(current, start=1):
            s.add(TeamSeasonStrength(
                season="2026-27", team_id=team, strength_overall_home=overall,
                strength_attack_home=attack,
            ))
        s.commit()
        s.close()
        return data_quality_gate.run_team_strength_scale_check("2026-27")

    return seed


def test_all_placeholders_is_a_warning_not_an_error(gate):
    issues = gate([(3, 0)] * 20)
    assert [(i.check, i.severity) for i in issues] == [("team_strength_scale", "warning")]


def test_half_published_is_still_an_error(gate):
    issues = gate([(3, 0)] * 10 + [(1200, 1150)] * 10)
    assert [i.severity for i in issues] == ["error"]


def test_published_strengths_pass(gate):
    assert gate([(1150, 1100)] * 20) == []
