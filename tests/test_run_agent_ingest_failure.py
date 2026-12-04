"""A failed FPL ingest must not quietly produce a decision (audit 2026-12-04).

It used to be logged as "Full FPL ingest skipped" at WARNING; the decision
went ahead on last week's prices, injury news and fixtures and exited 0. When
the DB was a full gameweek behind, it would also decide the wrong gameweek.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime, timedelta

import pytest

from scripts import run_agent, run_weekly


def test_the_ingest_is_retried_once_then_the_error_is_returned(monkeypatch):
    calls = []

    async def failing(season):
        calls.append(season)
        raise TimeoutError("FPL down")

    monkeypatch.setattr(run_agent, "run_full_ingest", failing)
    monkeypatch.setattr(run_agent, "INGEST_RETRY_WAIT_S", 0.0)
    path, error = run_agent._ingest_fpl("2026-27")
    assert path is None and isinstance(error, TimeoutError)
    assert len(calls) == run_agent.INGEST_ATTEMPTS == 2


def test_a_retry_that_succeeds_is_clean(monkeypatch, tmp_path):
    outcomes = iter([TimeoutError("blip"), tmp_path])

    async def flaky(season):
        result = next(outcomes)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(run_agent, "run_full_ingest", flaky)
    monkeypatch.setattr(run_agent, "INGEST_RETRY_WAIT_S", 0.0)
    assert run_agent._ingest_fpl("2026-27") == (tmp_path, None)


@pytest.fixture
def gameweeks_db(tmp_path, monkeypatch):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    import data.db as db_module
    from data.models import Base, Gameweek

    engine = create_engine(f"sqlite:///{tmp_path / 'gw.db'}")
    Base.metadata.create_all(bind=engine)
    Local = sessionmaker(bind=engine)
    monkeypatch.setattr(db_module, "get_session", lambda: Local())

    def seed(deadline: datetime | None) -> None:
        if deadline is None:
            return
        s = Local()
        s.add(Gameweek(id=14, season="2026-27", name="GW14", deadline_time=deadline,
                       finished=False, is_current=False, is_next=True))
        s.commit()
        s.close()

    return seed


def _now() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


def test_a_passed_deadline_means_the_db_is_behind(gameweeks_db):
    gameweeks_db(_now() - timedelta(hours=1))
    assert run_agent._decision_deadline_passed("2026-27") is True


def test_a_future_deadline_is_safe_to_decide(gameweeks_db):
    gameweeks_db(_now() + timedelta(days=1))
    assert run_agent._decision_deadline_passed("2026-27") is False


def test_no_next_gameweek_is_unknown_not_safe(gameweeks_db):
    gameweeks_db(None)
    assert run_agent._decision_deadline_passed("2026-27") is None


def test_run_weekly_knows_the_stale_inputs_exit_code():
    assert run_weekly.AGENT_EXIT_STALE_INPUTS == run_agent.EXIT_STALE_INPUTS


@pytest.mark.parametrize("agent_code,exported", [(0, True), (1, False), (2, False), (3, True)])
def test_the_site_is_exported_only_after_a_real_decision(
    monkeypatch, tmp_path, agent_code, exported,
):
    from scripts.weekly_run_log import StepOutput

    monkeypatch.setattr(run_weekly, "_live_gameweeks", lambda: (13, 10, 14))
    monkeypatch.setattr(run_weekly, "_season_has_started", lambda season: True)
    monkeypatch.setattr(run_weekly, "_git_state", lambda: ("abc", False))
    monkeypatch.setattr(run_weekly, "_count_rows", lambda sql, params: 100)
    ran: list[str] = []

    def fake(args, cwd=None, env=None, out=None):
        ran.append(args[1])
        code = agent_code if args[1] == "scripts/run_agent.py" else 0
        return StepOutput(exit_code=code, duration_s=0.1)

    monkeypatch.setattr(run_weekly, "stream_subprocess", fake)
    monkeypatch.setattr(sys, "argv", ["run_weekly.py", "--log-dir", str(tmp_path)])
    run_weekly.main()
    assert ("scripts/export_site_data.py" in ran) is exported


def test_a_refused_decision_is_not_exported(monkeypatch, tmp_path):
    from scripts.weekly_run_log import HISTORY_FILENAME, StepOutput, read_history

    monkeypatch.setattr(run_weekly, "_live_gameweeks", lambda: (13, 10, 14))
    monkeypatch.setattr(run_weekly, "_season_has_started", lambda season: True)
    monkeypatch.setattr(run_weekly, "_git_state", lambda: ("abc", False))
    monkeypatch.setattr(run_weekly, "_count_rows", lambda sql, params: 100)
    ran: list[str] = []

    def fake(args, cwd=None, env=None, out=None):
        ran.append(args[1])
        code = run_agent.EXIT_REFUSED if args[1] == "scripts/run_agent.py" else 0
        return StepOutput(exit_code=code, duration_s=0.1)

    monkeypatch.setattr(run_weekly, "stream_subprocess", fake)
    monkeypatch.setattr(sys, "argv", ["run_weekly.py", "--log-dir", str(tmp_path)])
    run_weekly.main()

    assert "scripts/export_site_data.py" not in ran
    run = read_history(tmp_path / HISTORY_FILENAME)[-1]
    export = next(s for s in run["steps"] if s["name"] == "scripts/export_site_data.py")
    assert "no new decision" in export["skipped"]
    assert run["status"] == "error"
