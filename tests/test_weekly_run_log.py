"""Run logging for scripts/run_weekly.py: transcript, history.jsonl, and the
recurring-problem view in scripts/weekly_history.py.

The point of all three is to make a failure visible a week LATER. The
Understat outage (from about 2026-10-31) failed the same post-condition on
every run and nothing compared one run with the next.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import scripts.run_weekly as run_weekly
from scripts.weekly_history import recurring_problems
from scripts.weekly_run_log import (
    HISTORY_FILENAME,
    StepOutput,
    read_history,
    start_log_session,
    stream_subprocess,
)

_CHILD = """
import sys
print("2026-12-03 10:00:00 INFO child: fine")
print("WARNING child: understat schedule unreadable")
print("ERROR:root:odds request failed")
sys.stderr.write("Traceback (most recent call last):\\n  File x\\nValueError: boom\\n")
print("a message that merely mentions an ERROR mid-line")
sys.exit(3)
"""


def test_child_output_is_teed_into_the_transcript_and_classified(tmp_path):
    session = start_log_session(tmp_path, "t")
    try:
        out = stream_subprocess([sys.executable, "-c", _CHILD], cwd=tmp_path)
    finally:
        session.close()

    assert out.exit_code == 3
    assert (out.warning_lines, out.error_lines, out.tracebacks) == (1, 1, 1)
    # stderr is merged, and lines that only mention a level mid-sentence are not counted.
    transcript = session.log_path.read_text()
    assert "understat schedule unreadable" in transcript
    assert "Traceback (most recent call last)" in transcript
    assert "merely mentions an ERROR" in transcript
    assert any("odds request failed" in s for s in out.samples)
    # The traceback's sample is its final exception line, not the header.
    assert "ValueError: boom" in out.samples
    assert not any(s.startswith("Traceback") for s in out.samples)


def test_a_missing_executable_is_recorded_not_raised(tmp_path):
    out = stream_subprocess([str(tmp_path / "nope")], cwd=tmp_path)
    assert out.exit_code == -1
    assert out.error_lines == 1


def test_warnings_cannot_crowd_out_a_traceback_sample(tmp_path):
    child = "print('WARNING x: n\\n' * 50); print('Traceback (most recent call last):')"
    out = stream_subprocess([sys.executable, "-c", child], cwd=tmp_path)
    assert out.warning_lines == 50
    assert out.tracebacks == 1


def _fake_stream(codes: dict[str, int]):
    def fake(args, *, cwd, env=None, out=None):
        script = args[1]
        code = codes.get(script, 0)
        lines = 1 if code else 0
        return StepOutput(exit_code=code, duration_s=0.5, error_lines=lines)
    return fake


@pytest.fixture
def weekly(monkeypatch, tmp_path):
    log_dir = tmp_path / "weekly"
    monkeypatch.setattr(run_weekly, "_live_gameweeks", lambda: (13, 10, None))
    monkeypatch.setattr(run_weekly, "_current_gameweek", lambda: 14)
    monkeypatch.setattr(run_weekly, "_season_has_started", lambda season: True)
    monkeypatch.setattr(run_weekly, "_git_state", lambda: ("abc123", False))
    # Every post-condition finds data except Understat's.
    monkeypatch.setattr(
        run_weekly, "_count_rows",
        lambda sql, params: 0 if "player_xg_stats" in sql else 100,
    )

    def run(codes: dict[str, int] | None = None, extra: list[str] | None = None) -> dict:
        monkeypatch.setattr(run_weekly, "stream_subprocess", _fake_stream(codes or {}))
        monkeypatch.setattr(
            sys, "argv", ["run_weekly.py", "--log-dir", str(log_dir), *(extra or [])]
        )
        run_weekly.main()
        return read_history(log_dir / HISTORY_FILENAME)[-1]

    return run


def test_carriage_return_progress_collapses_to_its_final_state(tmp_path):
    session = start_log_session(tmp_path, "t")
    try:
        stream_subprocess(
            [sys.executable, "-c", "print('10%\\r50%\\r100% done')"], cwd=tmp_path
        )
    finally:
        session.close()
    transcript = session.log_path.read_text()
    assert "100% done" in transcript
    assert "50%" not in transcript


def test_a_grandchild_holding_the_pipe_does_not_hang_the_run(tmp_path, monkeypatch):
    """An orphaned browser inheriting stdout must not keep the step "running"
    after the child itself has exited."""
    import scripts.weekly_run_log as wrl

    monkeypatch.setattr(wrl, "EOF_GRACE_S", 0.5)
    child = (
        "import subprocess, sys; "
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
        "print('parent done')"
    )
    out = stream_subprocess([sys.executable, "-c", child], cwd=tmp_path)
    assert out.exit_code == 0
    assert out.duration_s < 10


def test_an_interrupt_kills_the_child_and_keeps_partial_counts(tmp_path, monkeypatch):
    import scripts.weekly_run_log as wrl

    monkeypatch.setattr(wrl, "INTERRUPT_GRACE_S", 0.5)
    # Child ignores SIGINT, as a browser retry loop effectively can.
    child = (
        "import signal, time; signal.signal(signal.SIGINT, signal.SIG_IGN); "
        "print('WARNING x: started', flush=True); time.sleep(60)"
    )
    real_emit_logger = wrl.logging.getLogger(wrl.CHILD_LOGGER_NAME)
    seen: list[str] = []

    class _InterruptAfterFirstLine(wrl.logging.Handler):
        def emit(self, record):
            seen.append(record.getMessage())
            raise KeyboardInterrupt

    handler = _InterruptAfterFirstLine()
    real_emit_logger.addHandler(handler)
    real_emit_logger.propagate = False
    out = StepOutput(exit_code=-1, duration_s=0.0)
    try:
        with pytest.raises(KeyboardInterrupt):
            stream_subprocess([sys.executable, "-c", child], cwd=tmp_path, out=out)
    finally:
        real_emit_logger.removeHandler(handler)
    assert seen == ["WARNING x: started"]
    assert out.exit_code != 0  # killed, not left running
    assert out.duration_s < 30


def test_history_records_every_step_and_the_failing_postcondition(weekly):
    run = weekly()

    names = [s["name"] for s in run["steps"]]
    assert names[:4] == [
        "scripts/scrape_fbref.py", "scripts/scrape_whoscored.py",
        "scripts/scrape_setpieces.py", "scripts/scrape_understat_xg.py",
    ]
    assert "scripts/run_agent.py" in names and names[-1] == "scripts/run_simulations.py"
    assert (run["target_gw"], run["current_gw"], run["git_sha"]) == (13, 14, "abc123")

    understat = next(s for s in run["steps"] if s["name"] == "scripts/scrape_understat_xg.py")
    assert understat["postcondition_count"] == 0
    assert "EMPTY" in understat["postcondition_warning"]
    # Understat left no data and that is recorded, but since 2026-12-12 the
    # projection reads Opta xG, so the step is advisory and the run stays ok.
    # (A non-advisory empty post-condition still degrades: see
    # test_opta_data_sources.py::test_an_advisory_failure_is_recorded_...)
    assert understat["advisory"] is True
    assert run["status"] == "ok"
    assert Path(run["log_file"]).exists()


def test_a_failed_decision_makes_the_run_an_error(weekly):
    run = weekly({"scripts/run_agent.py": 1})
    assert run["status"] == "error"


def test_skipped_steps_are_recorded_with_their_reason(weekly):
    run = weekly(extra=["--skip-match-events"])
    fbref = next(s for s in run["steps"] if s["name"] == "scripts/scrape_fbref.py")
    assert fbref["skipped"] == "--skip-match-events"
    assert fbref["exit_code"] is None


def test_a_crash_still_writes_history(weekly, monkeypatch, tmp_path):
    def boom(args, *, cwd, env=None, out=None):
        raise RuntimeError("disk full")

    monkeypatch.setattr(run_weekly, "stream_subprocess", boom)
    monkeypatch.setattr(sys, "argv", ["run_weekly.py", "--log-dir", str(tmp_path / "weekly")])
    with pytest.raises(RuntimeError):
        run_weekly.main()
    run = read_history(tmp_path / "weekly" / HISTORY_FILENAME)[-1]
    assert run["status"] == "crashed"
    # The step that was running when it crashed is named in the record.
    assert run["steps"][-1]["name"] == "scripts/scrape_fbref.py"


def test_runs_do_not_leak_handlers_between_invocations(weekly):
    import logging

    before = len(logging.getLogger().handlers)
    weekly()
    weekly()
    assert len(logging.getLogger().handlers) == before


def test_error_lines_alone_are_noisy_not_a_problem():
    from scripts.weekly_run_log import StepRecord

    recovered = StepRecord(name="s", exit_code=0, error_lines=3, tracebacks=1)
    assert not recovered.problem and recovered.noisy
    assert StepRecord(name="s", exit_code=2).problem


def test_recurring_problems_counts_the_current_streak_only():
    def run(ts: str, *, understat_ok: bool, fbref_skipped: bool = False) -> dict:
        return {
            "started_at": ts,
            "steps": [
                {"name": "scripts/scrape_understat_xg.py", "exit_code": 0,
                 "postcondition_warning": None if understat_ok else "EMPTY"},
                {"name": "scripts/scrape_fbref.py", "exit_code": 0,
                 "skipped": "--skip-match-events" if fbref_skipped else None},
            ],
        }

    runs = [
        run("w1", understat_ok=False),  # old failure, broken streak
        run("w2", understat_ok=True),
        run("w3", understat_ok=False),
        run("w4", understat_ok=False, fbref_skipped=True),
        run("w5", understat_ok=False),
    ]
    assert recurring_problems(runs) == [("scripts/scrape_understat_xg.py", 3, "w3")]


def test_history_survives_a_corrupt_line(tmp_path):
    path = tmp_path / HISTORY_FILENAME
    path.write_text('{"status": "ok"}\nnot json\n{"status": "error"}\n')
    assert [r["status"] for r in read_history(path)] == ["ok", "error"]


def test_history_lines_are_single_json_objects(weekly, tmp_path):
    weekly()
    weekly()
    lines = (tmp_path / "weekly" / HISTORY_FILENAME).read_text().splitlines()
    assert len(lines) == 2
    assert all(isinstance(json.loads(line), dict) for line in lines)
