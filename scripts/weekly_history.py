#!/usr/bin/env python
"""Read logs/weekly/history.jsonl back: recent runs, and steps that keep failing.

    uv run python scripts/weekly_history.py            # last 10 runs
    uv run python scripts/weekly_history.py --last 30
    uv run python scripts/weekly_history.py --run -1   # every step of the latest run

The "recurring" section is the point of the file. A post-condition that fails
once is noise; one that fails on every run since a given date is an upstream
source that has gone away (Understat, from about 2026-10-31, failed this way
for weeks before anyone noticed).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.weekly_run_log import (  # noqa: E402 -- needs the sys.path insert above
    HISTORY_FILENAME,
    StepRecord,
    default_log_dir,
    read_history,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _as_record(step: dict[str, Any]) -> StepRecord:
    fields = {k: step[k] for k in StepRecord.__dataclass_fields__ if k in step}
    return StepRecord(**fields)


def _step_problem(step: dict[str, Any]) -> bool:
    # ``failed``, not ``problem``: an advisory step's outage is still a
    # recurring problem worth seeing, it just does not degrade the run.
    return _as_record(step).failed


def _short(name: str) -> str:
    return Path(name).stem


def recurring_problems(runs: list[dict[str, Any]]) -> list[tuple[str, int, str]]:
    """(step, consecutive problem runs ending at the latest run that ran it,
    first run of the streak), longest streak first. Runs where the step was
    skipped or absent neither extend nor break a streak."""
    streaks: list[tuple[str, int, str]] = []
    names = {s["name"] for r in runs for s in r.get("steps", [])}
    for name in names:
        count, since = 0, ""
        for run in reversed(runs):
            step = next((s for s in run.get("steps", []) if s["name"] == name), None)
            if step is None or step.get("skipped"):
                continue
            if not _step_problem(step):
                break
            count += 1
            since = run.get("started_at", "?")
        if count:
            streaks.append((name, count, since))
    return sorted(streaks, key=lambda t: (-t[1], t[0]))


def _format_run(run: dict[str, Any]) -> str:
    steps = [_as_record(s) for s in run.get("steps", [])]
    problems = [_short(s.name) for s in steps if s.problem]
    noisy = [_short(s.name) for s in steps if s.noisy]
    advisory = [_short(s.name) for s in steps if s.failed and s.advisory]
    gw = run.get("target_gw")
    line = (
        f"{run.get('started_at', '?'):<21} GW{gw if gw is not None else '?':<3} "
        f"{run.get('status', '?'):<11} {run.get('duration_s') or 0:>7.0f}s  "
        f"{', '.join(problems) if problems else '-'}"
    )
    line += f"  (advisory failed: {', '.join(advisory)})" if advisory else ""
    return line + (f"  (noisy: {', '.join(noisy)})" if noisy else "")


def _format_step(step: dict[str, Any]) -> list[str]:
    if step.get("skipped"):
        return [f"  {_short(step['name']):<28} skipped ({step['skipped']})"]
    rec = _as_record(step)
    flag = "!!" if rec.problem else ("a!" if rec.failed else ("~~" if rec.noisy else "ok"))
    lines = [
        f"  {flag} {_short(step['name']):<25} exit {step.get('exit_code')!s:<4} "
        f"{step.get('duration_s') or 0:>6.0f}s  warn {step.get('warning_lines', 0):<4} "
        f"err {step.get('error_lines', 0):<3} tb {step.get('tracebacks', 0)}"
    ]
    if step.get("postcondition_label"):
        lines.append(
            f"       post-condition: {step['postcondition_label']} -> "
            f"{step.get('postcondition_count')}"
        )
    lines.extend(f"       | {sample}" for sample in step.get("samples", []))
    return lines


def _positive_int(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return n


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--log-dir", type=Path, default=None)
    parser.add_argument(
        "--last", type=_positive_int, default=10, help="How many recent runs to list"
    )
    parser.add_argument(
        "--run", type=int, default=None,
        help="Show every step of one run (Python index: -1 is the latest)",
    )
    args = parser.parse_args()

    history = (args.log_dir or default_log_dir(REPO_ROOT)) / HISTORY_FILENAME
    runs = read_history(history)
    if not runs:
        print(f"No runs recorded yet in {history}")
        return 0

    if args.run is not None:
        try:
            run = runs[args.run]
        except IndexError:
            print(f"No run at index {args.run} ({len(runs)} recorded)")
            return 1
        print(_format_run(run))
        print(f"  transcript: {run.get('log_file')}")
        print(f"  git: {run.get('git_sha')}{' (dirty)' if run.get('git_dirty') else ''}")
        for step in run.get("steps", []):
            print("\n".join(_format_step(step)))
        return 0

    print(f"{'started (UTC)':<21} {'GW':<5} {'status':<11} {'took':>8}  problem steps")
    for run in runs[-args.last:]:
        print(_format_run(run))

    streaks = recurring_problems(runs)
    if streaks:
        print("\nRecurring problems (consecutive runs, latest first):")
        latest = {s["name"]: s for s in runs[-1].get("steps", [])}
        for name, count, since in streaks:
            tag = " (advisory)" if latest.get(name, {}).get("advisory") else ""
            print(f"  {_short(name):<28} {count} run(s) in a row, since {since}{tag}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
