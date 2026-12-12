#!/usr/bin/env python
"""Manual weekly kickoff: refreshes match-event + ownership data for the
gameweek that just finished, THEN runs the real agent decision, THEN the
simulation batch -- in that order, so the decision is made against
up-to-date DefCon/bonus/ownership data, not whatever was last scraped.

FBref -> WhoScored -> set-pieces -> ownership ->
run_agent.py -> backfill_decision_outcomes.py -> data_quality_gate.py ->
export_site_data.py -> preflight.py -> run_simulations.py.

The outcome backfill scores LAST gameweek's decisions (for the real bot and
all 90 personas). It runs AFTER run_agent.py because the ingest it depends on
lives inside that script; nothing in the decision path reads actual_outcome,
so the ordering costs nothing. It runs against
complete match data.
FBref must run before WhoScored (WhoScored only PATCHES rows FBref's
ingest already created, never inserts new -- see scrape_whoscored.py).
Each data step also declares a POST-CONDITION -- the data it must leave
behind. The exit code cannot see an empty result (these steps exit 0 on one
by design), and twice on 2026-08-28 a step reported success having written
nothing. Failures are logged where they happen and re-reported together at
the end of the run.

Every step degrades gracefully (logs a warning, continues) except the
final two, whose own exit codes are reported but never block each other
-- the simulation batch must always run regardless of the agent's exit
code (it legitimately exits 1 on the benign pre-season "no_projections"
case).

Match-event scraping needs a real browser (Chrome/Chromium) and can hit
Cloudflare -- pass --skip-match-events to skip FBref/WhoScored on a run
where that's not available or not worth the time.

Flags are passed straight through to scripts/run_agent.py -- pass nothing
to use its own .env-based DRY_RUN default, same as the systemd service.

Every run writes a full transcript (its own lines plus every child script's
output) to logs/weekly/<UTC timestamp>.log and appends a one-line JSON
summary to logs/weekly/history.jsonl -- see scripts/weekly_run_log.py, and
scripts/weekly_history.py to read it back.
"""
import argparse
import logging
import os
import signal
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.strategy import DATA_SOURCES  # noqa: E402 -- needs the sys.path insert above
from scripts.weekly_run_log import (  # noqa: E402 -- needs the sys.path insert above
    HISTORY_FILENAME,
    RunRecord,
    StepOutput,
    StepRecord,
    append_history,
    default_log_dir,
    start_log_session,
    stream_subprocess,
    utc_now_iso,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

# scripts/run_agent.py's EXIT_REFUSED / EXIT_STALE_INPUTS. Copied, not imported: importing
# run_agent pulls in the whole engine before the first step runs.
AGENT_EXIT_REFUSED = 2
AGENT_EXIT_STALE_INPUTS = 3

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)


def _run(
    record: RunRecord, args: list[str], env: dict[str, str] | None = None
) -> StepRecord:
    """Run one step, stream its output into the transcript, and add it to
    the run's history record. The step is named after its script path."""
    name = args[1] if len(args) > 1 else args[0]
    logger.info("Running: %s", " ".join(args))
    # Recorded BEFORE it runs and filled in afterwards -- including when the
    # run is interrupted or crashes mid-step, which is exactly the step the
    # history most needs to name.
    step = StepRecord(name=name)
    record.steps.append(step)
    out = StepOutput(exit_code=-1, duration_s=0.0)
    try:
        out = stream_subprocess(args, cwd=REPO_ROOT, env=env, out=out)
    finally:
        step.exit_code = out.exit_code
        step.duration_s = out.duration_s
        step.warning_lines = out.warning_lines
        step.error_lines = out.error_lines
        step.tracebacks = out.tracebacks
        step.samples = out.samples
    logger.info(
        "%s finished: exit %d in %.1fs (%d warning, %d error, %d traceback lines)",
        name, out.exit_code, out.duration_s,
        out.warning_lines, out.error_lines, out.tracebacks,
    )
    return step


# Steps that report success having written nothing (2026-08-28). Twice in one
# day a warn-and-continue step exited 0 with an empty result and the run read
# as healthy: scrape_understat_xg.py treated an unreadable schedule as "season
# not published" and skipped the refresh, leaving player_xg_stats at 2 non-zero
# xg rows out of 309; and before that the Understat step was missing from this
# pipeline altogether, which this module's own comments record as 11,495 rows
# for 2025-26 with 87 non-zero xg, "left in place because nothing ever ran it".
#
# The exit code cannot see any of that -- these steps exit 0 on an empty
# result by design. A post-condition asks the other question: is the data this
# step is responsible for actually there?
#
# Post-conditions, not before/after deltas: these are idempotent upserts, so a
# healthy re-run legitimately changes no counts, and warning on "nothing
# changed" would fire every week. Collected and re-reported together at the
# end, because a warning 200 lines up the log is a warning nobody reads.
#
# SCOPE is the whole game (2026-09-02). These checks were season-wide, which
# made them blind to exactly the failure they were written for: on the morning
# of 2026-09-02 the FBref scrape hit "CAPTCHA detected and could not be
# solved" on all five attempts and collected nothing for GW2, and the
# post-condition counted GW1's 302 rows still sitting in the table and passed.
# A season-wide count can only fail in the first week of a season; after that
# it answers "has this table ever had data", which is never the question.
#
# So each check is scoped to what THIS run was supposed to produce: the last
# finished gameweek for the three tables keyed by one, and the run's start
# instant for the two that carry a timestamp instead (set-piece roles and
# ownership snapshots). That is still a post-condition rather than a delta --
# an idempotent re-run bumps updated_at and re-satisfies it.
#
# Warnings are kept on each step's StepRecord (see _run_or_warn), so they also
# land in logs/weekly/history.jsonl and can be compared across weeks.


def _postcondition_warning(
    step_name: str, label: str, count: int | None, expected: int | None = None,
) -> str | None:
    """The warning this step's post-condition earns, or None if it is fine.

    ``count is None`` means the check itself could not run. That is warned
    rather than passed: a check that silently fails open is the same failure
    class it was written to catch.

    ``expected`` (2026-12-04) turns "count > 0" into a coverage check. A
    partial outage -- a CAPTCHA after 3 of 10 matches -- leaves a non-zero
    count and passed every check that only asked whether anything was there.
    """
    if count is None:
        return (
            f"{step_name}: post-condition ({label}) could not be checked -- "
            f"treat this run's output for that step as unverified"
        )
    if count == 0:
        # "finished", not "exited cleanly": the same check runs after a
        # non-zero exit, and the old wording then contradicted the line above.
        return (
            f"{step_name}: finished but {label} is EMPTY -- the step "
            f"left none of the data it is responsible for"
        )
    if expected is not None and count < expected:
        return (
            f"{step_name}: {label} covers only {count} of {expected} -- "
            f"a partial collection, the rest of the gameweek is missing"
        )
    return None


def _count_rows(sql: str, params: dict) -> int | None:
    """Row count for a post-condition, or None if the query cannot be run.

    A ``None`` in ``params`` means the scope of the check could not be
    resolved (typically the target gameweek). The query is NOT run with the
    scope dropped: an unscoped count is precisely the blind spot these
    post-conditions exist to close, so it is reported as unverified instead.
    """
    if any(v is None for v in params.values()):
        return None
    try:
        from sqlalchemy import text

        from data.db import get_session
        db = get_session()
        try:
            return int(db.execute(text(sql), params).scalar() or 0)
        finally:
            db.close()
    except Exception as exc:  # noqa: BLE001 -- an unrunnable check is reported, not raised
        logger.warning("Post-condition query failed: %s", exc)
        return None


def _run_or_warn(
    record: RunRecord,
    step_name: str,
    args: list[str],
    env: dict[str, str] | None = None,
    *,
    postcondition: tuple | None = None,
    advisory: bool = False,
) -> None:
    """Run a best-effort step. ``postcondition`` is (label, sql, params) or
    (label, sql, params, expected) naming the data the step must leave
    behind; ``expected`` is the count that means complete. An ``advisory``
    step's failure is recorded but does not degrade the run."""
    step = _run(record, args, env=env)
    step.name = step_name
    step.advisory = advisory
    if step.exit_code != 0:
        logger.warning(
            "%s exited with code %d -- continuing with whatever data is already "
            "in the DB (this step is best-effort, never blocks the rest of the run)",
            step_name, step.exit_code,
        )
    if postcondition is None:
        return
    label, sql, params, *rest = postcondition
    expected = rest[0] if rest else None
    count = _count_rows(sql, params)
    step.postcondition_label = label
    step.postcondition_count = count
    warning = _postcondition_warning(step_name, label, count, expected)
    if warning:
        logger.warning(warning)
        step.postcondition_warning = warning


def _season_has_started(season: str) -> bool:
    """Has a single gameweek of ``season`` actually been played?

    The match-event scrapers exist to collect what happened in matches. Before
    a season's first kickoff there are no matches, so running them is at best a
    slow no-op -- and at worst not a no-op at all: asked for a season FBref has
    no match reports for, the scrape wanders off fetching pages that have
    nothing to do with the current season (a 1926-1927 archive page was
    observed on 2026-08-18), burning browser time against Cloudflare for data
    that could only ever be discarded.

    Nothing was written -- the ingest keys on the requested season, so the junk
    had nowhere to land -- but a step whose only possible outcomes are "no-op"
    and "wrong" should not run at all.
    """
    from projection.pipeline import season_has_played_history

    try:
        return season_has_played_history(season)
    except Exception as exc:
        # Unreadable DB: assume it HAS started, so a real in-season week is
        # never silently skipped. Pre-season the cost of being wrong is a
        # wasted scrape; in-season it is stale DefCon and bonus data.
        logger.warning("Could not tell whether %s has started (%s) — not skipping", season, exc)
        return True


def _live_gameweeks() -> tuple[int | None, int | None, int | None]:
    """(last PLAYED gameweek, how many fixtures it had, current gameweek),
    from the live FPL feed -- the gameweek this run's match-event scrapes
    exist to collect, the game count that means they collected all of it,
    and the gameweek to sample ownership for.

    Deliberately not read from the local DB (2026-09-02). ``gameweeks`` is
    refreshed by ``run_full_ingest``, which happens inside ``run_agent.py``
    LATER in this pipeline, so at scrape time the table still says whatever
    last week's run left there. The same staleness had ownership sampled for
    GW12 on 2026-12-03, a gameweek after its deadline had moved on.

    PLAYED, not ``finished`` (2026-12-04). FPL flips ``finished`` only once
    bonus is confirmed, a day or more after the last match. The 2026-12-04
    run came the morning after GW13's last match: GW13 was not ``finished``,
    so every post-condition was scoped to GW12 and passed on the rows last
    week's run left there. A gameweek counts as played once every fixture in
    it is ``finished_provisional``.

    Any part that cannot be read is None, which makes the checks that depend
    on it report "unverified" rather than silently widening.
    """
    try:
        import asyncio

        from data.ingestors.fpl_api import fetch_bootstrap, fetch_fixtures

        bootstrap = asyncio.run(fetch_bootstrap())
        fixtures = asyncio.run(fetch_fixtures())
    except Exception as exc:  # noqa: BLE001 -- an unreadable feed is reported, not raised
        logger.warning("Could not read the live gameweek state: %s", exc)
        return None, None, None
    return _resolve_live_gameweeks(bootstrap.get("events", []), fixtures)


# A fixture still unplayed this long after its kickoff was postponed in place.
POSTPONED_AFTER = timedelta(days=2)


def _resolve_live_gameweeks(
    events: list[dict], fixtures: list[dict], now: datetime | None = None,
) -> tuple[int | None, int | None, int | None]:
    """The pure half of ``_live_gameweeks``.

    A postponed fixture normally leaves its gameweek (FPL sets ``event`` to
    null) and is ignored. FPL does not always do that at once, so a fixture
    with no kickoff, or one still unplayed two days after its kickoff, is
    ignored too: otherwise one postponement held the scope a gameweek back,
    and every check passed on the previous week's rows (review 2026-12-04)."""
    now = now or datetime.now(UTC)
    done_by_gw: dict[int, list[bool]] = {}
    for f in fixtures:
        if f.get("event") is None:
            continue
        done = bool(f.get("finished_provisional") or f.get("finished"))
        if not done:
            kickoff = _parse_kickoff(f.get("kickoff_time"))
            if kickoff is None or now - kickoff > POSTPONED_AFTER:
                continue
        done_by_gw.setdefault(int(f["event"]), []).append(done)
    played = [gw for gw, done in done_by_gw.items() if all(done)]
    if played:
        last_played: int | None = max(played)
    else:
        finished = [int(e["id"]) for e in events if e.get("finished")]
        last_played = max(finished) if finished else None
    games = len(done_by_gw[last_played]) if last_played in done_by_gw else None
    current = next((int(e["id"]) for e in events if e.get("is_current")), None)
    return last_played, games, current


def _parse_kickoff(value: object) -> datetime | None:
    """FPL's ISO kickoff ("2026-12-03T20:00:00Z") as an aware datetime."""
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _current_gameweek() -> int | None:
    """The gameweek whose deadline has just passed -- the one to sample a
    fresh ownership snapshot for (see ingest_ownership.py's own caveat:
    sampling before a GW's deadline gets zero ranked entries).

    Read from the local DB, so it is a week stale before run_agent's ingest;
    only the fallback for when the live feed (``_live_gameweeks``) is down."""
    from projection.pipeline import _get_current_and_next_gw

    try:
        current_gw, _ = _get_current_and_next_gw()
        return current_gw
    except Exception as exc:
        logger.warning("Could not determine the current gameweek for ownership: %s", exc)
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Accepted and ignored (2026-08-18). This engine has no submission "
             "path, so every run is what --dry-run used to mean. Kept so "
             "documented commands and the systemd unit keep working.",
    )
    parser.add_argument("--chip", default=None, help="Force a specific chip")
    parser.add_argument("--season", default="2026-27")
    parser.add_argument(
        "--skip-match-events", action="store_true",
        help="Skip FBref/WhoScored (no browser available, or not worth the time this week)",
    )
    parser.add_argument(
        "--log-dir", type=Path, default=None,
        help="Where the run transcript and history.jsonl go "
             "(default: $FPL_WEEKLY_LOG_DIR, else logs/weekly/)",
    )
    args = parser.parse_args()

    log_dir = args.log_dir or default_log_dir(REPO_ROOT)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    session = start_log_session(log_dir, stamp)
    record = RunRecord(
        started_at=utc_now_iso(),
        argv=sys.argv[1:],
        season=args.season,
        log_file=str(session.log_path),
    )
    record.git_sha, record.git_dirty = _git_state()
    started = time.monotonic()
    logger.info("Run transcript: %s", session.log_path)

    # Closing the terminal or `kill` would otherwise end the process without
    # a Python exception, and the run would vanish from the history.
    def _as_interrupt(signum: int, _frame: object) -> None:
        raise KeyboardInterrupt(f"signal {signum}")

    previous_handlers = {
        sig: signal.signal(sig, _as_interrupt) for sig in (signal.SIGTERM, signal.SIGHUP)
    }

    final_status: str | None = None
    try:
        _run_pipeline(args, record)
    except KeyboardInterrupt:
        final_status = "interrupted"
        raise
    except Exception:
        final_status = "crashed"
        logger.exception("run_weekly crashed")
        raise
    finally:
        record.finalise(started, status=final_status)
        append_history(log_dir / HISTORY_FILENAME, record)
        logger.info(
            "Run %s in %.0fs -- history: %s",
            record.status.upper(), record.duration_s or 0.0, log_dir / HISTORY_FILENAME,
        )
        session.close()
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)


def _git_state() -> tuple[str | None, bool | None]:
    """(HEAD sha, dirty) for the history record; (None, None) if git is unavailable."""
    try:
        from data.run_manifest import git_state

        return git_state()
    except Exception as exc:  # noqa: BLE001 -- missing provenance is logged, never fatal
        logger.warning("Could not read git state for the run history: %s", exc)
        return None, None


def _run_pipeline(args: argparse.Namespace, record: RunRecord) -> None:
    """The weekly steps, in order. Every step lands in ``record``."""
    # Post-condition scope. Both are resolved BEFORE any step runs: the
    # gameweek from the live feed (the local DB is a week stale at this point
    # -- see _live_gameweeks), and the wall-clock instant for the two
    # tables that carry a timestamp but no gameweek.
    target_gw, target_games, live_current_gw = _live_gameweeks()
    record.target_gw = target_gw
    run_started = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S.%f")
    if target_gw is None:
        logger.warning(
            "Could not resolve the last played gameweek -- every "
            "gameweek-scoped post-condition below will report as unverified"
        )
    else:
        logger.info(
            "Post-conditions scoped to GW%d (last played, %s fixtures)", target_gw, target_games,
        )

    match_event_steps = (
        "scripts/scrape_fbref.py", "scripts/scrape_whoscored.py", "scripts/scrape_setpieces.py",
    )
    if args.skip_match_events:
        logger.info("Skipping FBref/WhoScored match-event refresh (--skip-match-events)")
        record.steps.extend(
            StepRecord(name=n, skipped="--skip-match-events") for n in match_event_steps
        )
    elif not _season_has_started(args.season):
        record.steps.extend(
            StepRecord(name=n, skipped="season not started") for n in match_event_steps
        )
        logger.info(
            "Skipping FBref/WhoScored/set-piece refresh — %s has no played "
            "gameweeks yet, so there are no match events to collect. Resumes "
            "by itself once GW1 has been played. To refresh a PRIOR season's "
            "events, run scripts/scrape_fbref.py with that season directly.",
            args.season,
        )
    else:
        # scrape_fbref.py's own default is headless, but FBref sits behind
        # Cloudflare and headless mode cannot clear its CAPTCHA (confirmed
        # 2026-08-01: a real headless run on the user's machine hit
        # "CAPTCHA detected... attempting to solve" and failed) -- force
        # headed unless the user has already set an explicit override.
        fbref_env = {**os.environ, "FBREF_HEADED": os.environ.get("FBREF_HEADED", "1")}
        _run_or_warn(
            record,
            "scripts/scrape_fbref.py",
            [sys.executable, "scripts/scrape_fbref.py", args.season],
            env=fbref_env,
            # Games, not rows (2026-12-04): a scrape that stopped after 3
            # of 10 matches still wrote ~80 rows, and "count > 0" passed it.
            postcondition=(
                f"{args.season} GW{target_gw} matches with match events",
                "SELECT COUNT(DISTINCT game_id) FROM player_match_events "
                "WHERE season = :s AND gameweek = :gw",
                {"s": args.season, "gw": target_gw},
                target_games,
            ),
        )
        _run_or_warn(
            record,
            "scripts/scrape_whoscored.py",
            [sys.executable, "scripts/scrape_whoscored.py", args.season],
            # WhoScored only PATCHES rows FBref already created, so a row
            # count would pass on FBref's work alone. The defensive columns
            # are the ones only this step can fill -- the DefCon/bonus gap it
            # exists to close.
            postcondition=(
                f"{args.season} GW{target_gw} matches carrying defensive actions",
                "SELECT COUNT(DISTINCT game_id) FROM player_match_events "
                "WHERE season = :s AND gameweek = :gw "
                "AND (clearances > 0 OR interceptions > 0 OR recoveries > 0)",
                {"s": args.season, "gw": target_gw},
                target_games,
            ),
        )
        # P3.7: penalty/set-piece duty. Shares the browser requirement above,
        # so it lives behind the same --skip-match-events guard. Duty moves
        # with transfers and managers, so this is refreshed rather than
        # scraped once -- write_setpiece_roles updates in place.
        _run_or_warn(
            record,
            "scripts/scrape_setpieces.py",
            [sys.executable, "scripts/scrape_setpieces.py", args.season],
            env=fbref_env,
            postcondition=(
                f"{args.season} set-piece roles refreshed by THIS run",
                "SELECT COUNT(*) FROM player_setpiece_roles "
                "WHERE season = :s AND updated_at >= :since",
                {"s": args.season, "since": run_started},
            ),
        )

    # 2026-08-25: xG/xA/npxg/key-passes. NOT behind --skip-match-events, and
    # deliberately not grouped with the three scrapes above: Understat is
    # browserless (soccerdata's TLS client, no Chrome, no API key), so the
    # reason those are optional does not apply to it.
    #
    # This step did not exist, and the omission was silent and expensive.
    # player_xg_stats had 11,495 rows for 2025-26 and only 87 of them carried a
    # non-zero xg -- the "shots-only interim" that data/ingestors/understat_xg.py
    # was written to replace, left in place because nothing ever ran it after
    # the initial backfill. 2026-27 had no rows at all. projection/assemble.py
    # LEFT JOINs the table and COALESCEs to 0, so a missing row is
    # indistinguishable from a genuine zero: every projection was being built
    # with the attacking signal switched off, and nothing reported it.
    #
    # Warn-only like its neighbours: a failed xG refresh degrades the
    # projection, it does not invalidate the week's decision.
    #
    # Advisory since 2026-12-12: with DATA_SOURCES.xg_source == "opta" the
    # projection reads FPL's own xG and FBref's penalty attempts, so an
    # Understat outage (down since ~2026-10-31) no longer touches the decision
    # and should not mark every week degraded.
    if _season_has_started(args.season):
        _run_or_warn(
            record,
            "scripts/scrape_understat_xg.py",
            [sys.executable, "scripts/scrape_understat_xg.py", args.season],
            # xg > 0, not a row count: the failure mode this exists to catch
            # wrote 309 rows carrying shots and no xG at all.
            postcondition=(
                f"{args.season} GW{target_gw} xG rows carrying real xg",
                # Fallback rows from FPL (xg_fallback.py) do not count: this
                # asks whether UNDERSTAT delivered, and a re-run after the
                # fallback filled the gameweek must still say it did not.
                "SELECT COUNT(*) FROM player_xg_stats "
                "WHERE season = :s AND gameweek = :gw AND xg > 0 "
                "AND (source IS NULL OR source != 'fpl_fallback')",
                {"s": args.season, "gw": target_gw},
            ),
            advisory=DATA_SOURCES.xg_source == "opta",
        )

    gw = live_current_gw or _current_gameweek()
    record.current_gw = gw
    if not gw:
        record.steps.append(
            StepRecord(name="scripts/ingest_ownership.py", skipped="current gameweek unknown")
        )
    else:
        _run_or_warn(
            record,
            "scripts/ingest_ownership.py",
            [sys.executable, "scripts/ingest_ownership.py", str(gw)],
            postcondition=(
                "ownership snapshots taken by THIS run",
                "SELECT COUNT(*) FROM ownership_snapshots WHERE snapshot_ts >= :since",
                {"since": run_started},
            ),
        )

    agent_args = [sys.executable, "scripts/run_agent.py", "--season", args.season]
    if args.chip:
        agent_args.extend(["--chip", args.chip])

    agent_code = _run(record, agent_args).exit_code

    # P2.3 (2026-08-16): score the gameweek that just finished, for the real
    # bot and every persona. Without this the season produces a full record of
    # decisions and no record of how any of them turned out, which is the one
    # thing the live walk-through is for.
    #
    # Moved to AFTER run_agent on 2026-08-25. It ran before, and silently did
    # nothing all season: the scorer gates on gameweeks.finished AND
    # data_checked and needs player_gw_stats for the gameweek, and BOTH are
    # written by run_full_ingest -- which happens inside run_agent.py, after
    # this used to run. On the first live attempt the local DB still showed
    # GW1 unfinished with zero stats rows, so the gate correctly refused, and
    # the run reported success having scored nothing.
    #
    # Ordering it after the decision is safe: nothing in the decision path
    # reads `actual_outcome` (agent/decision_engine.py mentions it only in a
    # docstring and a comment). The scoring is a record of the PREVIOUS
    # gameweek either way, and this is the earliest point at which the data it
    # needs actually exists. Same argument the data-quality gate below already
    # makes for running after run_agent rather than before.
    _run_or_warn(
        record,
        "scripts/backfill_decision_outcomes.py",
        [sys.executable, "scripts/backfill_decision_outcomes.py", "--season", args.season],
    )
    if agent_code == AGENT_EXIT_STALE_INPUTS:
        logger.warning(
            "run_agent.py decided WITHOUT a fresh FPL ingest (exit 3) -- the "
            "decision exists but was made on the last sync's prices and news"
        )
    elif agent_code == AGENT_EXIT_REFUSED:
        logger.warning(
            "run_agent.py REFUSED to decide (exit 2): the FPL ingest failed and "
            "the database is a gameweek behind. No decision was made this run"
        )
    elif agent_code != 0:
        logger.warning(
            "Real agent run reported an error (exit %d) -- check the log above "
            "before assuming your GW decision went through", agent_code,
        )

    # P3.9 (2026-08-16): data-integrity checks, AFTER run_agent rather than
    # before it. The freshest ingest of players/teams/fixtures happens INSIDE
    # run_agent.py (run_full_ingest is the first thing it does), so running
    # the gate first checked last week's data and reported staleness that was
    # about to be fixed seconds later -- confirmed on the first scheduled run,
    # which flagged four team_ids that matched the live feed immediately
    # afterwards. Run here it validates the data this week's decision was
    # ACTUALLY made on, which is the question worth answering. Warn-only: a
    # blocked week is worse than a week decided on slightly stale data.
    _run_or_warn(
        record,
        "scripts/data_quality_gate.py",
        [sys.executable, "scripts/data_quality_gate.py"],
    )

    # 2026-08-18: regenerate the site export BEFORE preflight, because
    # preflight asserts the published site matches decision_log -- and nothing
    # in this pipeline produced it. So every legitimate re-decision left that
    # check failing until someone remembered to run the export by hand, which
    # trains you to ignore a failing preflight. Either the pipeline owns the
    # artefact or the check should not exist; it owns it.
    #
    # --no-push keeps the weekly run from touching a remote on its own; the
    # commit is local and the checklist covers publishing.
    #
    # Only when run_agent produced a decision (2026-12-04): after an engine
    # error (1) or a refusal (2) there is nothing new, and the export would
    # republish the previous one under this week's run. 3 is "decided on stale
    # inputs" -- a real decision, so it is published.
    if agent_code in (0, AGENT_EXIT_STALE_INPUTS):
        _run_or_warn(
            record,
            "scripts/export_site_data.py",
            [sys.executable, "scripts/export_site_data.py", "--no-push"],
        )
    else:
        record.steps.append(StepRecord(
            name="scripts/export_site_data.py",
            skipped=f"run_agent.py exited {agent_code}: no new decision to publish",
        ))

    # P4 (2026-08-17): the decision SURFACE, after the gate has checked the
    # data it was built from. The gate answers "is the data plausible"; this
    # answers "is the answer legal, and did it change". Five defects that day
    # were introduced by fixes made the same day, every one passing both the
    # suite and the gate, because each altered stored state that some other
    # consumer read. Drift against the committed baseline is the only signal
    # that catches that class. Warn-only for the same reason as the gate: a
    # blocked week is worse than a week that needs a look.
    #
    # --weekly (2026-12-04): the squad, captain and chip counts are this
    # week's answer and differ from any committed baseline every week, so
    # comparing them here failed preflight on every run. Only the fields that
    # should hold across gameweeks are compared; the full diff is for code
    # changes, run by hand.
    _run_or_warn(
        record,
        "scripts/preflight.py",
        [sys.executable, "scripts/preflight.py", "--weekly"],
    )

    sim_code = _run(
        record, [sys.executable, "scripts/run_simulations.py", "--season", args.season]
    ).exit_code
    if sim_code != 0:
        logger.warning(
            "Simulation batch reported an error (exit %d) -- check the log above", sim_code
        )

    # Re-reported together: a warning 200 lines up a scrape log is a warning
    # nobody reads, and these are precisely the failures that look like
    # success at the exit-code level.
    postcondition_warnings = record.postcondition_warnings()
    if postcondition_warnings:
        logger.warning(
            "%d step(s) finished without producing their data:",
            len(postcondition_warnings),
        )
        for warning in postcondition_warnings:
            logger.warning("  - %s", warning)
    else:
        logger.info("All step post-conditions satisfied")

    # Non-zero exits were logged once, mid-run, and never again -- so a run
    # where the quality gate and preflight both failed still ended on "All
    # step post-conditions satisfied".
    failed = [s for s in record.steps if s.exit_code not in (0, None)]
    if failed:
        logger.warning("%d step(s) exited non-zero:", len(failed))
        for step in failed:
            logger.warning("  - %s (exit %d)", step.name, step.exit_code)

    # Steps that logged errors or tracebacks but exited 0. Reported, but not
    # counted against the run: retries that recovered look exactly like this.
    for step in (s for s in record.steps if s.noisy):
        logger.warning(
            "%s exited 0 but logged %d error line(s) and %d traceback(s) -- see the transcript",
            step.name, step.error_lines, step.tracebacks,
        )


if __name__ == "__main__":
    main()
