"""A weekly step must not report success having written nothing (2026-08-28).

Twice in one day a warn-and-continue step exited 0 having ingested nothing,
and the run reported success:

- ``scrape_understat_xg.py`` treated an unreadable schedule as "the season
  isn't published yet", skipped the refresh and exited 0. ``player_xg_stats``
  sat at 2 non-zero xg rows out of 309 for weeks.
- Before that, the same shape hid the missing Understat step entirely --
  ``run_weekly.py``'s own comments record 11,495 rows for 2025-26 with 87
  non-zero xg, "left in place because nothing ever ran it".

``_run_or_warn`` only ever checked the exit code, and every one of these
steps exits 0 on an empty result. A post-condition asks the different
question: did the data this step is responsible for actually end up there?

Post-conditions rather than before/after deltas, deliberately. These steps
are idempotent upserts, so a re-run legitimately changes no row counts --
warning on "nothing changed" would fire every week on a healthy run, which
is the cry-wolf failure the gate's own comments warn about.
"""

from __future__ import annotations

from scripts.run_weekly import _count_rows, _postcondition_warning


def test_zero_rows_is_warned_and_names_the_step_and_the_data():
    warning = _postcondition_warning(
        "scripts/scrape_understat_xg.py", "2026-27 xG rows carrying real xg", 0
    )
    assert warning is not None
    assert "scripts/scrape_understat_xg.py" in warning
    assert "2026-27 xG rows carrying real xg" in warning


def test_rows_present_is_silent():
    assert _postcondition_warning("step", "some rows", 147) is None


def test_an_uncheckable_postcondition_is_warned_not_silently_passed():
    """A check that cannot run must never read as a pass -- that is the same
    failure class it exists to catch."""
    warning = _postcondition_warning("step", "some rows", None)
    assert warning is not None
    assert "could not be checked" in warning.lower()


# --- scope (2026-09-02) ---------------------------------------------------
#
# The checks above were season-wide, and a season-wide count cannot see a
# single failed week. On 2026-09-02 the FBref scrape hit "CAPTCHA detected and
# could not be solved" five times and wrote nothing for GW2; the check counted
# GW1's 302 rows, still in the table, and passed. Each check is now scoped to
# what this run was supposed to produce -- which means the scope itself can
# fail to resolve, and that must not quietly widen the query back out.


def test_unresolved_scope_is_not_run_as_an_unscoped_query():
    """A None parameter means the scope is unknown, not 'count everything'.

    Dropping it would restore precisely the season-wide blind spot, and the
    query would then pass on rows some earlier week wrote.
    """
    assert _count_rows("SELECT COUNT(*) FROM player_match_events", {"gw": None}) is None


def test_unresolved_scope_reports_as_unverified():
    warning = _postcondition_warning(
        "scripts/scrape_fbref.py",
        "2026-27 GWNone match events",
        _count_rows("SELECT 1", {"gw": None}),
    )
    assert warning is not None
    assert "could not be checked" in warning.lower()


# --- played, not finished; coverage, not "> 0" (2026-12-04) -----------------
#
# The 2026-12-04 run came the morning after GW13's last match. FPL had not yet
# flipped GW13 to ``finished`` (that waits for bonus), so every check was
# scoped to GW12 and passed on last week's rows. And every check asked only
# whether ANY row was there, so a scrape that stopped after 3 of 10 matches
# would have passed too.

from datetime import UTC, datetime  # noqa: E402

from scripts.run_weekly import _resolve_live_gameweeks  # noqa: E402


def _fixture(gw, done, kickoff="2026-12-03T20:00:00Z"):
    return {"event": gw, "finished_provisional": done, "finished": False,
            "kickoff_time": kickoff}


_NOW = datetime(2026, 12, 4, 8, 0, tzinfo=UTC)


def test_a_gameweek_counts_once_every_match_is_played_not_once_fpl_finishes_it():
    events = [
        {"id": 12, "finished": True}, {"id": 13, "finished": False, "is_current": True},
        {"id": 14, "finished": False},
    ]
    fixtures = (
        [_fixture(12, True)] * 10 + [_fixture(13, True)] * 10 + [_fixture(14, False)] * 10
    )
    assert _resolve_live_gameweeks(events, fixtures, _NOW) == (13, 10, 13)


def test_a_gameweek_still_in_progress_is_not_the_target():
    events = [{"id": 12, "finished": True}, {"id": 13, "is_current": True}]
    fixtures = [_fixture(12, True)] * 10 + [_fixture(13, True)] * 6 + [_fixture(13, False)] * 4
    assert _resolve_live_gameweeks(events, fixtures, _NOW) == (12, 10, 13)


def test_a_postponed_fixture_leaves_its_gameweek():
    events = [{"id": 13, "is_current": True}]
    fixtures = [_fixture(13, True)] * 9 + [{"event": None, "finished_provisional": False}]
    assert _resolve_live_gameweeks(events, fixtures, _NOW) == (13, 9, 13)


def test_a_partial_collection_is_warned():
    warning = _postcondition_warning("scripts/scrape_fbref.py", "GW13 matches", 3, expected=10)
    assert warning is not None and "3 of 10" in warning


def test_full_coverage_is_silent():
    assert _postcondition_warning("step", "GW13 matches", 10, expected=10) is None


def test_the_empty_warning_does_not_claim_a_clean_exit():
    """It runs after non-zero exits too; "exited cleanly" then contradicted
    the exit-code line just above it in the log."""
    warning = _postcondition_warning("step", "rows", 0)
    assert "cleanly" not in warning


def test_a_fixture_postponed_in_place_does_not_hold_the_scope_back():
    """FPL can leave a postponed fixture in its gameweek for a while. Still
    unplayed two days after kickoff, it no longer blocks the gameweek."""
    events = [{"id": 13, "is_current": True}]
    fixtures = [_fixture(13, True)] * 9 + [_fixture(13, False, "2026-11-30T15:00:00Z")]
    assert _resolve_live_gameweeks(events, fixtures, _NOW) == (13, 9, 13)


def test_a_fixture_with_no_kickoff_is_ignored():
    events = [{"id": 13, "is_current": True}]
    fixtures = [_fixture(13, True)] * 9 + [_fixture(13, False, None)]
    assert _resolve_live_gameweeks(events, fixtures, _NOW) == (13, 9, 13)


def test_a_match_kicked_off_today_and_unfinished_still_holds_the_gameweek():
    events = [{"id": 12, "finished": True}, {"id": 13, "is_current": True}]
    fixtures = [_fixture(12, True)] * 10 + [_fixture(13, True)] * 9 + [
        _fixture(13, False, "2026-12-04T07:30:00Z")
    ]
    assert _resolve_live_gameweeks(events, fixtures, _NOW) == (12, 10, 13)
