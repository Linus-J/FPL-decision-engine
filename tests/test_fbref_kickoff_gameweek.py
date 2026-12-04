"""FBref matches are placed in the FPL gameweek they were PLAYED in
(audit 2026-12-04).

FBref files a rescheduled match under its original round. On 2024-25 that
put Everton v Liverpool (round 15, played 12 Feb 2025) in GW15 instead of
GW24, so the weekly coverage check would warn on every double gameweek, and
WhoScored, which places by kickoff, patched the wrong rows.
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from data.ingestors.fbref import _kickoff_utc, schedule_gameweeks

DEADLINES = {
    15: datetime(2024, 12, 7, 11, 0),
    24: datetime(2025, 2, 1, 11, 0),
    25: datetime(2025, 2, 14, 18, 30),
    32: datetime(2025, 4, 12, 10, 0),
    33: datetime(2025, 4, 19, 10, 0),
}


def test_a_rescheduled_match_goes_to_the_gameweek_it_was_played_in():
    records = [
        {"game_id": "a", "date": pd.Timestamp("2025-02-12"), "time": "19:30", "week": 15},
        {"game_id": "b", "date": pd.Timestamp("2024-12-08"), "time": "14:00", "week": 15},
    ]
    assert schedule_gameweeks(records, DEADLINES) == {"a": 24, "b": 15}


def test_no_kickoff_falls_back_to_fbrefs_round():
    records = [{"game_id": "c", "date": pd.Timestamp("2025-04-16"), "time": None, "week": 29}]
    assert schedule_gameweeks(records, DEADLINES) == {"c": 29}


def test_no_deadlines_falls_back_to_fbrefs_round():
    records = [{"game_id": "d", "date": pd.Timestamp("2025-04-16"), "time": "19:30", "week": 29}]
    assert schedule_gameweeks(records, {}) == {"d": 29}


def test_bst_kickoffs_are_converted_to_utc():
    """A 19:30 BST kickoff is 18:30 UTC. Against a 19:00 UTC deadline that
    is the difference between this gameweek and the next."""
    assert _kickoff_utc(pd.Timestamp("2025-04-16"), "19:30") == datetime(2025, 4, 16, 18, 30)
    assert _kickoff_utc(pd.Timestamp("2025-01-16"), "19:30") == datetime(2025, 1, 16, 19, 30)


def test_unparseable_kickoffs_are_none():
    assert _kickoff_utc(pd.NaT, "19:30") is None
    assert _kickoff_utc(pd.Timestamp("2025-01-16"), "TBC") is None


def test_a_played_match_without_a_kickoff_is_warned(caplog):
    records = [{"game_id": "e", "date": pd.Timestamp("2025-04-16"), "time": None,
                "week": 29, "match_report": "/en/matches/e"}]
    schedule_gameweeks(records, DEADLINES)
    assert "no usable kickoff" in caplog.text


def test_an_unplayed_tbc_fixture_is_not_warned(caplog):
    records = [{"game_id": "f", "date": pd.Timestamp("2025-04-16"), "time": "TBC", "week": 29}]
    schedule_gameweeks(records, DEADLINES)
    assert "no usable kickoff" not in caplog.text
