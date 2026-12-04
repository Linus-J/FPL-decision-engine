"""The injury-severity discount must not re-price what the status flag already has.

Audit 2026-12-04: a doubtful ('d') player's playing mass is already scaled by
FPL's chance_of_playing in ``apply_availability_override``. The injury parser
then gives every 'd' player severity >= 1 (2 for "Hamstring injury - 75%
chance"), and ``_apply_injury_severity_discount`` multiplied xPts and start
probability again by 0.7 or 0.35, for every week of the horizon. McAtee (d,
75%) fell from 2.95 to 0.96 xPts in every week GW14-18; 20 live players.

The discount exists for news that is AHEAD of the status flag (its own
comment says so), so it applies only to status 'a'. Every status that is
not 'a' or 'd' already zeroes the player.

Status 'n' ("not available", e.g. ineligible to face a parent club) was in
neither set: it got only the 0.35 severity cut. It now zeroes like i/u/s.
"""

from __future__ import annotations

import pandas as pd
import pytest

from projection.minutes_model import UNAVAILABLE_STATUSES, apply_availability_override
from projection.pipeline import _apply_injury_severity_discount


def _frames(status: str, severity: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    projections = pd.DataFrame({
        "player_id": [1, 1], "gameweek": [14, 15],
        "xpts": [3.0, 3.0], "xpts_mean": [3.0, 3.0], "xpts_var": [4.0, 4.0],
        "start_probability": [0.7, 0.7], "blank_probability": [0.2, 0.2],
    })
    players = pd.DataFrame({"id": [1], "status": [status], "injury_severity": [severity]})
    return projections, players


@pytest.mark.parametrize("severity", [1, 2, 3])
def test_a_doubtful_player_is_not_discounted_twice(severity):
    projections, players = _frames("d", severity)
    out = _apply_injury_severity_discount(projections.copy(), players)
    pd.testing.assert_frame_equal(out, projections)


def test_news_ahead_of_the_status_flag_is_still_discounted():
    projections, players = _frames("a", 2)
    out = _apply_injury_severity_discount(projections.copy(), players)
    assert out["xpts"].tolist() == pytest.approx([3.0 * 0.35] * 2)
    assert out["start_probability"].tolist() == pytest.approx([0.7 * 0.35] * 2)


def test_a_frame_without_status_keeps_the_old_behaviour():
    """Callers that never passed a status column are not silently switched off."""
    projections, players = _frames("a", 1)
    out = _apply_injury_severity_discount(projections.copy(), players.drop(columns="status"))
    assert out["xpts"].tolist() == pytest.approx([2.1, 2.1])


def test_not_available_is_unavailable():
    assert "n" in UNAVAILABLE_STATUSES
    assert apply_availability_override(0.1, 0.2, 0.7, "n", None) == (1.0, 0.0, 0.0)


def test_the_unavailable_set_is_exactly_the_non_playing_flags():
    assert set(UNAVAILABLE_STATUSES) == {"i", "u", "s", "n"}
