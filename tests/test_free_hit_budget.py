"""A Free Hit is bought with the squad's selling value plus the bank, not
the cold start's 100.0 carried forward every week (audit 2026-12-04, item 7)."""

from __future__ import annotations

import pandas as pd

from agent.decision_engine import SquadState, _squad_selling_value


def _state(prices: dict[int, float], bank: float) -> SquadState:
    return SquadState(list(prices), 100.0, 1, bank, prices)


def test_selling_value_keeps_half_a_rise_and_all_of_a_fall():
    players = pd.DataFrame({"id": [1, 2, 3], "now_cost": [8.3, 5.0, 4.5]})
    # 1: bought 8.0, now 8.3 -> sells 8.1. 2: bought 5.5, now 5.0 -> 5.0.
    # 3: never recorded -> priced at its current 4.5.
    state = _state({1: 8.0, 2: 5.5}, bank=1.0)
    state.squad_ids.append(3)
    assert _squad_selling_value(state, players) == 8.1 + 5.0 + 4.5 + 1.0


def test_an_unpriceable_squad_is_none_not_a_guess():
    players = pd.DataFrame({"id": [1], "now_cost": [8.3]})
    assert _squad_selling_value(_state({1: 8.0, 2: 5.0}, bank=0.0), players) is None


def test_no_squad_is_none():
    empty = pd.DataFrame({"id": [], "now_cost": []})
    assert _squad_selling_value(_state({}, bank=0.0), empty) is None


def test_the_free_hit_solve_is_given_the_selling_value(monkeypatch):
    """End to end through _run_decision_cycle: the budget the Free Hit squad
    is solved with is the bank plus the squad's selling value, not the
    logged 100.0 (review of 2026-12-04, L5)."""
    import dataclasses

    import pytest

    from agent import decision_engine as de
    from optimiser.chips import Chip
    rows, pid = [], 0
    for pos, count in (("GKP", 2), ("DEF", 5), ("MID", 5), ("FWD", 3)):
        for _ in range(count):
            pid += 1
            rows.append({"id": pid, "web_name": f"p{pid}", "position": pos,
                         "now_cost": 4.0 + 0.1 * pid, "team_id": pid, "status": "a",
                         "start_probability": 0.75})
    players = pd.DataFrame(rows)
    projections = pd.DataFrame([
        {"player_id": r["id"], "gameweek": gw, "xpts": 5.0 - 0.1 * n, "xpts_var": 1.0,
         "upside": 0.5, "downside": 0.5, "start_probability": 0.75}
        for gw in (4, 5) for n, r in enumerate(rows)
    ])
    squad_ids = players["id"].tolist()
    seen: dict[str, float] = {}

    class _Stop(Exception):
        pass

    def _fake_squad_joint(*_a, budget=None, **_k):
        seen["budget"] = budget
        raise _Stop()

    monkeypatch.setattr(de, "_get_current_and_next_gw", lambda: (3, 4))
    monkeypatch.setattr(de, "season_has_played_history", lambda *a, **k: True)
    monkeypatch.setattr(de, "get_latest_projections", lambda **_: projections)
    monkeypatch.setattr(de, "_load_players", lambda: players.drop(columns=["start_probability"]))
    monkeypatch.setattr(
        de, "_load_squad_state",
        lambda *a, **k: de.SquadState(squad_ids, 100.0, 1, 0.5, {}),
    )
    monkeypatch.setattr(de, "_load_own_decision_log", lambda *a, **k: pd.DataFrame())
    monkeypatch.setattr(de, "_get_dgw_gameweeks", lambda *a, **k: set())
    monkeypatch.setattr(de, "_get_bgw_gameweeks", lambda *a, **k: set())
    monkeypatch.setattr(de, "load_latest_ownership", lambda *a, **k: None)
    monkeypatch.setattr(de, "optimise_squad_joint", _fake_squad_joint)

    timing = dataclasses.replace(de.CHIP_TIMING, chip_comparison_enabled=False)
    with pytest.raises(_Stop):
        de._run_decision_cycle(
            season="2026-27", dry_run=True, force_chip=Chip.FREE_HIT,
            config=de.OPTIMISER, chip_timing=timing,
            team_id=None, sim_manager_id=None, refresh_projections=False,
        )
    assert seen["budget"] == pytest.approx(round(players["now_cost"].sum() + 0.5, 1))
    assert seen["budget"] != 100.0
