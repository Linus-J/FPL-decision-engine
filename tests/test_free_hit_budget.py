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
