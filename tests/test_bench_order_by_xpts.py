"""The reported bench order is the autosub priority, so it must follow xPts.

Audit 2026-12-04: both bench sorts keyed on position before xPts, so every
bench DEF came before every bench MID whatever their projections. The live
GW14 lineup listed Neto (MID, 3.18) as third outfield sub behind Thomas (DEF,
1.48). The squad ILP's own slot weights are strictly decreasing and assume a
value-ordered bench (tests/test_bench_slots.py); the reported order disagreed
with what the solver priced.

The reserve keeper stays in slot 0: FPL only ever subs him for the starting
keeper, so his position in the outfield queue is not a choice.
"""

from __future__ import annotations

import pandas as pd

from optimiser.squad import optimise_squad, optimise_starting_xi

GW = 14

# (position, xpts). The XI is unambiguous: GK 5.0, four 6.0 DEFs, four 6.0
# MIDs, two 6.0 FWDs. The bench is GK 4.0 plus DEF 1.5, MID 3.2, FWD 2.0.
_SQUAD = (
    [("GKP", 5.0), ("GKP", 4.0)]
    + [("DEF", 6.0)] * 4 + [("DEF", 1.5)]
    + [("MID", 6.0)] * 4 + [("MID", 3.2)]
    + [("FWD", 6.0)] * 2 + [("FWD", 2.0)]
)


def _frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    players, proj = [], []
    for i, (position, xpts) in enumerate(_SQUAD):
        pid = i + 1
        players.append({
            "id": pid, "position": position, "now_cost": 4.5,
            "team_id": 1 + i // 3, "status": "a", "start_probability": 0.9,
            "web_name": f"p{pid}",
        })
        proj.append({"player_id": pid, "gameweek": GW, "xpts": xpts, "xpts_var": 1.0})
    return pd.DataFrame(players), pd.DataFrame(proj)


def _bench_xpts_in_order(squad: pd.DataFrame) -> list[tuple[str, float]]:
    _, proj = _frames()
    xpts = dict(zip(proj["player_id"], proj["xpts"], strict=True))
    bench = squad[~squad["is_starting"]].sort_values("bench_order")
    return [(row.position, xpts[row.id]) for row in bench.itertuples()]


def test_weekly_lineup_bench_is_ordered_by_xpts_not_position():
    players, proj = _frames()
    squad = players.assign(is_starting=False)
    solution = optimise_starting_xi(squad, proj, GW)

    assert _bench_xpts_in_order(solution.squad) == [
        ("GKP", 4.0), ("MID", 3.2), ("FWD", 2.0), ("DEF", 1.5),
    ]


def test_squad_build_bench_is_ordered_by_xpts_not_position():
    """optimise_squad is the Free Hit and cold-start path; same rule."""
    players, proj = _frames()
    solution = optimise_squad(proj, players, budget=100.0, horizon=1)

    assert _bench_xpts_in_order(solution.squad) == [
        ("GKP", 4.0), ("MID", 3.2), ("FWD", 2.0), ("DEF", 1.5),
    ]


def test_multi_week_bench_ranks_on_the_week_being_locked_in():
    """Autosubs happen in week 0, so a sub who is better over the horizon but
    worse this week must still sit behind this week's better option."""
    players, proj = _frames()
    # Next two weeks: the bench DEF (id 7) explodes, the bench MID (id 12) fades.
    later = []
    for gw in (GW + 1, GW + 2):
        week = proj.assign(gameweek=gw)
        week.loc[week["player_id"] == 7, "xpts"] = 9.0
        week.loc[week["player_id"] == 12, "xpts"] = 0.5
        later.append(week)
    horizon_proj = pd.concat([proj, *later], ignore_index=True)

    solution = optimise_squad(horizon_proj, players, budget=100.0, horizon=3)
    bench = solution.squad[~solution.squad["is_starting"]].sort_values("bench_order")
    outfield = [int(pid) for pid in bench["id"] if pid not in (1, 2)]
    # The pool is exactly 15 players, so both are in the squad, and in week 0
    # neither beats a 6.0 starter, so both are on the bench.
    assert {7, 12} <= set(outfield)
    assert outfield.index(12) < outfield.index(7)


def test_bench_ties_break_by_id():
    from optimiser.squad import _bench_order

    squad = pd.DataFrame({
        "id": [5, 3, 9, 1], "position": ["MID", "DEF", "FWD", "GKP"],
        "is_starting": [False] * 4,
    })
    order = _bench_order(squad, pd.Series([2.0, 2.0, 2.0, 1.0]))
    assert dict(zip(squad["id"], order, strict=True)) == {1: 0, 3: 1, 5: 2, 9: 3}
