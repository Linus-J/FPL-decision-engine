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
