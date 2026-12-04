import dataclasses

import pandas as pd
import pytest

from config.strategy import CHIP_TIMING, OPTIMISER, assert_horizons_consistent
from optimiser.chip_comparison import (
    ChipOption,
    build_free_hit_option,
    build_no_chip_option,
    pick_best,
)
from optimiser.transfers import TransferPlan, roll_forward_free_transfers


def test_comparison_ships_live_with_bars_seeded_from_the_legacy_thresholds():
    assert CHIP_TIMING.chip_comparison_enabled is True
    assert CHIP_TIMING.chip_comparison_horizon_gws == CHIP_TIMING.wildcard_eval_horizon_gws
    assert CHIP_TIMING.free_hit_comparison_margin == CHIP_TIMING.free_hit_single_gw_gain_threshold
    assert CHIP_TIMING.wildcard_comparison_margin == CHIP_TIMING.wildcard_pts_gain_threshold


def test_comparison_horizon_is_registered_as_a_consumer():
    """A horizon longer than the persisted projection frame must RAISE.

    Registration is the whole point: an unregistered consumer silently gets
    fewer gameweeks than its bar assumes.
    """
    too_long = dataclasses.replace(
        CHIP_TIMING, chip_comparison_horizon_gws=OPTIMISER.projection_horizon_gws + 1
    )
    with pytest.raises(ValueError, match="chip_comparison_horizon_gws"):
        assert_horizons_consistent(OPTIMISER, too_long)


def _projections(player_ids, gws, xpts=5.0):
    rows = []
    for gw in gws:
        for pid in player_ids:
            rows.append({"player_id": pid, "gameweek": gw, "xpts": xpts})
    return pd.DataFrame(rows)


def test_no_chip_option_is_base_plus_its_plan_gain(monkeypatch):
    """horizon_xpts is a TOTAL, so every option is on one scale."""
    squad = list(range(1, 16))
    proj = _projections(squad, [3, 4, 5], xpts=2.0)
    plan = TransferPlan(
        transfers_in=[], transfers_out=[], hits_taken=0, xpts_gain=9.0, net_xpts_gain=9.0
    )
    monkeypatch.setattr(
        "optimiser.chip_comparison.evaluate_transfers", lambda *a, **k: plan
    )
    option = build_no_chip_option(
        current_squad_ids=squad,
        projections=proj,
        players=pd.DataFrame({"id": squad}),
        free_transfers=1,
        horizon=3,
    )
    # 24 xpts a week (11 starters at 2.0 = 22, plus a 2.0 captain bonus),
    # across 3 gameweeks = 72, plus the plan's own 9.0 gain.
    assert option.horizon_xpts == pytest.approx(72.0 + 9.0)
    assert option.chip is None
    assert option.plan is plan


def test_a_failed_solve_yields_no_option_rather_than_a_zero(monkeypatch):
    """Scoring an unknown as 0 would rank it below every real option."""
    def _boom(*a, **k):
        raise ValueError("squad build failed — infeasible")

    monkeypatch.setattr("optimiser.chip_comparison.evaluate_transfers", _boom)
    option = build_no_chip_option(
        current_squad_ids=list(range(1, 16)),
        projections=_projections(list(range(1, 16)), [3]),
        players=pd.DataFrame({"id": list(range(1, 16))}),
        free_transfers=1,
        horizon=1,
    )
    assert option is None


def test_free_hit_continuation_keeps_the_banked_transfers(monkeypatch):
    """The point of the whole design.

    FPL RETAINS saved free transfers across a Free Hit (transfers.py:51-57,
    checked against the Premier League's own worked example). So the
    continuation must plan with the rolled-forward allowance, NOT with what
    would be left after spending them.
    """
    squad = list(range(1, 16))
    proj = _projections(squad, [3, 4, 5], xpts=2.0)
    seen = {}

    def _fake_evaluate(*args, **kwargs):
        seen["free_transfers"] = kwargs["free_transfers"]
        seen["horizon"] = kwargs["horizon"]
        return TransferPlan(
            transfers_in=[], transfers_out=[], hits_taken=0, xpts_gain=0.0, net_xpts_gain=0.0
        )

    # (a plain attribute assignment here would collide with the outer
    # `squad` name in class-body scope, raising NameError before the RHS
    # is even evaluated -- assign after the class is built instead)
    class _Solution:
        pass

    _Solution.squad = pd.DataFrame({"id": squad})

    monkeypatch.setattr("optimiser.chip_comparison.evaluate_transfers", _fake_evaluate)
    monkeypatch.setattr(
        "optimiser.chip_comparison.optimise_squad_joint", lambda *a, **k: _Solution()
    )

    build_free_hit_option(
        current_squad_ids=squad,
        projections=proj,
        players=pd.DataFrame({"id": squad}),
        free_transfers=2,
        horizon=3,
        current_gw=3,
        chip="FH",
    )
    assert seen["free_transfers"] == roll_forward_free_transfers(
        2, transfers_made=0, free_hit_played=True
    )
    assert seen["horizon"] == 2  # H - 1: the weeks AFTER the free hit


def test_free_hit_collapses_to_one_week_at_the_horizon_edge(monkeypatch):
    """Near a half boundary there is no continuation to plan."""
    squad = list(range(1, 16))
    proj = _projections(squad, [38], xpts=2.0)

    class _Solution:
        pass

    _Solution.squad = pd.DataFrame({"id": squad})

    def _must_not_be_called(*a, **k):
        raise AssertionError("no continuation should be planned at horizon 1")

    monkeypatch.setattr("optimiser.chip_comparison.evaluate_transfers", _must_not_be_called)
    monkeypatch.setattr(
        "optimiser.chip_comparison.optimise_squad_joint", lambda *a, **k: _Solution()
    )
    option = build_free_hit_option(
        current_squad_ids=squad,
        projections=proj,
        players=pd.DataFrame({"id": squad}),
        free_transfers=1,
        horizon=1,
        current_gw=38,
        chip="FH",
    )
    assert option is not None
    assert option.horizon_xpts == pytest.approx(24.0)


def _opt(chip, total):
    return ChipOption(
        chip=chip,
        horizon_xpts=total,
        plan=TransferPlan([], [], 0, 0.0, 0.0),
        detail="",
    )


def test_a_chip_must_beat_the_alternative_by_the_margin():
    options = [_opt(None, 100.0), _opt("FH", 108.0)]
    # 8 points better, but the bar is 12
    assert pick_best(options, free_hit_margin=12.0, wildcard_margin=25.0,
                     free_hit_chip="FH", wildcard_chip="WC") is None


def test_a_chip_clearing_the_margin_wins():
    options = [_opt(None, 100.0), _opt("FH", 113.0)]
    best = pick_best(options, free_hit_margin=12.0, wildcard_margin=25.0,
                     free_hit_chip="FH", wildcard_chip="WC")
    assert best is not None and best.chip == "FH"


def test_at_zero_margin_any_improvement_wins():
    options = [_opt(None, 100.0), _opt("FH", 100.5)]
    best = pick_best(options, free_hit_margin=0.0, wildcard_margin=0.0,
                     free_hit_chip="FH", wildcard_chip="WC")
    assert best is not None and best.chip == "FH"


def test_without_a_no_chip_baseline_nothing_is_chosen():
    """No honest margin exists against a baseline that did not solve."""
    options = [_opt("FH", 999.0)]
    assert pick_best(options, free_hit_margin=12.0, wildcard_margin=25.0,
                     free_hit_chip="FH", wildcard_chip="WC") is None


def test_the_better_of_two_qualifying_chips_wins():
    options = [_opt(None, 100.0), _opt("FH", 120.0), _opt("WC", 130.0)]
    best = pick_best(options, free_hit_margin=12.0, wildcard_margin=25.0,
                     free_hit_chip="FH", wildcard_chip="WC")
    assert best is not None and best.chip == "WC"


def test_the_wildcard_option_is_priced_with_the_real_allowance(monkeypatch):
    """Review of eaba933 (M1): the comparison hardcoded free_transfers=1, so
    with transfers banked it priced a different wildcard plan than the
    engine executes, which passes the real allowance."""
    import optimiser.chip_comparison as cc
    from optimiser.transfers import TransferPlan

    seen = {}

    def fake(**kwargs):
        seen["ft"] = kwargs["free_transfers"]
        return TransferPlan([], [], 0, 0.0, 0.0)

    monkeypatch.setattr(cc, "evaluate_transfers", fake)
    squad = list(range(1, 16))
    cc.build_wildcard_option(squad, _projections(squad, [3, 4, 5], xpts=2.0),
                             pd.DataFrame({"id": squad}), horizon=3, chip="wildcard",
                             free_transfers=4)
    assert seen["ft"] == 4
