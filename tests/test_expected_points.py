"""expected_points must be the exact mean of what assemble.sample_fixture
draws (2026-12-19). The sampler is the ground truth: with many scenarios its
own non-bonus mean has to converge to the closed form, player by player."""

from __future__ import annotations

import numpy as np
import pytest

from projection import assemble
from projection.expected_points import (
    _e_floor_div,
    expected_fixture_points,
)

SHARES = {
    "DEF": {"clearances": 0.4, "blocks": 0.1, "interceptions": 0.2, "tackles": 0.3},
    "MID_FWD": {"clearances": 0.1, "blocks": 0.05, "interceptions": 0.15,
                "tackles": 0.3, "recoveries": 0.4},
}


def _side(offset: int, rng: np.random.Generator) -> list[dict]:
    """A plausible squad: a keeper, defenders, mids, forwards, a doubt, a
    near-certain DNP and a zero-weight player."""
    spec = [
        ("GKP", (0.02, 0.0, 0.98)),
        ("DEF", (0.05, 0.05, 0.90)), ("DEF", (0.10, 0.10, 0.80)),
        ("DEF", (0.30, 0.30, 0.40)), ("DEF", (0.95, 0.04, 0.01)),
        ("MID", (0.05, 0.15, 0.80)), ("MID", (0.40, 0.40, 0.20)),
        ("MID", (0.10, 0.10, 0.80)), ("FWD", (0.05, 0.10, 0.85)),
        ("FWD", (0.50, 0.45, 0.05)), ("MID", (0.0, 0.0, 0.0)),
    ]
    out = []
    for i, (pos, (p0, p1, p2)) in enumerate(spec):
        out.append({
            "player_id": offset + i, "position": pos, "p0": p0, "p1": p1, "p2": p2,
            "goal_weight": 0.0 if i == 7 else float(rng.uniform(0.0, 0.5)),
            "assist_weight": float(rng.uniform(0.0, 0.3)),
            "defcon_rate": float(rng.uniform(4.0, 13.0)),
            "key_pass_rate": 1.0, "dribble_rate": 0.5,
            "yellow_rate": 0.12, "red_rate": 0.01,
        })
    return out


@pytest.mark.parametrize("lam_home,lam_away", [(1.7, 1.1), (0.6, 2.9)])
def test_closed_form_matches_the_samplers_own_mean(lam_home, lam_away):
    rng = np.random.default_rng(7)
    home, away = _side(100, rng), _side(200, rng)
    n = 4000

    bonus: dict[int, np.ndarray] = {}
    samples = assemble.sample_fixture(
        np.random.default_rng(11), home, away, lam_home, lam_away, n, SHARES, bonus_out=bonus,
    )
    exact = expected_fixture_points(
        np.random.default_rng(3), home, away, lam_home, lam_away, n_band_draws=20000,
    )

    assert set(exact) == set(samples)
    worst = 0.0
    for pid, arr in samples.items():
        non_bonus = arr - bonus[pid]
        se = non_bonus.std(ddof=1) / np.sqrt(n)
        if se == 0:
            assert exact[pid] == pytest.approx(non_bonus.mean(), abs=1e-9)
            continue
        z = abs(non_bonus.mean() - exact[pid]) / se
        worst = max(worst, z)
    # 22 players, two-sided: 4.5 sigma is a vanishing false-alarm rate, while a
    # real semantic mismatch (a wrong scale, a missed fallback) is many sigma.
    assert worst < 4.5, f"closed form disagrees with the sampler (max z {worst:.2f})"


def test_closed_form_is_far_less_noisy_than_150_scenarios():
    rng = np.random.default_rng(7)
    home, away = _side(100, rng), _side(200, rng)

    def mc_means(seed):
        s = assemble.sample_fixture(np.random.default_rng(seed), home, away, 1.5, 1.2, 150, SHARES)
        return np.array([s[p["player_id"]].mean() for p in home + away])

    def cf_means(seed):
        bonus: dict[int, np.ndarray] = {}
        assemble.sample_fixture(
            np.random.default_rng(seed), home, away, 1.5, 1.2, 150, SHARES, bonus_out=bonus,
        )
        e = expected_fixture_points(np.random.default_rng(seed), home, away, 1.5, 1.2)
        return np.array([e[p["player_id"]] + bonus[p["player_id"]].mean() for p in home + away])

    mc = np.stack([mc_means(s) for s in range(12)])
    cf = np.stack([cf_means(s) for s in range(12)])
    mc_sd = mc.std(axis=0, ddof=1).mean()
    cf_sd = cf.std(axis=0, ddof=1).mean()
    assert cf_sd < 0.5 * mc_sd, (mc_sd, cf_sd)


def test_e_floor_div_matches_brute_force():
    rng = np.random.default_rng(0)
    for mu in (0.0, 0.4, 2.3, 7.9):
        draws = rng.poisson(mu, 400000) // 3
        assert _e_floor_div(mu, 3) == pytest.approx(draws.mean(), abs=0.01)


def test_empty_side():
    assert expected_fixture_points(np.random.default_rng(0), [], [], 1.0, 1.0) == {}


def test_assembly_shifts_samples_onto_the_closed_form_mean(monkeypatch):
    """The persisted draws must average to the xpts the XI is chosen on, with
    their spread untouched (2026-12-19 review S2)."""
    import pandas as pd

    rng = np.random.default_rng(7)
    home, away = _side(1, rng), _side(100, rng)
    players = home + away

    history = pd.DataFrame([
        {"player_id": p["player_id"], "gameweek": 1, "season": "2099-00",
         "position": p["position"], "team_id_season": 10 if p in home else 20,
         "xg": 0.2, "xa": 0.1, "key_passes": 1, "yellow_cards": 0, "red_cards": 0}
        for p in players
    ])
    all_stats = pd.DataFrame([
        {"player_id": p["player_id"], "gameweek": 2,
         "team_id_season": 10 if p in home else 20,
         "opponent_team_id": 20 if p in home else 10, "was_home": p in home}
        for p in players
    ])
    bands = {p["player_id"]: (p["p0"], p["p1"], p["p2"]) for p in players}
    monkeypatch.setattr(
        assemble, "predict_minutes_bands_by_gameweek",
        lambda history, model, target_gws, **kw: {
            (pid, int(gw)): b for gw in target_gws for pid, b in bands.items()
        },
    )
    common = dict(
        history=history, all_stats=all_stats, minutes_model=None, target_gw=2, horizon=1,
        match_odds=pd.DataFrame(columns=["gameweek", "home_team_id", "away_team_id"]),
        defcon_events=pd.DataFrame(), defcon_field_shares=SHARES,
        n_scenarios=60, seed=5, season="2099-00",
    )
    sink_cf: list = []
    out = assemble.assemble_gw_projections(sample_sink=sink_cf, **common)
    sink_raw: list = []
    assemble.assemble_gw_projections(sample_sink=sink_raw, closed_form_means=False, **common)

    cf = pd.DataFrame(sink_cf).groupby("player_id")["xpts"]
    raw = pd.DataFrame(sink_raw).groupby("player_id")["xpts"]
    xpts = out.set_index("player_id")["xpts"]
    pd.testing.assert_series_equal(cf.mean(), xpts.loc[cf.mean().index], check_names=False)
    pd.testing.assert_series_equal(cf.std(), raw.std(), check_names=False)
