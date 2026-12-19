"""expected_points.py -- the decision-facing mean of a fixture's points, with
most of the Monte Carlo noise taken out (2026-12-19).

``assemble.sample_fixture`` draws 150 joint scenarios per fixture, and the mean
of 150 draws of a spiky variable (0/1/2 appearance points, 4-6 per goal, a
clean sheet that either happens or doesn't) carries a standard error of about
0.2-0.4 points. That is as large as the projection biases measured in the
2026-12-19 review, and enough to flip a captaincy or a one-transfer choice.

Most of what the sampler draws has a closed-form expectation given the same
inputs, so this computes the mean directly (Rao-Blackwellisation: replacing a
draw by its conditional expectation keeps the mean and removes that draw's
noise):

- appearance points, clean sheet, goals-conceded deduction, saves, DefCon and
  cards depend only on the player's own minutes band and the opponent's
  lambda: exact.
- goals and assists are split across teammates by weight x minutes, so a
  player's share depends on which teammates play. The player's OWN band is
  integrated exactly; teammates' bands are averaged over ``n_band_draws``
  cheap draws, with no goals, bonus or anything else drawn.
- bonus is a fixture-relative BPS rank with no closed form, so it stays
  Monte Carlo: ``assemble`` adds the scenarios' mean bonus to this.

The scenario draws themselves are untouched. They still carry the variance,
quantiles and teammate covariance; only the point estimate changes. The
correctness test is that, with enough scenarios, the sampler's own mean
converges to this value (tests/test_expected_points.py).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from scipy.stats import poisson

from config.strategy import DEFCON, SCORING
from projection import clean_sheets, defcon, saves
from projection.assists import ASSIST_FRACTION
from projection.goals import GOAL_POINTS

DEFAULT_N_BAND_DRAWS = 2000

# Average fraction of 90 minutes a "1-59" cameo represents, for scaling a
# cameo's attacking and defensive output. Owned here and re-exported by
# assemble (which imports this module, so the reverse import would cycle).
CAMEO_MINUTES_FRAC = 0.33

_GK_POSITIONS = {"GK", "GKP"}
# Band -> output scale, as assemble._minutes_scale.
_SCALES = np.array([0.0, CAMEO_MINUTES_FRAC, 1.0])
# Poisson tails are summed out to this survival probability.
_TAIL = 1e-12


def _band_probs(p: Mapping) -> np.ndarray:
    """Normalised (p0, p1, p2), exactly as ``assemble._draw_band`` treats them."""
    probs = np.array([max(0.0, p["p0"]), max(0.0, p["p1"]), max(0.0, p["p2"])], dtype=float)
    total = probs.sum()
    return probs / total if total > 0 else np.array([1.0, 0.0, 0.0])


def _e_floor_div(mu: float, step: int) -> float:
    """E[floor(N / step)] for N ~ Poisson(mu) = sum_{j>=1} P(N >= j * step)."""
    if mu <= 0:
        return 0.0
    hi = int(poisson.isf(_TAIL, mu)) + step
    j = np.arange(1, hi // step + 2)
    return float(poisson.sf(j * step - 1, mu).sum())


def _conceded_pmf(lam_opponent: float) -> tuple[np.ndarray, np.ndarray]:
    lam = max(0.0, lam_opponent)
    hi = int(poisson.isf(_TAIL, lam)) + 1 if lam > 0 else 1
    k = np.arange(0, hi + 1)
    return k, poisson.pmf(k, lam)


def _own_points(p: Mapping, lam_opponent: float, saves_by_conceded: float) -> float:
    """Everything except goals, assists and bonus, in closed form."""
    position = p["position"]
    p0, p1, p2 = _band_probs(p)
    played_any = p1 + p2

    pts = p1 * SCORING.points_sub_appearance + p2 * SCORING.points_full_appearance

    if position in clean_sheets._CS_ELIGIBLE:
        lam = max(0.0, lam_opponent)
        pts += p2 * float(np.exp(-lam)) * clean_sheets.CS_POINTS.get(position, 0)
        if position in clean_sheets._CONCEDE_POSITIONS:
            units = _e_floor_div(lam, SCORING.goals_conceded_per_penalty)
            pts += played_any * units * SCORING.points_goals_conceded_penalty

    if position in _GK_POSITIONS:
        pts += played_any * saves_by_conceded

    thr = defcon.defcon_threshold(position)
    if thr is not None:
        rate = max(0.0, float(p.get("defcon_rate", 0.0)))
        for prob, scale in ((p1, _SCALES[1]), (p2, _SCALES[2])):
            if prob > 0 and rate > 0:
                pts += prob * float(poisson.sf(thr - 1, rate * scale)) * DEFCON.points

    yellow = min(1.0, max(0.0, float(p.get("yellow_rate", 0.0))))
    red = min(1.0, max(0.0, float(p.get("red_rate", 0.0))))
    pts += played_any * (yellow * SCORING.points_yellow_card + red * SCORING.points_red_card)
    return pts


def _expected_save_points(lam_opponent: float) -> float:
    """E[save points | the keeper featured], over the conceded draw: the sampler
    sets shots faced from conceded and draws saves ~ Poisson around them."""
    k, pmf = _conceded_pmf(lam_opponent)
    conv = saves.LEAGUE_CONVERSION
    per_k = np.array([
        _e_floor_div(kk / conv * (1.0 - conv), SCORING.saves_per_bonus_point) for kk in k
    ])
    return float((pmf * per_k).sum()) * SCORING.points_save_bonus


def _expected_shares(
    rng: np.random.Generator, players: Sequence[Mapping], weight_key: str, n_draws: int,
) -> np.ndarray:
    """E[player's multinomial share] per player, matching
    ``covariance.split_multinomial`` including its zero-weight fallback.

    Own band integrated exactly; teammates' bands drawn ``n_draws`` times.
    """
    n = len(players)
    if n == 0:
        return np.zeros(0)
    probs = np.stack([_band_probs(p) for p in players])          # (n, 3)
    w = np.array([max(0.0, float(p.get(weight_key, 0.0))) for p in players])

    cum = probs.cumsum(axis=1)
    u = rng.random((n_draws, n))
    bands = (u[..., None] > cum[None, :, :]).sum(axis=2).clip(0, 2)  # (draws, n)
    s = _SCALES[bands]                                                # (draws, n)
    ws = w[None, :] * s
    rest_w = ws.sum(axis=1, keepdims=True) - ws                       # (draws, n)
    rest_s = s.sum(axis=1, keepdims=True) - s

    out = np.zeros(n)
    for b in range(3):
        own_s = _SCALES[b]
        own_w = w * own_s                                             # (n,)
        denom_w = rest_w + own_w[None, :]
        denom_s = rest_s + own_s
        with np.errstate(divide="ignore", invalid="ignore"):
            share = np.where(
                denom_w > 0,
                own_w[None, :] / denom_w,
                np.where(denom_s > 0, own_s / denom_s, 0.0),
            )
        out += probs[:, b] * share.mean(axis=0)
    return out


def expected_side_points(
    rng: np.random.Generator,
    players: Sequence[Mapping],
    own_lambda: float,
    lam_opponent: float,
    n_band_draws: int = DEFAULT_N_BAND_DRAWS,
) -> dict[int, float]:
    """``{player_id: E[points excluding bonus]}`` for one side of a fixture."""
    if not players:
        return {}
    lam = max(0.0, own_lambda)
    goal_share = _expected_shares(rng, players, "goal_weight", n_band_draws)
    assist_share = _expected_shares(rng, players, "assist_weight", n_band_draws)
    save_pts = _expected_save_points(lam_opponent)

    out: dict[int, float] = {}
    for i, p in enumerate(players):
        position = p["position"]
        goal_pts = GOAL_POINTS.get(position, SCORING.points_goal_mid)
        pts = _own_points(p, lam_opponent, save_pts)
        pts += lam * goal_share[i] * goal_pts
        pts += lam * ASSIST_FRACTION * assist_share[i] * SCORING.points_assist
        out[int(p["player_id"])] = pts
    return out


def expected_fixture_points(
    rng: np.random.Generator,
    home_players: Sequence[Mapping],
    away_players: Sequence[Mapping],
    lam_home: float,
    lam_away: float,
    n_band_draws: int = DEFAULT_N_BAND_DRAWS,
) -> dict[int, float]:
    """Both sides of a fixture: ``{player_id: E[points excluding bonus]}``."""
    return {
        **expected_side_points(rng, home_players, lam_home, lam_away, n_band_draws),
        **expected_side_points(rng, away_players, lam_away, lam_home, n_band_draws),
    }
