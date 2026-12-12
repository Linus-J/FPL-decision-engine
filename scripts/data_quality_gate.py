#!/usr/bin/env python
"""data_quality_gate.py — run the reusable checks in data/quality_checks.py
against live data. Meant to be run periodically (e.g. alongside the normal
ingestion cadence) so the bug classes found in the 2026-07-28
data-completeness audit get caught automatically instead of surfacing later
as a captaincy-monopoly or a suspiciously-low backtest number.

    DB_PATH=fpl_bot_v2.db uv run --extra events python scripts/data_quality_gate.py

Exits 1 if any check reports an "error"-severity issue, 0 otherwise
(warnings are printed but don't fail the run).
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

# The season the gate audits. Two checks defaulted to the PRIOR season
# (2026-08-28) while four defaulted to the live one, so every week the
# Understat name-match and minutes-weighted source-coverage checks re-measured
# a frozen historical season -- an answer that cannot change, and therefore
# cannot alert. One constant so they cannot drift apart again.
#
# Note this was NOT what hid the dead 2026-27 xG feed: coverage asks whether a
# row EXISTS for a player, and 309 rows existed carrying nothing but shots.
# run_xg_liveness_check is the check that catches that.
_LIVE_SEASON = "2026-27"

FPL_BOOTSTRAP_URL = "https://fantasy.premierleague.com/api/bootstrap-static/"


def run_team_id_freshness_check() -> list:
    """Any player still in today's live FPL feed whose stored team_id
    disagrees with it right now (the Penders/Anselmino/Garnacho/Targett
    staleness found during the audit -- fixed by re-running the normal
    ingestion pipeline, not a code change)."""
    import httpx

    from data.db import get_session
    from data.models import Player
    from data.quality_checks import check_team_id_matches_live

    live = httpx.get(FPL_BOOTSTRAP_URL, timeout=15).json()
    live_player_team = {e["code"]: e["team"] for e in live["elements"]}

    db = get_session()
    try:
        rows = (
            db.query(Player.code, Player.web_name, Player.team_id)
            .filter(Player.code.isnot(None))
            .all()
        )
    finally:
        db.close()

    player_team_ids = {code: (web, tid) for code, web, tid in rows}
    return check_team_id_matches_live(player_team_ids, live_player_team)


def run_understat_coverage_check(season: str = _LIVE_SEASON) -> list:
    """Name-match coverage against Understat's per-match feed for `season`.
    Would have caught the season-wide xG gap (only 14/524 players had any
    nonzero xg) immediately instead of it surfacing later as a captaincy
    monopoly. Best-effort: skipped (with a warning) if soccerdata isn't
    installed or the network call fails."""
    from data.quality_checks import check_name_match_coverage

    try:
        import soccerdata as sd

        from data.ingestors.fbref import _build_name_map, _match_player
        from data.ingestors.understat_xg import SEASON_MAP
    except ImportError:
        logger.warning("soccerdata not installed -- skipping Understat coverage check")
        return []

    yr = SEASON_MAP.get(season)
    if not yr:
        logger.warning("No Understat season mapping for %r -- skipping", season)
        return []

    try:
        name_map = _build_name_map()
        us = sd.Understat(leagues="ENG-Premier League", seasons=yr)
        names = us.read_player_match_stats().reset_index()["player"].unique()
    except Exception as exc:  # pragma: no cover - live network
        logger.warning("Understat coverage check failed to fetch live data: %s", exc)
        return []

    matched = sum(1 for n in names if _match_player(str(n), name_map) is not None)
    return check_name_match_coverage(f"understat/{season}", matched, len(names))



# --- Checks added 2026-08-16 ------------------------------------------------
#
# The suite proves the code does what it was written to do. These ask a
# different question: is the DATA the code is running on actually there, and
# are the numbers it produces plausible? Two of data/quality_checks.py's four
# checks had no caller at all -- including check_stat_column_not_dead, which
# is precisely the check that would have flagged cs_probability being 0.0 for
# every row ever written.


def run_source_coverage_checks(season: str = _LIVE_SEASON) -> list:
    """How much of the football we model does each source actually see?

    Weighted by MINUTES, not player count: a source missing thirty fringe
    players is noise; one missing three everpresents is a hole in every
    projection they appear in.
    """
    from sqlalchemy import text

    from data.db import get_session
    from data.quality_checks import check_source_coverage

    issues = []
    db = get_session()
    try:
        total = db.execute(
            text(
                "SELECT COALESCE(SUM(minutes), 0) FROM player_gw_stats "
                "WHERE season = :s"
            ),
            {"s": season},
        ).scalar() or 0
        for label, table in (
            ("understat xg", "player_xg_stats"),
            ("match events", "player_match_events"),
            ("recomputed bonus", "recomputed_bonus"),
        ):
            covered = db.execute(
                text(
                    f"SELECT COALESCE(SUM(s.minutes), 0) FROM player_gw_stats s "
                    f"WHERE s.season = :s AND EXISTS ("
                    f"  SELECT 1 FROM {table} x "
                    f"  WHERE x.player_id = s.player_id AND x.season = s.season)"
                ),
                {"s": season},
            ).scalar() or 0
            issues += check_source_coverage(
                f"{label}/{season}", float(covered), float(total)
            )
    finally:
        db.close()
    return issues


def run_dead_column_checks(season: str = _LIVE_SEASON) -> list:
    """Columns that are supposed to carry real per-player data.

    Catches the FBref dead-mapping bug class: a column that exists, is
    written on every row, and is always the same default -- which reads as
    "no signal" downstream rather than as an error.
    """
    from sqlalchemy import text

    from data.db import get_session
    from data.quality_checks import check_stat_column_not_dead
    from projection.pipeline import season_has_played_history

    # Cold-start projections legitimately carry defaults for anything that
    # needs a fixture lambda: projection/cold_start.py works from prior-season
    # points per appearance and never computes one, so cs_probability is
    # genuinely absent pre-season rather than broken. Checking it then would
    # fail the gate every week of pre-season for a correct state — the same
    # cry-wolf failure as running the gate before the ingest.
    lambda_derived = {"cs_probability"}
    in_season = season_has_played_history(season)

    issues = []
    db = get_session()
    try:
        for column in ("xpts", "xpts_var", "start_probability", "cs_probability"):
            if column in lambda_derived and not in_season:
                continue
            total = db.execute(
                text("SELECT COUNT(*) FROM player_projections WHERE gameweek IS NOT NULL")
            ).scalar() or 0
            nonzero = db.execute(
                text(
                    f"SELECT COUNT(*) FROM player_projections WHERE {column} != 0"
                )
            ).scalar() or 0
            issues += check_stat_column_not_dead(
                f"player_projections.{column}", int(nonzero), int(total)
            )
    finally:
        db.close()
    return issues


def run_xg_liveness_check(season: str = _LIVE_SEASON) -> list:
    """Is the LIVE season's xG feed actually carrying xG? (2026-08-28)

    ``player_xg_stats`` for 2026-27 held 309 rows, 147 with ``shots > 0``, and
    two with a non-zero ``xg`` -- the shots-only shape
    ``data/ingestors/understat_xg.py`` exists to replace. Nothing reported it:
    ``projection/assemble.py`` LEFT JOINs the table and COALESCEs a miss to 0,
    so a shots-only row is indistinguishable from a genuine zero, and the
    attacking signal was off for the whole live season.

    ``check_stat_column_not_dead`` already existed and was already pointed at
    ``player_projections``; nothing pointed it here.
    ``run_understat_coverage_check`` defaults to the PRIOR season and needs
    the network, so it could not cover this. This one is local and reads the
    season actually being projected.

    Eligible rows are those with ``shots > 0``: a player who took no shot has
    no xG to report, so counting him would put roster composition in the
    denominator. Everyone who DID shoot must carry some xG -- a healthy season
    sits near 100%, the broken state read 1.4%.
    """
    from sqlalchemy import text

    from data.db import get_session
    from data.quality_checks import check_stat_column_not_dead

    db = get_session()
    try:
        eligible = db.execute(
            text(
                "SELECT COUNT(*) FROM player_xg_stats "
                "WHERE season = :s AND shots > 0"
            ),
            {"s": season},
        ).scalar() or 0
        nonzero = db.execute(
            text(
                "SELECT COUNT(*) FROM player_xg_stats "
                "WHERE season = :s AND shots > 0 AND xg > 0"
            ),
            {"s": season},
        ).scalar() or 0
    finally:
        db.close()
    return check_stat_column_not_dead(
        f"player_xg_stats.xg ({season}, rows with shots)", int(nonzero), int(eligible)
    )


# Played rows in the newest gameweek that must carry FPL's own values once
# the projection reads them (DATA_SOURCES, 2026-12-12). FPL sends both for
# every player who played; the live season sat at 100% for GW1-14.
_FPL_SOURCE_MIN_COVERAGE = 0.9


def run_fpl_source_coverage_check(season: str = _LIVE_SEASON) -> list:
    """Is FPL still sending the xG and defensive counts the model now reads?

    Since 2026-12-12 the attacking shares come from ``player_gw_stats.
    expected_goals``/``expected_assists`` and the DefCon rate from its
    ``clearances_blocks_interceptions``/``tackles``/``recoveries``. Both are
    NULL when FPL omits them, and both read paths then fall back quietly (to
    Understat rows and to the scraped events). A renamed field upstream would
    therefore degrade the projection without anything failing. This checks the
    newest played gameweek, which is the one a rename would hit first.
    """
    from sqlalchemy import text

    from config.strategy import DATA_SOURCES
    from data.db import get_session
    from data.quality_checks import QualityIssue

    columns = []
    if DATA_SOURCES.xg_source == "opta":
        columns.append("expected_goals")
    if DATA_SOURCES.defcon_source == "fpl":
        columns.append("clearances_blocks_interceptions")
    if not columns:
        return []
    db = get_session()
    try:
        gw = db.execute(
            text("SELECT MAX(gameweek) FROM player_gw_stats WHERE season = :s AND minutes > 0"),
            {"s": season},
        ).scalar()
        if gw is None:
            return []
        played = db.execute(
            text(
                "SELECT COUNT(*) FROM player_gw_stats "
                "WHERE season = :s AND gameweek = :gw AND minutes > 0"
            ),
            {"s": season, "gw": gw},
        ).scalar() or 0
        counts = {
            col: db.execute(
                text(
                    f"SELECT COUNT(*) FROM player_gw_stats WHERE season = :s "
                    f"AND gameweek = :gw AND minutes > 0 AND {col} IS NOT NULL"
                ),
                {"s": season, "gw": gw},
            ).scalar() or 0
            for col in columns
        }
        # Opta npxG needs penalty attempts. With Understat down they come only
        # from FBref; if neither covered the gameweek, takers' penalties sit in
        # npxG AND in penalty_duty, i.e. counted twice (assemble.apply_opta_xg).
        pen_rows = None
        if DATA_SOURCES.xg_source == "opta":
            pen_rows = db.execute(
                text(
                    "SELECT (SELECT COUNT(*) FROM player_match_events WHERE season = :s "
                    "AND gameweek = :gw AND penalties_attempted IS NOT NULL) + "
                    "(SELECT COUNT(*) FROM player_xg_stats WHERE season = :s "
                    "AND gameweek = :gw AND xg > 0 "
                    "AND (source IS NULL OR source != 'fpl_fallback'))"
                ),
                {"s": season, "gw": gw},
            ).scalar() or 0
    finally:
        db.close()
    issues = []
    if pen_rows == 0 and played:
        issues.append(QualityIssue(
            check="fpl_source_coverage",
            severity="error",
            message=(
                f"{season} GW{gw}: no penalty record from FBref (penalties_attempted) or "
                f"Understat -- Opta npxG there still contains penalties, so takers are "
                f"counted twice. Re-run scripts/scrape_fbref.py {season}."
            ),
        ))
    for col, n in counts.items():
        if played and n / played < _FPL_SOURCE_MIN_COVERAGE:
            issues.append(QualityIssue(
                check="fpl_source_coverage",
                severity="error",
                message=(
                    f"player_gw_stats.{col} ({season} GW{gw}): only {n}/{played} played "
                    f"rows carry it -- FPL may have renamed or dropped the field, and the "
                    f"projection is quietly falling back to the old source."
                ),
            ))
    return issues


def run_copied_column_checks() -> list:
    """Columns that should differ from each other but do not.

    npxg was a verbatim copy of xg for all 11,306 rows: real, plausible,
    non-zero values that happened to be the same numbers. Nothing flagged it
    because nothing was empty or out of range — it only surfaced when a
    decomposition built on the pair (non-penalty xG + penalty duty) turned
    out to be double-counting.
    """
    from sqlalchemy import text

    from data.db import get_session
    from data.quality_checks import check_column_is_not_a_copy

    db = get_session()
    try:
        total = db.execute(text("SELECT COUNT(*) FROM player_xg_stats")).scalar() or 0
        differing = db.execute(
            text("SELECT COUNT(*) FROM player_xg_stats WHERE npxg < xg - 1e-9")
        ).scalar() or 0
    finally:
        db.close()
    return check_column_is_not_a_copy(
        "player_xg_stats.npxg vs xg", int(differing), int(total)
    )


def run_referential_integrity_checks() -> list:
    """Rows pointing at a player that does not exist. An orphan is silent --
    it simply never joins, so that player's data vanishes from projections
    rather than raising."""
    from sqlalchemy import text

    from data.db import get_session
    from data.quality_checks import check_referential_integrity

    issues = []
    db = get_session()
    try:
        for table in (
            "player_gw_stats", "player_xg_stats", "player_match_events",
            "player_projections", "player_setpiece_roles", "recomputed_bonus",
        ):
            total = db.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar() or 0
            orphans = db.execute(
                text(
                    f"SELECT COUNT(*) FROM {table} t "
                    f"WHERE NOT EXISTS (SELECT 1 FROM players p WHERE p.id = t.player_id)"
                )
            ).scalar() or 0
            issues += check_referential_integrity(table, int(orphans), int(total))
    finally:
        db.close()
    return issues


def run_setpiece_duty_consistency_check(season: str = _LIVE_SEASON) -> list:
    """Do the published depth-chart rows still agree with their own flags?

    Runs against the LIVE season only: a published taker list is a
    current-season artefact, and finished seasons carry whatever their
    contemporaneous ingest inferred.
    """
    from sqlalchemy import text

    from data.db import get_session
    from data.ingestors.setpiece import _PENALTY_ORDER_SHARE
    from data.quality_checks import check_setpiece_duty_consistency

    _PRICED_PENALTY_DEPTH = len(_PENALTY_ORDER_SHARE)

    db = get_session()
    try:
        published_total = db.execute(
            text(
                "SELECT COUNT(*) FROM player_setpiece_roles "
                "WHERE season = :s AND penalty_order IS NOT NULL"
            ),
            {"s": season},
        ).scalar() or 0
        rows = db.execute(
            text(
                "SELECT p.web_name, r.penalty_order, r.is_penalty_taker, "
                "       r.penalty_xg_per_game "
                "FROM player_setpiece_roles r JOIN players p ON p.id = r.player_id "
                "WHERE r.season = :s AND r.penalty_order IS NOT NULL "
                "  AND ((r.penalty_order = 1) <> (r.is_penalty_taker = 1) "
                # A zero value is only a contradiction within the depth the
                # model actually prices. penalty_xg_for_order returns 0.0 for
                # order 4 and beyond BY DESIGN -- _PENALTY_ORDER_SHARE runs
                # out at three -- so a fourth-choice taker carrying 0.0 is the
                # correct answer, not an overwritten one.
                "       OR (r.penalty_order <= :depth "
                "           AND r.penalty_xg_per_game = 0.0))"
            ),
            {"s": season, "depth": _PRICED_PENALTY_DEPTH},
        ).fetchall()
    finally:
        db.close()
    mismatches = [
        f"{name} (order {order}, taker={bool(taker)}, xg/g={xg})"
        for name, order, taker, xg in rows
    ]
    return check_setpiece_duty_consistency(mismatches, int(published_total))


def run_projection_sanity_checks() -> list:
    """Are the numbers plausible at all?

    Unit tests prove the arithmetic matches what was written; they cannot
    say the answer is sane. Every real defect this project has had showed up
    first as a number outside its plausible range.
    """
    from sqlalchemy import text

    from data.db import get_session
    from data.quality_checks import check_projection_sanity

    db = get_session()
    try:
        rows = db.execute(
            text(
                "SELECT xpts FROM player_projections WHERE gameweek = "
                "(SELECT MIN(gameweek) FROM player_projections)"
            )
        ).fetchall()
    finally:
        db.close()
    if not rows:
        return []  # nothing projected yet is a legitimate pre-season state
    values = [float(r[0]) for r in rows]
    # A per-player, per-gameweek expectation across the WHOLE pool, most of
    # whom are fringe. Sub-0.5 means a scale error (per-appearance mistaken
    # for per-gameweek, or availability applied twice); above 4 means the
    # pool average is scoring like a premium, which no pool does.
    return check_projection_sanity(
        "player_projections.xpts (pool mean)", values, low=0.5, high=4.0
    )


def run_odds_feature_liveness_check(season: str = _LIVE_SEASON) -> list:
    """Do the odds features carry real values in the season being PLAYED?

    They are the only model inputs whose two sources differ by season:
    ``historical_fixture_odds`` is a backfill of finished seasons, so it can
    only ever end before the current one, while ``fixture_odds`` is written
    live. When the live leg is missing, ``load_fixture_odds`` still returns a
    full frame -- every row on its COALESCE default. The model then applies
    coefficients fitted on five seasons of real variation to three constants,
    and nothing anywhere raises, because a defaulted column is indistinguishable
    from a populated one at every point downstream.

    That is not hypothetical: it was the live state on 2026-08-17, with the
    backfill ending at 2025-26 and the bot about to play 2026-27.
    """
    from data.quality_checks import QualityIssue
    from projection.features import ODDS_FEATURE_COLS, load_fixture_odds
    from projection.pipeline import season_has_played_history

    # Pre-season there are no player-gameweek rows to carry odds at all; the
    # cold start does not read these features. Checking then would fail the
    # gate every week for a correct state.
    if not season_has_played_history(season):
        return []

    df = load_fixture_odds(season)
    if df.empty:
        return []

    issues = []
    for column in ODDS_FEATURE_COLS:
        if df[column].nunique() > 1:
            continue
        issues.append(
            QualityIssue(
                check="odds_feature_liveness",
                severity="error",
                message=(
                    f"{column} is the same value ({df[column].iloc[0]}) on all "
                    f"{len(df)} {season} rows — the live fixture_odds leg is not "
                    f"reaching the minutes model, so this feature is inert for "
                    f"the whole season while the model was fitted on real "
                    f"variation. Check that scripts/run_weekly.py is ingesting "
                    f"odds and that fixtures resolve to the right team pair."
                ),
            )
        )
    return issues


def run_team_strength_scale_check(season: str = _LIVE_SEASON) -> list:
    """Are the season's team strengths on the SAME SCALE the model trained on?

    FPL serves pre-season placeholders -- attack/defence 0, overall on the 1-5
    tier -- and copying them verbatim put 2026-27 on a scale five seasons of
    training data never saw, with four of six columns pinned to zero. Nothing
    downstream could notice: ``load_fixture_difficulty``'s COALESCE only fires
    for a MISSING row, and a row full of zeros is present.

    Compared against the other seasons in the table rather than a hard-coded
    range, so this keeps working if FPL ever rescales.
    """
    from sqlalchemy import text

    from data.db import get_session
    from data.quality_checks import QualityIssue
    from projection.pipeline import season_has_played_history

    # Pre-season, placeholders are the CORRECT stored state: 0 is this
    # project's "not published" signal, cold_start falls back to prior-season
    # strengths because of it, and features.py treats sub-floor values as
    # absent. Failing the gate every pre-season week for a correct state is the
    # same cry-wolf failure the dead-column check already avoids.
    if not season_has_played_history(season):
        return []

    db = get_session()
    try:
        rows = db.execute(
            text(
                "SELECT season, MIN(strength_overall_home), MAX(strength_overall_home), "
                "       SUM(strength_attack_home != 0) "
                "FROM team_season_strength GROUP BY season"
            )
        ).fetchall()
    finally:
        db.close()

    current = [r for r in rows if r[0] == season]
    others = [r for r in rows if r[0] != season]
    if not current or not others:
        return []

    _, lo, hi, attack_nonzero = current[0]
    ref_lo = min(r[1] for r in others)
    ref_hi = max(r[2] for r in others)
    if lo >= ref_lo * 0.5 and hi <= ref_hi * 2 and attack_nonzero:
        return []

    # Every row still FPL's placeholder (2026-12-04). That is a state the
    # engine handles: features._usable reads anything under the floor as NULL
    # and the FDR features fall back, and cold_start falls back to prior-season
    # strengths. FPL has served placeholders all of 2026-27, so as an error this
    # failed the gate on every weekly run and hid any new error behind it. It
    # stays visible as a warning; a half-published or off-scale table, which
    # nothing downstream handles, is still an error.
    from projection.features import _PLAUSIBLE_STRENGTH_FLOOR

    if attack_nonzero == 0 and hi < _PLAUSIBLE_STRENGTH_FLOOR:
        return [
            QualityIssue(
                check="team_strength_scale",
                severity="warning",
                message=(
                    f"{season} team strengths are still FPL's placeholders "
                    f"(overall=[{lo},{hi}], no attack ratings). Handled: FDR "
                    f"features read them as missing and fall back, so the live "
                    f"season carries no team-strength signal. Clears by itself "
                    f"once FPL publishes and the bootstrap ingest re-runs."
                ),
            )
        ]

    return [
        QualityIssue(
            check="team_strength_scale",
            severity="error",
            message=(
                f"{season} team strengths are overall=[{lo},{hi}] with "
                f"{attack_nonzero}/20 non-zero attack ratings, against "
                f"[{ref_lo},{ref_hi}] in every other season. FPL's pre-season "
                f"placeholders have been stored as if they were real "
                f"strengths, so every FDR feature is off-scale for the live "
                f"season. Re-run the bootstrap ingest once FPL publishes."
            ),
        )
    ]


def main() -> int:
    issues = []
    issues += run_team_strength_scale_check()
    issues += run_team_id_freshness_check()
    issues += run_understat_coverage_check()
    issues += run_source_coverage_checks()
    issues += run_dead_column_checks()
    issues += run_copied_column_checks()
    issues += run_referential_integrity_checks()
    issues += run_setpiece_duty_consistency_check()
    issues += run_projection_sanity_checks()
    issues += run_odds_feature_liveness_check()
    issues += run_xg_liveness_check()
    issues += run_fpl_source_coverage_check()

    if not issues:
        logger.info("data quality gate: all checks passed")
        return 0

    has_error = False
    for issue in issues:
        level = logging.ERROR if issue.severity == "error" else logging.WARNING
        logger.log(level, "[%s] %s", issue.check, issue.message)
        has_error = has_error or issue.severity == "error"

    logger.info(
        "data quality gate: %d issue(s) found (%s)",
        len(issues),
        "FAILING" if has_error else "warnings only",
    )
    return 1 if has_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
