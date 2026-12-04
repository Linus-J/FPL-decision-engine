import asyncio
import logging
from datetime import datetime, timedelta

import aiohttp
from sqlalchemy import text
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from config.settings import settings
from data.db import get_session
from data.models import FixtureOdds

logger = logging.getLogger(__name__)

BASE_URL = "https://api.the-odds-api.com/v4"
SPORT = "soccer_epl"
REGIONS = "uk"
MARKETS = "h2h,totals"
ODDS_FORMAT = "decimal"


async def _fetch_odds(session: aiohttp.ClientSession) -> list[dict]:
    url = f"{BASE_URL}/sports/{SPORT}/odds/"
    params = {
        "apiKey": settings.the_odds_api_key,
        "regions": REGIONS,
        "markets": MARKETS,
        "oddsFormat": ODDS_FORMAT,
        "dateFormat": "iso",
    }
    async with session.get(url, params=params) as resp:
        if resp.status == 401:
            raise RuntimeError("The Odds API: invalid API key")
        if resp.status == 422:
            raise RuntimeError("The Odds API: invalid parameters")
        resp.raise_for_status()
        remaining = resp.headers.get("x-requests-remaining", "?")
        used = resp.headers.get("x-requests-used", "?")
        logger.info("Odds API: %s requests used, %s remaining", used, remaining)
        return await resp.json()


def _implied_prob(decimal_odds: float) -> float:
    if decimal_odds <= 0:
        return 0.0
    return 1.0 / decimal_odds


def _normalise(home: float, draw: float, away: float) -> tuple[float, float, float]:
    total = home + draw + away
    if total == 0:
        return 0.33, 0.33, 0.33
    return home / total, draw / total, away / total


def _extract_h2h(
    bookmakers: list[dict], home_team_name: str, away_team_name: str
) -> tuple[float, float, float] | None:
    """Real bug found 2026-07-28 (data-completeness audit): this used to sort
    the two non-Draw outcome names ALPHABETICALLY and assign the first to
    home, the second to away -- with no reference to which team is actually
    home. Whenever the away team's name sorted before the home team's
    (roughly half of all fixtures), home_win_prob/away_win_prob (and the
    home_cs_prob/away_cs_prob derived from them) were silently swapped, with
    no error or log line. Now keyed directly by the real home/away team
    names from the same odds-API event payload."""
    for bm in bookmakers:
        for market in bm.get("markets", []):
            if market["key"] == "h2h":
                outcomes = {o["name"]: _implied_prob(o["price"]) for o in market["outcomes"]}
                if home_team_name not in outcomes or away_team_name not in outcomes:
                    continue
                return _normalise(
                    outcomes[home_team_name],
                    outcomes.get("Draw", 0.33),
                    outcomes[away_team_name],
                )
    # No bookmaker priced this match (2026-12-04). This used to return a flat
    # 0.33/0.33/0.33, which was stored as a real snapshot and, being the
    # newest, replaced the fixture's last real price in every as-of read.
    return None


def _cs_from_h2h(
    home_win: float, draw: float, away_win: float, over25: float | None = None
) -> tuple[float, float]:
    """(P(home keeps a clean sheet), P(away keeps a clean sheet)).

    A clean sheet belongs to the DEFENCE — ``home_cs`` is the away side
    failing to score. The previous heuristic had it inverted:

        home_cs = draw + away_win * 0.3

    which is P(the HOME team fails to score), attributing home clean sheets
    to away wins. Against a fixture priced at 80.6%/13.2%/6.2% it returned
    home_cs=0.151 for the dominant side and 0.374 for the underdog — exactly
    backwards, and each side was handed the other's number.
    ``projection/features.py`` feeds these to the minutes model as
    ``my_cs_prob``/``opp_cs_prob``, so it has been reading them inverted.

    Replaced by the model's own Poisson rather than a re-swapped heuristic:
    goals are drawn as Poisson(lambda) everywhere else in this project
    (``projection/covariance.py::sample_team_goals``), so P(concede 0) is
    exactly exp(-lambda_opponent) — the same closed form
    ``projection/assemble.py`` uses. That makes this column consistent with
    the rest of the model instead of a parallel approximation.

    ``over25`` is what lets the total be split from the result; without it
    ``team_goals_from_odds`` cannot separate a 1-0 from a 3-2, so the caller
    should pass it whenever the totals market was available.

    Delegates to ``projection.team_goals`` so this (the live path) and
    ``scripts.backfill_odds`` (the training path) cannot drift apart — see that
    function's docstring for why they must not.
    """
    from projection.team_goals import clean_sheet_probs_from_odds

    return clean_sheet_probs_from_odds(home_win, draw, away_win, over25)


def _extract_over25(bookmakers: list[dict]) -> float | None:
    """Implied P(over 2.5 goals) from the totals market, de-vigged against the
    paired under. None if the 2.5 line is not offered.

    Was 0.0 until 2026-12-04, and the 0.0 was stored: 4 of the 10 GW14
    fixtures went from about 0.6 to 0.0 between two fetches because the
    provider omitted the totals market from one response. Real values run
    0.42-0.71; ``COALESCE(over25_prob, ..., 0.5)`` cannot catch a 0.0."""
    for bm in bookmakers:
        for market in bm.get("markets", []):
            if market["key"] != "totals":
                continue
            over = under = None
            for o in market.get("outcomes", []):
                if abs(float(o.get("point", 0)) - 2.5) > 1e-9:
                    continue
                if o["name"].lower() == "over":
                    over = _implied_prob(o["price"])
                elif o["name"].lower() == "under":
                    under = _implied_prob(o["price"])
            if over and under:
                return round(over / (over + under), 3)
    return None


def _last_real_over25(db, fixture_id: int) -> float | None:
    """The fixture's most recent stored over-2.5 price that is a real one.

    ``> 0`` rather than ``IS NOT NULL``: rows written before 2026-12-04 hold
    0.0 for "not offered", and carrying one of those forward would re-create
    the bug this exists to avoid."""
    return db.execute(
        text(
            "SELECT over25_prob FROM fixture_odds WHERE fixture_id = :f "
            "AND over25_prob > 0 ORDER BY fetched_at DESC LIMIT 1"
        ),
        {"f": fixture_id},
    ).scalar()


# FPL's short names against the bookmakers' full club names, for the four
# clubs where neither string contains the other (2026-08-18). Substring
# matching alone covers most of the league -- "Brighton" sits inside "Brighton
# and Hove Albion", "Bournemouth" inside "AFC Bournemouth" -- but it silently
# fails wherever FPL abbreviates a word rather than dropping one, and a failed
# match is invisible: the fixture just keeps its strength-model lambda.
#
# Measured on the live GW1 frame three days before the deadline: 6 of 10
# fixtures priced. The four missing were exactly Man City v Bournemouth,
# Hull City v Man Utd, Nott'm Forest v Leeds and Brentford v Spurs -- every
# one of them failing on one of the names below, and one of them the fixture
# the most expensive asset in the game plays in.
_TEAM_NAME_ALIASES = {
    "man city": "manchester city",
    "man utd": "manchester united",
    "man united": "manchester united",
    "nott'm forest": "nottingham forest",
    "notts forest": "nottingham forest",
    "spurs": "tottenham hotspur",
    "wolves": "wolverhampton wanderers",
    "sheffield utd": "sheffield united",
    "west brom": "west bromwich albion",
}


def _name_matches(db_name: str, api_name: str) -> bool:
    """True when a DB team name and a bookmaker's team name are the same club.

    Substring either way (the original rule), plus an alias lookup applied to
    BOTH sides so it works whichever vocabulary each source happens to use.
    """
    db_lower = db_name.lower().strip()
    api_lower = api_name.lower().strip()
    db_canon = _TEAM_NAME_ALIASES.get(db_lower, db_lower)
    api_canon = _TEAM_NAME_ALIASES.get(api_lower, api_lower)
    return (
        db_lower in api_lower
        or api_lower in db_lower
        or db_canon == api_canon
        or db_canon in api_canon
        or api_canon in db_canon
    )


def _match_fixture(
    home_team_name: str,
    away_team_name: str,
    commence_time: str,
    db_fixtures: list[dict],
) -> int | None:
    """Real bug found 2026-07-28 (data-completeness audit): this used to
    match on the HOME team name alone, against every one of that team's
    still-unfinished fixtures, with no away-team check and no ordering --
    a team with more than one unfinished home fixture in the response
    window got all its odds attached to whichever fixture the (unordered)
    query happened to return first, silently leaving its other fixture(s)
    with zero odds coverage. Now requires BOTH team names to match, and
    breaks ties (a genuine same-week double-header) by nearest kickoff
    time to the odds event's own ``commence_time``."""
    candidates = [
        fix
        for fix in db_fixtures
        if _name_matches(fix["team_h_name"], home_team_name)
        and _name_matches(fix["team_a_name"], away_team_name)
    ]
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]["id"]

    try:
        commence = datetime.fromisoformat(commence_time.replace("Z", "+00:00")).replace(tzinfo=None)
    except (ValueError, AttributeError):
        return candidates[0]["id"]

    def _kickoff_delta(fix: dict) -> timedelta:
        ko = fix.get("kickoff_time")
        if ko is None:
            return timedelta.max
        if isinstance(ko, str):
            ko = datetime.fromisoformat(ko)
        if ko.tzinfo is not None:
            ko = ko.replace(tzinfo=None)
        return abs(ko - commence)

    return min(candidates, key=_kickoff_delta)["id"]


async def ingest_odds() -> int:
    if not settings.the_odds_api_key:
        logger.warning("THE_ODDS_API_KEY not set — skipping odds ingest")
        return 0

    db = get_session()
    try:
        rows = db.execute(text("""
            SELECT f.id, t_h.name AS team_h_name, t_a.name AS team_a_name, f.kickoff_time
            FROM fixtures f
            JOIN teams t_h ON t_h.id = f.team_h_id
            JOIN teams t_a ON t_a.id = f.team_a_id
            WHERE f.finished = 0
        """)).fetchall()
        db_fixtures = [
            {"id": r[0], "team_h_name": r[1], "team_a_name": r[2], "kickoff_time": r[3]}
            for r in rows
        ]
    finally:
        db.close()

    async with aiohttp.ClientSession() as session:
        odds_data = await _fetch_odds(session)

    upserted = 0
    skipped_no_h2h = 0
    missing_totals = 0
    db = get_session()
    try:
        for event in odds_data:
            fixture_id = _match_fixture(
                event.get("home_team", ""),
                event.get("away_team", ""),
                event.get("commence_time", ""),
                db_fixtures,
            )
            if fixture_id is None:
                logger.debug(
                    "No fixture match for %s vs %s", event.get("home_team"), event.get("away_team")
                )
                continue

            bookmakers = event.get("bookmakers", [])
            h2h = _extract_h2h(
                bookmakers, event.get("home_team", ""), event.get("away_team", "")
            )
            if h2h is None:
                # Write nothing: the fixture's previous real snapshot stays the
                # latest, which is better than a flat prior posing as a price.
                skipped_no_h2h += 1
                continue
            home_win, draw, away_win = h2h
            over25 = _extract_over25(bookmakers)
            if over25 is None:
                # The totals line moves far less than the result price between
                # fetches, so the last real one is a better estimate than none.
                # With no history, 0.0: the column is NOT NULL, so 0.0 is the
                # stored "not offered" sentinel, and every reader treats it as
                # absent (team_goals ignores over25 <= 0; the features read
                # NULLIF(over25_prob, 0) and default to 0.5).
                over25 = _last_real_over25(db, fixture_id) or 0.0
                missing_totals += 1
            home_cs, away_cs = _cs_from_h2h(home_win, draw, away_win, over25)

            # Append-only (finding L4): one row per fetch, keyed
            # (fixture_id, fetched_at). Never UPDATE — the as-of read
            # (features.load_live_odds_asof) picks the latest ≤ deadline.
            # btts_prob is left NULL (MARKETS never requests a BTTS market —
            # see FixtureOdds.btts_prob) rather than a fake 0.0.
            stmt = sqlite_insert(FixtureOdds).values(
                fixture_id=fixture_id,
                home_win_prob=round(home_win, 3),
                draw_prob=round(draw, 3),
                away_win_prob=round(away_win, 3),
                over25_prob=over25,
                btts_prob=None,
                home_cs_prob=home_cs,
                away_cs_prob=away_cs,
                fetched_at=datetime.utcnow(),
            ).on_conflict_do_nothing(index_elements=["fixture_id", "fetched_at"])
            db.execute(stmt)
            upserted += 1

        db.commit()
        logger.info("Odds ingest complete: %d fixture snapshots appended", upserted)
        if skipped_no_h2h:
            logger.warning(
                "Odds: %d matched event(s) had no h2h price and were not stored",
                skipped_no_h2h,
            )
        if missing_totals:
            logger.warning(
                "Odds: %d snapshot(s) had no over/under 2.5 market -- carried the "
                "fixture's last real price forward (0.0 = not offered, if it never had one)",
                missing_totals,
            )
        return upserted
    finally:
        db.close()


def odds_coverage_by_gameweek(season: str, horizon: int) -> dict[int, tuple[int, int]]:
    """gameweek -> (fixtures WITH odds, fixtures total) for the next
    ``horizon`` gameweeks (P3.11, 2026-08-16).

    Bookmakers only price near-term fixtures, so the planning horizon is
    routinely longer than the odds window. When a gameweek has no odds,
    ``projection/assemble.py`` silently falls back to a flat
    ``lam_home=1.35, lam_away=1.15`` -- a league-average scoreline for every
    fixture, which erases exactly the fixture-difficulty signal the extra
    horizon was added to exploit.

    Measured at 6 of 10 GW1 fixtures and nothing beyond GW1 on 2026-08-16.
    Nothing here can widen the window; the point is that the horizon's real
    information content stops being an assumption.
    """
    db = get_session()
    try:
        rows = db.execute(text("""
            SELECT f.gameweek,
                   -- DISTINCT on both: fixture_odds is append-only (one row
                   -- per fetch), so a plain COUNT(*) counts fetches, not
                   -- fixtures, and reported 112 "fixtures" for a 10-match
                   -- gameweek.
                   COUNT(DISTINCT f.id) AS fixtures,
                   COUNT(DISTINCT fo.fixture_id) AS with_odds
            FROM fixtures f
            LEFT JOIN fixture_odds fo ON fo.fixture_id = f.id
            WHERE f.season = :season AND f.finished = 0
            GROUP BY f.gameweek
            ORDER BY f.gameweek
        """), {"season": season}).fetchall()
    finally:
        db.close()
    coverage = {int(gw): (int(with_odds), int(fixtures)) for gw, fixtures, with_odds in rows}
    upcoming = sorted(coverage)[:horizon]
    return {gw: coverage[gw] for gw in upcoming}


def log_odds_coverage(season: str, horizon: int) -> dict[int, tuple[int, int]]:
    """Report coverage across the planning horizon, warning on any gameweek
    the model will end up projecting with flat league-average scorelines."""
    coverage = odds_coverage_by_gameweek(season, horizon)
    for gw, (with_odds, total) in coverage.items():
        if with_odds < total:
            logger.warning(
                "Odds coverage GW%d: %d/%d fixtures — the rest project on a flat "
                "league-average scoreline, not real fixture difficulty",
                gw, with_odds, total,
            )
        else:
            logger.info("Odds coverage GW%d: %d/%d fixtures", gw, with_odds, total)
    return coverage


def ingest_odds_sync() -> int:
    return asyncio.run(ingest_odds())
