"""whoscored.py — WhoScored raw-event adapter for player_match_events (P10 follow-up).

FBref's free match-summary table structurally lacks clearances/blocks/
recoveries (confirmed by inspecting raw cached HTML — plan/phase-2-xpts-engine.md
P10) — this was the root cause of both the DefCon underestimate and the
GK-bonus miscalibration (the same crippled CBI/CBIRT channel). WhoScored's
soccerdata reader exposes the raw Opta event stream (one row per action)
instead of a pre-aggregated summary, and DOES carry these as distinct event
types: BallRecovery, Clearance, Tackle, Interception, BlockedPass, plus
TakeOn (dribbles) — confirmed against a real probed match (2026-07-26).

This module aggregates that stream into counts and PATCHES them onto the
EXISTING player_match_events rows FBref already wrote — it does not re-derive
goals/assists/xG/key_passes (Understat already covers those, see
understat_xg.py) or minutes (player_gw_stats/FPL API already covers that).

Cross-source note: WhoScored's own game_id is a different ID space than
FBref's — rather than crosswalk match IDs, this aggregates by (player,
gameweek) via kickoff-date -> gameweek assignment (same approach
understat_xg.py already uses) and UPDATEs existing rows keyed on (player_id,
season, gameweek). For a rare DGW gameweek this puts the same 2-match sum on
both of that week's existing rows — an accepted simplification (P12 already
defers precise per-team DGW handling elsewhere in this codebase).
"""

from __future__ import annotations

import json
import logging
import time
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import text

from data.db import get_session
from data.ingestors.fbref import _build_name_map, _match_player, load_deadlines, log_unmatched
from scripts.backfill_odds import assign_gameweek

logger = logging.getLogger(__name__)

WHOSCORED_LEAGUE = "ENG-Premier League"
SEASON_MAP = {
    "2021-22": "2021-2022", "2022-23": "2022-2023", "2023-24": "2023-2024",
    "2024-25": "2024-2025", "2025-26": "2025-2026", "2026-27": "2026-2027",
}

# WhoScored event `type` -> our player_match_events count field. Limited to
# the fields FBref's summary table structurally can't provide (verified
# absent from real cached match HTML — see the P10 plan entry) plus dribbles
# (also absent from FBref's summary table).
EVENT_TYPE_FIELD = {
    "Tackle": "tackles",
    "Interception": "interceptions",
    "Clearance": "clearances",
    "BlockedPass": "blocks",
    "BallRecovery": "recoveries",
}
DRIBBLE_TYPE = "TakeOn"

# Event types that WhoScored records with a success/failure outcome, and which
# FPL counts only when won. A Clearance, Interception, BlockedPass or
# BallRecovery is an achieved outcome by definition, so those are counted in
# full; a Tackle or a TakeOn is an ATTEMPT and must be filtered.
#
# `Tackle` was added here 2026-08-18 (engine review §5): FBref maps `tackles`
# to "Performance TklW" (tackles WON) and WhoScored overwrites that column, so
# the two sources were writing one column under two different definitions.
OUTCOME_SENSITIVE_TYPES = frozenset({"Tackle", DRIBBLE_TYPE})

UPDATE_FIELDS = (*EVENT_TYPE_FIELD.values(), "dribbles")


def _to_naive(dt: datetime) -> datetime:
    """Strip tzinfo if present. WhoScored's schedule dates come back
    tz-aware straight from the scrape; ``Gameweek.deadline_time`` is written
    tz-aware but round-trips through SQLite as naive, so ``assign_gameweek``
    needs both sides naive to compare (this fix: TypeError comparing
    offset-naive and offset-aware datetimes, discovered on the first live
    run)."""
    return dt.replace(tzinfo=None) if getattr(dt, "tzinfo", None) is not None else dt


# A match is scraped only once it is comfortably over. WhoScored's schedule
# carries every fixture of the season, so an unfiltered read_events opens a
# browser page for all 380 -- including fixtures that have not been played and
# have no events to return.
MATCH_SETTLE_HOURS = 3.0


def played_match_ids(
    kickoff_of: dict[int, datetime], now: datetime | None = None
) -> list[int]:
    """Game ids whose kickoff is far enough in the past to have finished.

    ``read_events(match_id=None)`` fetches the WHOLE schedule. On 2026-08-25,
    one gameweek into 26/27, that meant driving a real browser through all 380
    fixtures to collect events from the 10 that had been played -- slow, highly
    visible (it opens each page), and the sort of traffic that gets a scraper
    blocked. Reported by the user watching it happen.

    Kickoff time is the filter rather than a score column because ``kickoff_of``
    is already built here from the schedule and needs no extra request. The
    settle margin covers stoppage, half-time and the gap before WhoScored
    finishes publishing the event stream; a match kicked off three hours ago is
    over, and one kicked off in the future certainly is not.

    Undated rows are excluded: an unknown kickoff cannot be shown to be in the
    past, and ``assign_gameweek`` could not place its events anyway.
    """
    now = now or datetime.now()
    cutoff = now - timedelta(hours=MATCH_SETTLE_HOURS)
    return sorted(
        gid for gid, ko in kickoff_of.items()
        if ko is not None and not pd.isna(ko) and ko <= cutoff
    )


def aggregate_match_events(events: pd.DataFrame) -> pd.DataFrame:
    """Raw WhoScored event rows (one per action, from ``read_events``) -> one
    row per (game_id, player_id, player) with our count fields. Pure — no
    DB/network.

    ``TakeOn`` and ``Tackle`` count only when ``outcome_type == "Successful"``
    (see ``OUTCOME_SENSITIVE_TYPES``); the rest are plain per-type row counts,
    which is right because a Clearance, Interception, BlockedPass or
    BallRecovery is an achieved outcome by definition — there is no
    "unsuccessful interception".

    The tackle filter was added 2026-08-18 (engine review §5). FBref maps
    ``tackles`` to "Performance TklW" — tackles WON — and WhoScored, which
    OVERWRITES that column when it patches a row, was counting every ``Tackle``
    event regardless of outcome. Two sources were writing one column under two
    definitions, and which one you got depended on scrape order. Measured on
    2025-26 the patched rows carried ~80% more tackles per 90 than the
    FBref-only ones (DEF 1.69 vs 0.92, MID 1.88 vs 1.07), consistent with a
    ~55-60% tackle success rate.

    It matters twice: ``successful_tackle`` is +2 BPS, the highest-weight
    defensive action, and DefCon's CBIT threshold is a hard cutoff at 10, so a
    scale error on one of its four components does not wash out — it shifts
    P(threshold met) systematically.
    """
    empty = pd.DataFrame(columns=["game_id", "player_id", "player", *UPDATE_FIELDS])
    if events.empty:
        return empty

    df = events.reset_index()
    df = df[df["player_id"].notna()].copy()
    if df.empty:
        return empty
    df["player_id"] = df["player_id"].astype(int)

    df["_agg_field"] = df["type"].map(EVENT_TYPE_FIELD)
    unsuccessful = (
        df["type"].isin(OUTCOME_SENSITIVE_TYPES) & (df["outcome_type"] != "Successful")
    )
    df.loc[unsuccessful, "_agg_field"] = None
    is_dribble = (df["type"] == DRIBBLE_TYPE) & (df["outcome_type"] == "Successful")
    df.loc[is_dribble, "_agg_field"] = "dribbles"
    df = df.dropna(subset=["_agg_field"])
    if df.empty:
        return empty

    pivot = (
        df.groupby(["game_id", "player_id", "_agg_field"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=list(UPDATE_FIELDS), fill_value=0)
        .reset_index()
    )
    names = (
        events.reset_index()[["game_id", "player_id", "player"]]
        .dropna(subset=["player_id"])
        .assign(player_id=lambda d: d["player_id"].astype(int))
        .drop_duplicates(subset=["game_id", "player_id"])
    )
    return pivot.merge(names, on=["game_id", "player_id"], how="left")


def sum_by_gameweek(
    agg: pd.DataFrame,
    kickoff_of: dict,
    deadlines: dict[int, datetime],
    name_map: dict[str, int],
) -> tuple[dict[tuple[int, int], dict[str, int]], int]:
    """(game_id, player) counts -> summed (player_id, gameweek) counts (DGW-safe,
    same simplification understat_xg.py uses). Also resolves WhoScored's raw
    player name to our players.id via fuzzy name match. Pure given its inputs
    (no DB/network — deadlines/name_map are pre-fetched by the caller)."""
    totals: dict[tuple[int, int], dict[str, int]] = {}
    unmatched = 0
    unmatched_names: Counter = Counter()
    for _, row in agg.iterrows():
        name = str(row.get("player", ""))
        pid = _match_player(name, name_map)
        kickoff = kickoff_of.get(row["game_id"])
        gw = assign_gameweek(kickoff, deadlines) if kickoff is not None else None
        if not pid:
            unmatched_names[name] += 1
        if not pid or gw is None:
            unmatched += 1
            continue
        key = (int(pid), int(gw))
        bucket = totals.setdefault(key, dict.fromkeys(UPDATE_FIELDS, 0))
        for field in UPDATE_FIELDS:
            bucket[field] += int(row.get(field, 0))
    log_unmatched("WhoScored", unmatched_names)
    return totals, unmatched


def split_by_minutes(
    counts: dict[str, int], rows: list[tuple[int, int]],
) -> dict[int, dict[str, int]]:
    """Share one gameweek's counts across a player's match rows in proportion
    to minutes played (equally if none are recorded), in whole numbers that
    sum exactly to the total (largest remainder)."""
    weights = [max(m, 0) for _, m in rows]
    if sum(weights) == 0:
        weights = [1] * len(rows)
    total_w = sum(weights)
    out: dict[int, dict[str, int]] = {row_id: {} for row_id, _ in rows}
    for field, value in counts.items():
        shares = [value * w / total_w for w in weights]
        floors = [int(x) for x in shares]
        left = int(value) - sum(floors)
        order = sorted(range(len(rows)), key=lambda i: shares[i] - floors[i], reverse=True)
        for i in order[:left]:
            floors[i] += 1
        for (row_id, _), v in zip(rows, floors, strict=True):
            out[row_id][field] = v
    return out


def _write_defensive_counts(season: str, totals: dict[tuple[int, int], dict[str, int]]) -> int:
    """UPDATE existing player_match_events rows (written by fbref.py) with the
    richer WhoScored counts. Never INSERTs — a player/gameweek with no
    existing row (no FBref match report) is skipped, the same posture the rest
    of this pipeline uses (never invents an event row).

    ``source`` is stamped (2026-08-18, engine review §4). It was left saying
    ``'fbref'`` on every row this had patched — all 11,182 of them on the
    2025-26 season — even though clearances and recoveries are populated and
    FBref's summary table cannot supply either. Provenance was therefore
    unauditable, which is precisely what let §5's tackle-definition mismatch
    sit undetected: with the column telling the truth, comparing the two
    populations is a one-line query.
    """
    db = get_session()
    written = 0
    try:
        # A player with two matches in one gameweek has two rows here, and the
        # totals are per (player, gameweek). Writing the total into both would
        # double every defensive action; skipping them (the first fix,
        # 2026-12-04) left both at FBref's counts, which carry no defensive
        # data at all this season. The rows have no kickoff to place each
        # WhoScored match on, so the gameweek total is SPLIT across them by
        # minutes played: the player's total -- what the DefCon rates read --
        # is exact, and the per-match split is an approximation for bonus.
        rows_by_key: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for row_id, pid, gw, minutes in db.execute(
            text(
                "SELECT id, player_id, gameweek, minutes FROM player_match_events "
                "WHERE season = :season AND gameweek IS NOT NULL AND (player_id, gameweek) IN ("
                "  SELECT player_id, gameweek FROM player_match_events "
                "  WHERE season = :season AND gameweek IS NOT NULL "
                "  GROUP BY player_id, gameweek HAVING COUNT(*) > 1)"
            ),
            {"season": season},
        ).fetchall():
            rows_by_key.setdefault((int(pid), int(gw)), []).append((int(row_id), int(minutes or 0)))
        split = 0
        for key, rows in rows_by_key.items():
            if key not in totals:
                continue
            for row_id, counts in split_by_minutes(totals[key], rows).items():
                db.execute(
                    text("""
                        UPDATE player_match_events
                        SET tackles = :tackles, interceptions = :interceptions,
                            clearances = :clearances, blocks = :blocks,
                            recoveries = :recoveries, dribbles = :dribbles,
                            source = 'fbref+whoscored'
                        WHERE id = :row_id
                    """),
                    {**counts, "row_id": row_id},
                )
                written += 1
            split += 1
        if split:
            logger.info(
                "WhoScored %s: %d double-gameweek player total(s) split across "
                "their matches by minutes played", season, split,
            )
        for (pid, gw), counts in totals.items():
            if (pid, gw) in rows_by_key:
                continue
            result = db.execute(
                text("""
                    UPDATE player_match_events
                    SET tackles = :tackles, interceptions = :interceptions,
                        clearances = :clearances, blocks = :blocks,
                        recoveries = :recoveries, dribbles = :dribbles,
                        source = 'fbref+whoscored'
                    WHERE player_id = :pid AND season = :season AND gameweek = :gw
                """),
                {**counts, "pid": pid, "season": season, "gw": gw},
            )
            written += result.rowcount or 0
        db.commit()
    finally:
        db.close()
    return written


# Transient upstream failures (2026-11-20: Cloudflare "502: Bad gateway" on one
# month of the schedule) get past soccerdata's page validator -- it only checks
# for a non-empty body -- so the error page is cached as <...>.json and
# json.load raises. Retrying a little later is enough; the page was fine
# minutes afterwards.
SCHEDULE_ATTEMPTS = 3
SCHEDULE_RETRY_WAIT_S = 60.0


def _purge_non_json_schedule_cache(data_dir: Path) -> list[Path]:
    """Delete cached WhoScored schedule files that are not valid JSON.

    Without this a poisoned file for a PAST season would be served from cache
    forever (soccerdata only bypasses the cache for the current season).
    """
    removed: list[Path] = []
    for path in sorted((Path(data_dir) / "matches").glob(f"{WHOSCORED_LEAGUE}_*.json")):
        try:
            json.loads(path.read_bytes())
        except (json.JSONDecodeError, UnicodeDecodeError):
            path.unlink()
            removed.append(path)
    return removed


def read_schedule_with_retry(
    ws: Any,
    attempts: int = SCHEDULE_ATTEMPTS,
    wait_s: float = SCHEDULE_RETRY_WAIT_S,
    sleep: Callable[[float], None] = time.sleep,
) -> pd.DataFrame:
    """``ws.read_schedule()``, retried when a month comes back as non-JSON.

    Each failed attempt clears the bad cache file(s) first, including the last
    one, so the next weekly run does not trip over the same file.
    """
    for attempt in range(1, attempts + 1):
        try:
            return ws.read_schedule()
        except json.JSONDecodeError:
            removed = _purge_non_json_schedule_cache(ws.data_dir)
            names = ", ".join(p.name for p in removed) or "none found"
            if attempt == attempts:
                logger.error(
                    "WhoScored schedule still not JSON after %d attempts "
                    "(cleared: %s); giving up", attempts, names,
                )
                raise
            logger.warning(
                "WhoScored schedule returned a non-JSON page (attempt %d of %d; "
                "cleared: %s). Retrying in %.0fs.", attempt, attempts, names, wait_s,
            )
            sleep(wait_s)
    raise AssertionError("unreachable")  # pragma: no cover


def _existing_event_rows(season: str) -> int:
    """How many player_match_events rows this season already has to patch."""
    db = get_session()
    try:
        return int(db.execute(
            text("SELECT COUNT(*) FROM player_match_events WHERE season = :s"),
            {"s": season},
        ).scalar() or 0)
    finally:
        db.close()


def ingest_whoscored_season(  # pragma: no cover - live network + browser only
    season: str,
    *,
    no_cache: bool = False,
    path_to_browser: str | None = None,
    headless: bool = False,
) -> tuple[int, int]:
    """Scrape one PL season's WhoScored event stream and patch clearances/
    blocks/interceptions/tackles/recoveries/dribbles onto the EXISTING
    player_match_events rows (written by ``fbref.ingest_fbref_season`` — run
    that FIRST, this only updates rows it already created). Returns
    ``(rows_updated, unmatched player-games)``.
    """
    try:
        import soccerdata as sd
    except ImportError as exc:
        raise ImportError(
            "whoscored ingest needs soccerdata (+ a browser), intentionally not "
            "a core dependency. Run with soccerdata layered on for that run:\n"
            "    WHOSCORED_HEADED=1 uv run --with soccerdata "
            "python scripts/scrape_whoscored.py 2025-26"
        ) from exc

    sd_season = SEASON_MAP.get(season)
    if not sd_season:
        raise ValueError(f"No WhoScored season mapping for {season!r}")

    # This module only ever UPDATEs rows fbref.ingest_fbref_season wrote; it
    # never inserts. With no rows for the season there is nothing to patch, and
    # driving a browser through the schedule to compute counts that will be
    # discarded is pure waste. Reachable in practice: on 2026-08-25 the FBref
    # ingest refused 2026-27 outright (soccerdata's season-code collision --
    # its schedule came back with 1926-27 dates), and run_weekly.py calls this
    # immediately afterwards regardless, because each step is warn-and-continue.
    existing = _existing_event_rows(season)
    if existing == 0:
        logger.warning(
            "WhoScored %s: player_match_events has no rows for this season, and "
            "this ingest only patches existing ones. Run scripts/scrape_fbref.py "
            "successfully first; skipping rather than opening a browser.", season,
        )
        return 0, 0

    ws_kwargs: dict = {
        "leagues": WHOSCORED_LEAGUE, "seasons": sd_season,
        "no_cache": no_cache, "headless": headless,
    }
    if path_to_browser:
        ws_kwargs["path_to_browser"] = path_to_browser
    ws = sd.WhoScored(**ws_kwargs)

    schedule = read_schedule_with_retry(ws).reset_index()
    kickoff_of = {
        gid: _to_naive(dt)
        for gid, dt in zip(schedule["game_id"], schedule["date"], strict=False)
    }

    played = played_match_ids(kickoff_of)
    if not played:
        logger.warning(
            "WhoScored %s: no finished fixtures in the schedule yet -- nothing "
            "to scrape. Skipping rather than walking the whole season.", season,
        )
        return 0, 0
    logger.info(
        "WhoScored %s: %d of %d fixtures played; scraping those only",
        season, len(played), len(kickoff_of),
    )

    events = ws.read_events(match_id=played, output_fmt="events")
    agg = aggregate_match_events(events)

    deadlines = load_deadlines(season)
    name_map = _build_name_map()
    totals, unmatched = sum_by_gameweek(agg, kickoff_of, deadlines, name_map)

    written = _write_defensive_counts(season, totals)
    logger.info(
        "WhoScored %s: %d player-GW rows updated, %d unmatched",
        season, written, unmatched,
    )
    return written, unmatched
