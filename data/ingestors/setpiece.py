"""setpiece.py — penalty and set-piece takers (P3.7,
plan/decision-engine-recovery-plan.md).

``player_setpiece_roles`` has existed, and been empty, for the whole project.
``projection/features.py`` already LEFT JOINs it and ``COALESCE``s every field
to zero, so ``is_penalty_taker``, ``penalty_xg_per_game`` and
``is_set_piece_taker`` have silently been 0 for every player, always -- the
plumbing was built and the data never followed, and the COALESCE made its
absence invisible. Penalties are worth several points a season to a taker and
are among the most predictable things in the game, so this was the largest
missing source of real signal in the model.

**Source and method.** FBref's season-level shooting table carries penalties
attempted (``PKatt``) and scored (``PK``); its passing tables carry corner
kicks and key passes. Taker duty is inferred from ATTEMPT SHARE within a
squad rather than from any published depth chart, because attempts are what
actually happened -- a player credited with most of his team's penalties took
them, whatever the pre-season billing said.

**The honest limitation**, stated up front: this measures LAST season's
duties. Penalty responsibility moves with transfers, managers and the odd
public falling-out, and a new signing who took every penalty at his old club
has no PL record at all. Treat it as a strong prior that early-season
evidence should override, not as ground truth -- the same posture
``cold_start.py`` takes toward prior-season form.

Follows ``fbref.py``'s structure deliberately: the mapping logic below is
pure and unit-tested; only ``ingest_setpiece_roles`` needs soccerdata and a
browser, and it is excluded from coverage like its sibling.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from datetime import datetime

from sqlalchemy import text
from sqlalchemy.dialects.sqlite import insert

from data.db import get_session
from data.models import PlayerSetPieceRole, PlayerSetPieceSnapshot

logger = logging.getLogger(__name__)

# A player needs at least this share of his team's penalty attempts to be
# called the taker. Below it, attempts are more likely a stand-in during an
# absence than a duty.
MIN_PENALTY_SHARE = 0.5
# ...and at least this many attempts, so one penalty in a season of ten
# doesn't crown a taker on a single event.
MIN_PENALTY_ATTEMPTS = 2

# Same idea for dead balls, looser: corner duty is more often shared, and a
# secondary taker still carries real assist value.
MIN_SETPIECE_SHARE = 0.3
MIN_SETPIECE_EVENTS = 10

# Long-run conversion rate of a penalty. Used to turn "expected penalties per
# game" into expected goal value; the widely-cited figure is ~0.76-0.79 and
# the exact choice matters far less than having the term at all.
PENALTY_CONVERSION = 0.79


def _num(raw: Mapping, *keys: str, default: float | None = 0.0) -> float | None:
    """First present, non-null key wins. FBref's column names vary between
    the flattened season and match tables ('Standard PKatt' vs 'PKatt'), and
    a missing column must degrade to 0 rather than raise."""
    for key in keys:
        if key in raw and raw[key] is not None:
            try:
                value = float(raw[key])
            except (TypeError, ValueError):
                continue
            if value == value:  # not NaN
                return value
    return default


# The player-season tables this ingest reads. soccerdata 1.9.1 serves only
# standard, keeper, shooting, playing_time and misc; 'passing' (KP) and
# 'passing_types' (CK) are NOT among them and raise TypeError. Pinned by
# tests/test_setpiece.py against soccerdata's own list, so an upgrade that
# changes it fails in CI rather than at the end of a headed scrape.
REQUIRED_SEASON_STAT_TYPES: tuple[str, ...] = ("shooting", "standard")


def derive_setpiece_roles(rows: Iterable[Mapping]) -> list[dict]:
    """Per-player set-piece roles from season-level FBref rows.

    Each input row needs ``player``, ``team`` and whatever of
    ``penalty_attempts`` / ``corners`` / ``key_passes`` / ``matches`` is
    available. Shares are computed WITHIN a team, which is the only level at
    which "is he the taker" is a meaningful question.

    Returns one dict per player carrying a role, keyed by name for the
    caller to resolve against ``players`` -- name matching lives in
    ``fbref.py`` and is not duplicated here.
    """
    by_team: dict[str, list[dict]] = {}
    for raw in rows:
        player = (raw.get("player") or "").strip()
        team = (raw.get("team") or "").strip()
        if not player or not team:
            continue
        by_team.setdefault(team, []).append({
            "player": player,
            "team": team,
            "penalty_attempts": _num(raw, "penalty_attempts", "PKatt", "Standard PKatt"),
            # None, NOT 0.0, when the source carries no such column. soccerdata
            # 1.9.1 serves no player-season passing tables, so corners and key
            # passes are absent entirely -- and "absent" has to stay
            # distinguishable from "measured zero", or this writes a confident
            # False over a published depth chart that knows better.
            "corners": _num(raw, "corners", "CK", "Pass Types CK", default=None),
            "key_passes": _num(raw, "key_passes", "KP", default=None),
            "matches": _num(raw, "matches", "MP", "Playing Time MP", default=0.0),
        })

    roles: list[dict] = []
    for team, players in by_team.items():
        team_pens = sum(p["penalty_attempts"] for p in players)
        team_corners = sum(p["corners"] or 0.0 for p in players)

        for p in players:
            pen_share = p["penalty_attempts"] / team_pens if team_pens else 0.0
            is_penalty_taker = (
                p["penalty_attempts"] >= MIN_PENALTY_ATTEMPTS
                and pen_share >= MIN_PENALTY_SHARE
            )
            has_corners = p["corners"] is not None
            corner_share = (
                p["corners"] / team_corners if has_corners and team_corners else 0.0
            )
            is_setpiece_taker = has_corners and (
                p["corners"] >= MIN_SETPIECE_EVENTS
                and corner_share >= MIN_SETPIECE_SHARE
            )
            matches = p["matches"] or 0.0
            # Expected penalty GOAL value per game: attempts per game scaled
            # by the long-run conversion rate. Zero for a non-taker, so a
            # backup who took one while the taker was injured doesn't carry
            # a phantom expectation into next season.
            penalty_xg_per_game = (
                (p["penalty_attempts"] / matches) * PENALTY_CONVERSION
                if is_penalty_taker and matches > 0
                else 0.0
            )
            has_key_passes = p["key_passes"] is not None
            key_passes_per_game = (
                p["key_passes"] / matches if has_key_passes and matches > 0 else 0.0
            )

            if not (is_penalty_taker or is_setpiece_taker or key_passes_per_game):
                continue
            role = {
                "player": p["player"],
                "team": team,
                "is_penalty_taker": is_penalty_taker,
                "penalty_xg_per_game": round(penalty_xg_per_game, 4),
            }
            # Only claim a set-piece opinion when the source actually carried
            # one. write_setpiece_roles updates PARTIALLY for exactly this
            # reason: an omitted key leaves whatever another source wrote,
            # while a present one overwrites it.
            if has_corners:
                role["is_set_piece_taker"] = is_setpiece_taker
            if has_key_passes:
                role["key_passes_per_game"] = round(key_passes_per_game, 4)
            roles.append(role)
    return roles


# Columns a role dict may set. A source only writes the ones it actually
# has an opinion about -- a published taker list says nothing about key
# passes, and writing a 0.0 there would clobber a real FBref-derived value.
_ROLE_COLUMNS = (
    "is_penalty_taker",
    "penalty_xg_per_game",
    "is_set_piece_taker",
    "key_passes_per_game",
    "penalty_order",
    "freekick_order",
    "corner_order",
    "source",
)


def write_setpiece_roles(season: str, roles: Iterable[Mapping]) -> int:
    """Upsert resolved roles (each needing a ``player_id``) for ``season``.

    Idempotent on (player_id, season) -- re-running mid-season updates the
    duty rather than accumulating rows, which matters because penalty
    responsibility genuinely changes during a season.

    The update is PARTIAL: only keys present in the role dict are written.
    Two sources feed this table with different knowledge (a published depth
    chart knows order but not key passes; FBref knows the reverse), and a
    blanket write would have each silently erase the other's contribution.
    """
    rows = [r for r in roles if r.get("player_id")]
    if not rows:
        return 0

    written = 0
    db = get_session()
    try:
        for role in rows:
            fields = {k: role[k] for k in _ROLE_COLUMNS if k in role}
            # Nothing to say about this player. Happens whenever every field a
            # source could offer was either stripped (deferred to a published
            # depth chart) or never derivable in the first place. Touching the
            # row would only bump updated_at and inflate the written count with
            # writes that changed nothing.
            if not fields:
                continue
            written += 1
            stmt = (
                insert(PlayerSetPieceRole)
                .values(
                    player_id=int(role["player_id"]),
                    season=season,
                    updated_at=datetime.utcnow(),
                    **fields,
                )
                .on_conflict_do_update(
                    index_elements=["player_id", "season"],
                    set_={**fields, "updated_at": datetime.utcnow()},
                )
            )
            db.execute(stmt)
        db.commit()
        return written
    finally:
        db.close()


def players_with_published_duty(season: str) -> set[int]:
    """Players whose penalty duty came from a PUBLISHED depth chart.

    Source precedence (2026-08-16). ``run_weekly.py`` runs the FBref scrape
    every week, and its inference is from LAST season's attempt share. Left
    unchecked it would overwrite a published current-season duty with a stale
    one -- and because writes are partial, it would leave ``penalty_order``
    intact while zeroing the value the order is supposed to carry. A player
    who changed clubs in the summer is the worst case: the depth chart says
    he is the taker, FBref has no PL record of him taking one, and
    ``load_penalty_duty`` would then read his value as 0.0 while still
    counting him as being on duty.

    A published list beats inference from a season that has already ended,
    so the scrape defers on penalties for these players. It still contributes
    key passes, which the depth chart says nothing about.
    """
    db = get_session()
    try:
        rows = db.execute(
            text(
                "SELECT player_id FROM player_setpiece_roles "
                "WHERE season = :season AND penalty_order IS NOT NULL"
            ),
            {"season": season},
        ).fetchall()
    finally:
        db.close()
    return {int(r[0]) for r in rows}


def players_with_published_roles(season: str) -> set[int]:
    """Every player whose row came from a PUBLISHED depth chart, on any duty.

    The wider sibling of ``players_with_published_duty`` (2026-09-03). That
    one answers "whose PENALTY duty is published", which is the only question
    the FBref path can defer on -- soccerdata 1.9.1 serves no passing tables,
    so that path never has a set-piece opinion to defer with in the first
    place.

    ``data/ingestors/understat.py`` does. It derives ``is_set_piece_taker``
    from key passes per game, which is a creativity proxy and not set-piece
    duty at all, and it ran every week with no deference of any kind -- so a
    published corner/free-kick taker who is not especially creative was being
    written back to False. The depth chart states the duty outright; a proxy
    must not overwrite it.

    A row counts as published when it carries ANY depth-chart order, because
    that is what a taker list actually asserts: it names every duty a player
    holds, so the absence of a free-kick order on a listed player is itself
    the published claim that he takes no free kicks. Restricting this to
    ``freekick_order IS NOT NULL OR corner_order IS NOT NULL`` would let the
    proxy invent set-piece duty for the penalty-only takers -- Haaland, Isak,
    Solanke -- which is exactly the population it gets most wrong.
    """
    db = get_session()
    try:
        rows = db.execute(
            text(
                "SELECT player_id FROM player_setpiece_roles "
                "WHERE season = :season AND (penalty_order IS NOT NULL "
                "OR freekick_order IS NOT NULL OR corner_order IS NOT NULL)"
            ),
            {"season": season},
        ).fetchall()
    finally:
        db.close()
    return {int(r[0]) for r in rows}


def ingest_setpiece_roles(  # pragma: no cover - live network + browser only
    season: str,
    *,
    source_season: str | None = None,
    no_cache: bool = False,
    path_to_browser: str | None = None,
    headless: bool = True,
) -> tuple[int, int]:
    """Scrape one season's set-piece duties into ``player_setpiece_roles``.

    ``source_season`` is where the EVIDENCE comes from and defaults to the
    season before ``season`` -- at pre-season there is no current-season
    record to read, so duties are carried across the boundary exactly as
    ``cold_start.py`` carries form. Pass ``source_season == season`` once the
    season is under way to refresh from live evidence.

    Returns ``(rows_written, players_unmatched)``. Needs soccerdata and a
    Chromium/Chrome browser, same constraint as ``fbref.py`` -- FBref sits
    behind Cloudflare and headless is frequently blocked (see
    ``scripts/run_weekly.py``, which forces headed for this reason).
    """
    try:
        import soccerdata as sd
    except ImportError as exc:
        raise ImportError(
            "setpiece ingest needs soccerdata (+ a browser), intentionally not a "
            "core dependency. Layer it on for the run:\n"
            "    DB_PATH=fpl_bot_v2.db uv run --with soccerdata "
            "python scripts/scrape_setpieces.py 2026-27"
        ) from exc

    from data.ingestors.fbref import (
        FBREF_LEAGUE,
        SEASON_MAP,
        _build_name_map,
        _flatten_columns,
        _match_player,
        purge_unusable_stats_cache,
        purge_wrong_season_caches,
        refresh_stale_seasons_cache,
    )
    from projection.cold_start import prior_season_of

    evidence_season = source_season or prior_season_of(season)
    sd_season = SEASON_MAP.get(evidence_season)
    if not sd_season:
        raise ValueError(f"No FBref season mapping for {evidence_season!r}")

    # This builds its own FBref reader, so it needs the same two cache repairs
    # ingest_fbref_season does -- neither is inherited.
    refresh_stale_seasons_cache(sd_season)
    purge_wrong_season_caches(sd_season)
    # soccerdata 1.9.1 serves only these five player-season tables:
    # standard, keeper, shooting, playing_time, misc. 'passing' and
    # 'passing_types' -- which carried KP (key passes) and CK (corners) -- are
    # NOT among them and raise TypeError. See the note in _merge_season_tables
    # for what that costs.
    purge_unusable_stats_cache(sd_season, REQUIRED_SEASON_STAT_TYPES)

    fbref_kwargs: dict = {
        "leagues": FBREF_LEAGUE, "seasons": sd_season,
        "no_cache": no_cache, "headless": headless,
    }
    if path_to_browser:
        fbref_kwargs["path_to_browser"] = path_to_browser
    fbref = sd.FBref(**fbref_kwargs)

    shooting = _flatten_columns(fbref.read_player_season_stats(stat_type="shooting"))
    standard = _flatten_columns(fbref.read_player_season_stats(stat_type="standard"))

    merged = _merge_season_tables(shooting, standard)
    roles = derive_setpiece_roles(merged)

    name_map = _build_name_map()
    published = players_with_published_duty(season)
    unmatched = 0
    deferred = 0
    for role in roles:
        player_id = _match_player(role["player"], name_map)
        if player_id is None:
            unmatched += 1
            continue
        role["player_id"] = player_id
        if player_id in published:
            # A published depth chart already states this player's current
            # duty. Drop the penalty fields so last season's attempt share
            # cannot overwrite it; key passes still apply.
            role.pop("is_penalty_taker", None)
            role.pop("penalty_xg_per_game", None)
            deferred += 1

    written = write_setpiece_roles(season, roles)
    logger.info(
        "Set-piece roles %s (evidence: %s): %d written, %d unmatched, "
        "%d deferred to a published depth chart",
        season, evidence_season, written, unmatched, deferred,
    )
    return written, unmatched


def _merge_season_tables(shooting, standard) -> list[dict]:  # pragma: no cover
    """Flatten soccerdata's season tables into the plain mappings
    ``derive_setpiece_roles`` consumes. Indexed by (league, season, team,
    player) in soccerdata, so the index carries the identity.

    Only PENALTY duty is derivable from this source. soccerdata 1.9.1 offers
    five player-season tables -- standard, keeper, shooting, playing_time,
    misc -- and neither 'passing' (KP, key passes) nor 'passing_types' (CK,
    corners) is among them; asking for either raises TypeError. This module
    used to request both, which is what broke the 2026-08-25 scrape. 'misc'
    is not a substitute: it carries Crs (crosses from open play), not corners.

    The consequence is bounded rather than silent. ``derive_setpiece_roles``
    already treats a missing corner count as "not a set-piece taker" rather
    than guessing, so no false duty is invented -- corner and free-kick duty
    comes from FPL's own published orders (``ingest_fpl_setpiece_roles``),
    which this ingest defers to for any player with a published duty anyway.
    Penalty duty, the part that carries real expected-points weight, is
    unaffected.
    """
    records: dict[tuple[str, str], dict] = {}

    def _absorb(df, mapping: dict[str, tuple[str, ...]]) -> None:
        if df is None or getattr(df, "empty", True):
            return
        frame = df.reset_index()
        for raw in frame.to_dict("records"):
            player = str(raw.get("player") or "").strip()
            team = str(raw.get("team") or "").strip()
            if not player or not team:
                continue
            record = records.setdefault((team, player), {"player": player, "team": team})
            for target, sources in mapping.items():
                value = _num(raw, *sources, default=float("nan"))
                if value == value:
                    record[target] = value

    _absorb(shooting, {
        "penalty_attempts": ("Standard PKatt", "PKatt"),
        "matches": ("Playing Time MP", "MP", "matches"),
    })
    # 'standard' is the authoritative MP, and repeats PKatt under Performance.
    _absorb(standard, {
        "penalty_attempts": ("Performance PKatt", "PKatt"),
        "matches": ("Playing Time MP", "MP", "matches"),
    })
    return list(records.values())


# ---------------------------------------------------------------------------
# Depth-chart ORDER (2026-08-16; source replaced 2026-09-03)
#
# The FBref route above infers duty from last season's attempt share. Two
# problems with that at the start of a season, both real: FBref has not
# populated the new season yet, and attempt share cannot survive a summer
# transfer window -- Isak, Semenyo and Gyokeres all changed clubs, and their
# old clubs' penalty duty went with them.
#
# A published taker list beats both. It also carries ORDER, which attempt
# share only approximates and a boolean cannot express at all: the
# first-choice penalty taker is worth several times the third-choice one.
#
# That list used to be a hand-maintained text file parsed by name. It is now
# FPL's own bootstrap -- see ingest_fpl_setpiece_roles below.
# ---------------------------------------------------------------------------

# League-average penalties awarded to a given team in a given match. ~90-100
# penalties across 380 PL matches is ~0.12 per team per game. Combined with
# PENALTY_CONVERSION this turns depth-chart position into expected penalty
# goal value -- a prior, to be superseded by observed attempts once the
# season provides them.
TEAM_PENALTIES_PER_GAME = 0.12

# Share of a team's penalties taken by the 1st, 2nd, 3rd... choice. The
# primary taker takes nearly all of them; the rest only appear when he is
# absent or has already been substituted.
_PENALTY_ORDER_SHARE = (0.85, 0.12, 0.03)


def penalty_xg_for_order(order: int | None) -> float:
    """Expected penalty GOAL value per game for a taker at this depth-chart
    position. ``None`` (not on penalties) is 0.0, which is what the
    consuming query already COALESCEs a missing row to."""
    if not order or order < 1:
        return 0.0
    share = (
        _PENALTY_ORDER_SHARE[order - 1]
        if order <= len(_PENALTY_ORDER_SHARE)
        else 0.0
    )
    return round(TEAM_PENALTIES_PER_GAME * share * PENALTY_CONVERSION, 5)


# --- FPL's own published orders (2026-09-03) ------------------------------
#
# FPL publishes the taker list itself, on every element in bootstrap-static:
# `penalties_order`, `direct_freekicks_order` and
# `corners_and_indirect_freekicks_order`. This replaced a hand-maintained
# text file (`setPiece2627GW1.txt`) parsed by player name.
#
# Three things make it strictly better, and the first is not a nicety:
#
#   * It is refreshed every run, so it survives a transfer window. The hand
#     file was a GW1 snapshot; by GW3 it still had Ndiaye taking Everton's
#     penalties after he had moved to Man City, Marmoush at City after he had
#     moved to Spurs, and -- the one that mattered -- Liverpool's order as
#     Isak ahead of Szoboszlai, which FPL has the other way round.
#   * It is COMPLETE, so a player FPL stops listing can be retired
#     automatically. Reloading the text file could only ever add or update;
#     stale duty from a departed player had to be cleared by hand.
#   * It joins on `code`, so there is no name matching at all -- 651/651
#     exact against `players` on 2026-09-03. `fpl_id` is NOT usable here: it
#     is reassigned between seasons and mismatched 240 of the same 651.
#     Every name-matching failure the text loader had -- unresolved surnames,
#     the Chelsea "Pedro"/Neto collision, transliteration, squad aliases --
#     simply cannot occur.

_FPL_ORDER_FIELDS = (
    ("penalties_order", "penalty_order"),
    ("direct_freekicks_order", "freekick_order"),
    ("corners_and_indirect_freekicks_order", "corner_order"),
)

FPL_SOURCE = "fpl"


def roles_from_fpl_elements(
    elements: Iterable[Mapping], code_to_player_id: Mapping[int, int]
) -> list[dict]:
    """Role dicts for every element FPL gives at least one set-piece order.

    Elements with no order at all are skipped rather than written as False:
    that is the overwhelming majority of the pool, and a row saying "not a
    taker" carries the same information as no row. Retirement of a player who
    USED to hold an order is a separate, deliberate step -- see
    ``retirement_roles``.

    ``key_passes_per_game`` is deliberately absent. A taker list has no
    opinion on it, and ``write_setpiece_roles`` updates only the keys it is
    given, so leaving it out preserves whatever the Understat ingest wrote.
    """
    roles: list[dict] = []
    for el in elements:
        orders = {
            column: el.get(field)
            for field, column in _FPL_ORDER_FIELDS
        }
        if all(v is None for v in orders.values()):
            continue
        player_id = code_to_player_id.get(el.get("code"))
        if player_id is None:
            continue
        penalty_order = orders["penalty_order"]
        roles.append({
            "player_id": player_id,
            **orders,
            "is_penalty_taker": penalty_order == 1,
            "penalty_xg_per_game": penalty_xg_for_order(penalty_order),
            "is_set_piece_taker": (
                orders["freekick_order"] is not None
                or orders["corner_order"] is not None
            ),
            "source": FPL_SOURCE,
        })
    return roles


def retirement_roles(previously_published: set[int], now_listed: set[int]) -> list[dict]:
    """Clear the orders of players FPL no longer lists as taking anything.

    Only possible because the FPL feed is COMPLETE: absence from it is a
    positive statement that the player holds no duty, which absence from a
    partial source would not be. The text file could not support this -- it
    was reloaded, never diffed -- so a player who changed clubs kept his old
    club's duty until somebody noticed. On 2026-09-03 that was Enzo, Iliman
    Ndiaye and Marmoush, all three still holding orders at clubs they had
    left, and Ndiaye still marked Everton's FIRST-choice penalty taker.

    The flags are zeroed alongside the orders because ``load_penalty_duty``
    filters on ``penalty_order IS NOT NULL`` and then reads the VALUE: a row
    left half-cleared is exactly the shape that made the Understat clobber
    invisible.
    """
    return [
        {
            "player_id": pid,
            "penalty_order": None,
            "freekick_order": None,
            "corner_order": None,
            "is_penalty_taker": False,
            "penalty_xg_per_game": 0.0,
            "is_set_piece_taker": False,
            "source": FPL_SOURCE,
        }
        for pid in sorted(previously_published - now_listed)
    ]


# A complete feed names a first-choice penalty taker at nearly every club (20 of
# 20 on 2026-12-04). Below this many clubs, the feed is treated as broken, not
# as a league with no penalty takers.
MIN_FIRST_CHOICE_PENALTY_TAKERS = 15


def feed_problem(elements: list[Mapping], roles: list[dict]) -> str | None:
    """Why this bootstrap cannot be trusted to be COMPLETE, or None if it can.

    ``retirement_roles`` reads absence from the feed as "holds no duty". That
    holds only for a complete feed (audit 2026-12-04, item 8). If FPL renamed
    or emptied a field, every order would read as None, every previously
    published taker would be retired, and the run would log it at INFO."""
    if not elements:
        return "the bootstrap has no players"
    missing = [f for f, _ in _FPL_ORDER_FIELDS if not any(f in el for el in elements)]
    if missing:
        return f"field(s) {missing} are absent from every player (renamed?)"
    # Clubs, read straight off the feed: counting resolved ``roles`` would
    # also drop takers whose code is not yet in ``players`` (a new signing),
    # which is a gap in our table, not in FPL's feed.
    clubs = {el.get("team") for el in elements if el.get("penalties_order") == 1}
    if len(clubs) < MIN_FIRST_CHOICE_PENALTY_TAKERS:
        return (
            f"only {len(clubs)} clubs have a first-choice penalty taker, against "
            f"{MIN_FIRST_CHOICE_PENALTY_TAKERS}+ in a complete feed"
        )
    return None


def ingest_fpl_setpiece_roles(bootstrap: Mapping, season: str) -> tuple[int, int]:
    """Load FPL's published set-piece orders. Returns ``(written, retired)``.

    Called from ``run_full_ingest`` on every run, after ``upsert_players`` --
    it resolves against ``players.code``, so the players must be current.
    """
    db = get_session()
    try:
        from data.models import Player

        code_to_player_id = {
            p.code: p.id for p in db.query(Player).all() if p.code is not None
        }
    finally:
        db.close()

    elements = bootstrap.get("elements", [])
    roles = roles_from_fpl_elements(elements, code_to_player_id)
    listed = {r["player_id"] for r in roles}
    problem = feed_problem(elements, roles)
    if problem:
        # Roles that ARE listed are still written; nobody is retired on the
        # strength of a feed that may simply have lost the field.
        logger.warning(
            "FPL set-piece feed looks incomplete (%s) -- retiring nobody this "
            "run; existing orders are kept until a complete feed says otherwise",
            problem,
        )
        retirements: list[dict] = []
    else:
        retirements = retirement_roles(players_with_published_roles(season), listed)

    written = write_setpiece_roles(season, roles + retirements)
    # Append every state FPL published, retirements included, so the duty a
    # past gameweek was decided on can be read back as-of its deadline.
    write_setpiece_snapshots(season, roles + retirements, datetime.utcnow())
    takers = sum(1 for r in roles if r["is_penalty_taker"])
    logger.info(
        "FPL set-piece orders %s: %d roles written (%d first-choice penalty "
        "takers), %d retired",
        season, written, takers, len(retirements),
    )
    return written, len(retirements)


_SNAPSHOT_COLUMNS = (
    "penalty_order", "freekick_order", "corner_order",
    "is_penalty_taker", "penalty_xg_per_game", "is_set_piece_taker", "source",
)


def write_setpiece_snapshots(season: str, roles: Iterable[Mapping], captured_at: datetime) -> int:
    """Append one snapshot per resolved role. Returns the number of roles given.

    Unlike ``write_setpiece_roles`` this never updates: each capture is kept.
    Re-running with the same timestamp is a no-op, so a retried ingest cannot
    duplicate a capture.
    """
    rows = [r for r in roles if r.get("player_id")]
    if not rows:
        return 0
    db = get_session()
    try:
        for role in rows:
            values = {k: role[k] for k in _SNAPSHOT_COLUMNS if k in role}
            stmt = (
                insert(PlayerSetPieceSnapshot)
                .values(
                    player_id=int(role["player_id"]),
                    season=season,
                    snapshot_ts=captured_at,
                    **values,
                )
                .on_conflict_do_nothing(index_elements=["player_id", "season", "snapshot_ts"])
            )
            db.execute(stmt)
        db.commit()
        return len(rows)
    finally:
        db.close()
