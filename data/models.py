from datetime import datetime

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class Team(Base):
    __tablename__ = "teams"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String, nullable=False)
    short_name: Mapped[str] = mapped_column(String(3), nullable=False)
    strength_overall_home: Mapped[int] = mapped_column(Integer, default=0)
    strength_overall_away: Mapped[int] = mapped_column(Integer, default=0)
    strength_attack_home: Mapped[int] = mapped_column(Integer, default=0)
    strength_attack_away: Mapped[int] = mapped_column(Integer, default=0)
    strength_defence_home: Mapped[int] = mapped_column(Integer, default=0)
    strength_defence_away: Mapped[int] = mapped_column(Integer, default=0)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    players: Mapped[list["Player"]] = relationship("Player", back_populates="team")
    home_fixtures: Mapped[list["Fixture"]] = relationship(
        "Fixture", foreign_keys="Fixture.team_h_id", back_populates="team_h"
    )
    away_fixtures: Mapped[list["Fixture"]] = relationship(
        "Fixture", foreign_keys="Fixture.team_a_id", back_populates="team_a"
    )


class Player(Base):
    __tablename__ = "players"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    # fpl_id (FPL's per-season `element` id) is NOT unique across seasons — FPL
    # reassigns it yearly, so a departed player and a current one can share one
    # (M3). `code` is the stable cross-season identity and the upsert key.
    fpl_id: Mapped[int] = mapped_column(Integer, index=True, nullable=False)
    code: Mapped[int | None] = mapped_column(Integer, unique=True, nullable=True)
    first_name: Mapped[str] = mapped_column(String, nullable=False)
    second_name: Mapped[str] = mapped_column(String, nullable=False)
    web_name: Mapped[str] = mapped_column(String, nullable=False)
    team_id: Mapped[int] = mapped_column(Integer, ForeignKey("teams.id"), nullable=False)
    position: Mapped[str] = mapped_column(String(3), nullable=False)  # GKP DEF MID FWD

    now_cost: Mapped[float] = mapped_column(Float, nullable=False)  # in £m (divided by 10)
    cost_change_start: Mapped[float] = mapped_column(Float, default=0.0)

    # a=available, d=doubtful, i=injured, u=unavailable, s=suspended,
    # n=not in squad
    status: Mapped[str] = mapped_column(String(1), default="a")
    news: Mapped[str] = mapped_column(String, default="")
    news_added: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    selected_by_percent: Mapped[float] = mapped_column(Float, default=0.0)
    form: Mapped[float] = mapped_column(Float, default=0.0)
    total_points: Mapped[int] = mapped_column(Integer, default=0)
    minutes: Mapped[int] = mapped_column(Integer, default=0)
    goals_scored: Mapped[int] = mapped_column(Integer, default=0)
    assists: Mapped[int] = mapped_column(Integer, default=0)
    clean_sheets: Mapped[int] = mapped_column(Integer, default=0)
    goals_conceded: Mapped[int] = mapped_column(Integer, default=0)
    saves: Mapped[int] = mapped_column(Integer, default=0)
    yellow_cards: Mapped[int] = mapped_column(Integer, default=0)
    red_cards: Mapped[int] = mapped_column(Integer, default=0)
    bonus: Mapped[int] = mapped_column(Integer, default=0)
    bps: Mapped[int] = mapped_column(Integer, default=0)
    ict_index: Mapped[float] = mapped_column(Float, default=0.0)
    influence: Mapped[float] = mapped_column(Float, default=0.0)
    creativity: Mapped[float] = mapped_column(Float, default=0.0)
    threat: Mapped[float] = mapped_column(Float, default=0.0)

    chance_of_playing_next_round: Mapped[int | None] = mapped_column(Integer, nullable=True)
    chance_of_playing_this_round: Mapped[int | None] = mapped_column(Integer, nullable=True)

    transfers_in_event: Mapped[int] = mapped_column(Integer, default=0)
    transfers_out_event: Mapped[int] = mapped_column(Integer, default=0)
    injury_severity: Mapped[int] = mapped_column(Integer, default=0)

    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow
    )

    team: Mapped["Team"] = relationship("Team", back_populates="players")
    gw_stats: Mapped[list["PlayerGameweekStats"]] = relationship(
        "PlayerGameweekStats", back_populates="player"
    )
    xg_stats: Mapped[list["PlayerXGStats"]] = relationship("PlayerXGStats", back_populates="player")
    projections: Mapped[list["PlayerProjection"]] = relationship(
        "PlayerProjection", back_populates="player"
    )


class Fixture(Base):
    __tablename__ = "fixtures"
    # season disambiguates fixtures across seasons; FPL fpl_id repeats yearly
    # (Phase-1 finding M2). Feature JOINs key on (season, gameweek).
    __table_args__ = (
        UniqueConstraint("season", "fpl_id", name="uq_fixture_season_fpl"),
        Index("ix_fixture_season_gameweek", "season", "gameweek"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    fpl_id: Mapped[int] = mapped_column(Integer, nullable=False)
    season: Mapped[str] = mapped_column(String(7), nullable=False, default="2026-27")
    gameweek: Mapped[int | None] = mapped_column(Integer, nullable=True)
    team_h_id: Mapped[int] = mapped_column(Integer, ForeignKey("teams.id"), nullable=False)
    team_a_id: Mapped[int] = mapped_column(Integer, ForeignKey("teams.id"), nullable=False)
    team_h_score: Mapped[int | None] = mapped_column(Integer, nullable=True)
    team_a_score: Mapped[int | None] = mapped_column(Integer, nullable=True)
    finished: Mapped[bool] = mapped_column(Boolean, default=False)
    kickoff_time: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    is_dgw: Mapped[bool] = mapped_column(Boolean, default=False)

    team_h: Mapped["Team"] = relationship(
        "Team", foreign_keys=[team_h_id], back_populates="home_fixtures"
    )
    team_a: Mapped["Team"] = relationship(
        "Team", foreign_keys=[team_a_id], back_populates="away_fixtures"
    )
    odds: Mapped[list["FixtureOdds"]] = relationship("FixtureOdds", back_populates="fixture")


class TeamMatch(Base):
    """Every match a Premier League club played, in any competition
    (2026-09-06).

    Deliberately NOT rows in ``fixtures``. That table is keyed on FPL fixture
    ids and carries ``team_h_id``/``team_a_id``/``gameweek``/FDR columns; a
    City-Real Madrid tie has no FPL gameweek and one participant is not an FPL
    team. Forcing European matches in would pollute the table
    ``load_fixture_difficulty`` and ``_merge_on_fixture`` read on every
    projection run, for no gain.

    One row per (team, match) — so a single fixture between two PL clubs
    produces TWO rows, one from each club's perspective. That is what makes
    rest-day computation a simple per-team sort, and it is why
    ``opponent_name`` is free text rather than a foreign key: European
    opponents have no ``teams`` row and never will.

    Holds historical Premier League matches too, so the rest-day computation
    has exactly one implementation over exactly one table on both the training
    and serving paths.
    """

    __tablename__ = "team_matches"
    __table_args__ = (
        UniqueConstraint(
            "season", "team_code", "kickoff_time", name="uq_team_match"
        ),
        Index("ix_team_match_season_code", "season", "team_code"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    season: Mapped[str] = mapped_column(String(7), nullable=False)
    # The STABLE FPL club code, not teams.id. teams.id is reassigned every
    # season -- 19 of 29 clubs change id across the six backfilled seasons --
    # and `teams` holds only the current 20 while this calendar spans 29. No
    # foreign key: the historical clubs have no `teams` row to point at.
    # team_season_strength(season, code) resolves this to a season's team_id.
    team_code: Mapped[int] = mapped_column(Integer, nullable=False)
    kickoff_time: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    # "PL" | "UCL" | "UEL" | "UECL" — see data.ingestors.leagues.COMPETITIONS
    competition: Mapped[str] = mapped_column(String(8), nullable=False)
    opponent_name: Mapped[str] = mapped_column(String, default="")
    is_home: Mapped[bool] = mapped_column(Boolean, default=False)


class Gameweek(Base):
    __tablename__ = "gameweeks"

    # Composite key (season, id): id is the GW number, which repeats every
    # season. Without season, deadline(gw) would resolve to the wrong season's
    # calendar in a historical backtest (Phase-1 finding M1).
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    season: Mapped[str] = mapped_column(String(7), primary_key=True, default="2026-27")
    name: Mapped[str] = mapped_column(String, nullable=False)
    deadline_time: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    finished: Mapped[bool] = mapped_column(Boolean, default=False)
    # FPL's own "the data is FINAL" flag, distinct from `finished` (2026-08-18,
    # engine review §8). `finished` means the last ball was kicked; bonus and
    # defensive-contribution points are still provisional after it, and 26/27
    # widened that window enormously -- the gameweek lockdown moved from ~1
    # hour after the final whistle to 09:00 the NEXT DAY. Scoring a decision
    # inside that window writes provisional points into decision_log and
    # sim_decision_log, which are the calibration instrument and the persona
    # ranking. Nothing read this before; the outcome scorer gated on `finished`.
    data_checked: Mapped[bool] = mapped_column(Boolean, default=False)
    is_current: Mapped[bool] = mapped_column(Boolean, default=False)
    is_next: Mapped[bool] = mapped_column(Boolean, default=False)
    average_entry_score: Mapped[int] = mapped_column(Integer, default=0)
    highest_score: Mapped[int] = mapped_column(Integer, default=0)
    is_dgw: Mapped[bool] = mapped_column(Boolean, default=False)
    is_bgw: Mapped[bool] = mapped_column(Boolean, default=False)


class PlayerGameweekStats(Base):
    __tablename__ = "player_gw_stats"
    # season in the key: (player_id, gameweek) repeats every season, so without
    # it multi-season backfill collides and drops rows (Phase-1 finding M5).
    #
    # opponent_team_id is ALSO in the key (real bug found 2026-07-29, user's
    # own question about DGW awareness): a genuine double-gameweek player has
    # TWO real rows here (same gameweek, different opponent) -- confirmed
    # live against the real 2025-26 season, GW26/33/36 are real DGWs (up to
    # 248 players affected at GW33). The old (player_id, gameweek, season)
    # key made backfill_history.py's on_conflict_do_nothing silently DROP
    # the second fixture's entire contribution (points/minutes/bonus/
    # everything) -- not overwrite, just discard -- for every DGW in every
    # historical season this table covers. This is the same P12 double-
    # gameweek bug class already fixed in projection/assemble.py and
    # data/ingestors/fpl_api.py, reproduced unfixed in the historical
    # backfill itself -- the source of truth every backtest this session
    # was built on.
    __table_args__ = (
        UniqueConstraint(
            "player_id", "gameweek", "season", "opponent_team_id",
            name="uq_player_gw_season",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    player_id: Mapped[int] = mapped_column(Integer, ForeignKey("players.id"), nullable=False)
    gameweek: Mapped[int] = mapped_column(Integer, nullable=False)
    season: Mapped[str] = mapped_column(String(7), nullable=False)  # e.g. "2025-26"

    total_points: Mapped[int] = mapped_column(Integer, default=0)
    minutes: Mapped[int] = mapped_column(Integer, default=0)
    goals_scored: Mapped[int] = mapped_column(Integer, default=0)
    assists: Mapped[int] = mapped_column(Integer, default=0)
    clean_sheets: Mapped[int] = mapped_column(Integer, default=0)
    goals_conceded: Mapped[int] = mapped_column(Integer, default=0)
    saves: Mapped[int] = mapped_column(Integer, default=0)
    yellow_cards: Mapped[int] = mapped_column(Integer, default=0)
    red_cards: Mapped[int] = mapped_column(Integer, default=0)
    bonus: Mapped[int] = mapped_column(Integer, default=0)
    bps: Mapped[int] = mapped_column(Integer, default=0)
    selected: Mapped[int] = mapped_column(Integer, default=0)
    transfers_in: Mapped[int] = mapped_column(Integer, default=0)
    transfers_out: Mapped[int] = mapped_column(Integer, default=0)
    value: Mapped[float] = mapped_column(Float, default=0.0)

    # Per-GW fixture context (that season's team ids) — the leakage-safe source
    # of FDR without a cross-season fixtures/teams JOIN (Phase-1 T3b).
    team_id_season: Mapped[int | None] = mapped_column(Integer, nullable=True)
    opponent_team_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    was_home: Mapped[bool | None] = mapped_column(Boolean, nullable=True)

    # FPL's own per-fixture Opta xG/xA (element-summary history). NULL when FPL
    # did not supply it (backfilled seasons). Read by
    # data/ingestors/xg_fallback.py for gameweeks Understat never delivered.
    expected_goals: Mapped[float | None] = mapped_column(Float, nullable=True)
    expected_assists: Mapped[float | None] = mapped_column(Float, nullable=True)

    # FPL's own per-fixture defensive counts (2025-26 onward) -- the numbers
    # the DefCon award is scored on. NULL when FPL did not supply them.
    tackles: Mapped[int | None] = mapped_column(Integer, nullable=True)
    clearances_blocks_interceptions: Mapped[int | None] = mapped_column(
        Integer, nullable=True
    )
    recoveries: Mapped[int | None] = mapped_column(Integer, nullable=True)
    defensive_contribution: Mapped[int | None] = mapped_column(Integer, nullable=True)

    # FPL's per-fixture penalty counts (2026-12-19). NULL when FPL did not
    # supply them. Missed penalties floor the attempt count Opta npxG needs
    # (projection/assemble.py::load_penalty_attempts), and saved penalties
    # fill the BPS re-score, where FBref's free tables carry none.
    penalties_missed: Mapped[int | None] = mapped_column(Integer, nullable=True)
    penalties_saved: Mapped[int | None] = mapped_column(Integer, nullable=True)

    player: Mapped["Player"] = relationship("Player", back_populates="gw_stats")


class TeamSeasonStrength(Base):
    """Per-season FPL team strengths (teams change every season). Keyed by
    (season, team_id) where team_id is that season's FPL id — read alongside
    PlayerGameweekStats.team_id_season / opponent_team_id for point-in-time FDR
    (Phase-1 T3b). Avoids making the FK'd `teams` table season-aware."""

    __tablename__ = "team_season_strength"
    __table_args__ = (
        UniqueConstraint("season", "team_id", name="uq_team_season_strength"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    season: Mapped[str] = mapped_column(String(7), nullable=False)
    team_id: Mapped[int] = mapped_column(Integer, nullable=False)
    code: Mapped[int | None] = mapped_column(Integer, nullable=True)
    strength_overall_home: Mapped[int] = mapped_column(Integer, default=1200)
    strength_overall_away: Mapped[int] = mapped_column(Integer, default=1200)
    strength_attack_home: Mapped[int] = mapped_column(Integer, default=1200)
    strength_attack_away: Mapped[int] = mapped_column(Integer, default=1200)
    strength_defence_home: Mapped[int] = mapped_column(Integer, default=1200)
    strength_defence_away: Mapped[int] = mapped_column(Integer, default=1200)


class PlayerStateSnapshot(Base):
    """Point-in-time snapshot of a player's dynamic FPL attributes.

    Append-only: one row per capture (daily + pre-deadline). Never UPDATE.
    Feature reads take the latest row with ``snapshot_ts < deadline(gw)``, which
    is what kills the v1 backtest leakage (plan §1/§3.1). The mutable ``players``
    table stays for current-state convenience, but this is the source of truth
    for any leakage-free training/backtest read.
    """

    __tablename__ = "player_state_snapshots"
    __table_args__ = (
        UniqueConstraint("player_id", "snapshot_ts", name="uq_player_snapshot"),
        Index("ix_player_state_snapshot_ts", "snapshot_ts"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    player_id: Mapped[int] = mapped_column(Integer, ForeignKey("players.id"), nullable=False)
    snapshot_ts: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    season: Mapped[str] = mapped_column(String(7), nullable=False)
    gameweek_context: Mapped[int | None] = mapped_column(Integer, nullable=True)

    now_cost: Mapped[float] = mapped_column(Float, default=0.0)  # £m
    status: Mapped[str] = mapped_column(String(1), default="a")
    chance_of_playing_this_round: Mapped[int | None] = mapped_column(Integer, nullable=True)
    chance_of_playing_next_round: Mapped[int | None] = mapped_column(Integer, nullable=True)

    selected_by_percent: Mapped[float] = mapped_column(Float, default=0.0)
    form: Mapped[float] = mapped_column(Float, default=0.0)
    ict_index: Mapped[float] = mapped_column(Float, default=0.0)
    influence: Mapped[float] = mapped_column(Float, default=0.0)
    creativity: Mapped[float] = mapped_column(Float, default=0.0)
    threat: Mapped[float] = mapped_column(Float, default=0.0)

    news: Mapped[str] = mapped_column(String, default="")
    news_added: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    transfers_in_event: Mapped[int] = mapped_column(Integer, default=0)
    transfers_out_event: Mapped[int] = mapped_column(Integer, default=0)


class PlayerXGStats(Base):
    __tablename__ = "player_xg_stats"
    __table_args__ = (UniqueConstraint("player_id", "gameweek", "season", name="uq_player_xg_gw"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    player_id: Mapped[int] = mapped_column(Integer, ForeignKey("players.id"), nullable=False)
    gameweek: Mapped[int] = mapped_column(Integer, nullable=False)
    season: Mapped[str] = mapped_column(String(7), nullable=False)

    xg: Mapped[float] = mapped_column(Float, default=0.0)
    xa: Mapped[float] = mapped_column(Float, default=0.0)
    xgi: Mapped[float] = mapped_column(Float, default=0.0)
    npxg: Mapped[float] = mapped_column(Float, default=0.0)
    shots: Mapped[int] = mapped_column(Integer, default=0)
    key_passes: Mapped[int] = mapped_column(Integer, default=0)
    # Who supplied xg/xa/npxg: 'understat', 'fbref', or 'fpl_fallback' (rescaled
    # FPL xG for a gameweek Understat never delivered). NULL = written before
    # the column existed (2026-11-20), i.e. Understat or FBref.
    source: Mapped[str | None] = mapped_column(String(16), nullable=True)

    player: Mapped["Player"] = relationship("Player", back_populates="xg_stats")


class PlayerMatchEvents(Base):
    """Per-player-per-match raw event counts (Opta/FBref-derived) — the input
    to the 26/27 BPS simulator (plan §3.3-3.4 / T5b).

    Grain is one match, NOT one gameweek: bonus is awarded per fixture, so a
    DGW player has two rows (one per ``game_id``). Source-agnostic — the FBref
    adapter (``data/ingestors/fbref.py``) is one writer, but the columns are
    exactly the metrics ``projection.bps_sim`` reads, so recompute needs no
    JOINs. Metrics a provider cannot supply (e.g. FBref lacks Opta big-chances)
    are left 0; that gap is the documented tolerance of the sanity harness.
    """

    __tablename__ = "player_match_events"
    __table_args__ = (
        UniqueConstraint("player_id", "season", "game_id", name="uq_match_events"),
        Index("ix_match_events_season_gw", "season", "gameweek"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    player_id: Mapped[int] = mapped_column(Integer, ForeignKey("players.id"), nullable=False)
    season: Mapped[str] = mapped_column(String(7), nullable=False)
    gameweek: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # Stable per-match identifier (FBref match id, or synthesised season+gw+teams).
    game_id: Mapped[str] = mapped_column(String, nullable=False)
    position: Mapped[str] = mapped_column(String(3), default="MID")
    source: Mapped[str] = mapped_column(String, default="fbref")

    minutes: Mapped[int] = mapped_column(Integer, default=0)
    goals: Mapped[int] = mapped_column(Integer, default=0)
    winning_goals: Mapped[int] = mapped_column(Integer, default=0)
    assists: Mapped[int] = mapped_column(Integer, default=0)
    clean_sheet: Mapped[int] = mapped_column(Integer, default=0)

    # Attacking contribution
    big_chances_created: Mapped[int] = mapped_column(Integer, default=0)
    key_passes: Mapped[int] = mapped_column(Integer, default=0)
    open_play_crosses: Mapped[int] = mapped_column(Integer, default=0)
    dribbles: Mapped[int] = mapped_column(Integer, default=0)

    # Goalkeeping
    saves: Mapped[int] = mapped_column(Integer, default=0)
    saves_in_box: Mapped[int] = mapped_column(Integer, default=0)
    big_chances_saved: Mapped[int] = mapped_column(Integer, default=0)
    penalties_saved: Mapped[int] = mapped_column(Integer, default=0)

    # Defensive actions
    tackles: Mapped[int] = mapped_column(Integer, default=0)
    clearances: Mapped[int] = mapped_column(Integer, default=0)
    blocks: Mapped[int] = mapped_column(Integer, default=0)
    interceptions: Mapped[int] = mapped_column(Integer, default=0)
    recoveries: Mapped[int] = mapped_column(Integer, default=0)

    # Passing accuracy
    passes: Mapped[int] = mapped_column(Integer, default=0)
    pass_completion_pct: Mapped[float] = mapped_column(Float, default=0.0)

    # Negative
    being_tackled: Mapped[int] = mapped_column(Integer, default=0)
    penalties_conceded: Mapped[int] = mapped_column(Integer, default=0)
    penalties_missed: Mapped[int] = mapped_column(Integer, default=0)
    # FBref's PKatt. NULL on rows scraped before the column existed, so
    # "not recorded" never reads as "took none". Opta npxG needs it.
    penalties_attempted: Mapped[int | None] = mapped_column(Integer, nullable=True)
    yellow_cards: Mapped[int] = mapped_column(Integer, default=0)
    red_cards: Mapped[int] = mapped_column(Integer, default=0)
    own_goals: Mapped[int] = mapped_column(Integer, default=0)
    big_chances_missed: Mapped[int] = mapped_column(Integer, default=0)
    errors_leading_to_goal: Mapped[int] = mapped_column(Integer, default=0)
    errors_leading_to_shot: Mapped[int] = mapped_column(Integer, default=0)
    fouls: Mapped[int] = mapped_column(Integer, default=0)
    offsides: Mapped[int] = mapped_column(Integer, default=0)
    shots_off_target: Mapped[int] = mapped_column(Integer, default=0)


class RecomputedBonus(Base):
    """Historical bonus re-derived under the 26/27 BPS rules (plan §3.4 / T5b).

    One row per (player, match). ``bps_2627``/``bonus_2627`` are the simulator's
    output over ``player_match_events`` using the current ``BPS_WEIGHTS``; Phase 2
    reads these instead of the as-played ``PlayerGameweekStats.bonus`` so that
    training targets reflect the rules the bot will actually play under.
    """

    __tablename__ = "recomputed_bonus"
    __table_args__ = (
        UniqueConstraint("player_id", "season", "game_id", name="uq_recomputed_bonus"),
        Index("ix_recomputed_bonus_season_gw", "season", "gameweek"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    player_id: Mapped[int] = mapped_column(Integer, ForeignKey("players.id"), nullable=False)
    season: Mapped[str] = mapped_column(String(7), nullable=False)
    gameweek: Mapped[int | None] = mapped_column(Integer, nullable=True)
    game_id: Mapped[str] = mapped_column(String, nullable=False)
    bps_2627: Mapped[int] = mapped_column(Integer, default=0)
    bonus_2627: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class FixtureOdds(Base):
    """Live odds for a (current-season) fixture. APPEND-ONLY: one row per fetch,
    keyed ``(fixture_id, fetched_at)`` — never UPDATE (Phase-1 finding L4). The
    leakage-free read (``features.load_live_odds_asof``) takes the latest row
    with ``fetched_at <= deadline(season, gw)``. Historical closing odds live in
    ``HistoricalFixtureOdds`` instead (past seasons have no ``fixtures`` rows)."""

    __tablename__ = "fixture_odds"
    __table_args__ = (
        UniqueConstraint("fixture_id", "fetched_at", name="uq_fixture_odds_asof"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    fixture_id: Mapped[int] = mapped_column(Integer, ForeignKey("fixtures.id"), nullable=False)
    home_win_prob: Mapped[float] = mapped_column(Float, default=0.0)
    draw_prob: Mapped[float] = mapped_column(Float, default=0.0)
    away_win_prob: Mapped[float] = mapped_column(Float, default=0.0)
    over25_prob: Mapped[float] = mapped_column(Float, default=0.0)
    # Nullable (real bug found 2026-07-28): MARKETS never requests a BTTS
    # market, so there is no real value to store. NULL means "we don't know"
    # and lets the downstream COALESCE(..., 0.5)/.fillna(0.5) reads treat it
    # as unknown; a hardcoded 0.0 silently fed those same reads a fake
    # "BTTS never happens" signal because they only fall back on NULL/NaN.
    btts_prob: Mapped[float | None] = mapped_column(Float, nullable=True, default=None)
    home_cs_prob: Mapped[float] = mapped_column(Float, default=0.0)
    away_cs_prob: Mapped[float] = mapped_column(Float, default=0.0)
    fetched_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    fixture: Mapped["Fixture"] = relationship("Fixture", back_populates="odds")


class HistoricalFixtureOdds(Base):
    """Closing pre-match odds for a past-season fixture (plan T6).

    Season-keyed rather than FK'd to ``fixtures`` — past seasons have no fixture
    rows (same reason T3b keyed FDR off the stat row). Read via the point-in-time
    context on ``player_gw_stats`` (``team_id_season``/``opponent_team_id``/
    ``was_home``). ``fetched_at`` is stamped ``deadline(season, gw) − ε`` (NOT
    kickoff − ε, per finding C2) so the as-of ``< deadline`` filter keeps it."""

    __tablename__ = "historical_fixture_odds"
    __table_args__ = (
        UniqueConstraint(
            "season", "gameweek", "home_team_id", "away_team_id",
            name="uq_hist_odds",
        ),
        Index("ix_hist_odds_season_gw", "season", "gameweek"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    season: Mapped[str] = mapped_column(String(7), nullable=False)
    gameweek: Mapped[int] = mapped_column(Integer, nullable=False)
    # That season's FPL team ids (match player_gw_stats.team_id_season).
    home_team_id: Mapped[int] = mapped_column(Integer, nullable=False)
    away_team_id: Mapped[int] = mapped_column(Integer, nullable=False)

    home_win_prob: Mapped[float] = mapped_column(Float, default=0.0)
    draw_prob: Mapped[float] = mapped_column(Float, default=0.0)
    away_win_prob: Mapped[float] = mapped_column(Float, default=0.0)
    over25_prob: Mapped[float] = mapped_column(Float, default=0.0)
    btts_prob: Mapped[float] = mapped_column(Float, default=0.0)
    home_cs_prob: Mapped[float] = mapped_column(Float, default=0.0)
    away_cs_prob: Mapped[float] = mapped_column(Float, default=0.0)
    fetched_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    # Where the prices came from. football-data.co.uk rows are CLOSING lines
    # struck at kickoff, which is after the deadline they are stamped with --
    # so they are not knowable at the deadline. Nullable because rows written
    # before this column existed are unlabelled, not known to be live.
    source: Mapped[str | None] = mapped_column(String, nullable=True)


class PlayerProjection(Base):
    __tablename__ = "player_projections"
    __table_args__ = (
        UniqueConstraint("player_id", "gameweek", "created_at", name="uq_projection"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    player_id: Mapped[int] = mapped_column(Integer, ForeignKey("players.id"), nullable=False)
    gameweek: Mapped[int] = mapped_column(Integer, nullable=False)
    # xpts kept as the back-compatible alias of xpts_mean during the Phase-2
    # migration; xpts_mean/xpts_var are the distributional contract (P0), summed
    # from the component Monte-Carlo draws in projection_samples (P10).
    xpts: Mapped[float] = mapped_column(Float, default=0.0)
    xpts_mean: Mapped[float] = mapped_column(Float, default=0.0)
    xpts_var: Mapped[float] = mapped_column(Float, default=0.0)
    start_probability: Mapped[float] = mapped_column(Float, default=0.0)
    # P(0 minutes) -- the real FPL autosub trigger, distinct from
    # 1 - start_probability (which also counts a 1-59 minute cameo as a
    # "blank" even though it does not promote a bench player). Added
    # 2026-09-22 alongside optimiser/bench_weights.py's switch to pricing
    # bench slots off this instead of the P(60+)-derived approximation.
    blank_probability: Mapped[float] = mapped_column(Float, default=0.0)
    cs_probability: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    player: Mapped["Player"] = relationship("Player", back_populates="projections")


class ProjectionSample(Base):
    """One Monte-Carlo draw of a player's GW xPts (Phase-2 P0 output contract;
    populated by the joint sampler in P10). ``scenario_id`` is shared across all
    players drawn in the SAME scenario, so teammate covariance is recoverable
    (P-COV) — the reason samples are stored rather than just mean/var."""

    __tablename__ = "projection_samples"
    # No uniqueness constraint (2026-12-19): the old one on (player, gw, season,
    # scenario, created_at) was a 1 GB index enforcing what one write per run
    # already guarantees. Only the latest run per (season, gameweek) is ever
    # read, and data.migrations.prune_superseded_projection_samples deletes the
    # rest after every write -- this index serves both the readers and that prune.
    __table_args__ = (
        Index("ix_projection_sample_gw_run", "season", "gameweek", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    player_id: Mapped[int] = mapped_column(Integer, ForeignKey("players.id"), nullable=False)
    gameweek: Mapped[int] = mapped_column(Integer, nullable=False)
    season: Mapped[str] = mapped_column(String(7), default="")
    scenario_id: Mapped[int] = mapped_column(Integer, nullable=False)
    xpts: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class OwnershipSnapshot(Base):
    """Effective ownership (P3-2, v2-build-plan §3.2) — feeds the rank-aware
    objective's differential-value term (§5): ``your_pts - EO*field_pts``,
    where the "field" that actually matters for rank is the top-10k, not the
    whole 11M+ player base a casual manager competes against.

    ``overall_selected_pct`` is real (FPL bootstrap-static's
    ``selected_by_percent``, already ingested elsewhere — duplicated here so
    one snapshot row carries the full picture for a given ``snapshot_ts``).
    ``top10k_selected_pct``/``captaincy_pct_top10k`` come from sampling the
    "Overall" classic league (id 314) standings + a sample of those
    managers' picks for the gameweek — real but a SAMPLE, not the true
    population value (the plan's own §3.2 wording: "aggregating a top-10k
    mini-league sample"). ``captaincy_pct_overall`` has no free population-
    wide source (would need sampling all ~11M managers) — left nullable,
    NOT populated by the current ingestor; a documented gap, not silently 0.

    UNVERIFIED AGAINST LIVE DATA as of authoring (2026-07-26): the 2026-27
    season has zero played gameweeks, so the "Overall" league has zero
    ranked entries and the sampling endpoints return empty — this schema
    and its ingestor are built against the well-documented, stable shape of
    FPL's public (undocumented but widely relied-upon) API, not verified
    against a real populated response. Re-verify at GW1.
    """

    __tablename__ = "ownership_snapshots"
    __table_args__ = (
        UniqueConstraint("player_id", "snapshot_ts", name="uq_ownership_snapshot"),
        Index("ix_ownership_snapshot_ts", "snapshot_ts"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    player_id: Mapped[int] = mapped_column(Integer, ForeignKey("players.id"), nullable=False)
    snapshot_ts: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    overall_selected_pct: Mapped[float] = mapped_column(Float, default=0.0)
    top10k_selected_pct: Mapped[float] = mapped_column(Float, default=0.0)
    captaincy_pct_overall: Mapped[float | None] = mapped_column(Float, nullable=True)
    captaincy_pct_top10k: Mapped[float] = mapped_column(Float, default=0.0)
    sample_size: Mapped[int] = mapped_column(Integer, default=0)


class PlayerSetPieceRole(Base):
    __tablename__ = "player_setpiece_roles"
    __table_args__ = (UniqueConstraint("player_id", "season", name="uq_setpiece_player_season"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    player_id: Mapped[int] = mapped_column(Integer, ForeignKey("players.id"), nullable=False)
    season: Mapped[str] = mapped_column(String(7), nullable=False)
    is_penalty_taker: Mapped[bool] = mapped_column(Boolean, default=False)
    penalty_xg_per_game: Mapped[float] = mapped_column(Float, default=0.0)
    is_set_piece_taker: Mapped[bool] = mapped_column(Boolean, default=False)
    key_passes_per_game: Mapped[float] = mapped_column(Float, default=0.0)
    # Depth-chart position within the team, 1 = primary (2026-08-16). A
    # published taker list carries ORDER, which is the part that actually
    # matters -- the first-choice penalty taker is worth several times the
    # third-choice one, and a boolean cannot express that. NULL means "not on
    # this duty". Inferring order from prior-season attempt share was the
    # original plan; a published list is both more accurate and survives the
    # summer transfer window, which attempt share does not.
    penalty_order: Mapped[int | None] = mapped_column(Integer, nullable=True)
    freekick_order: Mapped[int | None] = mapped_column(Integer, nullable=True)
    corner_order: Mapped[int | None] = mapped_column(Integer, nullable=True)
    source: Mapped[str] = mapped_column(String, default="")
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class PriorLeagueStats(Base):
    """Prior-season per-90 attacking rates from a non-PL league (FBref season
    stats) — the raw input to P11's cold-start prior for players new to the PL
    (foreign signings + promoted-team players). Keyed by (player_name, team,
    league, season): these players have no PL `code` until P11's identity step
    matches them to an FPL entry (`code` is filled in then). Rates are stored
    already normalised per-90; league-strength translation to PL-equivalent is
    applied downstream (P11), not here."""

    __tablename__ = "prior_league_stats"
    __table_args__ = (
        UniqueConstraint("player_name", "team", "league", "season", name="uq_prior_league"),
        Index("ix_prior_league_season", "league", "season"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    player_name: Mapped[str] = mapped_column(String, nullable=False)
    team: Mapped[str] = mapped_column(String, default="")
    league: Mapped[str] = mapped_column(String, nullable=False)   # e.g. "ENG-Championship"
    season: Mapped[str] = mapped_column(String(7), nullable=False)
    position: Mapped[str] = mapped_column(String(8), default="")
    # matched FPL identity, filled by P11 (null until then)
    code: Mapped[int | None] = mapped_column(Integer, nullable=True)

    minutes: Mapped[int] = mapped_column(Integer, default=0)
    matches: Mapped[int] = mapped_column(Integer, default=0)
    goals90: Mapped[float] = mapped_column(Float, default=0.0)
    assists90: Mapped[float] = mapped_column(Float, default=0.0)
    # Non-penalty goals per 90 (FBref "G-PK"). Added 2026-08-17: npxg90 has
    # never been populated -- FBref's season-standard table carries no Expected
    # column group for any scraped league -- so the cold start fell back to
    # goals90, which INCLUDES penalties. That both overstates a prior-league
    # penalty taker and is why the tier is excluded from the cold-start penalty
    # bonus (its goals already contain penalties, unattributably). npg90 is the
    # same quantity the in-season engine works in, and it IS in the scraped
    # table -- it was simply never read.
    npg90: Mapped[float] = mapped_column(Float, default=0.0)
    npxg90: Mapped[float] = mapped_column(Float, default=0.0)
    xa90: Mapped[float] = mapped_column(Float, default=0.0)
    # Never written by any code path -- compute_per90 does not produce it and
    # soccerdata's player-season API has no goal_shot_creation stat type.
    sca90: Mapped[float] = mapped_column(Float, default=0.0)


class DecisionLog(Base):
    __tablename__ = "decision_log"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    gameweek: Mapped[int] = mapped_column(Integer, nullable=False)
    decision_type: Mapped[str] = mapped_column(String, nullable=False)
    details: Mapped[str] = mapped_column(String, nullable=False)
    projected_gain: Mapped[float] = mapped_column(Float, default=0.0)
    actual_outcome: Mapped[float | None] = mapped_column(Float, nullable=True)
    dry_run: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    # The run that wrote this row (see RunManifest). NULL for rows written
    # before manifests existed.
    manifest_id: Mapped[int | None] = mapped_column(Integer, nullable=True)


class SimManager(Base):
    """A simulated "shadow" manager persona (plan/simulation-engine-v1.md):
    never submitted to the real FPL app, run purely to compare risk
    postures against the real squad and each other post-season. Generated
    once per season with a fixed seed and persisted -- a given persona's
    parameters never change mid-season."""

    __tablename__ = "sim_managers"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    season: Mapped[str] = mapped_column(String(7), nullable=False)
    label: Mapped[str] = mapped_column(String, nullable=False)
    # Continuous risk posture in [-1.0, 1.0], superseding the old 3-way
    # "safe"/"balanced"/"aggressive" string switch (plan/risk-aware-cold-
    # start-v1.md, 2026-07-31) -- see optimiser/scoring.py.
    risk_level: Mapped[float] = mapped_column(Float, nullable=False)
    max_ownership_differential: Mapped[float] = mapped_column(Float, nullable=False)
    chip_aggressiveness: Mapped[float] = mapped_column(Float, nullable=False)
    # P2.4 (2026-08-16): the knobs the cohort actually exists to test.
    # Before this the sweep varied risk_level, max_ownership_differential
    # (completely inert -- no call site passes ownership, and the table is
    # empty) and chip_aggressiveness, while every genuinely untuned,
    # load-bearing parameter was pinned to the real bot's value across all
    # 100 personas. A season is one experiment; it should be spent on the
    # parameters actually in question.
    transfer_switching_cost: Mapped[float] = mapped_column(Float, nullable=False, default=1.5)
    ft_terminal_value: Mapped[float] = mapped_column(Float, nullable=False, default=2.0)
    bench_value_weight: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)
    transfer_planning_horizon_gws: Mapped[int] = mapped_column(Integer, nullable=False, default=3)
    mu_baseline: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    # Which axis this persona varies ("baseline" for the all-defaults
    # control). Makes the post-season analysis a group-by rather than an
    # archaeology exercise.
    swept_axis: Mapped[str] = mapped_column(String, nullable=False, default="baseline")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class SimDecisionLog(Base):
    """Exact mirror of ``DecisionLog``'s shape, scoped to one ``SimManager``
    -- lets every existing decision_log-shaped query (chips_used_this_season,
    the dashboard's Decision History queries) work unmodified against sim
    data by simply pointing it at this table instead."""

    __tablename__ = "sim_decision_log"
    __table_args__ = (
        Index("ix_sim_decision_log_manager_gw", "sim_manager_id", "gameweek"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    sim_manager_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("sim_managers.id"), nullable=False
    )
    gameweek: Mapped[int] = mapped_column(Integer, nullable=False)
    decision_type: Mapped[str] = mapped_column(String, nullable=False)
    details: Mapped[str] = mapped_column(String, nullable=False)
    projected_gain: Mapped[float] = mapped_column(Float, default=0.0)
    actual_outcome: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    manifest_id: Mapped[int | None] = mapped_column(Integer, nullable=True)


class ChipComparisonLog(Base):
    """What the horizon-total comparison said, every run (2026-09-02).

    Read by nothing in the decision path. It exists so "the cohort agrees"
    is a measurable claim rather than a vibe: how often the legacy gate and
    the corrected comparison diverge, and when they do, which scored better.

    ``sim_manager_id`` is NULL for the real bot.
    """

    __tablename__ = "chip_comparison_log"
    # ``created_at`` is deliberately part of the key, following `Projection`,
    # `OwnershipSnapshot` and `FixtureOdds`. Re-running a gameweek is normal,
    # and if the re-run flips the verdict that flip IS the measurement -- an
    # upsert on (season, gameweek, sim_manager_id, option) would silently
    # delete it. What the key buys instead is that one RUN cannot write the
    # same option twice. Readers must therefore filter to the latest
    # ``created_at`` per (season, gameweek, sim_manager_id); without that,
    # counting how often live and shadow diverge double-counts every re-run.
    #
    # It does NOT enforce for the real bot's own rows (2026-09-02). SQLite
    # treats NULLs as distinct for uniqueness purposes, and ``sim_manager_id``
    # is NULL for the real bot -- so no two of its rows ever collide on this
    # key, whatever else they share. Nobody should mistake this for protection
    # the live path has. It is left as written rather than reworked: with
    # ``created_at`` at microsecond resolution the constraint rejects nothing
    # but a byte-identical re-insert anyway, and within one run each option is
    # written at most once by construction. The real defence against
    # double-counting is the read-side filter to the latest ``created_at``
    # described above, for whenever something actually queries this table.
    __table_args__ = (
        UniqueConstraint(
            "season", "gameweek", "sim_manager_id", "option", "created_at",
            name="uq_chip_comparison",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    season: Mapped[str] = mapped_column(String(7), nullable=False)
    gameweek: Mapped[int] = mapped_column(Integer, nullable=False)
    sim_manager_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("sim_managers.id"), nullable=True
    )
    option: Mapped[str] = mapped_column(String(16), nullable=False)  # none|free_hit|wildcard
    horizon_xpts: Mapped[float] = mapped_column(Float, nullable=False)
    detail: Mapped[str] = mapped_column(String, nullable=False, default="")
    # What the live path actually did, and what the comparison WOULD have
    # done. Both stored so divergence is a query rather than a reconstruction.
    chosen_live: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    chosen_shadow: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class ChipUsage(Base):
    """Chips the real FPL entry has ACTUALLY played, straight from
    ``/entry/{id}/history/``.

    ``decision_log`` records what the bot RECOMMENDED, which is a different
    fact. This engine has no submission path (removed 2026-08-18): a human
    reads the team sheet and enters it, and may decline. Every heuristic in
    ``optimiser.chips.chips_used_this_season`` -- the de-duplication
    (2026-08-16), the supersede-by-newer-lineup rule (2026-08-28), the
    ignore-a-chip-recorded-against-the-gameweek-being-decided rule
    (2026-09-02) -- exists to reconstruct from recommendations something FPL
    publishes directly. This table is that fact, and the inference is kept
    only for the paths that have no real entry to ask about: the backtest and
    the shadow personas.
    """

    __tablename__ = "chip_usage"
    __table_args__ = (
        UniqueConstraint(
            "season", "entry_id", "chip", "gameweek", name="uq_chip_usage"
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    season: Mapped[str] = mapped_column(String(7), nullable=False)
    entry_id: Mapped[int] = mapped_column(Integer, nullable=False)
    # FPL's own name: wildcard | freehit | bboost | 3xc. Matches optimiser.chips.Chip.
    chip: Mapped[str] = mapped_column(String(16), nullable=False)
    gameweek: Mapped[int] = mapped_column(Integer, nullable=False)
    played_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    synced_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class ChipUsageSync(Base):
    """"We asked FPL about this entry, and this is when."

    Separate from ``ChipUsage`` because an EMPTY chip list is a real and
    informative answer -- "nothing played yet" -- and is indistinguishable
    from "never asked" if the only evidence is a row count. That distinction
    is the entire point of the table: if the bot recommends a chip and the
    operator declines it, and it is the season's only chip event, then ground
    truth is legitimately empty, and a fallback keyed on emptiness would read
    the recommendation log and report the declined chip as played -- spending
    it for the rest of the half.
    """

    __tablename__ = "chip_usage_sync"
    __table_args__ = (
        UniqueConstraint("season", "entry_id", name="uq_chip_usage_sync"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    season: Mapped[str] = mapped_column(String(7), nullable=False)
    entry_id: Mapped[int] = mapped_column(Integer, nullable=False)
    chips_seen: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    synced_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class EntryGameweek(Base):
    """What the entry ACTUALLY did each gameweek, from the same
    ``/entry/{id}/history/`` payload as ``ChipUsage``.

    Exists for the free-transfer count, which nothing publishes directly: FPL
    states it only on the authenticated transfers page. It is exactly
    reconstructible from this table though, because everyone starts Gameweek 2
    with one free transfer (Gameweek 1's transfers are unlimited and free) and
    ``optimiser.transfers.roll_forward_free_transfers`` is deterministic from
    there -- see ``free_transfers_this_gameweek``.

    Reconstructing it from ``decision_log`` instead is the mistake
    ``ChipUsage`` was created to stop: the log records what the bot ADVISED,
    and an operator who declines a transfer, or makes one of their own, leaves
    the stored allowance wrong for the rest of the season.

    Unlike ``ChipUsage`` this needs no sync marker. An empty chip list is a
    real answer ("nothing played yet") and so is indistinguishable from never
    having asked; an empty gameweek list is not, because an entry that has
    played a gameweek always has a row. No rows means either nobody asked or
    the season has not started, and both take the fallback.
    """

    __tablename__ = "entry_gameweek"
    __table_args__ = (
        UniqueConstraint("season", "entry_id", "gameweek", name="uq_entry_gameweek"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    season: Mapped[str] = mapped_column(String(7), nullable=False)
    entry_id: Mapped[int] = mapped_column(Integer, nullable=False)
    gameweek: Mapped[int] = mapped_column(Integer, nullable=False)
    # FPL reports 0 transfers in a Free Hit gameweek even though the squad was
    # rebuilt -- verified against entry 504618's GW3, where
    # `/entry/504618/transfers/` lists the moves and `event_transfers` is 0.
    # The reconstruction zeroes chip weeks explicitly anyway.
    transfers_made: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    # 4 x the number of transfers beyond the allowance, so it pins the
    # allowance exactly whenever a hit was taken. Used to CHECK the
    # reconstruction rather than to drive it.
    transfers_cost: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    points: Mapped[int | None] = mapped_column(Integer, nullable=True)
    synced_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class RunManifest(Base):
    """One row per decision, backtest or simulation batch: the code, the
    strategy configuration and the archived inputs that produced its results.

    Written before the run's results are recorded, and never updated. A
    result that cannot be matched to a manifest row was not produced by any
    run this database knows about. ``config_json`` is the full strategy
    configuration in force, so a parameter change is visible in the record
    rather than only in the code diff.
    """

    __tablename__ = "run_manifest"
    __table_args__ = (Index("ix_run_manifest_kind_created", "kind", "created_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    kind: Mapped[str] = mapped_column(String, nullable=False)  # decision | backtest | simulation
    season: Mapped[str] = mapped_column(String(7), nullable=False)
    gameweek: Mapped[int | None] = mapped_column(Integer, nullable=True)
    git_sha: Mapped[str | None] = mapped_column(String, nullable=True)
    git_dirty: Mapped[bool] = mapped_column(Boolean, default=False)
    config_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    config_json: Mapped[str] = mapped_column(String, nullable=False)
    seed: Mapped[int | None] = mapped_column(Integer, nullable=True)
    archive_path: Mapped[str | None] = mapped_column(String, nullable=True)
    output_path: Mapped[str | None] = mapped_column(String, nullable=True)
    notes: Mapped[str | None] = mapped_column(String, nullable=True)


class TeamStrengthSnapshot(Base):
    """Append-only team strengths, one row per team per ingest.

    ``team_season_strength`` is overwritten on every sync, so the values a
    past gameweek was decided on are lost. This table keeps them. Read it
    as-of a deadline, never as "latest". ``is_placeholder`` marks the zeroed
    strengths FPL publishes before it has rated a team: they are stored
    as-is, and flagged so no consumer mistakes them for data.
    """

    __tablename__ = "team_strength_snapshots"
    __table_args__ = (
        UniqueConstraint("season", "team_id", "snapshot_ts", name="uq_team_strength_snapshot"),
        Index("ix_team_strength_snapshot_ts", "season", "snapshot_ts"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    season: Mapped[str] = mapped_column(String(7), nullable=False)
    team_id: Mapped[int] = mapped_column(Integer, nullable=False)
    snapshot_ts: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    code: Mapped[int | None] = mapped_column(Integer, nullable=True)
    strength_overall_home: Mapped[int] = mapped_column(Integer, default=0)
    strength_overall_away: Mapped[int] = mapped_column(Integer, default=0)
    strength_attack_home: Mapped[int] = mapped_column(Integer, default=0)
    strength_attack_away: Mapped[int] = mapped_column(Integer, default=0)
    strength_defence_home: Mapped[int] = mapped_column(Integer, default=0)
    strength_defence_away: Mapped[int] = mapped_column(Integer, default=0)
    is_placeholder: Mapped[bool] = mapped_column(Boolean, default=False)


class PlayerSetPieceSnapshot(Base):
    """Append-only set-piece duty, one row per player per ingest.

    ``player_setpiece_roles`` holds one row per (player, season) and is
    updated in place, so the duty a past gameweek was decided on cannot be
    recovered from it. This table keeps every state FPL published, including
    the retirement of a duty (all orders NULL). Read as-of a deadline.
    """

    __tablename__ = "player_setpiece_snapshots"
    __table_args__ = (
        UniqueConstraint(
            "player_id", "season", "snapshot_ts", name="uq_setpiece_snapshot"
        ),
        Index("ix_setpiece_snapshot_ts", "season", "snapshot_ts"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    player_id: Mapped[int] = mapped_column(Integer, ForeignKey("players.id"), nullable=False)
    season: Mapped[str] = mapped_column(String(7), nullable=False)
    snapshot_ts: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    penalty_order: Mapped[int | None] = mapped_column(Integer, nullable=True)
    freekick_order: Mapped[int | None] = mapped_column(Integer, nullable=True)
    corner_order: Mapped[int | None] = mapped_column(Integer, nullable=True)
    is_penalty_taker: Mapped[bool] = mapped_column(Boolean, default=False)
    penalty_xg_per_game: Mapped[float] = mapped_column(Float, default=0.0)
    is_set_piece_taker: Mapped[bool] = mapped_column(Boolean, default=False)
    source: Mapped[str] = mapped_column(String, default="")
