"""Library-side schema migrations for databases that predate a constraint.

Split out of ``scripts/migrate_chip_comparison_unique.py`` (2026-09-02, Task
7d item 5). ``data/db.py::init_db`` is a library entry point with 12 call
sites across the repo, and it was importing ``migrate`` FROM ``scripts/`` --
which re-ran that module's own ``sys.path.insert(0, repo_root)`` line as a
side effect of every single ``init_db()`` call, purely so the script could
also be invoked directly as ``python scripts/migrate_....py``. A library
should not depend on a scripts directory for its own logic, and importing it
should not mutate global interpreter state (``sys.path``) just to make that
import work. ``migrate`` now lives here with no ``sys.path`` involvement at
all; ``scripts/migrate_chip_comparison_unique.py`` keeps working as a CLI by
importing it from here instead of defining it.
"""
from __future__ import annotations

import logging

from sqlalchemy import Engine, MetaData, bindparam, inspect, text
from sqlalchemy.schema import CreateTable

from data.models import ChipComparisonLog, Player, ProjectionSample, SimManager, Team

logger = logging.getLogger(__name__)

_TMP = "chip_comparison_log_new"


def _new_table_ddl(engine: Engine) -> str:
    """The CREATE TABLE the model itself implies, under a temporary name.

    Generated rather than hand-written so the rebuilt table cannot drift from
    ``ChipComparisonLog`` -- and so SQLAlchemy can reflect its constraint back,
    which is what makes the idempotency check below work.
    """
    metadata = MetaData()
    # The sim_managers table comes along only so the foreign key has something
    # to resolve against; it is never created here.
    SimManager.__table__.to_metadata(metadata)
    table = ChipComparisonLog.__table__.to_metadata(metadata, name=_TMP)
    return str(CreateTable(table).compile(engine))


def migrate(engine: Engine) -> bool:
    """Add ``uq_chip_comparison`` to ``chip_comparison_log`` if it's missing it.

    SQLite cannot add a constraint in place, so the table is rebuilt: create
    the new shape under a temporary name, copy every row across, drop the
    old, rename. Rows are preserved exactly -- re-running a gameweek and
    getting a different verdict is the measurement this table exists to
    capture, and collapsing those rows would destroy it.

    Idempotent: does nothing when the constraint is already present, or when
    the table does not exist yet (``init_db``'s own ``create_all`` will then
    create it with the constraint). Every caller passes its own ``engine``
    explicitly -- unlike the script this was split from, there is no implicit
    default here; resolving "which database" is a CLI/caller concern, not a
    library one.

    Returns True when the table was rebuilt, False when nothing was needed.
    """
    inspector = inspect(engine)
    if "chip_comparison_log" not in inspector.get_table_names():
        logger.info("chip_comparison_log does not exist yet; init_db will create it")
        return False
    names = {c["name"] for c in inspector.get_unique_constraints("chip_comparison_log")}
    if "uq_chip_comparison" in names:
        logger.info("uq_chip_comparison already present; nothing to do")
        return False

    columns = ", ".join(c.name for c in ChipComparisonLog.__table__.columns)
    with engine.begin() as conn:
        # Python's sqlite3 auto-commits DDL issued before the first DML, so an
        # interrupted earlier attempt can leave the temp table behind; without
        # this every later startup would fail on "already exists".
        conn.execute(text(f"DROP TABLE IF EXISTS {_TMP}"))
        conn.execute(text(_new_table_ddl(engine)))
        conn.execute(text(
            f"INSERT INTO {_TMP} ({columns}) SELECT {columns} FROM chip_comparison_log"
        ))
        conn.execute(text("DROP TABLE chip_comparison_log"))
        conn.execute(text(f"ALTER TABLE {_TMP} RENAME TO chip_comparison_log"))
    logger.info("chip_comparison_log rebuilt with uq_chip_comparison")
    return True


def rebuild_team_matches_on_code(engine: Engine) -> bool:
    """Move `team_matches` from `team_id` to `team_code` (2026-09-06).

    The table shipped keyed on teams.id, which is reassigned every season and
    covers only the current 20 clubs. Dropping is safe and deliberate: no
    backfill has run, so the table is empty, and preserving rows keyed on a
    column that means different clubs in different seasons would preserve the
    defect rather than the data.

    Idempotent: does nothing once the table already has `team_code`.
    """
    inspector = inspect(engine)
    if "team_matches" not in inspector.get_table_names():
        return False
    columns = {c["name"] for c in inspector.get_columns("team_matches")}
    if "team_code" in columns:
        return False
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE team_matches"))
    logger.info("team_matches dropped; create_all will rebuild it keyed on team_code")
    return True


def drop_player_press_signals(engine: Engine) -> bool:
    """Drop ``player_press_signals``, retired 2026-09-06.

    The Guardian press-conference layer was unwired from the weekly run in
    August 2026 (``scripts/run_agent.py``) and its one feature was already
    neutralised by ``_pin_degenerate``, so the table has been written by
    nothing and read by nothing since. ``create_all`` builds missing tables but
    never drops a retired one, so without this a database that ran the agent
    while the layer existed keeps a dead table indefinitely.

    Idempotent, and safe on a database that never had the table.
    Returns True when a table was actually dropped.
    """
    if "player_press_signals" not in inspect(engine).get_table_names():
        return False
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE player_press_signals"))
    logger.info("player_press_signals dropped (Guardian press layer retired)")
    return True


_SAMPLES_TMP = "projection_samples_new"


def prune_superseded_projection_samples(
    conn, season: str | None = None, gameweeks: list[int] | None = None,
    created_at=None,
) -> int:
    """Delete every ``projection_samples`` run that a later run has superseded
    for the same (season, gameweek). Returns the number of rows deleted.

    Every reader takes only the latest run per (season, gameweek)
    (``optimiser.captaincy.load_latest_samples``, ``optimiser.joint_risk``,
    ``scripts/site_export/payload.py``). Older draws were never read, and at
    about 68 MB per run they had grown to 97% of the database by GW16. What is
    kept for each gameweek is its last run, which in practice is the final
    pre-deadline projection, so past gameweeks can still be calibrated against
    what happened.

    ``conn`` is an open SQLAlchemy connection; the caller owns the transaction.

    The latest run per gameweek is computed once into a temp table, not as a
    correlated subquery: on a table without a (season, gameweek) index the
    subquery re-scans for every row, which on the 18M-row pre-migration table
    did not finish in ten minutes.

    The writer passes ``season``/``gameweeks``/``created_at`` (its own run),
    which turns this into one indexed DELETE of exactly the rows that run
    supersedes, with no full-table scan.
    """
    if season is not None and gameweeks and created_at is not None:
        stmt = text(
            "DELETE FROM projection_samples WHERE season = :s "
            "AND gameweek IN :gws AND created_at < :c"
        ).bindparams(bindparam("gws", expanding=True))
        result = conn.execute(
            stmt, {"s": season, "gws": [int(g) for g in gameweeks], "c": created_at},
        )
        return result.rowcount or 0
    conn.execute(text("DROP TABLE IF EXISTS temp._latest_sample_run"))
    conn.execute(text("""
        CREATE TEMP TABLE _latest_sample_run AS
        SELECT season, gameweek, MAX(created_at) AS created_at
        FROM projection_samples GROUP BY season, gameweek
    """))
    result = conn.execute(text("""
        DELETE FROM projection_samples
        WHERE created_at < (
            SELECT l.created_at FROM temp._latest_sample_run AS l
            WHERE l.season = projection_samples.season
              AND l.gameweek = projection_samples.gameweek
        )
    """))
    conn.execute(text("DROP TABLE temp._latest_sample_run"))
    return result.rowcount or 0


def rebuild_projection_samples_slim(engine: Engine) -> bool:
    """Drop ``uq_projection_sample`` from a database created before 2026-12-19.

    SQLite cannot drop a table constraint in place, so the table is pruned to
    the latest run per (season, gameweek) first (otherwise the copy would move
    gigabytes of unread draws), then rebuilt from the model's own DDL, and its
    index recreated.

    The freed pages only return to the filesystem after a ``VACUUM``, which is
    deliberately not done here: it rewrites the whole file and needs as much
    free disk again, which is not something to do silently on every startup.

    Idempotent: does nothing when the constraint is already gone, or when the
    table does not exist (``create_all`` then builds the slim shape directly).
    Returns True when the table was rebuilt.
    """
    inspector = inspect(engine)
    if "projection_samples" not in inspector.get_table_names():
        return False
    names = {c["name"] for c in inspector.get_unique_constraints("projection_samples")}
    if "uq_projection_sample" not in names:
        return False

    metadata = MetaData()
    # Only so the foreign key resolves when compiling the DDL; never created.
    Team.__table__.to_metadata(metadata)
    Player.__table__.to_metadata(metadata)
    tmp = ProjectionSample.__table__.to_metadata(metadata, name=_SAMPLES_TMP)
    ddl = str(CreateTable(tmp).compile(engine))
    columns = ", ".join(c.name for c in ProjectionSample.__table__.columns)

    select_cols = ", ".join(f"p.{c.name}" for c in ProjectionSample.__table__.columns)
    with engine.begin() as conn:
        total = conn.execute(text("SELECT COUNT(*) FROM projection_samples")).scalar() or 0
        # See migrate(): a leftover from an interrupted attempt must not wedge
        # every later startup.
        conn.execute(text(f"DROP TABLE IF EXISTS {_SAMPLES_TMP}"))
        conn.execute(text(ddl))
        # Copy only the latest run per (season, gameweek): far cheaper than
        # deleting the superseded majority first and then copying the rest.
        conn.execute(text(f"""
            INSERT INTO {_SAMPLES_TMP} ({columns})
            SELECT {select_cols}
            FROM projection_samples AS p
            JOIN (
                SELECT season, gameweek, MAX(created_at) AS created_at
                FROM projection_samples GROUP BY season, gameweek
            ) AS l
              ON l.season = p.season AND l.gameweek = p.gameweek
             AND l.created_at = p.created_at
        """))
        kept = conn.execute(text(f"SELECT COUNT(*) FROM {_SAMPLES_TMP}")).scalar() or 0
        pruned = total - kept
        conn.execute(text("DROP TABLE projection_samples"))
        conn.execute(text(f"ALTER TABLE {_SAMPLES_TMP} RENAME TO projection_samples"))
        for index in ProjectionSample.__table__.indexes:
            index.create(conn, checkfirst=True)
    logger.info(
        "projection_samples rebuilt without uq_projection_sample "
        "(%s superseded rows pruned first); run VACUUM to reclaim the space",
        pruned,
    )
    return True
