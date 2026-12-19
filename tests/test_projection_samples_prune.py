"""projection_samples keeps only the latest run per (season, gameweek)
(2026-12-19), and an old-shape table is migrated off its uniqueness index."""

from __future__ import annotations

from datetime import datetime, timedelta

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import sessionmaker

from data.migrations import (
    prune_superseded_projection_samples,
    rebuild_projection_samples_slim,
)
from data.models import Base
from projection import assemble

T0 = datetime(2026, 12, 1, 12, 0, 0)


def _rows(conn, created_at, gameweeks, season="2026-27", players=(1, 2)):
    for gw in gameweeks:
        for pid in players:
            for sid in range(3):
                conn.execute(
                    text(
                        "INSERT INTO projection_samples "
                        "(player_id, gameweek, season, scenario_id, xpts, created_at) "
                        "VALUES (:p, :g, :s, :i, 1.0, :c)"
                    ),
                    {"p": pid, "g": gw, "s": season, "i": sid, "c": created_at},
                )


def _runs(conn):
    return conn.execute(text(
        "SELECT season, gameweek, created_at, COUNT(*) FROM projection_samples "
        "GROUP BY season, gameweek, created_at ORDER BY season, gameweek, created_at"
    )).fetchall()


def test_prune_keeps_latest_run_per_gameweek(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'p.db'}")
    Base.metadata.create_all(engine)
    old, new = T0, T0 + timedelta(days=7)
    with engine.begin() as conn:
        _rows(conn, old, [15, 16, 17])          # run for GW15, horizon to 17
        _rows(conn, new, [16, 17, 18])          # next week's run supersedes 16-17
        _rows(conn, old, [16], season="2025-26")  # other season: untouched
        deleted = prune_superseded_projection_samples(conn)
        runs = _runs(conn)

    assert deleted == 2 * 2 * 3  # GW16 + GW17 of the old run, 2 players x 3 scenarios
    kept = {(s, gw): str(c) for s, gw, c, _ in runs}
    assert kept[("2026-27", 15)].startswith("2026-12-01")  # never superseded
    assert kept[("2026-27", 16)].startswith("2026-12-08")
    assert kept[("2026-27", 17)].startswith("2026-12-08")
    assert ("2025-26", 16) in kept
    assert len(runs) == len(kept)  # exactly one run per (season, gameweek)


def test_write_prunes_in_the_same_call(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 'w.db'}")
    Base.metadata.create_all(engine)
    Local = sessionmaker(bind=engine)
    monkeypatch.setattr(assemble, "get_session", lambda: Local())
    with engine.begin() as conn:
        _rows(conn, T0, [20])

    assemble._write_projection_samples([
        {"player_id": 1, "gameweek": 20, "season": "2026-27", "scenario_id": 0, "xpts": 2.0},
    ])

    with engine.connect() as conn:
        rows = conn.execute(text("SELECT xpts FROM projection_samples")).fetchall()
    assert rows == [(2.0,)]


# Verbatim shape of the live database's table before 2026-12-19.
_OLD_DDL = """
CREATE TABLE projection_samples (
	id INTEGER NOT NULL, 
	player_id INTEGER NOT NULL, 
	gameweek INTEGER NOT NULL, 
	season VARCHAR(7) NOT NULL, 
	scenario_id INTEGER NOT NULL, 
	xpts FLOAT NOT NULL, 
	created_at DATETIME NOT NULL, 
	PRIMARY KEY (id), 
	CONSTRAINT uq_projection_sample UNIQUE (player_id, gameweek, season, scenario_id, created_at)
)
"""


def test_rebuild_drops_unique_constraint_and_prunes(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'm.db'}")
    with engine.begin() as conn:
        conn.execute(text(_OLD_DDL))
        conn.execute(text(
            "CREATE INDEX ix_projection_sample_run ON projection_samples (created_at, scenario_id)"
        ))
        _rows(conn, T0, [10, 11])
        _rows(conn, T0 + timedelta(days=7), [11, 12])
    Base.metadata.create_all(engine)  # init_db order: create_all leaves the old table alone

    assert rebuild_projection_samples_slim(engine) is True

    insp = inspect(engine)
    assert insp.get_unique_constraints("projection_samples") == []
    assert {i["name"] for i in insp.get_indexes("projection_samples")} == {
        "ix_projection_sample_gw_run"
    }
    with engine.connect() as conn:
        assert [(gw, n) for _, gw, _, n in _runs(conn)] == [(10, 6), (11, 6), (12, 6)]

    assert rebuild_projection_samples_slim(engine) is False  # idempotent


def test_rebuild_noop_on_fresh_schema(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'f.db'}")
    Base.metadata.create_all(engine)
    assert rebuild_projection_samples_slim(engine) is False


def test_rebuild_recovers_from_an_interrupted_attempt(tmp_path):
    """sqlite3 auto-commits DDL before the first DML, so a crash mid-copy can
    leave projection_samples_new behind; the next startup must not wedge."""
    engine = create_engine(f"sqlite:///{tmp_path / 'i.db'}")
    with engine.begin() as conn:
        conn.execute(text(_OLD_DDL))
        _rows(conn, T0, [10])
        conn.execute(text("CREATE TABLE projection_samples_new (id INTEGER)"))
    Base.metadata.create_all(engine)

    assert rebuild_projection_samples_slim(engine) is True
    assert "projection_samples_new" not in inspect(engine).get_table_names()
