"""Shrink a copy of the database (a backup, a replay) by dropping superseded
projection_samples runs, then VACUUM.

    uv run python scripts/slim_db.py backups/fpl_bot_v2.pre-opta-20261212.db archive/replays/*.db

Only Monte Carlo draws that a later run superseded for the same (season,
gameweek) are removed; nothing reads them (see
data.migrations.prune_superseded_projection_samples). Every other table is
left exactly as it was, so a backup keeps its value as a rollback point.

The live database is slimmed automatically by init_db() and pruned after every
projection write, so it does not need this.
"""
from __future__ import annotations

import argparse
import logging
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy import create_engine

from config.settings import settings
from data.db import _resolve_db_path
from data.migrations import prune_superseded_projection_samples, rebuild_projection_samples_slim

logger = logging.getLogger(__name__)


def slim(path: Path) -> tuple[int, int]:
    """Returns (bytes before, bytes after)."""
    before = path.stat().st_size
    engine = create_engine(f"sqlite:///{path}")
    try:
        if not rebuild_projection_samples_slim(engine):
            with engine.begin() as conn:
                pruned = prune_superseded_projection_samples(conn)
            logger.info("%s: already slim schema, pruned %d rows", path, pruned)
    finally:
        engine.dispose()
    con = sqlite3.connect(path)
    try:
        con.execute("VACUUM")
    finally:
        con.close()
    return before, path.stat().st_size


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    live = Path(_resolve_db_path(settings.db_path)).resolve()
    for path in args.paths:
        if path.resolve() == live:
            logger.error("%s: the live database, skipped (init_db() maintains it)", path)
            continue
        if not path.is_file():
            logger.error("%s: not a file, skipped", path)
            continue
        before, after = slim(path)
        logger.info("%s: %.0f MB -> %.0f MB", path, before / 1e6, after / 1e6)


if __name__ == "__main__":
    main()
