"""Per-player history failures are retried and reported, not dropped.

Audit 2026-12-04: each failed element-summary fetch was logged and forgotten.
The player then had no ``player_gw_stats`` row for the gameweek, and the
outcome backfill scored the gap as 0 points, permanently.
"""

from __future__ import annotations

import asyncio

import data.ingestors.fpl_api as fpl_api


def test_failed_histories_are_returned_for_retry(monkeypatch):
    calls: list[int] = []

    async def flaky(fpl_id, db_id, season, sides):
        calls.append(fpl_id)
        if fpl_id == 2:
            raise TimeoutError("slow")

    monkeypatch.setattr(fpl_api, "ingest_player_history", flaky)
    failed = asyncio.run(fpl_api._ingest_histories({1: 10, 2: 20, 3: 30}, "2026-27", {},
                                                    concurrency=2))
    assert failed == [2]
    assert sorted(calls) == [1, 2, 3]
