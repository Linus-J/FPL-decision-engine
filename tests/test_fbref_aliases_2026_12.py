"""FBref spellings that left regular starters with no match events all season
(audit 2026-12-04, item 9), and the warning that names the next one."""

from __future__ import annotations

import logging
from collections import Counter

import pytest

from data.ingestors.fbref import _match_player, _normalize_name, log_unmatched

# (FBref's spelling, our stored first + second name, web_name)
CASES = [
    ("Andy Robertson", "Andrew Robertson", "Robertson"),
    ("Vitaliy Mykolenko", "Vitalii Mykolenko", "Mykolenko"),
    ("Oliver McBurnie", "Oli McBurnie", "McBurnie"),
    ("Kostas Tzolakis", "Konstantinos Tzolakis", "Tzolakis"),
    ("Bachir Belloumi", "Mohamed Belloumi", "Belloumi"),
    ("Joshua Acheampong", "Josh Acheampong", "Acheampong"),
    ("Emi Buendía", "Emiliano Buendía Stati", "Buendía"),
    ("Estêvão Willian", "Estêvão Almeida de Oliveira Gonçalves", "Estêvão"),
    ("Emanuel Emegha", "Emmanuel Emegha", "Emegha"),
    ("Nicolás González", "Nico González Iglesias", "N.Gonzalez"),
    ("Chema", "José María Andrés Baixauli", "Andrés"),
    ("Charly Alcaraz", "Carlos Alcaraz Durán", "Alcaraz"),
    ("Timur Tuterov", "Tymur Tutierov", "Tutierov"),
    ("Riquelme Angulo", "Juan Angulo", "J.Angulo"),
]


@pytest.fixture
def name_map() -> dict[str, int]:
    out: dict[str, int] = {}
    for pid, (_, full, web) in enumerate(CASES, start=1):
        out[_normalize_name(full)] = pid
        out[_normalize_name(web)] = pid
    # Decoys sharing a surname or first name, so a loose match would show.
    out[_normalize_name("Andrew Robertson Jr")] = 99
    out[_normalize_name("Mohamed Salah")] = 98
    return out


@pytest.mark.parametrize("pid,case", list(enumerate(CASES, start=1)))
def test_fbref_spelling_resolves_to_the_stored_player(name_map, pid, case):
    assert _match_player(case[0], name_map) == pid


def test_whoscored_full_nickname_resolves_like_fbref_short_one(name_map):
    """WhoScored writes "Chema Andrés" where FBref writes "Chema"."""
    assert _match_player("Chema Andrés", name_map) == _match_player("Chema", name_map)


def test_unmatched_names_are_warned_by_name(caplog):
    with caplog.at_level(logging.WARNING):
        log_unmatched("FBref 2026-27", Counter({"Someone New": 3}))
    assert "Someone New (3)" in caplog.text


def test_nothing_unmatched_is_silent(caplog):
    with caplog.at_level(logging.WARNING):
        log_unmatched("FBref 2026-27", Counter())
    assert caplog.text == ""


def test_a_renamed_fbref_column_is_reported():
    """A column FBref renames is otherwise written as 0 on every new row."""
    from data.ingestors.fbref import FBREF_SUMMARY_MAP, missing_columns

    present = [c for c in FBREF_SUMMARY_MAP.values() if c != "Performance Int"]
    assert missing_columns(present, FBREF_SUMMARY_MAP) == ["Performance Int"]


def test_columns_known_to_be_absent_are_not_news():
    from data.ingestors.fbref import FBREF_KEEPER_MAP, missing_columns

    assert missing_columns(["Shot Stopping Saves"], FBREF_KEEPER_MAP) == []
