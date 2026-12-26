"""Tests for reading what the web page shows."""
from pathlib import Path
from typing import Final

import pytest

from cfm.settings import SettingsError
from cfm.web_settings import load_web

CONFIG: Final[Path] = Path(__file__).parents[1] / 'config'
TEXT: Final[str] = (
    '[operators]\nA = "Oak Buses"\n'
    '[[time]]\nname = "noon"\ntitle = "Noon"\nwords = "at noon"\n'
    'days = ["monday", "tuesday", "wednesday"]\nhours = [10, 15]\n'
)


def test_load_web_of_the_map() -> None:
    """The file of the map is fine and starts with midday."""
    web = load_web(path=CONFIG / 'web.toml', band=(10, 15))
    assert [band.name for band in web.times] == [
        'midday', 'evening', 'saturday', 'sunday',
    ]


def test_load_web(tmp_path: Path) -> None:
    """The middle of the days is the one that is put in words."""
    path = tmp_path / 'web.toml'
    path.write_text(TEXT, encoding='utf-8')
    web = load_web(path=path, band=(10, 15))
    assert web.operators == {'A': 'Oak Buses'}
    band, = web.times
    assert (band.day, band.hours) == ('tuesday', (10, 15))


@pytest.mark.parametrize(
    ('old', 'new', 'problem'),
    [
        ('title = "Noon"\n', '', 'missing time 1: title'),
        ('"Noon"', '""', 'time 1: title is not a text'),
        ('"monday"', '"lundi"', 'time 1: days are not days of the week'),
        ('[10, 15]', '[15, 10]', 'time 1: hours are not a start and an end'),
        ('[10, 15]', '[9, 15]', 'the first time does not have the hours'),
        ('"Oak Buses"', '3', 'operators is not a table of texts'),
        ('[operators]', '[other]', 'unknown other'),
        (TEXT, '', 'missing time'),
    ],
)
def test_load_web_problems(
    tmp_path: Path, old: str, new: str, problem: str,
) -> None:
    """Every problem is named, with the file."""
    path = tmp_path / 'web.toml'
    path.write_text(TEXT.replace(old, new, 1), encoding='utf-8')
    with pytest.raises(SettingsError, match=problem):
        load_web(path=path, band=(10, 15))
