"""Tests for loading the map settings."""
from pathlib import Path
from typing import Final

import pytest

from cfm.settings import SettingsError, load_settings

CONFIG: Final[Path] = Path(__file__).parents[1] / 'config'


def _changed_copy(*, folder: Path, old: str, new: str) -> Path:
    """Copy map.toml into a folder with one piece of text replaced.

    Parameters
    ----------
    folder : Path
        Where the copy goes.
    old : str
        Text that appears exactly once in map.toml.
    new : str
        Text to put in its place.

    Returns
    -------
    Path
        The changed copy.
    """
    text = (CONFIG / 'map.toml').read_text(encoding='utf-8')
    assert text.count(old) == 1
    copy = folder / 'map.toml'
    copy.write_text(text.replace(old, new), encoding='utf-8')
    return copy


def test_load_settings_reads_map_toml() -> None:
    """Values from each kind of table reach the settings."""
    settings = load_settings(path=CONFIG / 'map.toml')
    assert settings.sheet.extent == (539500, 250900, 553000, 265200)
    assert settings.sheet.scale == 25000
    assert settings.sheet.origin == (27, 27)
    assert settings.base.park_and_ride['4162064'] == (
        'Madingley Road Park & Ride'
    )
    assert settings.streets.factors['bus_guideway'] == 0.9
    assert settings.stops.reach == 40
    assert settings.shapes.corridor == 22
    assert settings.checks.operators['SCCM'] == 'stagecoach'


@pytest.mark.parametrize(
    ('old', 'new', 'named'),
    [
        ('[base]\n', '[base]\ntolerence = 1\n', 'base.tolerence'),
        ('[sheet]\n', '[extra]\n\n[sheet]\n', 'extra'),
    ],
)
def test_load_settings_unknown_key(
    tmp_path: Path, old: str, new: str, named: str,
) -> None:
    """An unknown key or table is refused by name."""
    copy = _changed_copy(folder=tmp_path, old=old, new=new)
    with pytest.raises(SettingsError, match=f'unknown.*{named}'):
        load_settings(path=copy)


@pytest.mark.parametrize(
    ('old', 'new', 'named'),
    [
        ('scale = 25000\n', '', 'sheet.scale'),
        ('[shapes]\n', '[stops.shapes]\n', 'shapes'),
    ],
)
def test_load_settings_missing_key(
    tmp_path: Path, old: str, new: str, named: str,
) -> None:
    """A missing key or table is refused by name."""
    copy = _changed_copy(folder=tmp_path, old=old, new=new)
    with pytest.raises(SettingsError, match=f'missing.*{named}'):
        load_settings(path=copy)
