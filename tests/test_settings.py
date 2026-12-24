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
    assert settings.network.reach == 13
    assert settings.lines.widths['frequent'] == 1.5
    assert settings.lines.thresholds == (4, 2, 1)
    assert settings.insets.scale == 10000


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


def test_load_settings_array_of_tables(tmp_path: Path) -> None:
    """A list of tables where one table belongs is refused by name."""
    copy = _changed_copy(folder=tmp_path, old='[sheet]\n', new='[[sheet]]\n')
    with pytest.raises(SettingsError, match='sheet is not a table'):
        load_settings(path=copy)


@pytest.mark.parametrize(
    ('old', 'new', 'problem'),
    [
        ('few = 0.5\n', '', 'missing lines.widths.few'),
        (
            'few = 0.5\n',
            'few = 0.5\nfewer = 1\n',
            'unknown lines.widths.fewer',
        ),
        (
            'few = 0.5\n',
            'few = "0.5"\n',
            'lines.widths.few is not a number above 0',
        ),
        (
            'few = 0.5\n',
            'few = true\n',
            'lines.widths.few is not a number above 0',
        ),
        (
            'few = 0.5\n',
            'few = 0\n',
            'lines.widths.few is not a number above 0',
        ),
        ('rare = "#9C9C94"\n', '', 'missing lines.colours.rare'),
        (
            'rare = "#9C9C94"\n',
            'rare = "#9C9C9"\n',
            'lines.colours.rare is not a colour like "#40106E"',
        ),
        (
            'rare = "#9C9C94"\n',
            'rare = 9\n',
            'lines.colours.rare is not a colour like "#40106E"',
        ),
        (
            '[lines.widths]       # mm\n',
            '[[lines.widths]]\n',
            'lines.widths is not a table',
        ),
        (
            'thresholds = [4, 2, 1]',
            'thresholds = [4, 2]',
            'lines.thresholds is not three falling numbers above 0',
        ),
        (
            'thresholds = [4, 2, 1]',
            'thresholds = [1, 2, 4]',
            'lines.thresholds is not three falling numbers above 0',
        ),
        (
            'thresholds = [4, 2, 1]',
            'thresholds = 4',
            'lines.thresholds is not three falling numbers above 0',
        ),
        (
            'share = 0.75',
            'share = 75',
            'lines.share is not a number above 0 and up to 1',
        ),
        (
            'share = 0.75',
            'share = nan',
            'lines.share is not a number above 0 and up to 1',
        ),
        (
            'band = [10, 15]',
            'band = [15, 10]',
            'lines.band is not two rising hours from 0',
        ),
        ('gap = 0.2 ', '# ', 'missing lines.gap'),
        ('gap = 0.2 ', 'gap = -1 ', 'lines.gap is not a number from 0'),
        ('gap = 0.2 ', 'gap = "a" ', 'lines.gap is not a number from 0'),
        ('gap = 0.2 ', 'gap = true ', 'lines.gap is not a number from 0'),
        ('cap = 5.0', 'cap = 0', 'lines.cap is not a number above 0'),
        ('cap = 5.0', 'cap = [5]', 'lines.cap is not a number above 0'),
        ('hard = 6.5', 'hard = nan', 'lines.hard is not a number above 0'),
        ('hard = 6.5', 'hard = 4.9', 'lines.hard is under lines.cap'),
        ('flip = 250', '# ', 'missing lines.flip'),
        ('flip = 250', 'flip = -1', 'lines.flip is not a number from 0'),
        ('flip = 250', 'flip = inf', 'lines.flip is not a number from 0'),
        *(
            (
                'scale = 10000',
                f'scale = {value}',
                'insets.scale is not a whole number above 0',
            )
            for value in ('0', '-10000', '10000.5', '"10000"', 'true', '[1]')
        ),
        (
            'centre = [544700, 257700, 546100, 259300]',
            'centre = [544700, 257700, 546100]',
            'insets.centre is not [west, south, east, north]',
        ),
        (
            'hospital = [545200, 254500, 547000, 257500]',
            'hospital = [547000, 254500, 545200, 257500]',
            'insets.hospital is not [west, south, east, north]',
        ),
    ],
)
def test_load_settings_wrong_line_or_inset(
    tmp_path: Path, old: str, new: str, problem: str,
) -> None:
    """A wrong value in the lines or the insets is one line with its key."""
    copy = _changed_copy(folder=tmp_path, old=old, new=new)
    with pytest.raises(SettingsError) as error:
        load_settings(path=copy)
    assert str(error.value) == f'{copy}: {problem}'


def test_load_settings_lines_at_their_limits(tmp_path: Path) -> None:
    """No gap, and a hard limit that is the cap, are fine."""
    copy = _changed_copy(folder=tmp_path, old='gap = 0.2 ', new='gap = 0 ')
    copy.write_text(
        copy.read_text(encoding='utf-8').replace('hard = 6.5', 'hard = 5.0'),
        encoding='utf-8',
    )
    lines = load_settings(path=copy).lines
    assert (lines.gap, lines.hard) == (0, lines.cap)
