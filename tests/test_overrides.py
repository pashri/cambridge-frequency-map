"""Tests for the hand-kept corrections to routes."""
from dataclasses import replace
from pathlib import Path
from typing import Final

import pandas as pd
import pytest
from shapely import Point

from cfm.overrides import OverrideError, Via, load_overrides, override_problems

CONFIG: Final[Path] = Path(__file__).parents[1] / 'config'
ENTRY: Final[str] = (
    '[[via]]\n'
    'operator = "WHIP"\n'
    'route = "U1"\n'
    'from = "0500CCITY417"\n'
    'to = "0500CCITY419"\n'
    'points = [[544870, 257790], [544900, 257800]]\n'
    'note = "Silver Street"\n'
)
VIA: Final[Via] = Via(
    operator='WHIP',
    route='U1',
    start='0500CCITY417',
    end='0500CCITY419',
    points=(Point(544870, 257790), Point(544900, 257800)),
    note='Silver Street',
)


def patterns_of(*rows: tuple[str, str, tuple[str, ...]]) -> pd.DataFrame:
    """Make a table of patterns.

    Parameters
    ----------
    *rows : tuple[str, str, tuple[str, ...]]
        Operator, route and stops of each.

    Returns
    -------
    pd.DataFrame
        The table.
    """
    return pd.DataFrame(rows, columns=['operator', 'route', 'stops'])


def write(*, folder: Path, text: str) -> Path:
    """Write an overrides file.

    Parameters
    ----------
    folder : Path
        Where it goes.
    text : str
        What it holds.

    Returns
    -------
    Path
        The file.
    """
    path = folder / 'overrides.toml'
    path.write_text(text, encoding='utf-8')
    return path


def test_load_overrides(tmp_path: Path) -> None:
    """Each entry becomes one override, its points in order."""
    path = write(folder=tmp_path, text=ENTRY)
    assert load_overrides(path=path) == [VIA]


def test_load_overrides_project_file() -> None:
    """The file of the project loads, and corrects each leg once."""
    vias = load_overrides(path=CONFIG / 'overrides.toml')
    legs = {(via.operator, via.route, via.start, via.end) for via in vias}
    assert len(legs) == len(vias)


def test_load_overrides_example_works(tmp_path: Path) -> None:
    """The example is valid once it is uncommented."""
    text = (CONFIG / 'overrides.toml').read_text(encoding='utf-8')
    lines = [
        line.removeprefix('# ')
        for line in text.splitlines()
        if line.startswith('# ')
    ]
    example, = load_overrides(
        path=write(folder=tmp_path, text='\n'.join(lines)),
    )
    assert (example.start, example.end) == ('0500CCITY417', '0500CCITY419')


@pytest.mark.parametrize(('text', 'problem'), [
    (f'{ENTRY}shape_id = "9"\n', 'unknown via 1 shape_id'),
    (ENTRY + ENTRY.replace('note', 'notes'), 'missing via 2 note'),
    (ENTRY.replace('via', 'vias'), 'unknown vias'),
    (ENTRY.replace('[[via]]', '[via]'), 'via is not a list'),
    ('via = [1]', 'via is not a list'),
])
def test_load_overrides_unknown_key(
    tmp_path: Path, text: str, problem: str,
) -> None:
    """A key that is not known, or is not there, is an error."""
    with pytest.raises(OverrideError, match=problem):
        load_overrides(path=write(folder=tmp_path, text=text))


@pytest.mark.parametrize('points', [
    '[]', '[[1]]', '[1, 2]', '[["a", "b"]]', '[[1, 2, 3]]', '"1, 2"',
    '[[true, 2]]', '[[1, nan]]', '[[1, 2], [3]]',
])
def test_load_overrides_bad_points(tmp_path: Path, points: str) -> None:
    """Points that are not pairs of numbers are an error."""
    good = '[[544870, 257790], [544900, 257800]]'
    path = write(folder=tmp_path, text=ENTRY + ENTRY.replace(good, points))
    with pytest.raises(OverrideError, match='via 2 points'):
        load_overrides(path=path)


@pytest.mark.parametrize(
    'key', ['operator', 'route', 'from', 'to', 'note'],
)
def test_load_overrides_value_not_text(tmp_path: Path, key: str) -> None:
    """A number where text belongs is an error."""
    lines = [
        f'{key} = 8' if line.startswith(f'{key} =') else line
        for line in ENTRY.splitlines()
    ]
    path = write(folder=tmp_path, text='\n'.join(lines))
    with pytest.raises(OverrideError, match=f'via 1 {key} is not text'):
        load_overrides(path=path)


def test_load_overrides_reports_every_problem(tmp_path: Path) -> None:
    """The error names each entry that has something wrong."""
    text = (
        ENTRY.replace('"U1"', '1')
        + ENTRY.replace('note', 'notes')
        + ENTRY.replace('[[544870, 257790], [544900, 257800]]', '[]')
    )
    with pytest.raises(OverrideError) as caught:
        load_overrides(path=write(folder=tmp_path, text=text))
    for problem in ('via 1 route', 'via 2 note', 'via 3 points'):
        assert problem in str(caught.value)


def test_override_problems_none() -> None:
    """An override of a leg that the route has is fine."""
    patterns = patterns_of(
        ('WHIP', 'U1', ('A', '0500CCITY417', '0500CCITY419', 'B')),
    )
    assert not override_problems(overrides=[VIA], patterns=patterns)


@pytest.mark.parametrize('row', [
    ('WHIP', 'U2', ('0500CCITY417', '0500CCITY419')),
    ('SCCM', 'U1', ('0500CCITY417', '0500CCITY419')),
    ('WHIP', 'U1', ('0500CCITY419', '0500CCITY417')),
    ('WHIP', 'U1', ('0500CCITY417', 'A', '0500CCITY419')),
])
def test_override_problems_stale(
    row: tuple[str, str, tuple[str, ...]],
) -> None:
    """An override that fits no leg of its route is named."""
    problems = override_problems(
        overrides=[VIA], patterns=patterns_of(row),
    )
    assert len(problems) == 1
    assert 'WHIP:U1' in problems[0] and '0500CCITY417' in problems[0]


def test_override_problems_same_leg_twice() -> None:
    """Two overrides of one leg are one problem, and others are none."""
    patterns = patterns_of(
        ('WHIP', 'U1', ('0500CCITY417', '0500CCITY419', '0500CCITY417')),
        ('WHIP', 'U2', ('0500CCITY417', '0500CCITY419')),
    )
    back = replace(VIA, start=VIA.end, end=VIA.start)
    others = [VIA, back, replace(VIA, route='U2')]
    assert not override_problems(overrides=others, patterns=patterns)
    problems = override_problems(
        overrides=[*others, replace(VIA, note='Again')], patterns=patterns,
    )
    assert len(problems) == 1
    for text in ('WHIP:U1', VIA.start, VIA.end, '2 times'):
        assert text in problems[0]
