"""Tests for what the tag of each route says."""
from pathlib import Path
from typing import Final

import pandas as pd
import pytest

from cfm.counts import COACH_ROUTE
from cfm.gtfs import WEEKDAY_COLUMNS
from cfm.label_settings import TagSettings, load_labels
from cfm.signs import make_signs, sign_problems
from cfm.typeface import text_width

LABELS: Final[Path] = Path(__file__).parents[1] / 'config' / 'labels.toml'
NINE: Final[int] = 21 * 3600  # seconds after midnight
WEEK: Final[int] = 5  # weekdays


@pytest.fixture(name='tags', scope='module')
def _tags() -> TagSettings:
    """Return the settings of the tags.

    Returns
    -------
    TagSettings
        Those of labels.toml.
    """
    return load_labels(path=LABELS).tags


def times_of(*buses: tuple[str, int, str]) -> pd.DataFrame:
    """List some buses.

    Parameters
    ----------
    *buses : tuple[str, int, str]
        Pattern, start in seconds after midnight, and a 1 or 0 for each
        day from Monday.

    Returns
    -------
    pd.DataFrame
        The buses, as in ``times.parquet``.
    """
    return pd.DataFrame([
        {
            'pattern_id': pattern,
            'departure': departure,
            **{
                day: flag == '1'
                for day, flag in zip(WEEKDAY_COLUMNS, days, strict=True)
            },
        }
        for pattern, departure, days in buses
    ])


def test_make_signs_letters(tags: TagSettings) -> None:
    """Letters are for a last bus before nine and for no Sunday bus."""
    signs = make_signs(
        tagged={name: f'A:{name}' for name in 'pqrst'},
        times=times_of(
            ('p', NINE - 60, '1111100'),
            ('q', NINE, '1111111'),
            ('r', NINE - 60, '1111000'),
            ('s', NINE - 60, '1111111'),
            ('s', NINE + 60, '0000010'),
            ('t', NINE, '1111100'),
        ),
        settings=tags,
    )
    assert {route: sign.letters for route, sign in signs.items()} == {
        'A:p': 'es', 'A:q': '', 'A:r': '', 'A:s': 'e', 'A:t': 's',
    }


def test_make_signs_all_patterns_of_a_route(tags: TagSettings) -> None:
    """Every pattern of a route counts, and coaches have no sign."""
    signs = make_signs(
        tagged={'p': 'A:1', 'q': 'A:1', 'c': COACH_ROUTE},
        times=times_of(
            ('p', 100, '1111100'), ('q', NINE, '1000001'),
            ('c', 100, '1111111'),
        ),
        settings=tags,
    )
    assert list(signs) == ['A:1']
    assert (signs['A:1'].number, signs['A:1'].letters) == ('1', '')


def test_make_signs_width(tags: TagSettings) -> None:
    """A tag is as wide as what it says, and more with round ends."""
    signs = make_signs(
        tagged={'p': 'A:1', 'q': 'A2BR:18', 'r': 'A:2'},
        times=times_of(
            ('p', 100, '1111100'), ('q', NINE, '1111111'),
            ('r', NINE, '1111111'),
        ),
        settings=tags,
    )
    one = text_width(text='1', size=2.1, bold=True)
    assert signs['A:1'].width == pytest.approx(
        one + 0.2 + text_width(text='es', size=1.39, bold=True) + 1,
    )
    assert signs['A:2'].width == pytest.approx(one + 1)
    assert signs['A2BR:18'].width == pytest.approx(2 * one + 1.4)
    assert [sign.rounded for sign in signs.values()] == [True, False, False]


def test_sign_problems_route_that_is_gone(tags: TagSettings) -> None:
    """A round-ended route that is not in the timetable is named."""
    signs = make_signs(
        tagged={'p': 'SESX:8'}, times=times_of(('p', 1, '1111111')),
        settings=tags,
    )
    problems = sign_problems(signs=signs, settings=tags)
    assert len(problems) == 1
    assert 'A2BR:18' in problems[0]


def test_sign_problems_two_routes_look_the_same(tags: TagSettings) -> None:
    """Routes with one number need tags of different shapes."""
    tagged = {
        'p': 'SCCM:7', 'q': 'NEWB:7', 'r': 'SCCM:8', 's': 'SESX:8',
        't': 'A2BR:18',
    }
    signs = make_signs(
        tagged=tagged,
        times=times_of(*((pattern, 1, '1111111') for pattern in tagged)),
        settings=tags,
    )
    assert sign_problems(signs=signs, settings=tags) == [
        'NEWB:7 and SCCM:7 have the same tag; add one to rounded in '
        'labels.toml',
    ]
