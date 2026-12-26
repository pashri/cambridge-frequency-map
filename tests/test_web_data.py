"""Tests for the words of the web page."""
from dataclasses import replace
from pathlib import Path
from typing import Final

import pandas as pd
import pytest

from cfm.frequency import Frequency
from cfm.gtfs import WEEKDAY_COLUMNS
from cfm.label_settings import load_labels
from cfm.poster import PosterParts
from cfm.poster_settings import PosterSettings
from cfm.route_list import Entry, TagStyle
from cfm.settings import Settings
from cfm.signs import Sign
from cfm.stop_marks import StopMark
from cfm.web_data import WebInputs, best_kind, web_data
from cfm.web_settings import TimeBand, WebSettings

HOUR: Final[int] = 3600  # seconds
NAMES: Final[dict[str, str]] = {
    'S1': 'Oak', 'S2': 'Oak', 'T1': 'Elm', 'T2': 'Elm', 'M': 'Ash',
}
BANDS: Final[tuple[TimeBand, ...]] = (
    TimeBand(
        name='midday', title='Midday', words='at midday',
        days=('wednesday',), hours=(10, 15),
    ),
    TimeBand(
        name='sunday', title='Sunday', words='on Sundays',
        days=('sunday',), hours=(10, 15),
    ),
)


def buses(
    *, pattern: str, starts: list[float], days: tuple[str, ...],
) -> list[dict[str, object]]:
    """List buses that are at each of three stops ten minutes apart.

    Parameters
    ----------
    pattern : str
        Their pattern.
    starts : list[float]
        When they start, in hours after midnight.
    days : tuple[str, ...]
        When they run.

    Returns
    -------
    list[dict[str, object]]
        Rows like those of ``times.parquet``.
    """
    return [
        {
            'pattern_id': pattern, 'departure': start * HOUR,
            'times': [start * HOUR + 600 * stop for stop in range(3)],
            **{day: day in days for day in WEEKDAY_COLUMNS},
        }
        for start in starts
    ]


@pytest.fixture(name='inputs')
def _inputs(map_settings: Settings) -> WebInputs:
    """Return a route both ways, with a late bus and a few on Sunday.

    Parameters
    ----------
    map_settings : Settings
        The map's settings.

    Returns
    -------
    WebInputs
        The tables and the words.
    """
    labels = load_labels(
        path=Path(__file__).parents[1] / 'config' / 'labels.toml',
    )
    weekdays = WEEKDAY_COLUMNS[:5]
    return WebInputs(
        patterns=pd.DataFrame({
            'pattern_id': ['P', 'Q'], 'direction': ['0', '1'],
            'operator': ['A', 'A'],
            'stops': [['S1', 'M', 'T1'], ['T2', 'M', 'S2']],
        }),
        times=pd.DataFrame([
            *buses(
                pattern='P', days=weekdays,
                starts=[*(6 + n / 2 for n in range(20)), 24.25],
            ),
            *buses(
                pattern='Q', days=weekdays,
                starts=[7 + n / 2 for n in range(20)],
            ),
            *buses(pattern='P', days=('sunday',), starts=[11, 14]),
        ]),
        names=NAMES,
        tagged={'P': 'A:1', 'Q': 'A:1'},
        drawn={'A:1': 'A:1'},
        parts=PosterParts(
            words=PosterSettings(
                title='A map', subtitle='Of buses', captions={},
                ends={'A:1': 'Oak – Elm'}, places={},
                between={'A:1': (('Oak',), ('Elm',))},
            ),
            entries=[Entry(
                'A:1', Frequency.REGULAR, 'Oak – Elm', 'every 30 min',
            )],
            style=TagStyle(
                signs={'A:1': Sign('1', 's', True, 3)}, tags=labels.tags,
                lines=map_settings.lines,
            ),
            labels=labels,
            week={
                'monday': '2027-02-08', 'feed_version': '', 'extract_time': '',
            },
        ),
        web=WebSettings(times=BANDS, operators={}),
        kinds={
            'midday': {
                (1, 'A:1'): Frequency.HOURLY, (2, 'A:1'): Frequency.REGULAR,
            },
            'sunday': {(1, 'A:1'): Frequency.FEW},
        },
    )


def test_web_data_route(inputs: WebInputs) -> None:
    """A route has its words, its best class and its first and last bus."""
    marks = [
        StopMark(name='Oak', dots=(), stops=('S1', 'S2')),
        StopMark(name='Elm', dots=(), stops=('T1', 'T2')),
    ]
    data, problems = web_data(inputs=inputs, marks={'main': marks})
    assert problems == ['web.toml has no name for the operator A']
    assert data['times'][1] == {
        'name': 'sunday', 'title': 'Sunday', 'words': 'on Sundays',
    }
    assert data['routes'] == {'A:1': {
        'number': '1', 'letters': 's', 'rounded': True, 'operator': 'A',
        'ends': 'Oak – Elm', 'line': 'A:1',
        'kinds': {'midday': 'regular', 'sunday': 'few'},
        'often': {
            'midday': 'every 30 min', 'sunday': '2 buses, one way only',
        },
        'buses': {
            'weekday': [['06:00', '00:15'], ['07:00', '16:30']],
            'saturday': [None, None],
            'sunday': [['11:00', '14:00'], None],
        },
        'stops': ['S1 S2', 'T1 T2'],
    }}


def test_web_data_stops(inputs: WebInputs) -> None:
    """A stop of any drawing has the buses that leave from its kerbs."""
    data, _ = web_data(inputs=inputs, marks={
        'main': [StopMark(name='Oak', dots=(), stops=('S1', 'S2'))],
        'centre': [
            StopMark(name='Ash', dots=(), stops=('M',)),
            StopMark(name='Elm', dots=(), stops=('T1',)),
        ],
    })
    assert data['stops'] == {
        'S1 S2': {'name': 'Oak', 'calls': [{
            'route': 'A:1',
            'often': {'midday': 'every 30 min', 'sunday': '2 buses'},
        }]},
        'M': {'name': 'Ash', 'calls': [{
            'route': 'A:1',
            'often': {'midday': 'every 30 min', 'sunday': '2 buses'},
        }]},
        'T1': {'name': 'Elm', 'calls': []},
    }


def test_best_kind_of_no_street() -> None:
    """A line that is on no street is rare."""
    assert best_kind(kinds={}, line='A:1') is Frequency.RARE


def test_web_data_part_way(inputs: WebInputs) -> None:
    """Buses of another operator that go a part of the way are told."""
    more = replace(
        inputs, tagged={**inputs.tagged, 'R': 'A:1'},
        patterns=pd.concat([inputs.patterns, pd.DataFrame({
            'pattern_id': ['R'], 'direction': ['1'], 'operator': ['B'],
            'stops': [['T2', 'M', 'X']],
        })]),
        times=pd.concat([inputs.times, pd.DataFrame(buses(
            pattern='R', starts=[11, 12], days=('saturday', 'sunday'),
        ))]),
        web=WebSettings(operators={'A': 'Ay', 'B': 'Bee'}, times=(
            *BANDS, replace(BANDS[1], name='saturday', days=('saturday',)),
        )),
        kinds={**inputs.kinds, 'saturday': {}},
    )
    data, problems = web_data(inputs=more, marks={'main': [
        StopMark(name='Ash', dots=(), stops=('M',)),
    ]})
    route = data['routes']['A:1']
    assert route['operator'] == 'Ay and Bee'
    assert route['often']['saturday'] == '2 buses, part of the way'
    assert route['buses']['saturday'] == [None, []]
    assert route['buses']['sunday'] == [['11:00', '14:00'], []]
    assert problems == [
        f'A:1: only 0 of 2 buses from its second end run all the way ({day})'
        for day in ('saturday', 'sunday')
    ]


def test_web_data_some_days(inputs: WebInputs) -> None:
    """A stop has the days of a route that does not run every weekday."""
    days = ('tuesday', 'friday')
    some = replace(inputs, times=pd.DataFrame(
        buses(pattern='P', starts=[11], days=days),
    ))
    data, _ = web_data(inputs=some, marks={'main': [
        StopMark(name='Ash', dots=(), stops=('M',)),
    ]})
    assert data['stops']['M']['calls'][0]['often'] == {
        'midday': 'Tue and Fri only', 'sunday': 'no buses',
    }
    assert data['routes']['A:1']['kinds']['sunday'] == 'rare'


def test_web_data_goes_on(inputs: WebInputs) -> None:
    """Buses that go on after the hours of a part have no last one in it."""
    often = replace(inputs, times=pd.DataFrame(buses(
        pattern='P', days=('sunday',), starts=[
            *(10 + n / 10 for n in range(46)), 15.1,
        ],
    )))
    data, _ = web_data(inputs=often, marks={'main': [
        StopMark(name='Ash', dots=(), stops=('M',)),
    ]})
    words = data['stops']['M']['calls'][0]['often']['sunday']
    assert words == '9 an hour, uneven'
