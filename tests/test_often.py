"""Tests for saying how often a route runs."""
from collections.abc import Sequence
from typing import Final

import pandas as pd
import pytest

from cfm.gtfs import WEEKDAY_COLUMNS
from cfm.often import (
    list_calls,
    list_through,
    often,
    often_then,
    route_words,
    through_problems,
)

DAYS: Final[tuple[str, ...]] = WEEKDAY_COLUMNS[:5]
BAND: Final[tuple[float, float]] = (10, 15)


def calls_of(
    *minutes: float, days: Sequence[str] = DAYS, route: str = 'A:1',
) -> pd.DataFrame:
    """List buses at one stop.

    Parameters
    ----------
    *minutes : float
        When each is there, in minutes after ten.
    days : Sequence[str]
        When they run.
    route : str
        Their route.

    Returns
    -------
    pd.DataFrame
        The calls.
    """
    return pd.DataFrame([
        {
            'route': route, 'direction': '0', 'stop_id': 'S',
            'time': 36000 + 60 * minute,
            **{day: day in days for day in WEEKDAY_COLUMNS},
        }
        for minute in minutes
    ])


@pytest.mark.parametrize(
    ('minutes', 'words'),
    [
        (range(0, 300, 10), 'every 10 min'),
        (range(5, 300, 12), 'every 12 min'),
        ([30 * (n // 2) + 14 * (n % 2) for n in range(20)], 'every 15 min'),
        (range(0, 300, 60), 'every hour'),
        ([0, 57, 117, 177, 237, 297], 'every hour'),
        ([0, 65, 135, 201, 269], 'every 65–70 min'),
        ([0, 40, 80, 150, 220, 290], 'every 40–70 min'),
        ([4 * (n % 2) + 24 * (n // 2) for n in range(25)],
         '5 an hour, uneven'),
        ([0, 8, 40, 48, *range(68, 300, 20)], 'every 20 min'),
        ([*range(0, 80, 15), *range(195, 300, 15)], 'every 15–120 min'),
        (range(0, 121, 15), 'every 15–180 min'),
        (range(0, 121, 20), 'every 20–180 min'),
        ([0, 90, 180, 240], '4 a day'),
        ([30], '1 a day'),
        ([-120, 30], '2 a day'),
        ([*range(-240, -40, 20), 30, 200], '12 a day, 2 at midday'),
        ([*range(-240, -40, 20)], '10 a day, none at midday'),
        ([-60], '1 a day'),
    ],
)
def test_often(minutes: Sequence[float], words: str) -> None:
    """The words fit the gaps between the buses at midday."""
    assert often(calls=calls_of(*minutes), band=BAND) == words


@pytest.mark.parametrize(
    ('days', 'words'),
    [
        (['tuesday'], 'Tue only'),
        (['sunday'], 'Sun only'),
        (['thursday', 'saturday'], 'Thu and Sat only'),
        (['tuesday', 'wednesday', 'friday'], 'Tue, Wed and Fri only'),
    ],
)
def test_often_some_days(days: list[str], words: str) -> None:
    """A route that does not run every weekday has its days."""
    assert often(calls=calls_of(30, 60, days=days), band=BAND) == words


def test_often_days_differ() -> None:
    """A route with more buses on some days has the least and the most."""
    calls = pd.concat([calls_of(0, 100, 200), calls_of(50, days=['friday'])])
    assert often(calls=calls, band=BAND) == '3–4 a day'


def test_often_worse_direction() -> None:
    """The direction with the longer wait counts, and both a day."""
    calls = pd.concat([
        calls_of(*range(0, 300, 30)),
        calls_of(*range(5, 300, 60)).assign(direction='1'),
    ])
    assert often(calls=calls, band=BAND) == 'every hour'
    calls = pd.concat([
        calls_of(0, 100, 200, 250), calls_of(0, 90).assign(direction='1'),
    ])
    assert often(calls=calls, band=BAND) == '2–4 a day'


def test_route_words_shared_line() -> None:
    """Routes that make a better line together say so."""
    own = pd.concat([
        calls_of(*range(0, 300, 30), route='A:U1'),
        calls_of(*range(15, 300, 30), route='A:U2'),
        calls_of(*range(0, 300, 60), route='A:13A'),
        calls_of(30, 270, route='A:13'),
        calls_of(*range(0, 300, 20), route='A:4'),
    ])
    assert route_words(
        own=own, calls=own, band=BAND,
        lines={
            'A:U1': 'A:U1', 'A:U2': 'A:U1', 'A:13A': 'A:13A',
            'A:13': 'A:13A', 'A:4': 'A:4',
        },
    ) == {
        'A:U1': 'every 30 min, 15 with U2',
        'A:U2': 'every 30 min, 15 with U1',
        'A:13A': 'every hour', 'A:13': '2 a day',
        'A:4': 'every 20 min',
    }


def test_list_calls() -> None:
    """A bus is once at each stop inside, and not where it only arrives."""
    patterns = pd.DataFrame({
        'pattern_id': ['P', 'C'], 'direction': ['0', '0'],
        'stops': [['S', 'T', 'S', 'OUT', 'T'], ['S', 'T']],
    })
    times = pd.DataFrame({
        'pattern_id': ['P', 'P', 'C'],
        'times': [
            [1., float('nan'), 3., 4., 5.], [11., 12., 13., 14., 15.],
            [1., 2.],
        ],
        **dict.fromkeys(WEEKDAY_COLUMNS, True),
    })
    calls = list_calls(
        patterns=patterns, times=times, inside={'S', 'T'},
        routes={'P': 'A:1', 'C': 'coach'},
    )
    assert calls[['route', 'stop_id', 'time']].values.tolist() == [
        ['A:1', 'S', 1], ['A:1', 'S', 11], ['A:1', 'T', 12],
    ]


def test_list_through() -> None:
    """Only the buses that run from one place to the other are there."""
    patterns = pd.DataFrame({
        'pattern_id': ['P', 'Q', 'R', 'U'],
        'stops': [['S', 'M', 'T'], ['T', 'S'], ['S', 'M'], ['M', 'S2']],
    })
    times = pd.DataFrame({
        'pattern_id': ['P', 'Q', 'R', 'U'],
        'times': [[1., 2., 3.], [11., 12.], [21., 22.], [31., 32.]],
        **dict.fromkeys(WEEKDAY_COLUMNS, True),
    })
    routes = dict.fromkeys('PQRU', 'A:1')
    names = {'S': 'Oak', 'S2': 'Oak Road', 'M': 'Ash', 'T': 'Elm'}
    calls = list_through(
        patterns=patterns, times=times, names=names, routes=routes,
        between={
            'A:1': (('Oak Road', 'Oak'), ('Elm', 'Ash')),
            'A:9': (('Oak',), ('Elm',)),
        },
    )
    assert calls[['route', 'direction', 'stop_id', 'time']].values.tolist() == [
        ['A:1', '0', 'Oak Road', 1], ['A:1', '1', 'Elm', 11],
        ['A:1', '0', 'Oak Road', 21], ['A:1', '1', 'Elm', 31],
    ]


def test_through_problems() -> None:
    """A route without a pair of places, or without buses there, is named."""
    assert through_problems(
        routes=['A:1', 'A:2', 'A:3'], found={'A:1'},
        between={
            'A:1': (('Oak',), ('Elm',)), 'A:2': (('Oak', 'Ash'), ('Fir',)),
        },
    ) == [
        'poster.toml: no A:2 runs between Oak or Ash and Fir',
        'poster.toml has no stops for A:3',
    ]


@pytest.mark.parametrize(
    ('ways', 'words'),
    [
        ([range(0, 240, 20), range(5, 240, 20)], 'every 20 min'),
        ([range(0, 240, 20), range(5, 240, 60)], 'every hour'),
        ([range(0, 90, 20), range(0, 70, 20)], 'every 20 min until 20:00'),
        ([[-8, 22, 52, 82, 112, 142], [*range(0, 240, 24)]],
         'every 30 min until 21:22'),
        ([[*range(0, 224, 6), 262]], '10 an hour, uneven'),
        ([[10, 70, 130], [20, 80, 140]], '3 buses'),
        ([[10, 70, 130], [20]], '1–3 buses'),
        ([[10], []], '1 bus, one way only'),
        ([[10]], '1 bus'),
        ([[-10, 240], [300]], 'no buses'),
        ([[]], 'no buses'),
    ],
)
def test_often_then(ways: Sequence[Sequence[int]], words: str) -> None:
    """Only the buses from 19:00 to 23:00 are there, worse direction."""
    assert often_then(
        ways=[[68400 + 60 * minute for minute in way] for way in ways],
        band=(19, 23),
    ) == words
