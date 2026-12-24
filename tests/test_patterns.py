"""Tests for grouping trips into stop patterns."""
from collections.abc import Callable
from datetime import date
from hashlib import sha1
from typing import Final

import pandas as pd
import pytest

from cfm.patterns import build_patterns
from cfm.timetable import Timetable

MONDAY: Final[date] = date(2027, 1, 4)
DAYS: Final[list[str]] = [
    'monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday',
    'sunday',
]
TRIPS: Final[str] = (
    'route_id,service_id,trip_id,trip_headsign,direction_id,shape_id\n'
)
TIMES: Final[str] = (
    'trip_id,arrival_time,departure_time,stop_id,stop_sequence\n'
)


def stop_times(**trips: tuple[str, ...]) -> str:
    """Write ``stop_times.txt`` for some trips, each an hour later.

    Parameters
    ----------
    **trips : tuple[str, ...]
        Stops by trip id.

    Returns
    -------
    str
        The table.
    """
    return TIMES + ''.join(
        f'{trip},{hour}:00:00,{hour}:00:00,{stop},{order}\n'
        for hour, (trip, stops) in enumerate(trips.items(), start=10)
        for order, stop in enumerate(stops)
    )


@pytest.fixture(scope='module')
def patterns(timetable: Timetable) -> pd.DataFrame:
    """Return the patterns of the timetable piece.

    Parameters
    ----------
    timetable : Timetable
        The piece.

    Returns
    -------
    pd.DataFrame
        The patterns.
    """
    return build_patterns(timetable=timetable, monday=MONDAY)


def test_build_patterns_columns(patterns: pd.DataFrame) -> None:
    """The table has the columns, types and order later stages read."""
    assert patterns.columns.tolist() == [
        'pattern_id', 'operator', 'route', 'coach', 'direction', 'stops',
        'shape_id', *DAYS,
    ]
    assert patterns['pattern_id'].is_unique
    assert patterns['coach'].dtype == bool
    assert set(patterns[DAYS].dtypes) == {pd.Series([1]).dtype}
    keys = list(zip(
        patterns['operator'], patterns['route'], patterns['direction'],
        patterns['stops'],
    ))
    assert keys == sorted(keys)


def test_build_patterns_drops_duplicate_trips(
    patterns: pd.DataFrame,
) -> None:
    """A trip that the feed lists many times is counted once."""
    assert patterns.loc[
        patterns['operator'] == 'FLIX', 'wednesday',
    ].sum() == 1


def test_build_patterns_keeps_market_day_route(
    patterns: pd.DataFrame,
) -> None:
    """A Tuesday-only route has trips on Tuesday alone."""
    market = patterns[
        patterns['operator'].eq('A2BR') & patterns['route'].eq('18')
    ]
    totals = market[DAYS].sum()
    assert totals[totals > 0].index.tolist() == ['tuesday']


def test_build_patterns_keeps_sunday_only_route(
    load_feed: Callable[..., Timetable],
) -> None:
    """The week runs to its Sunday."""
    found = build_patterns(
        timetable=load_feed(calendar=(
            f'service_id,{",".join(DAYS)},start_date,end_date\n'
            'WK,0,0,0,0,0,0,1,20261201,20270131\n'
        )),
        monday=MONDAY,
    )
    assert found[DAYS].to_numpy().tolist() == [[0, 0, 0, 0, 0, 0, 1]]


def test_build_patterns_from_stops_not_headsigns(
    load_feed: Callable[..., Timetable],
) -> None:
    """Trips are grouped by their stops, whatever the headsign says."""
    found = build_patterns(
        timetable=load_feed(
            trips=(
                f'{TRIPS}R1,WK,T1,City,0,\nR1,WK,T2,Centre,0,\n'
                'R1,WK,T3,City,0,\n'
            ),
            stop_times=stop_times(
                T1=('S1', 'S2'), T2=('S1', 'S2'), T3=('S1', 'FAR'),
            ),
        ),
        monday=MONDAY,
    )
    assert dict(zip(found['stops'], found['monday'])) == {
        ('S1', 'S2'): 2, ('S1', 'FAR'): 1,
    }


def test_pattern_id_ignores_feed_ids(
    load_feed: Callable[..., Timetable],
) -> None:
    """A feed with every id renumbered gives the same pattern ids."""
    before = build_patterns(
        timetable=load_feed(
            trips=f'{TRIPS}R1,WK,T1,City,0,P1\n',
            stop_times=stop_times(T1=('S1', 'S2')),
        ),
        monday=MONDAY,
    )
    after = build_patterns(
        timetable=load_feed(
            routes='route_id,agency_id,route_short_name\nR9,A1,8\n',
            trips=f'{TRIPS}R9,NEW,T9,City,0,P9\n',
            stop_times=stop_times(T9=('S1', 'S2')),
            calendar=(
                f'service_id,{",".join(DAYS)},start_date,end_date\n'
                'NEW,1,1,1,1,1,0,0,20261201,20270131\n'
            ),
        ),
        monday=MONDAY,
    )
    wanted = sha1(b'SCCM|8|0|S1>S2').hexdigest()[:10]
    assert before['pattern_id'].tolist() == [wanted]
    assert after['pattern_id'].tolist() == [wanted]


@pytest.mark.parametrize(
    ('shapes', 'chosen'),
    [
        (('A', 'B', 'B'), 'B'),
        (('B', 'A', ''), 'A'),
        (('', '', 'B'), 'B'),
        (('', '', ''), ''),
    ],
)
def test_build_patterns_shape(
    load_feed: Callable[..., Timetable],
    shapes: tuple[str, str, str],
    chosen: str,
) -> None:
    """The commonest shape is chosen, then the lowest, then none."""
    rows = ''.join(
        f'R1,WK,T{number},City,0,{shape}\n'
        for number, shape in enumerate(shapes)
    )
    found = build_patterns(
        timetable=load_feed(
            trips=TRIPS + rows,
            stop_times=stop_times(
                T0=('S1', 'S2'), T1=('S1', 'S2'), T2=('S1', 'S2'),
            ),
        ),
        monday=MONDAY,
    )
    assert found['shape_id'].tolist() == [chosen]
