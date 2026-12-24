"""Tests for the times of every bus of a week."""
from collections.abc import Callable
from datetime import date
from typing import Final

import pandas as pd
import pytest

from cfm.gtfs import WEEKDAY_COLUMNS
from cfm.patterns import build_patterns
from cfm.times import build_times
from cfm.timetable import Timetable

MONDAY: Final[date] = date(2027, 1, 4)
DAYS: Final[list[str]] = list(WEEKDAY_COLUMNS)
CALENDAR: Final[str] = (
    f'service_id,{",".join(DAYS)},start_date,end_date\n'
    'MON,1,0,0,0,0,0,0,20261201,20270131\n'
    'TUE,0,1,0,0,0,0,0,20261201,20270131\n'
    'BOTH,1,1,0,0,0,0,0,20261201,20270131\n'
)
EARLY: Final[tuple[str, ...]] = ('10:00:00', '10:05:00', '10:20:00')
LATE: Final[tuple[str, ...]] = ('10:00:00', '10:06:00', '10:15:00')
BLANK: Final[tuple[str, ...]] = ('10:00:00', '', '10:20:00')
EARLY_SECONDS: Final[list[float]] = [36000, 36300, 37200]
LATE_SECONDS: Final[list[float]] = [36000, 36360, 36900]


@pytest.fixture
def load_buses(
    load_feed: Callable[..., Timetable],
) -> Callable[..., pd.DataFrame]:
    """Give a function that builds the times of trips on one route.

    Parameters
    ----------
    load_feed : Callable[..., Timetable]
        Loads a feed.

    Returns
    -------
    Callable[..., pd.DataFrame]
        Takes the service and the times of each trip.
    """
    def build(*trips: tuple[str, tuple[str, ...]]) -> pd.DataFrame:
        """Build the times.

        Parameters
        ----------
        *trips : tuple[str, tuple[str, ...]]
            Service of each trip and its times at S1, S2 and FAR.

        Returns
        -------
        pd.DataFrame
            One row per bus.
        """
        timetable = load_feed(
            calendar=CALENDAR,
            trips='route_id,service_id,trip_id\n' + ''.join(
                f'R1,{service},T{number}\n'
                for number, (service, _) in enumerate(trips)
            ),
            stop_times=(
                'trip_id,departure_time,stop_id,stop_sequence\n'
                + ''.join(
                    f'T{number},{time},{stop},{order}\n'
                    for number, (_, times) in enumerate(trips)
                    for order, (time, stop) in enumerate(
                        zip(times, ('S1', 'S2', 'FAR'), strict=True),
                    )
                )
            ),
        )
        return build_times(timetable=timetable, monday=MONDAY)

    return build


def days_of(*, buses: pd.DataFrame) -> list[list[str]]:
    """List the days that each bus runs.

    Parameters
    ----------
    buses : pd.DataFrame
        One row per bus.

    Returns
    -------
    list[list[str]]
        Names of the days, by row.
    """
    return [
        [day for day in DAYS if row[day]]
        for row in buses.to_dict(orient='records')
    ]


def test_build_times_one_row_per_bus(
    load_buses: Callable[..., pd.DataFrame],
) -> None:
    """A trip on two days is one row, with its times in seconds."""
    buses = load_buses(('BOTH', EARLY))
    assert buses.columns.tolist() == [
        'pattern_id', 'departure', 'times', *DAYS,
    ]
    assert buses['departure'].tolist() == [36000]
    assert buses['departure'].dtype == 'int64'
    assert buses['times'].tolist() == [EARLY_SECONDS]
    assert set(buses[DAYS].dtypes) == {pd.Series([True]).dtype}
    assert days_of(buses=buses) == [['monday', 'tuesday']]


@pytest.mark.parametrize(
    ('trips', 'times', 'days'),
    [
        (
            [('MON', LATE), ('MON', EARLY)],
            [EARLY_SECONDS],
            [['monday']],
        ),
        (
            [('MON', EARLY), ('TUE', EARLY)],
            [EARLY_SECONDS],
            [['monday', 'tuesday']],
        ),
        (
            [('MON', LATE), ('TUE', EARLY)],
            [EARLY_SECONDS, LATE_SECONDS],
            [['tuesday'], ['monday']],
        ),
        (
            [('BOTH', LATE), ('MON', EARLY)],
            [EARLY_SECONDS, LATE_SECONDS],
            [['monday'], ['tuesday']],
        ),
    ],
)
def test_build_times_repeated_departure_is_one_bus(
    load_buses: Callable[..., pd.DataFrame],
    trips: list[tuple[str, tuple[str, ...]]],
    times: list[list[float]],
    days: list[list[str]],
) -> None:
    """One bus leaves at a time each day, with the times sorting first."""
    buses = load_buses(*trips)
    assert buses['times'].tolist() == times
    assert days_of(buses=buses) == days


def test_build_times_sorted(
    load_buses: Callable[..., pd.DataFrame], timetable: Timetable,
) -> None:
    """Rows are in order of pattern, then departure as a number."""
    buses = load_buses(
        ('MON', ('10:00:00', '10:05:00', '10:20:00')),
        ('MON', ('9:00:00', '9:05:00', '9:20:00')),
    )
    assert buses['departure'].tolist() == [32400, 36000]
    every = build_times(timetable=timetable, monday=MONDAY)
    keys = list(zip(every['pattern_id'], every['departure'], every['times']))
    assert keys == sorted(keys)


def test_build_times_agrees_with_patterns(timetable: Timetable) -> None:
    """Each pattern has as many buses a day as its count of trips."""
    buses = build_times(timetable=timetable, monday=MONDAY)
    patterns = build_patterns(timetable=timetable, monday=MONDAY)
    pd.testing.assert_frame_equal(
        buses.groupby('pattern_id')[DAYS].sum(),
        patterns.set_index('pattern_id')[DAYS].sort_index(),
    )


def test_build_times_blank_time(
    load_buses: Callable[..., pd.DataFrame],
) -> None:
    """A stop with no time in the feed has none here."""
    buses = load_buses(('MON', BLANK))
    assert buses['times'].tolist() == [
        pytest.approx([36000, float('nan'), 37200], nan_ok=True),
    ]


def test_build_times_blank_times_are_equal(
    load_buses: Callable[..., pd.DataFrame],
) -> None:
    """Buses with the same blank are joined, and a blank sorts last."""
    joined = load_buses(('MON', BLANK), ('TUE', BLANK))
    assert days_of(buses=joined) == [['monday', 'tuesday']]
    timed = load_buses(('MON', BLANK), ('MON', EARLY))
    assert timed['times'].tolist() == [EARLY_SECONDS]
