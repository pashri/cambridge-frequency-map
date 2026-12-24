"""Tests for reading and checking a timetable feed."""
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Final

import pytest

from cfm.gtfs import (
    Calendar,
    feed_problems,
    feed_version,
    load_calendar,
    parse_time,
    read_table,
)

ALL_ZERO_WEEKDAYS: Final[str] = (
    'service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,'
    'start_date,end_date\n'
    'WK,0,0,0,0,0,0,0,20261201,20270131\n'
)
ONLY_REMOVALS: Final[str] = (
    'service_id,date,exception_type\nWK,20261225,2\n'
)
ONLY_ADDITIONS: Final[str] = (
    'service_id,date,exception_type\nWK,20261224,1\n'
)


@pytest.fixture(scope='module')
def fixture_calendar(buses_zip: Path) -> Calendar:
    """Return the calendar of the timetable piece.

    Parameters
    ----------
    buses_zip : Path
        The piece.

    Returns
    -------
    Calendar
        The calendar.
    """
    return load_calendar(path=buses_zip)


@pytest.mark.parametrize(
    ('change', 'problem'),
    [
        ({'trips': None}, 'trips.txt is missing'),
        ({'calendar': None, 'calendar_dates': None}, 'no calendar'),
        (
            {'calendar': None, 'calendar_dates': ONLY_REMOVALS},
            'no service runs',
        ),
        ({'calendar': ALL_ZERO_WEEKDAYS}, 'no service runs'),
        ({}, None),
        ({'calendar': None, 'calendar_dates': ONLY_ADDITIONS}, None),
        (
            {
                'calendar': ALL_ZERO_WEEKDAYS,
                'calendar_dates': ONLY_ADDITIONS,
            },
            None,
        ),
    ],
)
def test_feed_problems(
    make_feed: Callable[..., Path],
    change: dict[str, str | None],
    problem: str | None,
) -> None:
    """A feed needs its tables and a service that runs."""
    problems = feed_problems(path=make_feed(**change))
    assert problems == ([] if problem is None else [problem])


def test_read_table_bom_and_missing_column(
    make_feed: Callable[..., Path],
) -> None:
    """A BOM and CRLF are dropped and a missing column is empty."""
    feed = make_feed(stops='\ufeffstop_id,stop_name\r\nS1,Drummer St\r\n')
    rows = read_table(
        path=feed, name='stops', columns=['stop_id', 'platform_code'],
    )
    assert rows.columns.tolist() == ['stop_id', 'platform_code']
    assert rows['stop_id'].tolist() == ['S1']
    assert rows['platform_code'].tolist() == ['']


def test_read_table_no_known_column(make_feed: Callable[..., Path]) -> None:
    """Every row is kept when the table has none of the columns."""
    feed = make_feed(stops='stop_id,stop_name\nS1,Drummer St\nS2,Hills Rd\n')
    rows = read_table(path=feed, name='stops', columns=['platform_code'])
    assert rows.columns.tolist() == ['platform_code']
    assert rows['platform_code'].tolist() == ['', '']


def test_read_table_keeps_text(make_feed: Callable[..., Path]) -> None:
    """Codes keep their zeros, and empty or NA-like cells stay text."""
    feed = make_feed(stops='stop_name,stop_id,note\nNA,0500,\nnull,007\n')
    rows = read_table(
        path=feed, name='stops', columns=['stop_id', 'stop_name', 'note'],
    )
    assert rows['stop_id'].tolist() == ['0500', '007']
    assert rows['stop_name'].tolist() == ['NA', 'null']
    assert rows['note'].tolist() == ['', '']


@pytest.mark.parametrize(
    ('feed_info', 'version'),
    [
        (None, ''),
        (
            'feed_publisher_name,feed_version\nBODS,20261223_0605\n',
            '20261223_0605',
        ),
        ('feed_publisher_name\nBODS\n', ''),
        ('feed_publisher_name,feed_version\n', ''),
    ],
)
def test_feed_version(
    make_feed: Callable[..., Path], feed_info: str | None, version: str,
) -> None:
    """The version is empty when the feed does not give one."""
    assert feed_version(path=make_feed(feed_info=feed_info)) == version


@pytest.mark.parametrize(
    ('value', 'seconds'),
    [('00:00:00', 0), ('10:02:03', 36123), ('9:00:00', 32400)],
)
def test_parse_time(value: str, seconds: int) -> None:
    """Hours, minutes and seconds all count."""
    assert parse_time(value=value) == seconds


def test_parse_time_after_midnight() -> None:
    """Hours pass 23 on a trip that runs after midnight."""
    assert parse_time(value='25:10:00') == 90600


def test_services_on_weekday(make_feed: Callable[..., Path]) -> None:
    """A service runs on the weekdays that are set."""
    services = load_calendar(path=make_feed())
    assert services.services_on(day=date(2026, 12, 4)) == {'WK'}
    assert services.services_on(day=date(2026, 12, 5)) == frozenset()


def test_services_on_end_date_is_inclusive(
    make_feed: Callable[..., Path],
) -> None:
    """A service runs on its first and last dates, and not beyond."""
    services = load_calendar(path=make_feed(calendar=(
        'service_id,monday,tuesday,wednesday,thursday,friday,saturday,'
        'sunday,start_date,end_date\n'
        'WK,1,1,1,1,1,1,1,20261201,20261203\n'
    )))
    running = [
        day
        for day in range(1, 7)
        if services.services_on(day=date(2026, 12, day))
    ]
    assert running == [1, 2, 3]
    assert not services.services_on(day=date(2026, 11, 30))


def test_services_on_removal_beats_calendar(
    make_feed: Callable[..., Path],
) -> None:
    """A removed date does not run, and the next one does."""
    services = load_calendar(path=make_feed(calendar_dates=ONLY_REMOVALS))
    assert services.services_on(day=date(2026, 12, 25)) == frozenset()
    assert services.services_on(day=date(2026, 12, 28)) == {'WK'}


@pytest.mark.parametrize(
    ('service', 'day'),
    [
        ('97', date(2027, 1, 5)),  # A2BR:75
        ('35792', date(2026, 12, 28)),  # WHIP:U1
    ],
)
def test_services_on_service_only_in_calendar_dates(
    fixture_calendar: Calendar, service: str, day: date,
) -> None:
    """A service that only has added dates runs on them."""
    assert service not in set(fixture_calendar.weeks['service_id'])
    assert service in fixture_calendar.services_on(day=day)


def test_services_on_no_calendar_table(
    make_feed: Callable[..., Path],
) -> None:
    """Added dates are enough."""
    services = load_calendar(
        path=make_feed(calendar=None, calendar_dates=ONLY_ADDITIONS),
    )
    assert services.services_on(day=date(2026, 12, 24)) == {'WK'}
    assert services.services_on(day=date(2026, 12, 25)) == frozenset()
    assert services.span == (date(2026, 12, 24), date(2026, 12, 24))


def test_calendar_span(make_feed: Callable[..., Path]) -> None:
    """Added dates stretch the span and removed ones do not."""
    services = load_calendar(path=make_feed(calendar_dates=(
        'service_id,date,exception_type\n'
        'WK,20261101,2\nXX,20270214,1\n'
    )))
    assert services.span == (date(2026, 12, 1), date(2027, 2, 14))
