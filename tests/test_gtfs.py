"""Tests for reading and checking a timetable feed."""
from collections.abc import Callable
from pathlib import Path
from typing import Final

import pytest

from cfm.gtfs import feed_problems, feed_version, read_table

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
