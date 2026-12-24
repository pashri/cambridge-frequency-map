"""Tests for choosing the week that the map shows."""
from dataclasses import replace
from datetime import date
from functools import partial
from pathlib import Path
from typing import Final

import pandas as pd
import pytest

from cfm.config import ConfigError
from cfm.gtfs import Calendar
from cfm.timetable import Timetable
from cfm.week import Terms, WeekError, load_terms, pick_week, week_problems

CONFIG: Final[Path] = Path(__file__).parents[1] / 'config'
FIRST_WEEK: Final[date] = date(2027, 1, 4)


@pytest.fixture(scope='module')
def terms() -> Terms:
    """Return the school terms of terms.toml.

    Returns
    -------
    Terms
        The terms.
    """
    return load_terms(path=CONFIG / 'terms.toml')


def with_extra_trip(
    *, timetable: Timetable, operator: str, route: str, day: date,
) -> Timetable:
    """Add one more trip of a route, on one day only.

    Parameters
    ----------
    timetable : Timetable
        The timetable to copy.
    operator : str
        Operator code.
    route : str
        Route number.
    day : date
        When the trip runs.

    Returns
    -------
    Timetable
        The copy, with a trip a second after midnight.
    """
    trips = timetable.trips
    trip = trips[
        trips['operator'].eq(operator) & trips['route'].eq(route)
    ].head(1).assign(trip_id='EXTRA', service_id='EXTRA', departure=1)
    change = pd.DataFrame({
        'service_id': ['EXTRA'],
        'date': [day.strftime('%Y%m%d')],
        'exception_type': ['1'],
    })
    return replace(
        timetable,
        trips=pd.concat([trips, trip], ignore_index=True),
        calendar=Calendar(
            weeks=timetable.calendar.weeks,
            changes=pd.concat([timetable.calendar.changes, change]),
        ),
    )


@pytest.mark.parametrize(('text', 'problem'), [
    ('', 'terms is not'),
    ('term = []\nbreaks = []', 'terms is not'),
    ('terms = 3\nbreaks = []', 'terms is not'),
    ('terms = [[2026-09-01]]\nbreaks = []', 'terms is not'),
    ('terms = []\nbreaks = [["2026-10-26", "2026-10-30"]]', 'breaks is not'),
    (
        'terms = [[2026-09-01T00:00:00, 2026-12-18T00:00:00]]\nbreaks = []',
        'terms is not',
    ),
])
def test_load_terms_wrong_shape(
    tmp_path: Path, text: str, problem: str,
) -> None:
    """Terms that are not pairs of days are refused with the path."""
    path = tmp_path / 'terms.toml'
    path.write_text(text, encoding='utf-8')
    with pytest.raises(ConfigError) as caught:
        load_terms(path=path)
    assert str(caught.value).startswith(f'{path}: {problem}')


@pytest.mark.parametrize(
    ('day', 'held'),
    [
        (date(2027, 1, 3), False),
        (date(2027, 1, 4), True),
        (date(2027, 3, 25), True),
        (date(2027, 3, 26), False),
        (date(2027, 2, 14), True),
        (date(2027, 2, 15), False),
        (date(2027, 2, 19), False),
        (date(2027, 2, 20), True),
    ],
)
def test_terms_holds(terms: Terms, day: date, held: bool) -> None:
    """First and last days count, and breaks are out of term."""
    assert terms.holds(day=day) is held


def test_pick_week_december_feed(
    timetable: Timetable, terms: Terms,
) -> None:
    """A feed from the Christmas holidays gives the first week of term."""
    assert pick_week(timetable=timetable, terms=terms) == FIRST_WEEK


def test_pick_week_skips_uneven_week(
    timetable: Timetable, terms: Terms,
) -> None:
    """A week with a one-day change is passed over for the next."""
    changed = with_extra_trip(
        timetable=timetable, operator='SCCM', route='1',
        day=date(2027, 1, 6),
    )
    assert pick_week(timetable=changed, terms=terms) == date(2027, 1, 11)


def test_pick_week_none(timetable: Timetable) -> None:
    """With no normal week the error says how to name one."""
    over = Terms(terms=((date(2026, 9, 1), date(2026, 12, 18)),), breaks=())
    with pytest.raises(WeekError, match='--week'):
        pick_week(timetable=timetable, terms=over)


def test_pick_week_stays_within_feed(timetable: Timetable) -> None:
    """A week after the feed ends is not normal for having no trips."""
    after = Terms(terms=((date(2027, 10, 4), date(2028, 7, 1)),), breaks=())
    with pytest.raises(WeekError):
        pick_week(timetable=timetable, terms=after)


def test_pick_week_skips_part_week(
    timetable: Timetable, terms: Terms,
) -> None:
    """A week that the feed ends within is not offered."""
    weeks = timetable.calendar.weeks
    changes = timetable.calendar.changes
    short = replace(
        timetable,
        calendar=Calendar(
            weeks=weeks[weeks['start_date'].le('20270107')].assign(
                end_date=weeks['end_date'].where(
                    weeks['end_date'].le('20270107'), '20270107',
                ),
            ),
            changes=changes[changes['date'].le('20270107')],
        ),
    )
    assert week_problems(
        timetable=short, monday=FIRST_WEEK, terms=terms,
    ) == []
    with pytest.raises(WeekError):
        pick_week(timetable=short, terms=terms)


def test_week_problems(timetable: Timetable, terms: Terms) -> None:
    """Holidays are reported, and a normal week has no problem."""
    problems = partial(week_problems, timetable=timetable, terms=terms)
    assert problems(monday=FIRST_WEEK) == []
    assert 'not in term' in problems(monday=date(2027, 2, 15))[0]
    assert 'bank holiday' in ' '.join(problems(monday=date(2026, 12, 28)))


def test_week_problems_part_of_week_in_term(
    timetable: Timetable, terms: Terms,
) -> None:
    """One weekday out of term is enough, and it is named."""
    found = week_problems(
        timetable=timetable, monday=date(2027, 3, 22), terms=terms,
    )
    assert found[0] == 'not in term: 2027-03-26'


def test_week_problems_weekend_bank_holiday(
    timetable: Timetable, terms: Terms,
) -> None:
    """A bank holiday on a Saturday counts."""
    found = week_problems(
        timetable=timetable, monday=date(2026, 12, 21), terms=terms,
    )
    assert '2026-12-26 is a bank holiday' in ' '.join(found)


def test_week_problems_day_differs(
    timetable: Timetable, terms: Terms,
) -> None:
    """A route with one more trip on Wednesday is named."""
    changed = with_extra_trip(
        timetable=timetable, operator='SCCM', route='1',
        day=date(2027, 1, 6),
    )
    found = week_problems(timetable=changed, monday=FIRST_WEEK, terms=terms)
    assert len(found) == 1
    assert 'SCCM:1 ' in found[0]


def test_week_problems_ignores_market_day_route(
    timetable: Timetable, terms: Terms,
) -> None:
    """A route that skips a day is not compared."""
    keys = [
        set(zip(trips['operator'], trips['route']))
        for trips in (
            timetable.running(day=date(2027, 1, day)) for day in (5, 6)
        )
    ]
    assert [('A2BR', '18') in found for found in keys] == [True, False]
    assert week_problems(
        timetable=timetable, monday=FIRST_WEEK, terms=terms,
    ) == []


def test_week_problems_ignores_coaches(
    timetable: Timetable, terms: Terms,
) -> None:
    """A coach can differ from day to day."""
    changed = with_extra_trip(
        timetable=timetable, operator='FLIX', route='UK066',
        day=date(2027, 1, 6),
    )
    assert week_problems(
        timetable=changed, monday=FIRST_WEEK, terms=terms,
    ) == []
