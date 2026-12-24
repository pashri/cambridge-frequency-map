"""The week of the timetable that the map shows."""
from collections.abc import Hashable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Final

from holidays import country_holidays

from cfm.config import ConfigError, read_toml
from cfm.timetable import Timetable

type Spans = tuple[tuple[date, date], ...]  # first and last days, included

DAYS_PER_WEEK: Final[int] = 7
WEEKDAYS: Final[slice] = slice(0, 5)  # Monday to Friday
MIDWEEK: Final[slice] = slice(1, 4)  # Tuesday to Thursday


class WeekError(Exception):
    """The timetable has no week that can be used."""


@dataclass(frozen=True, kw_only=True)
class Terms:
    """When schools are open.

    Attributes
    ----------
    terms : Spans
        First and last days of each term.
    breaks : Spans
        First and last days of each half-term break.
    """

    terms: Spans
    breaks: Spans

    def holds(self, *, day: date) -> bool:
        """Say whether a day is in term.

        Parameters
        ----------
        day : date
            The day. A weekend within a term is in it.

        Returns
        -------
        bool
            True when the day is in a term and not in a break.
        """
        return _within(day=day, spans=self.terms) and not _within(
            day=day, spans=self.breaks,
        )


def load_terms(*, path: Path) -> Terms:
    """Read the school terms.

    Parameters
    ----------
    path : Path
        A TOML file with ``terms`` and ``breaks``, each a list of first
        and last days.

    Returns
    -------
    Terms
        The terms.

    Raises
    ------
    ConfigError
        If either is missing or is not a list of pairs of days.
    """
    tables = read_toml(path=path)
    problems = [
        f'{key} is not a list of [first day, last day]'
        for key in ('terms', 'breaks')
        if not _are_spans(value=tables.get(key))
    ]
    if problems:
        raise ConfigError(f'{path}: {", ".join(problems)}')
    return Terms(
        terms=tuple((first, last) for first, last in tables['terms']),
        breaks=tuple((first, last) for first, last in tables['breaks']),
    )


def week_problems(
    *, timetable: Timetable, monday: date, terms: Terms,
) -> list[str]:
    """Find what stops a week from being a normal one.

    Parameters
    ----------
    timetable : Timetable
        The timetable.
    monday : date
        First day of the week.
    terms : Terms
        The school terms.

    Returns
    -------
    list[str]
        Weekdays out of term, bank holidays, and local routes that differ
        from Tuesday to Thursday. Empty when the week is normal.
    """
    days = [monday + timedelta(days=count) for count in range(DAYS_PER_WEEK)]
    out = [str(day) for day in days[WEEKDAYS] if not terms.holds(day=day)]
    closed = country_holidays('GB', subdiv='ENG')
    return [
        *([f'not in term: {", ".join(out)}'] if out else []),
        *(
            f'{day} is a bank holiday: {closed[day]}'
            for day in days
            if day in closed
        ),
        *(
            f'{route} is not the same from Tuesday to Thursday'
            for route in _uneven_routes(
                timetable=timetable, days=days[MIDWEEK],
            )
        ),
    ]


def covers_week(*, timetable: Timetable, monday: date) -> bool:
    """Say whether the timetable covers a whole week.

    Parameters
    ----------
    timetable : Timetable
        The timetable.
    monday : date
        First day of the week.

    Returns
    -------
    bool
        True when its calendar spans Monday to Sunday.
    """
    first, last = timetable.calendar.span
    return first <= monday <= last - timedelta(days=DAYS_PER_WEEK - 1)


def pick_week(*, timetable: Timetable, terms: Terms) -> date:
    """Find the first normal week that the timetable covers whole.

    Parameters
    ----------
    timetable : Timetable
        The timetable.
    terms : Terms
        The school terms.

    Returns
    -------
    date
        Its Monday.

    Raises
    ------
    WeekError
        If no week is normal.
    """
    first, last = timetable.calendar.span
    monday = first + timedelta(days=-first.weekday() % DAYS_PER_WEEK)
    while covers_week(timetable=timetable, monday=monday):
        if not week_problems(
            timetable=timetable, monday=monday, terms=terms,
        ):
            return monday
        monday += timedelta(days=DAYS_PER_WEEK)
    raise WeekError(
        f'no normal week from {first} to {last}; choose one with --week',
    )


def _within(*, day: date, spans: Spans) -> bool:
    """Say whether a day is in any of some spans.

    Parameters
    ----------
    day : date
        The day.
    spans : Spans
        First and last days.

    Returns
    -------
    bool
        True when it is.
    """
    return any(first <= day <= last for first, last in spans)


def _uneven_routes(*, timetable: Timetable, days: list[date]) -> list[str]:
    """Find the local routes whose trips change between some days.

    Parameters
    ----------
    timetable : Timetable
        The timetable.
    days : list[date]
        Days to compare.

    Returns
    -------
    list[str]
        Operator and number of each route, sorted. A route that does not
        run on every one of the days is left out.
    """
    found = [_local_trips(timetable=timetable, day=day) for day in days]
    shared = set(found[0]).intersection(*found[1:])
    return sorted(
        route
        for route in shared
        if any(trips[route] != found[0][route] for trips in found[1:])
    )


def _local_trips(
    *, timetable: Timetable, day: date,
) -> dict[str, set[tuple[Hashable, ...]]]:
    """List the trips of each local route on a day.

    Parameters
    ----------
    timetable : Timetable
        The timetable.
    day : date
        The day.

    Returns
    -------
    dict[str, set[tuple[Hashable, ...]]]
        Direction, stops and departure of each trip, by operator and
        number such as ``SCCM:8``.
    """
    trips = timetable.running(day=day)
    found: dict[str, set[tuple[Hashable, ...]]] = {}
    for operator, route, *trip in trips.loc[
        ~trips['coach'],
        ['operator', 'route', 'direction', 'stops', 'departure'],
    ].itertuples(index=False, name=None):
        found.setdefault(f'{operator}:{route}', set()).add(tuple(trip))
    return found


def _are_spans(*, value: Any) -> bool:
    """Decide if a value is a list of first and last days.

    Parameters
    ----------
    value : Any
        The value.

    Returns
    -------
    bool
        True when each item is a pair of dates without a time, and for an
        empty list.
    """
    return isinstance(value, list) and all(
        isinstance(span, list)
        and len(span) == 2
        and all(
            isinstance(day, date) and not isinstance(day, datetime)
            for day in span
        )
        for span in value
    )
