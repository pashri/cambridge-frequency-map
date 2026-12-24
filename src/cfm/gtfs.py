"""Read and check a GTFS timetable feed."""
import calendar
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Final

import pandas as pd

REQUIRED_TABLES: Final[tuple[str, ...]] = (
    'agency', 'stops', 'routes', 'trips', 'stop_times',
)
CALENDAR_TABLES: Final[tuple[str, ...]] = ('calendar', 'calendar_dates')
WEEKDAY_COLUMNS: Final[tuple[str, ...]] = tuple(
    day.name.lower() for day in calendar.Day
)
CALENDAR_COLUMNS: Final[tuple[str, ...]] = (
    'service_id', *WEEKDAY_COLUMNS, 'start_date', 'end_date',
)
CHANGE_COLUMNS: Final[tuple[str, ...]] = (
    'service_id', 'date', 'exception_type',
)
DATE_FORMAT: Final[str] = '%Y%m%d'
RUNS: Final[str] = '1'
ADDED: Final[str] = '1'
SECONDS_PER_MINUTE: Final[int] = 60
SECONDS_PER_HOUR: Final[int] = 3600


@dataclass(frozen=True, kw_only=True)
class Calendar:
    """The days that each service runs.

    Attributes
    ----------
    weeks : pd.DataFrame
        Rows of ``calendar.txt``, as text.
    changes : pd.DataFrame
        Rows of ``calendar_dates.txt``, as text. A service can be here
        and not in ``weeks``.
    """

    weeks: pd.DataFrame
    changes: pd.DataFrame

    @property
    def span(self) -> tuple[date, date]:
        """Return the first and last dates that the calendar covers.

        Returns
        -------
        tuple[date, date]
            Both dates are included.
        """
        added = self.changes['exception_type'].eq(ADDED)
        dates = [
            *self.weeks['start_date'],
            *self.weeks['end_date'],
            *self.changes.loc[added, 'date'],
        ]
        return date.fromisoformat(min(dates)), date.fromisoformat(max(dates))

    def services_on(self, *, day: date) -> frozenset[str]:
        """Find the services that run on a day.

        Parameters
        ----------
        day : date
            The day.

        Returns
        -------
        frozenset[str]
            Service ids.
        """
        text = day.strftime(DATE_FORMAT)
        weekly = self.weeks.loc[
            self.weeks[WEEKDAY_COLUMNS[day.weekday()]].eq(RUNS)
            & self.weeks['start_date'].le(text)
            & self.weeks['end_date'].ge(text),
            'service_id',
        ]
        changes = self.changes[self.changes['date'].eq(text)]
        added = changes['exception_type'].eq(ADDED)
        return frozenset(weekly).difference(
            changes.loc[~added, 'service_id'],
        ).union(changes.loc[added, 'service_id'])


def read_table(
    *, path: Path, name: str, columns: Sequence[str],
) -> pd.DataFrame:
    """Read some columns of one table as text.

    Parameters
    ----------
    path : Path
        Feed zip.
    name : str
        Name of the table, without ``.txt``.
    columns : Sequence[str]
        Columns to read.

    Returns
    -------
    pd.DataFrame
        The columns in the order asked for. Empty cells, and columns the
        table does not have, are ``''``.

    Raises
    ------
    KeyError
        If the feed does not have the table.
    """
    with zipfile.ZipFile(path) as archive:
        with archive.open(f'{name}.txt') as raw:
            header = pd.read_csv(raw, encoding='utf-8-sig', nrows=0).columns
        # One column is always read, so that the rows are counted.
        kept = set(header.intersection(list(columns))) or {header[0]}
        with archive.open(f'{name}.txt') as raw:
            rows = pd.read_csv(
                raw,
                dtype=str,
                encoding='utf-8-sig',
                index_col=False,
                na_filter=False,
                usecols=lambda column: column in kept,
            )
    return rows.reindex(columns=list(columns), fill_value='')


def feed_problems(*, path: Path) -> list[str]:
    """Find what stops a feed from being used.

    Parameters
    ----------
    path : Path
        Feed zip.

    Returns
    -------
    list[str]
        Missing tables, or a calendar on which nothing runs. Empty when
        fine.
    """
    tables = _table_names(path=path)
    problems = [
        f'{name}.txt is missing'
        for name in REQUIRED_TABLES
        if name not in tables
    ]
    if tables.isdisjoint(CALENDAR_TABLES):
        problems.append('no calendar')
    elif not _any_service(path=path, tables=tables):
        problems.append('no service runs')
    return problems


def feed_version(*, path: Path) -> str:
    """Read the version a feed gives itself.

    Parameters
    ----------
    path : Path
        Feed zip.

    Returns
    -------
    str
        The version, or ``''`` when the feed does not give one.
    """
    if 'feed_info' not in _table_names(path=path):
        return ''
    rows = read_table(path=path, name='feed_info', columns=['feed_version'])
    return next(iter(rows['feed_version']), '')


def parse_time(*, value: str) -> int:
    """Convert a time of day to seconds.

    Parameters
    ----------
    value : str
        Time as ``HH:MM:SS``. The hour passes 23 after midnight.

    Returns
    -------
    int
        Seconds after midnight at the start of the service day.
    """
    hours, minutes, seconds = map(int, value.split(':'))
    return hours * SECONDS_PER_HOUR + minutes * SECONDS_PER_MINUTE + seconds


def load_calendar(*, path: Path) -> Calendar:
    """Read the days that each service runs.

    Parameters
    ----------
    path : Path
        Feed zip. It can leave out one of the two calendar tables.

    Returns
    -------
    Calendar
        The calendar.
    """
    tables = _table_names(path=path)
    weeks, changes = (
        read_table(path=path, name=name, columns=columns)
        if name in tables
        else pd.DataFrame(columns=list(columns), dtype=str)
        for name, columns in (
            ('calendar', CALENDAR_COLUMNS),
            ('calendar_dates', CHANGE_COLUMNS),
        )
    )
    return Calendar(weeks=weeks, changes=changes)


def _table_names(*, path: Path) -> set[str]:
    """List the tables of a feed.

    Parameters
    ----------
    path : Path
        Feed zip.

    Returns
    -------
    set[str]
        Names without ``.txt``.
    """
    with zipfile.ZipFile(path) as archive:
        return {name.removesuffix('.txt') for name in archive.namelist()}


def _any_service(*, path: Path, tables: set[str]) -> bool:
    """Say whether any service runs on any day.

    Parameters
    ----------
    path : Path
        Feed zip.
    tables : set[str]
        Tables the feed has.

    Returns
    -------
    bool
        True when a service has a weekday or an added date.
    """
    if 'calendar' in tables:
        weeks = read_table(
            path=path, name='calendar', columns=WEEKDAY_COLUMNS,
        )
        if weeks.eq(RUNS).to_numpy().any():
            return True
    if 'calendar_dates' in tables:
        dates = read_table(
            path=path, name='calendar_dates', columns=['exception_type'],
        )
        return bool(dates['exception_type'].eq(ADDED).any())
    return False
