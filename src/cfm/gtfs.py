"""Read and check a GTFS timetable feed."""
import calendar
import zipfile
from collections.abc import Sequence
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
RUNS: Final[str] = '1'
ADDED: Final[str] = '1'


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
