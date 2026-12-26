"""What the web page shows, from ``web.toml``."""
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cfm.gtfs import WEEKDAY_COLUMNS
from cfm.settings import SettingsError, key_problems, read_toml

__all__ = ['TimeBand', 'WebSettings', 'load_web']


@dataclass(frozen=True, kw_only=True)
class TimeBand:
    """A part of the week to show the buses of.

    Attributes
    ----------
    name : str
        Part of the names of its files.
    title : str
        What to call it.
    words : str
        Its days and hours in words.
    days : tuple[str, ...]
        The days whose mean is shown.
    hours : tuple[float, float]
        The hours of the day.
    """

    name: str
    title: str
    words: str
    days: tuple[str, ...]
    hours: tuple[float, float]

    @property
    def day(self) -> str:
        """The day whose times are put in words, in the middle of them."""
        return self.days[len(self.days) // 2]


@dataclass(frozen=True, kw_only=True)
class WebSettings:
    """Everything in ``web.toml``.

    Attributes
    ----------
    times : tuple[TimeBand, ...]
        The parts of the week. The poster shows the first.
    operators : Mapping[str, str]
        Name of each operator, by its code.
    """

    times: tuple[TimeBand, ...]
    operators: Mapping[str, str]


def load_web(*, path: Path, band: tuple[float, float]) -> WebSettings:
    """Read what the web page shows.

    Parameters
    ----------
    path : Path
        The TOML file.
    band : tuple[float, float]
        The hours that the poster shows.

    Returns
    -------
    WebSettings
        The settings.

    Raises
    ------
    SettingsError
        If a key is missing or unknown, or a value is wrong.
    """
    tables = read_toml(path=path)
    times, operators = tables.pop('time', []), tables.pop('operators', {})
    problems = [f'unknown {name}' for name in sorted(tables)]
    problems += [
        problem
        for number, table in enumerate(times, start=1)
        for problem in _time_problems(table=table, prefix=f'time {number}: ')
    ]
    if not all(isinstance(name, str) for name in operators.values()):
        problems.append('operators is not a table of texts')
    if not times:
        problems.append('missing time')
    elif not problems and tuple(times[0]['hours']) != tuple(band):
        problems.append('the first time does not have the hours of map.toml')
    if problems:
        raise SettingsError(f'{path}: {", ".join(problems)}')
    return WebSettings(operators=operators, times=tuple(
        TimeBand(**{
            **table,
            'days': tuple(table['days']),
            'hours': tuple(table['hours']),
        })
        for table in times
    ))


def _time_problems(*, table: Mapping[str, Any], prefix: str) -> list[str]:
    """Find what is wrong with a part of the week.

    Parameters
    ----------
    table : Mapping[str, Any]
        Its table.
    prefix : str
        Put before each problem.

    Returns
    -------
    list[str]
        One text for each problem, empty when fine.
    """
    problems = key_problems(kind=TimeBand, table=table, prefix=prefix)
    if problems:
        return problems
    problems += [
        f'{prefix}{name} is not a text'
        for name in ('name', 'title', 'words')
        if not (isinstance(table[name], str) and table[name].strip())
    ]
    days, hours = table['days'], table['hours']
    if not (days and set(days) <= set(WEEKDAY_COLUMNS)):
        problems.append(f'{prefix}days are not days of the week')
    if not (
        len(hours) == 2
        and all(isinstance(hour, int | float) for hour in hours)
        and 0 <= hours[0] < hours[1]
    ):
        problems.append(f'{prefix}hours are not a start and an end')
    return problems
