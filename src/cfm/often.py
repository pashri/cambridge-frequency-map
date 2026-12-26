"""How often each route runs, in words."""
from collections.abc import Collection, Mapping, Sequence
from typing import Final

import numpy as np
import pandas as pd

from cfm.counts import COACH_ROUTE
from cfm.gtfs import WEEKDAY_COLUMNS

WEEKDAYS: Final[tuple[str, ...]] = WEEKDAY_COLUMNS[:5]
HOUR: Final[int] = 3600  # seconds
NORMAL: Final[str] = 'wednesday'  # the day whose midday is measured
CLOSE: Final[float] = 5  # minutes between an even gap and the middle one
EVEN: Final[float] = 0.75  # share of the gaps that are close, at least
ROUND: Final[int] = 5  # minutes; a gap within one of a multiple is that
MANY: Final[int] = 8  # buses a day; with more, those at midday are told
BUSY: Final[float] = 4  # buses an hour; with fewer, uneven gaps are told
PLACE: Final[list[str]] = ['direction', 'stop_id']


def list_calls(
    *,
    patterns: pd.DataFrame,
    times: pd.DataFrame,
    inside: Collection[str],
    routes: Mapping[str, str],
) -> pd.DataFrame:
    """List every bus at every stop on the map that it leaves.

    Parameters
    ----------
    patterns : pd.DataFrame
        ``pattern_id``, ``direction`` and ``stops``.
    times : pd.DataFrame
        ``pattern_id``, ``times`` and a flag for each day.
    inside : Collection[str]
        The stops on the map.
    routes : Mapping[str, str]
        Route of each pattern. Coaches are left out.

    Returns
    -------
    pd.DataFrame
        ``route``, ``direction``, ``stop_id``, ``time`` in seconds after
        midnight and a flag for each day. A bus that is at a stop twice is
        there once, and it is not at its last stop.
    """
    buses = times.reset_index(drop=True).merge(
        patterns[['pattern_id', 'direction', 'stops']], on='pattern_id',
    )
    buses = buses.assign(
        route=buses['pattern_id'].map(routes),
        bus=buses.index,
        stop_id=buses['stops'].map(lambda stops: list(stops)[:-1]),
        time=buses['times'].map(lambda clock: list(clock)[:-1]),
    )
    calls = buses[buses['route'] != COACH_ROUTE].explode(['stop_id', 'time'])
    calls = calls[calls['stop_id'].isin(inside) & calls['time'].notna()]
    return calls.drop_duplicates(['bus', 'stop_id']).reset_index(drop=True)[
        ['route', *PLACE, 'time', *WEEKDAY_COLUMNS]
    ]


def route_words(
    *,
    calls: pd.DataFrame,
    band: tuple[float, float],
    thresholds: Sequence[float],
    lines: Mapping[str, str],
) -> dict[str, str]:
    """Say how often each route runs.

    Parameters
    ----------
    calls : pd.DataFrame
        The buses at each stop, from `list_calls`.
    band : tuple[float, float]
        The hours of midday.
    thresholds : Sequence[float]
        Least buses an hour of each class.
    lines : Mapping[str, str]
        The route that each route is drawn as.

    Returns
    -------
    dict[str, str]
        The words by route. A route that shares a line of a better class
        than its own has the words of the line, and the routes it shares
        with.
    """
    words = {}
    for route, own in calls.groupby('route'):
        others = [
            other
            for other in calls['route'].unique()
            if other != route and lines[other] == lines[str(route)]
        ]
        line = calls[calls['route'].isin([route, *others])]
        ranks = [
            sum(_rate(calls=part, band=band) >= least for least in thresholds)
            for part in (own, line)
        ]
        if ranks[0] < ranks[1]:
            numbers = ' and '.join(
                other.partition(':')[2] for other in sorted(others)
            )
            words[str(route)] = (
                f'{often(calls=line, band=band)} with {numbers}'
            )
        else:
            words[str(route)] = often(calls=own, band=band)
    return words


def often(*, calls: pd.DataFrame, band: tuple[float, float]) -> str:
    """Say how often the buses of a route run.

    Parameters
    ----------
    calls : pd.DataFrame
        Its buses at each stop.
    band : tuple[float, float]
        The hours of midday.

    Returns
    -------
    str
        The days for a route that does not run every weekday, the buses a
        day for one with less than one an hour at midday, and the time
        between them for the others.
    """
    days = [day for day in WEEKDAY_COLUMNS if calls[day].any()]
    if not set(WEEKDAYS) <= set(days):
        return f'{_listed([day[:3].title() for day in days])} only'
    midday = _midday(calls=calls, band=band)
    if len(midday) < band[1] - band[0]:
        return _a_day(calls=calls, midday=len(midday))
    gaps = np.diff(midday) / 60
    middle = float(np.median(gaps))
    even = gaps[np.abs(gaps - middle) <= CLOSE]
    if len(even) >= EVEN * len(gaps):
        return _every(minutes=round(float(even.mean())))
    if _rate(calls=calls, band=band) >= BUSY:
        return f'{_rate(calls=calls, band=band):.0f} an hour, uneven'
    return f'every {gaps.min():.0f}–{gaps.max():.0f} min'


def _midday(
    *, calls: pd.DataFrame, band: tuple[float, float],
) -> list[float]:
    """List the buses at midday at the busiest stop.

    Parameters
    ----------
    calls : pd.DataFrame
        The buses at each stop.
    band : tuple[float, float]
        The hours of midday.

    Returns
    -------
    list[float]
        Their times in one direction, in order, in seconds after midnight.
    """
    start, stop = (hour * HOUR for hour in band)
    shown = calls[
        calls[NORMAL] & calls['time'].ge(start) & calls['time'].lt(stop)
    ]
    if shown.empty:
        return []
    _, busiest = max(
        shown.groupby(PLACE), key=lambda group: len(group[1]),
    )
    return sorted(busiest['time'])


def _rate(*, calls: pd.DataFrame, band: tuple[float, float]) -> float:
    """Count the buses an hour at midday.

    Parameters
    ----------
    calls : pd.DataFrame
        The buses at each stop.
    band : tuple[float, float]
        The hours of midday.

    Returns
    -------
    float
        The rate at the busiest stop.
    """
    return len(_midday(calls=calls, band=band)) / (band[1] - band[0])


def _a_day(*, calls: pd.DataFrame, midday: int) -> str:
    """Say how many buses run in a day.

    Parameters
    ----------
    calls : pd.DataFrame
        The buses at each stop.
    midday : int
        How many run at midday.

    Returns
    -------
    str
        The least and the most on a weekday, at the busiest stop, and those
        at midday when there are many others.
    """
    counts = [
        int(calls[calls[day]].groupby(PLACE).size().max())
        for day in WEEKDAYS
    ]
    least, most = min(counts), max(counts)
    text = f'{most} a day' if least == most else f'{least}–{most} a day'
    if most <= MANY:
        return text
    return f'{text}, {midday or "none"} at midday'


def _every(*, minutes: int) -> str:
    """Say the time between two buses.

    Parameters
    ----------
    minutes : int
        The time.

    Returns
    -------
    str
        The words, with the nearest multiple of five when it is one minute
        away.
    """
    near = round(minutes / ROUND) * ROUND
    if abs(minutes - near) <= 1:
        minutes = near
    return 'every hour' if minutes == 60 else f'every {minutes} min'


def _listed(names: Sequence[str]) -> str:
    """Join names with commas and an "and".

    Parameters
    ----------
    names : Sequence[str]
        The names.

    Returns
    -------
    str
        The list.
    """
    return ' and '.join(filter(None, [', '.join(names[:-1]), names[-1]]))
