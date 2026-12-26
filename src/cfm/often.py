"""How often each route runs, in words."""
from collections.abc import Collection, Mapping, Sequence
from typing import Final

import numpy as np
import pandas as pd

from cfm.counts import COACH_ROUTE
from cfm.gtfs import WEEKDAY_COLUMNS
from cfm.poster_settings import Ends

WEEKDAYS: Final[tuple[str, ...]] = WEEKDAY_COLUMNS[:5]
HOUR: Final[int] = 3600  # seconds
NORMAL: Final[str] = 'wednesday'  # the day whose midday is measured
CLOSE: Final[float] = 5  # minutes between an even gap and the middle one
EVEN: Final[float] = 0.8  # share of the gaps that are close, at least
ROUND: Final[int] = 5  # minutes; a gap within one of a multiple is that
MANY: Final[int] = 8  # buses a day; with more, those at midday are told
BUSY: Final[float] = 4  # buses an hour; with fewer, uneven gaps are told
HOLE: Final[float] = 2  # longest gap over the middle one, when even
LONGEST: Final[float] = 30  # minutes; with a longer gap, the gaps are told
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


def list_through(
    *,
    patterns: pd.DataFrame,
    times: pd.DataFrame,
    names: Mapping[str, str],
    routes: Mapping[str, str],
    between: Mapping[str, Ends],
) -> pd.DataFrame:
    """List the buses that run between the two ends of each route.

    Parameters
    ----------
    patterns : pd.DataFrame
        ``pattern_id``, ``direction`` and ``stops``.
    times : pd.DataFrame
        ``pattern_id``, ``times`` and a flag for each day.
    names : Mapping[str, str]
        Name of each stop.
    routes : Mapping[str, str]
        Route of each pattern.
    between : Mapping[str, Ends]
        Names of the stops at each end, by route.

    Returns
    -------
    pd.DataFrame
        ``route``, ``direction`` (``0`` from the first end and ``1`` from
        the second), ``stop_id`` (the first name of the end), ``time`` at
        the first stop of the end in seconds after midnight, ``pattern_id``
        and a flag for each day.
    """
    called = {
        pattern: [names.get(stop, '') for stop in stops]
        for pattern, stops in zip(
            patterns['pattern_id'], patterns['stops'], strict=True,
        )
    }
    rows = []
    for bus in times.to_dict('records'):
        route = routes[bus['pattern_id']]
        for direction, (one, two) in enumerate(
            (between[route], between[route][::-1]) if route in between
            else (),
        ):
            stops = called[bus['pattern_id']]
            start = next(
                (at for at, name in enumerate(stops) if name in one), None,
            )
            if start is not None and set(two) & set(stops[start + 1:]):
                rows.append({
                    'route': route,
                    'direction': str(direction),
                    'stop_id': one[0],
                    'time': bus['times'][start],
                    'pattern_id': bus['pattern_id'],
                    **{day: bus[day] for day in WEEKDAY_COLUMNS},
                })
    return pd.DataFrame(
        rows,
        columns=['route', *PLACE, 'time', 'pattern_id', *WEEKDAY_COLUMNS],
    )


def through_problems(
    *,
    routes: Collection[str],
    found: Collection[str],
    between: Mapping[str, Ends],
) -> list[str]:
    """Find the routes whose ends are missing or wrong.

    Parameters
    ----------
    routes : Collection[str]
        The routes on the map.
    found : Collection[str]
        Those with a bus between their ends.
    between : Mapping[str, Ends]
        Names of the stops at each end, by route.

    Returns
    -------
    list[str]
        One problem for each, empty when fine.
    """
    return [
        f'poster.toml: no {route} runs between '
        + ' and '.join(' or '.join(names) for names in between[route])
        if route in between
        else f'poster.toml has no stops for {route}'
        for route in routes
        if route not in found
    ]


def route_words(
    *,
    own: pd.DataFrame,
    calls: pd.DataFrame,
    band: tuple[float, float],
    lines: Mapping[str, str],
) -> dict[str, str]:
    """Say how often each route runs from one end to the other.

    Parameters
    ----------
    own : pd.DataFrame
        The buses between the ends of each route, from `list_through`.
    calls : pd.DataFrame
        The buses at each stop on the map, from `list_calls`.
    band : tuple[float, float]
        The hours of midday.
    lines : Mapping[str, str]
        The route that each route is drawn as.

    Returns
    -------
    dict[str, str]
        The words by route. An even route that shares a line where the
        buses are more often has those, and the routes it shares with.
    """
    words = {}
    for name, buses in own.groupby('route'):
        route = str(name)
        words[route] = often(calls=buses, band=band)
        others = sorted(
            other
            for other in calls['route'].unique()
            if other != route and lines[other] == lines[route]
        )
        line = calls[calls['route'].isin([route, *others])]
        if not others or not words[route].startswith('every'):
            continue
        together = often(calls=_busiest(calls=line, band=band), band=band)
        if together.endswith(' min') and together != words[route]:
            numbers = ' and '.join(
                other.partition(':')[2] for other in others
            )
            least = together.removeprefix('every ').removesuffix(' min')
            if least.isdigit():
                words[route] += f', {least} with {numbers}'
    return words


def _busiest(
    *, calls: pd.DataFrame, band: tuple[float, float],
) -> pd.DataFrame:
    """Take the buses at the busiest stop.

    Parameters
    ----------
    calls : pd.DataFrame
        The buses at each stop.
    band : tuple[float, float]
        The hours of midday.

    Returns
    -------
    pd.DataFrame
        Those at the stop and in the direction with the most at midday.
    """
    return max(
        (group for _, group in calls.groupby(PLACE)),
        key=lambda group: len(_midday(calls=group, band=band)),
    )


def often(*, calls: pd.DataFrame, band: tuple[float, float]) -> str:
    """Say how often the buses of a route run.

    Parameters
    ----------
    calls : pd.DataFrame
        Its buses at one stop in each direction.
    band : tuple[float, float]
        The hours of midday.

    Returns
    -------
    str
        The days for a route that does not run every weekday, the buses a
        day for one with less than one an hour at midday, and the time
        between them for the others, in the direction with the longest
        wait.
    """
    days = [day for day in WEEKDAY_COLUMNS if calls[day].any()]
    if not set(WEEKDAYS) <= set(days):
        return days_only(days=days)
    ways = [
        _midday(calls=group, band=band) for _, group in calls.groupby(PLACE)
    ]
    hours = band[1] - band[0]
    if min(map(len, ways)) < hours:
        return _a_day(calls=calls, midday=max(map(len, ways)))
    return _spaced(ways=ways, bands=[band] * len(ways))


def often_then(
    *, ways: Sequence[Sequence[float]], band: tuple[float, float],
) -> str:
    """Say how often the buses of a route run in one part of a day.

    Parameters
    ----------
    ways : Sequence[Sequence[float]]
        Their times that day in each direction, in seconds after midnight.
    band : tuple[float, float]
        The hours of the part.

    Returns
    -------
    str
        How many there are when there is less than one an hour, and the
        time between them otherwise, in the direction with the longest
        wait. The time of the last one is there when it is the last of the
        day and long before the end of the part.
    """
    start, stop = (hour * HOUR for hour in band)
    later = [any(time >= stop for time in times) for times in ways]
    ways = [
        sorted(time for time in times if start <= time < stop)
        for times in ways
    ]
    sizes = sorted(map(len, ways))
    if not any(sizes):
        return 'no buses'
    if sizes[0] >= band[1] - band[0]:
        early = [
            times[-1] for times, more in zip(ways, later, strict=True)
            if not more
            and stop - times[-1] > HOLE * float(np.median(np.diff(times)))
        ]
        words = _spaced(ways=ways, bands=[
            (band[0], times[-1] / HOUR if times[-1] in early else band[1])
            for times in ways
        ])
        return (
            f'{words} until {clock(seconds=min(early))}' if early else words
        )
    if sizes[0] == sizes[-1] or not sizes[0]:
        return f'{sizes[-1]} bus{"es" if sizes[-1] > 1 else ""}' + (
            '' if sizes[0] else ', one way only'
        )
    return f'{sizes[0]}–{sizes[-1]} buses'


def days_only(*, days: Sequence[str]) -> str:
    """Name the only days that a route runs on.

    Parameters
    ----------
    days : Sequence[str]
        The days in order.

    Returns
    -------
    str
        Such as ``Tue and Fri only``.
    """
    return f'{_listed([day[:3].title() for day in days])} only'


def clock(*, seconds: float) -> str:
    """Write a time of day.

    Parameters
    ----------
    seconds : float
        Seconds after midnight. A bus after the next midnight has more than
        a day.

    Returns
    -------
    str
        Such as ``06:05``.
    """
    minutes = int(seconds) // 60
    return f'{minutes // 60 % 24:02}:{minutes % 60:02}'


def _spaced(
    *,
    ways: Sequence[Sequence[float]],
    bands: Sequence[tuple[float, float]],
) -> str:
    """Say the time between buses that run at least every hour or so.

    Parameters
    ----------
    ways : Sequence[Sequence[float]]
        Their times in each direction, in order, in seconds after midnight.
    bands : Sequence[tuple[float, float]]
        The hours that those of each direction are from.

    Returns
    -------
    str
        The time in the direction with the longest wait, or how many an
        hour there are when they are many and uneven.
    """
    gaps = max(
        (
            _gaps(times=times, band=band)
            for times, band in zip(ways, bands, strict=True)
        ),
        key=max,
    )
    middle = float(np.median(gaps))
    even = [gap for gap in gaps if abs(gap - middle) <= CLOSE]
    if len(even) >= EVEN * len(gaps) and max(gaps) <= HOLE * middle:
        return _every(gaps=even)
    rate = min(
        len(times) / (stop - start)
        for times, (start, stop) in zip(ways, bands, strict=True)
    )
    if rate >= BUSY and max(gaps) <= LONGEST:
        return f'{rate:.0f} an hour, uneven'
    return f'every {min(gaps):.0f}–{max(gaps):.0f} min'


def _midday(
    *, calls: pd.DataFrame, band: tuple[float, float],
) -> list[float]:
    """List the buses at midday.

    Parameters
    ----------
    calls : pd.DataFrame
        The buses at one stop in one direction.
    band : tuple[float, float]
        The hours of midday.

    Returns
    -------
    list[float]
        Their times in order, in seconds after midnight.
    """
    start, stop = (hour * HOUR for hour in band)
    return sorted(calls.loc[
        calls[NORMAL] & calls['time'].ge(start) & calls['time'].lt(stop),
        'time',
    ])


def _gaps(
    *, times: Sequence[float], band: tuple[float, float],
) -> list[float]:
    """Measure the time between the buses.

    Parameters
    ----------
    times : Sequence[float]
        When they are there, in order, in seconds after midnight.
    band : tuple[float, float]
        The hours of midday.

    Returns
    -------
    list[float]
        The gaps in minutes. The time before the first bus and after the
        last one is there when it is much longer than the others.
    """
    gaps = [float(gap) for gap in np.diff(times) / 60]
    ends = (
        (times[0] - band[0] * HOUR) / 60, (band[1] * HOUR - times[-1]) / 60,
    )
    limit = HOLE * float(np.median(gaps))
    return gaps + [end for end in ends if end > limit]


def _a_day(*, calls: pd.DataFrame, midday: int) -> str:
    """Say how many buses run in a day.

    Parameters
    ----------
    calls : pd.DataFrame
        The buses at one stop in each direction.
    midday : int
        How many run at midday.

    Returns
    -------
    str
        The least and the most on a weekday in one direction, and those at
        midday when there are many others.
    """
    counts = [
        int(group[day].sum())
        for _, group in calls.groupby(PLACE)
        for day in WEEKDAYS
    ]
    least, most = min(counts), max(counts)
    text = f'{most} a day' if least == most else f'{least}–{most} a day'
    if most <= MANY:
        return text
    return f'{text}, {midday or "none"} at midday'


def _every(*, gaps: Sequence[float]) -> str:
    """Say the time between two buses.

    Parameters
    ----------
    gaps : Sequence[float]
        The times in minutes, all about the same.

    Returns
    -------
    str
        The mean, or the nearest multiple of five when it is a minute away.
        The least and the most when they differ and the mean is neither.
    """
    minutes = round(float(np.mean(gaps)))
    near = round(minutes / ROUND) * ROUND
    if abs(minutes - near) <= 1:
        minutes = near
    elif max(gaps) - min(gaps) > 1:
        return f'every {min(gaps):.0f}–{max(gaps):.0f} min'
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
