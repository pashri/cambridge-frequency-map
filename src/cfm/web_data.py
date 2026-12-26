"""The words of the web page: what each route and each stop has."""
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, TypedDict

import pandas as pd

from cfm.frequency import RANK, Frequency
from cfm.gtfs import WEEKDAY_COLUMNS
from cfm.often import clock, list_calls, list_through, often_then
from cfm.poster import PosterParts
from cfm.restyle import Kinds
from cfm.stop_marks import StopMark
from cfm.web_settings import TimeBand, WebSettings

HOUR: Final[int] = 3600  # seconds
DAYS: Final[Mapping[str, tuple[str, ...]]] = {
    'weekday': WEEKDAY_COLUMNS[:5],
    'saturday': WEEKDAY_COLUMNS[5:6],
    'sunday': WEEKDAY_COLUMNS[6:7],
}

class RouteData(TypedDict):
    """A route on the page.

    ``often`` and ``kinds`` are by the name of the time of day. ``buses``
    has the first and the last bus from each end by kind of day, or None
    for an end that no bus leaves then.
    """

    number: str
    letters: str
    rounded: bool
    operator: str
    ends: str
    line: str
    kinds: dict[str, str]
    often: dict[str, str]
    buses: dict[str, list[list[str] | None]]
    stops: list[str]


class CallData(TypedDict):
    """A route at a stop, with how often it is there by time of day."""

    route: str
    often: dict[str, str]


class StopData(TypedDict):
    """A stop on the page."""

    name: str
    calls: list[CallData]


@dataclass(frozen=True, kw_only=True)
class WebInputs:
    """What the words are made from.

    Attributes
    ----------
    patterns : pd.DataFrame
        The stop patterns.
    times : pd.DataFrame
        The buses.
    names : Mapping[str, str]
        Name of each stop.
    tagged : Mapping[str, str]
        Route of each pattern, as its tag shows it.
    drawn : Mapping[str, str]
        The route that each route is drawn as.
    parts : PosterParts
        The words of the poster.
    web : WebSettings
        The times of day and the operators.
    kinds : Mapping[str, Kinds]
        Class of each route on each street, by time of day.
    """

    patterns: pd.DataFrame
    times: pd.DataFrame
    names: Mapping[str, str]
    tagged: Mapping[str, str]
    drawn: Mapping[str, str]
    parts: PosterParts
    web: WebSettings
    kinds: Mapping[str, Kinds]


def web_data(
    *, inputs: WebInputs, marks: Mapping[str, Sequence[StopMark]],
) -> tuple[dict[str, Any], list[str]]:
    """Put the words of the page together.

    Parameters
    ----------
    inputs : WebInputs
        What to make them from.
    marks : Mapping[str, Sequence[StopMark]]
        The stops of each drawing. Those of ``main`` are in the lists of
        the routes.

    Returns
    -------
    tuple[dict[str, Any], list[str]]
        ``times``, ``routes`` and ``stops``, and one problem for each
        operator without a name.
    """
    order = [entry.route for entry in inputs.parts.entries]
    codes = {route.partition(':')[0] for route in order}
    return {
        'times': [
            {'name': band.name, 'title': band.title, 'words': band.words}
            for band in inputs.web.times
        ],
        'routes': _routes(inputs=inputs, marks=marks['main']),
        'stops': _stops(inputs=inputs, order=order, marks={
            ' '.join(mark.stops): mark
            for found in marks.values()
            for mark in found
        }),
    }, [
        f'web.toml has no name for the operator {code}'
        for code in sorted(codes - inputs.web.operators.keys())
    ]


def _routes(
    *, inputs: WebInputs, marks: Sequence[StopMark],
) -> dict[str, RouteData]:
    """Describe each route.

    Parameters
    ----------
    inputs : WebInputs
        What to make it from.
    marks : Sequence[StopMark]
        The stops of the main map.

    Returns
    -------
    dict[str, RouteData]
        The routes in the order of the poster's list.
    """
    own = list_through(
        patterns=inputs.patterns, times=inputs.times, names=inputs.names,
        routes=inputs.tagged, between=inputs.parts.words.between,
    )
    stops = _stop_lists(inputs=inputs, marks=marks)
    found: dict[str, RouteData] = {}
    for entry in inputs.parts.entries:
        code, _, number = entry.route.partition(':')
        sign = inputs.parts.style.signs[entry.route]
        buses = own[own['route'] == entry.route]
        line = inputs.drawn[entry.route]
        found[entry.route] = RouteData(
            number=number,
            letters=sign.letters,
            rounded=sign.rounded,
            operator=inputs.web.operators.get(code, code),
            ends=entry.ends,
            line=line,
            kinds={
                name: best_kind(kinds=kinds, line=line).value
                for name, kinds in inputs.kinds.items()
            },
            often=_often(
                ways=[
                    buses[buses['direction'] == way] for way in ('0', '1')
                ],
                bands=inputs.web.times,
            ) | {inputs.web.times[0].name: entry.often},
            buses=first_and_last(buses=buses),
            stops=stops.get(entry.route, []),
        )
    return found


def best_kind(*, kinds: Kinds, line: str) -> Frequency:
    """Find the best class that a line has on any street.

    Parameters
    ----------
    kinds : Kinds
        Class of each route on each street.
    line : str
        The route, as it is drawn.

    Returns
    -------
    Frequency
        The class. Rare when the line is on no street.
    """
    return min(
        (kind for (_, route), kind in kinds.items() if route == line),
        key=RANK.__getitem__,
        default=Frequency.RARE,
    )


def first_and_last(
    *, buses: pd.DataFrame,
) -> dict[str, list[list[str] | None]]:
    """Find the first and the last bus from each end of a route.

    Parameters
    ----------
    buses : pd.DataFrame
        Its buses from `list_through`.

    Returns
    -------
    dict[str, list[list[str] | None]]
        For weekdays, Saturday and Sunday the two times from the first end
        and those from the second, or None when no bus leaves there.
    """
    found: dict[str, list[list[str] | None]] = {}
    for name, days in DAYS.items():
        runs = buses[buses[list(days)].any(axis=1)]
        found[name] = [
            [clock(seconds=ways.min()), clock(seconds=ways.max())]
            if len(ways := runs.loc[runs['direction'] == way, 'time'])
            else None
            for way in ('0', '1')
        ]
    return found


def _often(
    *, ways: Iterable[pd.DataFrame], bands: Sequence[TimeBand],
) -> dict[str, str]:
    """Say how often some buses run in each part of the week.

    Parameters
    ----------
    ways : Iterable[pd.DataFrame]
        The buses in each direction, with ``time`` and a flag for each day.
    bands : Sequence[TimeBand]
        The parts of the week.

    Returns
    -------
    dict[str, str]
        The words by the name of the part.
    """
    ways = list(ways)
    return {
        band.name: often_then(
            ways=[way.loc[way[band.day], 'time'].tolist() for way in ways],
            band=band.hours,
        )
        for band in bands
    }


def _stop_lists(
    *, inputs: WebInputs, marks: Sequence[StopMark],
) -> dict[str, list[str]]:
    """List the stops of each route in order of travel.

    Parameters
    ----------
    inputs : WebInputs
        The stop patterns.
    marks : Sequence[StopMark]
        The stops of the main map.

    Returns
    -------
    dict[str, list[str]]
        Keys of the stops, by route, of the pattern with the most on the
        map.
    """
    keys = {
        kerb: ' '.join(mark.stops) for mark in marks for kerb in mark.stops
    }
    found: dict[str, list[str]] = {}
    for pattern, stops in zip(
        inputs.patterns['pattern_id'], inputs.patterns['stops'], strict=True,
    ):
        route = inputs.tagged[pattern]
        listed = list(dict.fromkeys(
            keys[stop] for stop in stops if stop in keys
        ))
        if len(listed) > len(found.get(route, [])):
            found[route] = listed
    return found


def _stops(
    *,
    inputs: WebInputs,
    order: Sequence[str],
    marks: Mapping[str, StopMark],
) -> dict[str, StopData]:
    """Describe each stop.

    Parameters
    ----------
    inputs : WebInputs
        What to make it from.
    order : Sequence[str]
        The routes in the order to list them.
    marks : Mapping[str, StopMark]
        The stops by key.

    Returns
    -------
    dict[str, StopData]
        The stops by key, with the routes that a bus can be caught of. How
        often is that of the kerb with the most buses in each part of the
        week.
    """
    calls = list_calls(
        patterns=inputs.patterns,
        times=inputs.times,
        inside={kerb for mark in marks.values() for kerb in mark.stops},
        routes=inputs.tagged,
    )
    at: defaultdict[tuple[str, str], list[pd.DataFrame]] = defaultdict(list)
    for (kerb, route, _), buses in calls.groupby(
        ['stop_id', 'route', 'direction'],
    ):
        at[str(route), str(kerb)].append(buses)
    found = {}
    for key, mark in marks.items():
        ways = {
            route: [buses for kerb in mark.stops for buses in at[route, kerb]]
            for route in order
        }
        found[key] = StopData(name=mark.name, calls=[
            CallData(route=route, often=_busiest(
                ways=buses, bands=inputs.web.times,
            ))
            for route, buses in ways.items()
            if buses
        ])
    return found


def _busiest(
    *, ways: Sequence[pd.DataFrame], bands: Sequence[TimeBand],
) -> dict[str, str]:
    """Say how often a route is at the kerb where it is most often.

    Parameters
    ----------
    ways : Sequence[pd.DataFrame]
        Its buses at each kerb in each direction.
    bands : Sequence[TimeBand]
        The parts of the week.

    Returns
    -------
    dict[str, str]
        The words by the name of the part.
    """
    words = {}
    for band in bands:
        start, stop = (hour * HOUR for hour in band.hours)
        times = [
            [time for time in way.loc[way[band.day], 'time']
             if start <= time < stop]
            for way in ways
        ]
        words[band.name] = often_then(
            ways=[max(times, key=len)], band=band.hours,
        )
    return words
