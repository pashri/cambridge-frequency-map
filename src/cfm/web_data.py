"""The words of the web page: what each route and each stop has."""
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, NamedTuple, TypedDict

import pandas as pd

from cfm.frequency import RANK, Frequency
from cfm.gtfs import WEEKDAY_COLUMNS
from cfm.often import (
    WEEKDAYS,
    clock,
    days_only,
    list_calls,
    list_through,
    often_then,
)
from cfm.poster import PosterParts
from cfm.restyle import Kinds
from cfm.stop_marks import StopMark
from cfm.web_settings import TimeBand, WebSettings

HOUR: Final[int] = 3600  # seconds
NONE: Final[str] = 'no buses'
DAYS: Final[Mapping[str, tuple[str, ...]]] = {
    'weekday': WEEKDAYS,
    'saturday': WEEKDAY_COLUMNS[5:6],
    'sunday': WEEKDAY_COLUMNS[6:7],
}

class RouteData(TypedDict):
    """A route on the page.

    ``often`` and ``kinds`` are by the name of the time of day. A route
    with no buses then is rare, also when others share its line. ``buses``
    has the first and the last bus from each end by kind of day. It is None
    for an end that no bus leaves then, and empty when they all go only a
    part of the way.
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
        operator without a name and each route whose ends leave out most
        of its buses.
    """
    order = [entry.route for entry in inputs.parts.entries]
    codes = {
        code for route, codes in _operators(inputs=inputs).items()
        for code in codes
        if route in order
    }
    marks_by_key = {
        ' '.join(mark.stops): mark for found in marks.values() for mark in found
    }
    calls = list_calls(
        patterns=inputs.patterns,
        times=inputs.times,
        inside={kerb for mark in marks_by_key.values() for kerb in mark.stops},
        routes=inputs.tagged,
    )
    routes, problems = _routes(
        inputs=inputs, marks=marks['main'], calls=calls,
    )
    return {
        'times': [
            {'name': band.name, 'title': band.title, 'words': band.words}
            for band in inputs.web.times
        ],
        'routes': routes,
        'stops': _stops(
            inputs=inputs, order=order, marks=marks_by_key, calls=calls,
        ),
    }, problems + [
        f'web.toml has no name for the operator {code}'
        for code in sorted(codes - inputs.web.operators.keys())
    ]


def _operators(*, inputs: WebInputs) -> dict[str, list[str]]:
    """List the operators of each route.

    Parameters
    ----------
    inputs : WebInputs
        The stop patterns.

    Returns
    -------
    dict[str, list[str]]
        Their codes by route, the one that the route is named after first.
    """
    found: dict[str, list[str]] = {}
    for pattern, code in zip(
        inputs.patterns['pattern_id'], inputs.patterns['operator'],
        strict=True,
    ):
        route = inputs.tagged[pattern]
        codes = found.setdefault(route, [route.partition(':')[0]])
        if code not in codes:
            codes.append(code)
    return found


def _routes(
    *, inputs: WebInputs, marks: Sequence[StopMark], calls: pd.DataFrame,
) -> tuple[dict[str, RouteData], list[str]]:
    """Describe each route.

    Parameters
    ----------
    inputs : WebInputs
        What to make it from.
    marks : Sequence[StopMark]
        The stops of the main map.
    calls : pd.DataFrame
        The buses at each stop, from `list_calls`.

    Returns
    -------
    tuple[dict[str, RouteData], list[str]]
        The routes in the order of the poster's list, and one problem for
        each whose ends leave out most of its buses.
    """
    own = list_through(
        patterns=inputs.patterns, times=inputs.times, names=inputs.names,
        routes=inputs.tagged, between=inputs.parts.words.between,
    )
    stops = _stop_lists(inputs=inputs, marks=marks)
    operators = _operators(inputs=inputs)
    runs = _all_runs(inputs=inputs)
    found: dict[str, RouteData] = {}
    problems: list[str] = []
    for entry in inputs.parts.entries:
        sign = inputs.parts.style.signs[entry.route]
        ways = split_ways(
            through=own[own['route'] == entry.route],
            runs=runs[runs['route'] == entry.route],
        )
        problems += _left_out(route=entry.route, ways=ways)
        line = inputs.drawn[entry.route]
        words = _often(
            ways=ways, calls=calls[calls['route'] == entry.route],
            bands=inputs.web.times,
        ) | {inputs.web.times[0].name: entry.often}
        found[entry.route] = RouteData(
            number=entry.route.partition(':')[2],
            letters=sign.letters,
            rounded=sign.rounded,
            operator=' and '.join(
                inputs.web.operators.get(code, code)
                for code in operators[entry.route]
            ),
            ends=entry.ends,
            line=line,
            kinds={
                name: Frequency.RARE.value if words[name] == NONE
                else best_kind(kinds=kinds, line=line).value
                for name, kinds in inputs.kinds.items()
            },
            often=words,
            buses=first_and_last(ways=ways),
            stops=stops.get(entry.route, []),
        )
    return found, problems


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


class Way(NamedTuple):
    """The buses of a route in one direction.

    ``through`` has those from one end to the other, and ``runs`` has every
    bus, also those that go only a part of the way.
    """

    through: pd.DataFrame
    runs: pd.DataFrame


def _all_runs(*, inputs: WebInputs) -> pd.DataFrame:
    """List every bus with its route and its direction in the timetable.

    Parameters
    ----------
    inputs : WebInputs
        The tables.

    Returns
    -------
    pd.DataFrame
        ``pattern_id``, ``route``, ``direction`` and a flag for each day.
    """
    runs = inputs.times.merge(
        inputs.patterns[['pattern_id', 'direction']], on='pattern_id',
    )
    return runs.assign(route=runs['pattern_id'].map(inputs.tagged))[
        ['pattern_id', 'route', 'direction', *WEEKDAY_COLUMNS]
    ]


def split_ways(
    *, through: pd.DataFrame, runs: pd.DataFrame,
) -> tuple[Way, Way]:
    """Split the buses of a route by the end that they come from.

    Parameters
    ----------
    through : pd.DataFrame
        Those from one end to the other, from `list_through`.
    runs : pd.DataFrame
        All of them, with ``pattern_id`` and their direction in the
        timetable.

    Returns
    -------
    tuple[Way, Way]
        Those from the first end and those from the second. A direction of
        the timetable belongs to the end that most of its through buses
        come from.
    """
    known = runs.drop_duplicates('pattern_id').set_index(
        'pattern_id',
    )['direction']
    ends = through['direction'].groupby(
        through['pattern_id'].map(known),
    ).agg(lambda found: found.mode().iloc[0])
    first, second = (
        Way(
            through=through[through['direction'] == end],
            runs=runs[runs['direction'].map(ends) == end],
        )
        for end in ('0', '1')
    )
    return first, second


def _left_out(*, route: str, ways: Sequence[Way]) -> list[str]:
    """Find the days on which the ends of a route leave out most buses.

    Parameters
    ----------
    route : str
        The route.
    ways : Sequence[Way]
        Its buses in each direction.

    Returns
    -------
    list[str]
        One problem for each kind of day and direction, empty when fine.
    """
    return [
        f'{route}: only {some} of {every} buses from its '
        f'{("first", "second")[number]} end run all the way ({name})'
        for number, way in enumerate(ways)
        for name, days in DAYS.items()
        for some, every in [(
            int(way.through[list(days)].any(axis=1).sum()),
            int(way.runs[list(days)].any(axis=1).sum()),
        )]
        if some < every / 2
    ]


def first_and_last(
    *, ways: Sequence[Way],
) -> dict[str, list[list[str] | None]]:
    """Find the first and the last bus from each end of a route.

    Parameters
    ----------
    ways : Sequence[Way]
        Its buses in each direction.

    Returns
    -------
    dict[str, list[list[str] | None]]
        For weekdays, Saturday and Sunday the two times from the first end
        and those from the second. None when no bus leaves there, and empty
        when they all go only a part of the way.
    """
    return {
        name: [_ends_of_day(way=way, days=list(days)) for way in ways]
        for name, days in DAYS.items()
    }


def _ends_of_day(*, way: Way, days: list[str]) -> list[str] | None:
    """Find the first and the last bus in one direction.

    Parameters
    ----------
    way : Way
        The buses.
    days : list[str]
        The days to look at.

    Returns
    -------
    list[str] | None
        The two times, nothing when every bus goes only a part of the way,
        or None when there is no bus.
    """
    times = way.through.loc[way.through[days].any(axis=1), 'time']
    if len(times):
        return [clock(seconds=times.min()), clock(seconds=times.max())]
    return [] if way.runs[days].any(axis=None) else None


def _often(
    *, ways: Sequence[Way], calls: pd.DataFrame, bands: Sequence[TimeBand],
) -> dict[str, str]:
    """Say how often a route runs in each part of the week.

    Parameters
    ----------
    ways : Sequence[Way]
        Its buses in each direction.
    calls : pd.DataFrame
        Those at each stop.
    bands : Sequence[TimeBand]
        The parts of the week.

    Returns
    -------
    dict[str, str]
        The words by the name of the part. When no bus goes all the way,
        they are those of the stop with the most buses.
    """
    kerbs = [kerb for _, kerb in calls.groupby(['stop_id', 'direction'])]
    words = {}
    for band in bands:
        told = _then(ways=[way.through for way in ways], band=band)
        if told == NONE and kerbs:
            told = _busiest(ways=kerbs, band=band)
            told += '' if told == NONE else ', part of the way'
        words[band.name] = told
    return words


def _then(*, ways: Sequence[pd.DataFrame], band: TimeBand) -> str:
    """Say how often some buses run in one part of the week.

    Parameters
    ----------
    ways : Sequence[pd.DataFrame]
        The buses in each direction, with ``time`` and a flag for each day.
    band : TimeBand
        The part of the week.

    Returns
    -------
    str
        The words. For a part of the working week in which they do not run
        every day, the days.
    """
    times = [_in_band(buses=way, band=band) for way in ways]
    days = [
        day for day in WEEKDAYS if any(way[day].any() for way in times)
    ]
    if set(band.days) <= set(WEEKDAYS) and 0 < len(days) < len(WEEKDAYS):
        return days_only(days=days)
    return often_then(
        ways=[way.loc[way[band.day], 'time'].tolist() for way in ways],
        band=band.hours,
    )


def _in_band(*, buses: pd.DataFrame, band: TimeBand) -> pd.DataFrame:
    """Take the buses in the hours of a part of the week, on any day.

    Parameters
    ----------
    buses : pd.DataFrame
        The buses, with ``time``.
    band : TimeBand
        The part.

    Returns
    -------
    pd.DataFrame
        Those in it.
    """
    start, stop = (hour * HOUR for hour in band.hours)
    return buses[buses['time'].ge(start) & buses['time'].lt(stop)]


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
    calls: pd.DataFrame,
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
    calls : pd.DataFrame
        The buses at each stop, from `list_calls`.

    Returns
    -------
    dict[str, StopData]
        The stops by key, with the routes that a bus can be caught of. How
        often is that of the kerb with the most buses in each part of the
        week.
    """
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
            CallData(route=route, often={
                band.name: _busiest(ways=buses, band=band)
                for band in inputs.web.times
            })
            for route, buses in ways.items()
            if buses
        ])
    return found


def _busiest(*, ways: Sequence[pd.DataFrame], band: TimeBand) -> str:
    """Say how often a route is at the kerb where it is most often.

    Parameters
    ----------
    ways : Sequence[pd.DataFrame]
        Its buses at each kerb in each direction.
    band : TimeBand
        The part of the week.

    Returns
    -------
    str
        The words.
    """
    return _then(band=band, ways=[max(ways, key=lambda way: (
        int(_in_band(buses=way, band=band)[band.day].sum()),
        int(_in_band(buses=way, band=band)[list(WEEKDAYS)].to_numpy().sum()),
    ))])
