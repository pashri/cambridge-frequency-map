"""How often each route runs on each street, and its class there."""
from collections.abc import Iterator, Mapping, Sequence
from typing import Any, Final, NamedTuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from cfm.corrections import SharedRoute
from cfm.drawing import step_spans
from cfm.frequency import RANK, Frequency
from cfm.gtfs import WEEKDAY_COLUMNS
from cfm.network import PIECE_KEY, Network
from cfm.settings import LineSettings

__all__ = [
    'COACH_ROUTE', 'RANK', 'Frequency', 'Passes', 'call_positions', 'classify',
    'empty_streets', 'hourly_counts', 'route_keys', 'shared_problems',
    'tag_routes',
]

COACH_ROUTE: Final[str] = 'coach'
MEAN_DAYS: Final[tuple[str, ...]] = ('tuesday', 'wednesday', 'thursday')
WORKDAYS: Final[list[str]] = list(WEEKDAY_COLUMNS[:5])  # Monday to Friday
RUN_KEY: Final[list[str]] = ['pattern_id', 'run']
HOUR: Final[int] = 3600  # seconds
ROUNDING: Final[float] = 1e-9  # buses an hour; a smaller gap counts as none


def route_keys(
    *, patterns: pd.DataFrame, shared: Sequence[SharedRoute],
) -> dict[str, str]:
    """Name the route that each pattern is drawn as.

    Parameters
    ----------
    patterns : pd.DataFrame
        The stop patterns.
    shared : Sequence[SharedRoute]
        Routes to draw as one.

    Returns
    -------
    dict[str, str]
        ``operator:number`` by pattern id. Shared routes have the first of
        their entry, and coaches ``COACH_ROUTE``.
    """
    first = {
        route: entry.routes[0] for entry in shared for route in entry.routes
    }
    return {
        pattern_id: COACH_ROUTE if coach else first.get(route, route)
        for pattern_id, route, coach in zip(
            patterns['pattern_id'],
            _route_names(patterns=patterns),
            patterns['coach'],
            strict=True,
        )
    }


def tag_routes(
    *, patterns: pd.DataFrame, shared: Sequence[SharedRoute],
) -> dict[str, str]:
    """Name the route that the tag of each pattern shows.

    Parameters
    ----------
    patterns : pd.DataFrame
        The stop patterns.
    shared : Sequence[SharedRoute]
        Routes to draw as one.

    Returns
    -------
    dict[str, str]
        ``operator:number`` by pattern id, and ``COACH_ROUTE`` for coaches.
        Shared routes with the same number have the first of them.
    """
    first: dict[str, str] = {}
    for entry in shared:
        by_number: dict[str, str] = {}
        for route in entry.routes:
            number = route.partition(':')[2]
            first[route] = by_number.setdefault(number, route)
    return {
        pattern_id: COACH_ROUTE if coach else first.get(route, route)
        for pattern_id, route, coach in zip(
            patterns['pattern_id'],
            _route_names(patterns=patterns),
            patterns['coach'],
            strict=True,
        )
    }


def shared_problems(
    *, patterns: pd.DataFrame, shared: Sequence[SharedRoute],
) -> list[str]:
    """Find the shared routes that are not in the timetable.

    Parameters
    ----------
    patterns : pd.DataFrame
        The stop patterns.
    shared : Sequence[SharedRoute]
        Routes to draw as one.

    Returns
    -------
    list[str]
        One problem per route, empty when fine.
    """
    known = set(_route_names(patterns=patterns))
    return [
        f'shared "{entry.name}": no route {route} in the timetable'
        for entry in shared
        for route in entry.routes
        if route not in known
    ]


def _route_names(*, patterns: pd.DataFrame) -> list[str]:
    """Name the route of each pattern as the timetable has it.

    Parameters
    ----------
    patterns : pd.DataFrame
        The stop patterns.

    Returns
    -------
    list[str]
        ``operator:number`` of each row.
    """
    return [
        f'{operator}:{route}'
        for operator, route in zip(
            patterns['operator'], patterns['route'], strict=True,
        )
    ]


def call_positions(
    *,
    steps: pd.DataFrame,
    calls: pd.DataFrame,
    patterns: pd.DataFrame,
    lengths: pd.Series,
) -> pd.DataFrame:
    """Measure how far along its run each call is.

    Parameters
    ----------
    steps : pd.DataFrame
        Edges of every path.
    calls : pd.DataFrame
        Stops of every path.
    patterns : pd.DataFrame
        The stop patterns.
    lengths : pd.Series
        Length of each edge in metres, by edge id.

    Returns
    -------
    pd.DataFrame
        One row per call: ``pattern_id``, ``run``, ``stop`` (its place in
        the pattern's ``stops``) and ``metres`` from the first call of the
        run. In a run they are in order of travel and never decrease.
    """
    spans = step_spans(steps=steps, calls=calls, lengths=lengths)
    covered = spans['stop'] - spans['start']
    whole = spans['edge_id'].map(lengths)
    spans = spans.assign(
        before=covered.groupby([spans[name] for name in RUN_KEY]).cumsum()
        - covered,
        skipped=spans['start'].where(spans['forward'], whole - spans['stop']),
    )
    rows = calls.sort_values([*RUN_KEY, 'seq'], ignore_index=True)
    last = pd.merge_asof(
        rows.assign(
            leg=(rows['seq'] - 1).clip(lower=0), row=rows.index,
        ).sort_values('leg', kind='stable'),
        spans.sort_values('leg', kind='stable')[
            [*RUN_KEY, 'leg', 'before', 'skipped']
        ],
        on='leg',
        by=RUN_KEY,
    ).sort_values('row', ignore_index=True)
    metres = (last['before'] + last['offset'] - last['skipped']).where(
        rows['seq'].gt(0), 0,
    )
    return rows[RUN_KEY].assign(
        stop=_stop_places(calls=rows, patterns=patterns),
        metres=metres.groupby([rows[name] for name in RUN_KEY]).cummax(),
    )


def _stop_places(
    *, calls: pd.DataFrame, patterns: pd.DataFrame,
) -> list[int]:
    """Find each call in the list of stops of its pattern.

    Parameters
    ----------
    calls : pd.DataFrame
        Stops of every path, sorted by pattern, run and ``seq``.
    patterns : pd.DataFrame
        The stop patterns.

    Returns
    -------
    list[int]
        Place of each call, from 0. A run follows on from the one before,
        and may start with the stop where that one ended.
    """
    stops = dict(zip(patterns['pattern_id'], patterns['stops'], strict=True))
    places: list[int] = []
    for name, rows in calls.groupby('pattern_id'):
        listed = list(stops[name])
        first = 0
        for _, run in rows.groupby('run')['stop_id']:
            wanted = run.tolist()
            while listed[first:first + len(wanted)] != wanted:
                first += 1
            places += range(first, first + len(wanted))
            first += len(wanted) - 1
    return places


class Passes(NamedTuple):
    """The tables that buses are counted from.

    Attributes
    ----------
    chains : pd.DataFrame
        The streets that each pattern follows.
    times : pd.DataFrame
        The buses, with their time at each stop.
    positions : pd.DataFrame
        Metres along the run of each call.
    patterns : pd.DataFrame
        The stop patterns.
    routes : Mapping[str, str]
        Route of each pattern, as it is drawn.
    """

    chains: pd.DataFrame
    times: pd.DataFrame
    positions: pd.DataFrame
    patterns: pd.DataFrame
    routes: Mapping[str, str]


def hourly_counts(
    *,
    passes: Passes,
    band: tuple[float, float],
    days: Sequence[str] = MEAN_DAYS,
) -> pd.DataFrame:
    """Count the buses an hour of each route on each street.

    Parameters
    ----------
    passes : Passes
        The buses and the streets.
    band : tuple[float, float]
        Hours of the day between which buses are counted.
    days : Sequence[str]
        Days whose mean is taken.

    Returns
    -------
    pd.DataFrame
        One row per street and route, sorted: ``street``, ``route``,
        ``hourly`` (buses an hour in the busier direction, the mean of the
        days) and ``weekdays`` (whether a bus uses the
        street on each of Monday to Friday, at any time).
    """
    begin, end = band
    found = pd.concat(
        _street_times(
            chains=passes.chains, times=passes.times,
            positions=passes.positions,
        ),
        ignore_index=True,
    ).merge(
        passes.patterns[['pattern_id', 'direction']],
        on='pattern_id',
        validate='many_to_one',
    )
    midday = found['time'].between(
        begin * HOUR, end * HOUR, inclusive='left',
    )
    found = found.assign(
        route=found['pattern_id'].map(passes.routes),
        buses=found[list(days)].sum(axis=1).where(midday, 0),
    )
    key = ['street', 'route']
    buses = found.groupby([*key, 'direction'])['buses'].sum()
    return pd.DataFrame({
        'hourly': buses.groupby(key).max()
        / (len(days) * (end - begin)),
        'weekdays': found.groupby(key)[WORKDAYS].any().all(axis=1),
    }).reset_index()


def _street_times(
    *, chains: pd.DataFrame, times: pd.DataFrame, positions: pd.DataFrame,
) -> Iterator[pd.DataFrame]:
    """Find when each bus is halfway through each street.

    Parameters
    ----------
    chains : pd.DataFrame
        The streets that each pattern follows.
    times : pd.DataFrame
        The buses, with their time at each stop.
    positions : pd.DataFrame
        Metres along the run of each call.

    Yields
    ------
    pd.DataFrame
        For one run, a row per bus and street: ``pattern_id``, ``street``,
        ``time`` in seconds after midnight and the days that the bus runs.
        Only the first visit of a pattern to a street is there.
    """
    visits = chains.sort_values([*PIECE_KEY, 'seq']).drop_duplicates(
        ['pattern_id', 'street'],
    )
    middles = (visits['begin'] + visits['end']) / 2
    buses: dict[Any, pd.DataFrame] = dict(iter(times.groupby('pattern_id')))
    calls: dict[Any, pd.DataFrame] = dict(
        iter(positions.groupby(RUN_KEY)),
    )
    for (name, run), rows in visits.assign(middle=middles).groupby(RUN_KEY):
        table, places = buses[name], calls[name, run]
        found = _interpolated(
            times=np.vstack(table['times'].tolist())[:, places['stop']],
            metres=places['metres'].to_numpy(),
            middles=rows['middle'].to_numpy(),
        )
        yield table.loc[
            table.index.repeat(len(rows)), ['pattern_id', *WEEKDAY_COLUMNS],
        ].assign(
            street=np.tile(rows['street'], len(table)), time=found.ravel(),
        )


def _interpolated(
    *,
    times: NDArray[np.float64],
    metres: NDArray[np.float64],
    middles: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Find when each bus is at some places, from its calls.

    Parameters
    ----------
    times : NDArray[np.float64]
        One row per bus and one column per call, ``nan`` where blank.
    metres : NDArray[np.float64]
        Metres along the run of each call.
    middles : NDArray[np.float64]
        Metres along the run of each place.

    Returns
    -------
    NDArray[np.float64]
        One row per bus and one column per place. A bus with no times has
        ``nan``.
    """
    found = np.full((len(times), len(middles)), np.nan)
    for row, known in enumerate(~np.isnan(times)):
        if known.any():
            found[row] = np.interp(
                middles, metres[known], times[row, known],
            )
    return found


def classify(
    *, counts: pd.DataFrame, settings: LineSettings,
) -> pd.DataFrame:
    """Give each route its class on each street.

    Parameters
    ----------
    counts : pd.DataFrame
        The table of `hourly_counts`.
    settings : LineSettings
        The thresholds, and the share of a route's best street that has
        the class of the best.

    Returns
    -------
    pd.DataFrame
        The table with ``kind``, one of ``Frequency``.
    """
    hourly = counts['hourly']
    best = hourly.groupby(counts['route']).transform('max')
    near = hourly >= settings.share * best - ROUNDING
    return counts.assign(
        kind=pd.Series(
            [
                _kind(
                    route=route,
                    hourly=figure,
                    runs=runs,
                    thresholds=settings.thresholds,
                )
                for route, figure, runs in zip(
                    counts['route'],
                    best.where(near, hourly),
                    counts['weekdays'] & hourly.gt(0),
                    strict=True,
                )
            ],
            index=counts.index,
            dtype='str',
        ),
    )


def _kind(
    *, route: str, hourly: float, runs: bool, thresholds: Sequence[float],
) -> str:
    """Choose the class of a route on one street.

    Parameters
    ----------
    route : str
        The route.
    hourly : float
        Buses an hour to judge it by.
    runs : bool
        Whether it runs at midday, and on every weekday.
    thresholds : Sequence[float]
        Fewest buses an hour of the frequent, regular and hourly classes.

    Returns
    -------
    str
        The class.
    """
    if route == COACH_ROUTE:
        return Frequency.COACH.value
    if not runs:
        return Frequency.RARE.value
    for kind, least in zip(Frequency, thresholds):
        if hourly >= least:
            return kind.value
    return Frequency.FEW.value


def empty_streets(*, network: Network, counts: pd.DataFrame) -> list[str]:
    """Find the streets of the network that no route runs on.

    Parameters
    ----------
    network : Network
        The network.
    counts : pd.DataFrame
        The table of `hourly_counts`.

    Returns
    -------
    list[str]
        One line per street, with its length and the easting and northing
        of its middle. Empty when every street has a route.
    """
    used = set(counts['street'])
    lines = [
        street.line
        for number, street in network.streets.items()
        if number not in used
    ]
    middles = [line.interpolate(0.5, normalized=True) for line in lines]
    return [
        f'no route on the {line.length:.0f} m street at '
        f'({middle.x:.0f}, {middle.y:.0f})'
        for line, middle in zip(lines, middles, strict=True)
    ]
