"""The streets that each stop pattern runs along."""
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from itertools import accumulate, islice, pairwise
from typing import Final, NamedTuple

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from numpy.typing import NDArray
from shapely import LineString, Point

from cfm.overrides import Via
from cfm.relations import Check
from cfm.router import Chain, Leg, LegCache, chain
from cfm.settings import Box, Settings, ShapeSettings
from cfm.snap import Spot, gateway_spots, spots_at, via_spots
from cfm.streets import Graph

STEP_COLUMNS: Final[list[str]] = [
    'pattern_id', 'run', 'leg', 'seq', 'edge_id', 'forward',
]
CALL_COLUMNS: Final[list[str]] = [
    'pattern_id', 'run', 'seq', 'stop_id', 'edge_id', 'forward', 'offset',
    'gateway',
]

# The spots of each point to pass, by the stops of the leg.
type Detours = dict[tuple[str, str], list[list[Spot]]]


class PathSource(StrEnum):
    """What a path was fitted to."""

    SHAPE = 'shape'
    STREETS = 'streets'


class Pattern(NamedTuple):
    """A stop pattern, with the columns of its table that a path needs."""

    pattern_id: str
    operator: str
    route: str
    coach: bool
    stops: tuple[str, ...]
    shape_id: str


@dataclass(frozen=True, kw_only=True)
class Run:
    """A stretch of a pattern without a gap.

    Attributes
    ----------
    stops : tuple[str, ...]
        Stop ids in order. The first and the last can lie beyond the area.
    chain : Chain
        One spot per stop, and one leg per pair of stops.
    """

    stops: tuple[str, ...]
    chain: Chain


@dataclass(frozen=True, kw_only=True)
class RoutePath:
    """The streets of one stop pattern.

    Attributes
    ----------
    pattern_id : str
        The pattern.
    source : PathSource
        What the path was fitted to.
    via : bool
        Whether one of its legs was fitted with an override.
    runs : tuple[Run, ...]
        The stretches in order.
    shape_gap : float | None
        Furthest stop from the shape in metres, or None without a shape.
    off_shape : float | None
        Share of the path away from the shape, without the legs that have an
        override. None when nothing was fitted to a shape.
    problems : tuple[str, ...]
        What went wrong.
    """

    pattern_id: str
    source: PathSource
    via: bool
    runs: tuple[Run, ...]
    shape_gap: float | None
    off_shape: float | None
    problems: tuple[str, ...]


@dataclass(frozen=True, kw_only=True)
class Link:
    """How to get from one stop to the next.

    Attributes
    ----------
    vias : list[list[Spot]]
        The spots of each point to pass, in order.
    costs : NDArray[np.float64]
        Cost per metre of each edge.
    """

    vias: list[list[Spot]]
    costs: NDArray[np.float64]


def split_runs(
    *,
    stops: Sequence[str],
    places: Mapping[str, Point],
    area: Box,
    extent: Box,
) -> list[tuple[str, ...]]:
    """Cut a list of stops into the stretches to fit.

    Parameters
    ----------
    stops : Sequence[str]
        Stop ids in order.
    places : Mapping[str, Point]
        Position of each stop.
    area : Box
        Ground that routes are fitted in, in metres.
    extent : Box
        Ground the map shows, in metres.

    Returns
    -------
    list[tuple[str, ...]]
        Two or more stops each. A stop beyond the area is only ever first
        or last, and only when the straight line to it meets the extent.
    """
    ground, shown = shapely.box(*area), shapely.box(*extent)
    runs: list[list[str]] = []
    run: list[str] = []
    for start, end in pairwise(stops):
        near = [ground.covers(places[stop]) for stop in (start, end)]
        line = LineString([places[start], places[end]])
        if not all(near) and not (any(near) and line.intersects(shown)):
            run = []
            continue
        if not run or not near[0]:
            run = [start]
            runs.append(run)
        run.append(end)
    return [tuple(run) for run in runs]


def shape_gap(*, shape: LineString, stops: Sequence[Point]) -> float:
    """Measure how far a shape is from the stops it should pass.

    Parameters
    ----------
    shape : LineString
        The shape.
    stops : Sequence[Point]
        Positions of the stops.

    Returns
    -------
    float
        Metres from the shape to the furthest stop.
    """
    return max(shape.distance(stop) for stop in stops)


def shape_problems(
    *, shape: LineString, stops: Sequence[Point], settings: ShapeSettings,
) -> list[str]:
    """Find reasons not to trust a shape.

    Parameters
    ----------
    shape : LineString
        The shape.
    stops : Sequence[Point]
        Positions of the stops, in order.
    settings : ShapeSettings
        Limits.

    Returns
    -------
    list[str]
        The reasons, empty when fine.
    """
    problems = []
    gap = shape_gap(shape=shape, stops=stops)
    if gap > settings.worst_gap:
        problems.append(f'a stop is {gap:.0f} m from the shape')
    direct = sum(start.distance(end) for start, end in pairwise(stops))
    if shape.length > settings.longest * direct:
        problems.append(
            f'the shape is {shape.length:.0f} m long for {direct:.0f} m '
            'from stop to stop',
        )
    return problems


class Fitter:
    """Fits stop patterns to the streets.

    The path of a pattern does not depend on the patterns fitted before.

    Attributes
    ----------
    graph : Graph
        The streets.
    places : dict[str, Point]
        Position of each stop.
    bearings : dict[str, str]
        Compass point of the traffic at each stop, or ``''``.
    shapes : Mapping[str, LineString]
        Timetable shapes by id.
    vias : dict[tuple[str, str, str, str], Via]
        Overrides by operator, route, start and end.
    settings : Settings
        The map's settings.
    costs : dict[tuple[str | bool, bool], NDArray[np.float64]]
        Every cost array in use, by shape id, or whether the route is a
        coach, and by whether it uses the guideway. ``cache`` is keyed on
        their ids, so none is ever replaced or changed.
    cache : LegCache
        Legs already found.
    """

    def __init__(
        self,
        *,
        graph: Graph,
        stops: gpd.GeoDataFrame,
        shapes: Mapping[str, LineString],
        overrides: Sequence[Via],
        settings: Settings,
    ) -> None:
        self.graph = graph
        self.places: dict[str, Point] = dict(
            zip(stops['stop_id'], stops.geometry),
        )
        self.bearings: dict[str, str] = dict(
            zip(stops['stop_id'], stops['bearing']),
        )
        self.shapes = shapes
        self.vias = {
            (via.operator, via.route, via.start, via.end): via
            for via in overrides
        }
        self.settings = settings
        self.costs: dict[
            tuple[str | bool, bool], NDArray[np.float64]
        ] = {}
        self.cache: LegCache = {}

    def fit(self, *, pattern: Pattern) -> RoutePath:
        """Find the streets of a stop pattern.

        Parameters
        ----------
        pattern : Pattern
            The pattern.

        Returns
        -------
        RoutePath
            Its path, with what went wrong.
        """
        shape = self.shapes.get(pattern.shape_id)
        problems = self._shape_problems(pattern=pattern)
        usable = shape is not None and not problems
        runs, detours, gaps = self._fit_all(pattern=pattern, usable=usable)
        problems += gaps
        away = self._off_shape(
            runs=runs, shape=shape, detours=detours,
        ) if usable else None
        if away is not None and away > self.settings.checks.off_shape:
            problems.append(f'{away:.0%} of the path is away from the shape')
        return RoutePath(
            pattern_id=pattern.pattern_id,
            source=PathSource.SHAPE if usable else PathSource.STREETS,
            via=bool(detours),
            runs=tuple(runs),
            shape_gap=None if shape is None else shape_gap(
                shape=shape, stops=self._points(stops=pattern.stops),
            ),
            off_shape=away,
            problems=tuple(problems),
        )

    def _fit_all(
        self, *, pattern: Pattern, usable: bool,
    ) -> tuple[list[Run], Detours, list[str]]:
        """Fit every run, with the overrides that can be used.

        Parameters
        ----------
        pattern : Pattern
            The pattern.
        usable : bool
            Whether to follow the pattern's shape.

        Returns
        -------
        tuple[list[Run], Detours, list[str]]
            The runs, the detours used, and one problem per override left
            out and per leg with no way. An override is left out when a
            point has no street near, or when it cuts a run.
        """
        detours: Detours = {}
        problems: list[str] = []
        runs, gaps = self._fit_runs(
            pattern=pattern, usable=usable, detours=detours,
        )
        legs = dict.fromkeys(
            leg for run in runs for leg in pairwise(run.stops)
        )
        for leg in legs:
            via = self.vias.get((pattern.operator, pattern.route, *leg))
            if via is None:
                continue
            spots = [
                via_spots(
                    graph=self.graph,
                    point=point,
                    settings=self.settings.stops,
                )
                for point in via.points
            ]
            lost = [
                point for point, near in zip(via.points, spots) if not near
            ]
            if lost:
                problems.append(
                    f'override {via.name}: no street near '
                    f'{_listed(points=lost)}',
                )
                continue
            tried, cuts = self._fit_runs(
                pattern=pattern,
                usable=usable,
                detours={**detours, leg: spots},
            )
            if cuts != gaps:
                problems.append(
                    f'override {via.name}: no way through '
                    f'{_listed(points=via.points)}',
                )
                continue
            detours[leg] = spots
            runs = tried
        return runs, detours, problems + gaps

    def _fit_runs(
        self, *, pattern: Pattern, usable: bool, detours: Detours,
    ) -> tuple[list[Run], list[str]]:
        """Fit every run with some detours.

        Parameters
        ----------
        pattern : Pattern
            The pattern.
        usable : bool
            Whether to follow the pattern's shape.
        detours : Detours
            The detours.

        Returns
        -------
        tuple[list[Run], list[str]]
            The runs, and one problem per leg with no way.
        """
        runs: list[Run] = []
        problems: list[str] = []
        for stops in split_runs(
            stops=pattern.stops,
            places=self.places,
            area=self.graph.area,
            extent=self.settings.sheet.extent,
        ):
            pieces, gaps = self._fit_run(
                stops=stops,
                links=self._links(
                    pattern=pattern,
                    stops=stops,
                    usable=usable,
                    detours=detours,
                ),
            )
            runs += pieces
            problems += gaps
        return runs, problems

    def _points(self, *, stops: Sequence[str]) -> list[Point]:
        """Look up the positions of stops.

        Parameters
        ----------
        stops : Sequence[str]
            Stop ids.

        Returns
        -------
        list[Point]
            Their positions.
        """
        return [self.places[stop] for stop in stops]

    def _shape_problems(self, *, pattern: Pattern) -> list[str]:
        """Find reasons not to use the shape of a pattern.

        Parameters
        ----------
        pattern : Pattern
            The pattern.

        Returns
        -------
        list[str]
            The reasons. Empty when the shape is fine, and when the pattern
            names none.
        """
        if not pattern.shape_id:
            return []
        if pattern.shape_id not in self.shapes:
            return ['the timetable does not have its shape']
        return shape_problems(
            shape=self.shapes[pattern.shape_id],
            stops=self._points(stops=pattern.stops),
            settings=self.settings.shapes,
        )

    def _links(
        self,
        *,
        pattern: Pattern,
        stops: Sequence[str],
        usable: bool,
        detours: Detours,
    ) -> list[Link]:
        """Work out how each leg of a run is to be fitted.

        Parameters
        ----------
        pattern : Pattern
            The pattern.
        stops : Sequence[str]
            Stops of the run.
        usable : bool
            Whether to follow the pattern's shape.
        detours : Detours
            The detours.

        Returns
        -------
        list[Link]
            One link per leg. A leg with a detour follows the streets.
        """
        guideway = self._uses_guideway(stops=pattern.stops)
        streets = self._street_costs(coach=pattern.coach, guideway=guideway)
        costs = self._shape_costs(
            shape_id=pattern.shape_id, guideway=guideway,
        ) if usable else streets
        return [
            Link(vias=detours[leg], costs=streets)
            if leg in detours
            else Link(vias=[], costs=costs)
            for leg in pairwise(stops)
        ]

    def _street_costs(
        self, *, coach: bool, guideway: bool,
    ) -> NDArray[np.float64]:
        """Return the costs for a pattern without a shape.

        Parameters
        ----------
        coach : bool
            Whether the route is a coach.
        guideway : bool
            Whether the pattern uses the guideway.

        Returns
        -------
        NDArray[np.float64]
            Cost per metre of each edge. The same array each time.
        """
        key = coach, guideway
        if key not in self.costs:
            self.costs[key] = self.graph.costs(
                settings=self.settings.streets,
                coach=coach,
                guideway=guideway,
            )
        return self.costs[key]

    def _shape_costs(
        self, *, shape_id: str, guideway: bool,
    ) -> NDArray[np.float64]:
        """Return the costs that keep a bus on a shape.

        Parameters
        ----------
        shape_id : str
            The shape.
        guideway : bool
            Whether the pattern uses the guideway.

        Returns
        -------
        NDArray[np.float64]
            Cost per metre of each edge. The same array each time.
        """
        key = shape_id, guideway
        if key not in self.costs:
            costs = np.where(
                self._on_shape(shape=self.shapes[shape_id]),
                1.0,
                self.settings.shapes.off_corridor,
            )
            if not guideway:
                costs[
                    self.graph.edges['kind'].eq('bus_guideway')
                ] *= self.settings.streets.guideway_detour
            self.costs[key] = costs
        return self.costs[key]

    def _on_shape(self, *, shape: LineString) -> NDArray[np.bool_]:
        """Mark the edges that lie along a shape.

        Parameters
        ----------
        shape : LineString
            The shape.

        Returns
        -------
        NDArray[np.bool_]
            True for each edge that is wholly within the corridor.
        """
        corridor = shape.buffer(self.settings.shapes.corridor)
        marks = np.zeros(len(self.graph.lengths), dtype=bool)
        marks[self.graph.tree.query(corridor, 'covers')] = True
        return marks

    def _uses_guideway(self, *, stops: Sequence[str]) -> bool:
        """Decide if a pattern runs on the guideway.

        Parameters
        ----------
        stops : Sequence[str]
            Its stops.

        Returns
        -------
        bool
            True when the nearest street of a stop is a guideway in reach.
        """
        _, rows = self.graph.tree.query_nearest(
            np.array(self._points(stops=stops)),
            max_distance=self.settings.stops.guideway_reach,
        )
        kinds = self.graph.edges['kind'].iloc[rows]
        return bool(kinds.eq('bus_guideway').any())

    def _fit_run(
        self, *, stops: Sequence[str], links: Sequence[Link],
    ) -> tuple[list[Run], list[str]]:
        """Fit a run, in pieces where there is no way on.

        Parameters
        ----------
        stops : Sequence[str]
            Its stops.
        links : Sequence[Link]
            How to fit each leg.

        Returns
        -------
        tuple[list[Run], list[str]]
            The pieces of two or more stops, and one problem per leg with
            no way.
        """
        places = [
            self._spots(stop=stop, inbound=not place)
            for place, stop in enumerate(stops)
        ]
        runs, problems = [], []
        first, final = 0, len(stops) - 1
        while first < final:
            last = first
            for end in range(final, first, -1):
                found = self._chain(
                    places=places[first:end + 1], links=links[first:end],
                )
                if found is not None:
                    last = end
                    runs.append(
                        Run(stops=tuple(stops[first:end + 1]), chain=found),
                    )
                    break
            if last < final:
                problems.append(
                    f'no way from {stops[last]} to {stops[last + 1]}',
                )
            first = last + 1
        return runs, problems

    def _spots(self, *, stop: str, inbound: bool) -> list[Spot]:
        """Find where a bus could be at a stop.

        Parameters
        ----------
        stop : str
            The stop.
        inbound : bool
            Whether the bus sets off from it. Only matters for a stop
            beyond the area.

        Returns
        -------
        list[Spot]
            Spots at the stop, or at the gateways for one beyond the area.
        """
        point = self.places[stop]
        if not shapely.box(*self.graph.area).covers(point):
            return gateway_spots(
                graph=self.graph, far=point, inbound=inbound,
            )
        return spots_at(
            graph=self.graph,
            point=point,
            bearing=self.bearings[stop],
            settings=self.settings.stops,
        )

    def _chain(
        self, *, places: Sequence[list[Spot]], links: Sequence[Link],
    ) -> Chain | None:
        """Find the cheapest way through some stops.

        Parameters
        ----------
        places : Sequence[list[Spot]]
            The spots of each stop.
        links : Sequence[Link]
            How to fit each leg.

        Returns
        -------
        Chain | None
            One spot per stop and one leg per pair, or None when there is
            no way through.
        """
        through = [places[0]]
        costs = []
        for link, place in zip(links, places[1:], strict=True):
            through += [*link.vias, place]
            costs += [link.costs] * (len(link.vias) + 1)
        found = chain(
            graph=self.graph,
            costs=costs,
            places=through,
            u_turn=self.settings.streets.u_turn,
            cache=self.cache,
        )
        if found is None:
            return None
        return _without_vias(
            found=found, counts=[len(link.vias) + 1 for link in links],
        )

    def _off_shape(
        self,
        *,
        runs: Sequence[Run],
        shape: LineString | None,
        detours: Detours,
    ) -> float | None:
        """Measure how much of a path is away from its shape.

        Parameters
        ----------
        runs : Sequence[Run]
            The runs of the path.
        shape : LineString | None
            The shape.
        detours : Detours
            The legs to leave out.

        Returns
        -------
        float | None
            Share of the length of the edges that touch the extent, each
            counted once per run. None when there are none.
        """
        if shape is None:
            return None
        rows = np.array(
            [
                row
                for run in runs
                for row in sorted({
                    row
                    for ends, leg in zip(
                        pairwise(run.stops), run.chain.legs, strict=True,
                    )
                    if ends not in detours
                    for row, _ in leg.steps
                })
            ],
            dtype=np.int64,
        )
        shown = shapely.box(*self.settings.sheet.extent)
        rows = rows[shapely.intersects(
            shown, self.graph.tree.geometries[rows],
        )]
        lengths = self.graph.lengths[rows]
        if not rows.size:
            return None
        away = lengths[~self._on_shape(shape=shape)[rows]]
        return float(away.sum() / lengths.sum())


def unused_overrides(
    *,
    overrides: Sequence[Via],
    patterns: Sequence[Pattern],
    paths: Sequence[RoutePath],
) -> list[str]:
    """Find overrides that a path could not follow or that no path reaches.

    Parameters
    ----------
    overrides : Sequence[Via]
        The overrides.
    patterns : Sequence[Pattern]
        The stop patterns.
    paths : Sequence[RoutePath]
        The path of each, in the same order.

    Returns
    -------
    list[str]
        Each problem once, empty when fine. An override of a leg that is in
        no pattern is left out.
    """
    served = {
        (pattern.operator, pattern.route, *leg)
        for pattern in patterns
        for leg in pairwise(pattern.stops)
    }
    fitted = {
        (pattern.operator, pattern.route, *leg)
        for pattern, path in zip(patterns, paths, strict=True)
        for run in path.runs
        for leg in pairwise(run.stops)
    }
    return list(dict.fromkeys([
        *(
            problem
            for path in paths
            for problem in path.problems
            if problem.startswith('override ')
        ),
        *(
            f'override {via.name}: not used, as the leg is off the map or '
            'has no way through'
            for via in overrides
            if (via.operator, via.route, via.start, via.end)
            in served - fitted
        ),
    ]))


def path_tables(
    *, paths: Sequence[RoutePath], graph: Graph,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """List the edges and the calls of some paths.

    Parameters
    ----------
    paths : Sequence[RoutePath]
        The paths.
    graph : Graph
        The streets they were fitted to.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        The steps with `STEP_COLUMNS`, and the calls with `CALL_COLUMNS`.
        Runs, legs and ``seq`` count from 0: ``seq`` is the place of an
        edge in its leg, and of a stop in its run. A leg starts on the edge
        that the one before ended on.
    """
    ids = graph.edges['edge_id'].tolist()
    steps = [
        (path.pattern_id, number, leg, seq, ids[row], forward)
        for path in paths
        for number, run in enumerate(path.runs)
        for leg, found in enumerate(run.chain.legs)
        for seq, (row, forward) in enumerate(found.steps)
    ]
    calls = [
        (
            path.pattern_id,
            number,
            seq,
            stop,
            ids[spot.step[0]],
            spot.step[1],
            spot.offset,
            _is_gateway(graph=graph, spot=spot),
        )
        for path in paths
        for number, run in enumerate(path.runs)
        for seq, (stop, spot) in enumerate(
            zip(run.stops, run.chain.spots, strict=True),
        )
    ]
    return (
        pd.DataFrame(steps, columns=STEP_COLUMNS),
        pd.DataFrame(calls, columns=CALL_COLUMNS),
    )


def check_table(
    *, paths: Sequence[RoutePath], checks: Sequence[Check],
) -> pd.DataFrame:
    """List how well each path was fitted.

    Parameters
    ----------
    paths : Sequence[RoutePath]
        The paths.
    checks : Sequence[Check]
        How each compares with OpenStreetMap, in the same order.

    Returns
    -------
    pd.DataFrame
        One row per path.
    """
    return pd.DataFrame({
        'pattern_id': [path.pattern_id for path in paths],
        'source': [str(path.source) for path in paths],
        'via': [path.via for path in paths],
        'shape_gap': pd.Series(
            [path.shape_gap for path in paths], dtype=np.float64,
        ),
        'off_shape': pd.Series(
            [path.off_shape for path in paths], dtype=np.float64,
        ),
        'relation_id': pd.Series(
            [check.relation_id for check in checks], dtype='Int64',
        ),
        'agreement': pd.Series(
            [check.agreement for check in checks], dtype=np.float64,
        ),
        'verdict': [str(check.verdict) for check in checks],
        'strays': [check.strays for check in checks],
        'problems': [path.problems for path in paths],
    })


def _without_vias(*, found: Chain, counts: Sequence[int]) -> Chain:
    """Join the legs on either side of the points that are not stops.

    Parameters
    ----------
    found : Chain
        A chain through stops and points.
    counts : Sequence[int]
        How many legs of the chain lead from each stop to the next.

    Returns
    -------
    Chain
        The chain with the spots of the stops only.
    """
    return Chain(
        spots=tuple(
            found.spots[place] for place in accumulate(counts, initial=0)
        ),
        legs=tuple(_joined_legs(legs=found.legs, counts=counts)),
    )


def _joined_legs(
    *, legs: Sequence[Leg], counts: Sequence[int],
) -> Iterator[Leg]:
    """Join legs into longer ones.

    Parameters
    ----------
    legs : Sequence[Leg]
        The legs. Each starts on the step that the one before ended on.
    counts : Sequence[int]
        How many to join each time.

    Yields
    ------
    Leg
        The joined leg.
    """
    left = iter(legs)
    for count in counts:
        first, *others = islice(left, count)
        yield Leg(
            steps=(
                *first.steps,
                *(step for leg in others for step in leg.steps[1:]),
            ),
            cost=first.cost + sum(leg.cost for leg in others),
        )


def _listed(*, points: Sequence[Point]) -> str:
    """Write points as text.

    Parameters
    ----------
    points : Sequence[Point]
        The points.

    Returns
    -------
    str
        Each as its easting and northing in brackets.
    """
    return ', '.join(f'({point.x:.0f}, {point.y:.0f})' for point in points)


def _is_gateway(*, graph: Graph, spot: Spot) -> bool:
    """Decide if a spot is where a bus crosses the edge of the area.

    Parameters
    ----------
    graph : Graph
        The streets.
    spot : Spot
        The spot.

    Returns
    -------
    bool
        True for a spot of `gateway_spots`.
    """
    row, forward = spot.step
    tail = graph.head(step=(row, not forward))
    return (spot.offset == 0 and tail in graph.gateways) or (
        spot.offset == graph.lengths.item(row)
        and graph.head(step=spot.step) in graph.gateways
    )
