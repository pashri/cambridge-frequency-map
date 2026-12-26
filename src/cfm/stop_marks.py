"""Where the dots of the stops go."""
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import Final, NamedTuple

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components
from shapely import LineString, MultiPoint, Point, STRtree
from shapely.geometry.base import BaseGeometry

from cfm.counts import COACH_ROUTE
from cfm.frequency import Frequency
from cfm.label_settings import StopMarkSettings
from cfm.ribbons import Cloth, Ribbon
from cfm.sheet import Sheet

BOX_MARGIN: Final[float] = 0.5  # mm between a dot's middle and a box
FRAME_MARGIN: Final[float] = 0.6  # mm between a dot's middle and the frame
MILLIMETRES: Final[int] = 1000  # in a metre


class Dot(NamedTuple):
    """A dot on a line.

    Attributes
    ----------
    x, y : float
        Its middle in mm.
    kind : Frequency
        Class of the line.
    width : float
        Width of the line in mm.
    """

    x: float
    y: float
    kind: Frequency
    width: float


class StopMark(NamedTuple):
    """A stop, with both its kerbs.

    Attributes
    ----------
    name : str
        Its name.
    dots : tuple[Dot, ...]
        A dot on each line that calls.
    stops : tuple[str, ...]
        Ids of its kerbs, sorted.
    """

    name: str
    dots: tuple[Dot, ...]
    stops: tuple[str, ...] = ()


class Kerb(NamedTuple):
    """A route's call at one kerb.

    Attributes
    ----------
    stop : int
        Number of the stop that the kerb is part of.
    name : str
        Its name.
    point : Point
        Where it is, in mm.
    route : str
        The route, as it is drawn.
    kerb : str
        Id of the kerb.
    """

    stop: int
    name: str
    point: Point
    route: str
    kerb: str


class Side(NamedTuple):
    """The calls of a stop on one street.

    Attributes
    ----------
    middle : Point
        The middle of its kerbs, in mm.
    routes : frozenset[str]
        Routes that call.
    kerbs : frozenset[str]
        Ids of its kerbs.
    """

    middle: Point
    routes: frozenset[str]
    kerbs: frozenset[str]


class Lines:
    """The lines of a drawing, to find the nearest one of a route.

    Parameters
    ----------
    ribbons : Sequence[Ribbon]
        The pieces of the lines.
    """

    def __init__(self, *, ribbons: Sequence[Ribbon]) -> None:
        """Sort the pieces by route."""
        self.ribbons = ribbons
        self.places: defaultdict[str, list[int]] = defaultdict(list)
        for place, ribbon in enumerate(ribbons):
            for route in ribbon.routes:
                self.places[route].append(place)
        self.trees = {
            route: STRtree([ribbons[place].line for place in places])
            for route, places in self.places.items()
        }

    def nearest(self, *, route: str, point: Point) -> Ribbon | None:
        """Find the piece of a route's line that is nearest to a point.

        Parameters
        ----------
        route : str
            The route.
        point : Point
            The point in mm.

        Returns
        -------
        Ribbon | None
            The piece, or None when the route has no line.
        """
        if route not in self.trees:
            return None
        nearest = min(self.trees[route].query_nearest(point).tolist())
        return self.ribbons[self.places[route][nearest]]


def place_stops(
    *,
    sheet: Sheet,
    cloth: Cloth,
    stops: gpd.GeoDataFrame,
    calls: pd.DataFrame,
    routes: Mapping[str, str],
    settings: StopMarkSettings,
) -> tuple[list[StopMark], list[str]]:
    """Put a dot on each line at each stop where it calls.

    Parameters
    ----------
    sheet : Sheet
        The sheet.
    cloth : Cloth
        The lines on it.
    stops : gpd.GeoDataFrame
        ``stop_id``, ``name`` and a point on the National Grid.
    calls : pd.DataFrame
        ``pattern_id``, ``stop_id`` and ``gateway``.
    routes : Mapping[str, str]
        Route of each pattern, as it is drawn.
    settings : StopMarkSettings
        How near kerbs and lines have to be.

    Returns
    -------
    tuple[list[StopMark], list[str]]
        The stops on the sheet, but for those in boxes, and one problem for
        each route that is too far from a stop where it calls.
    """
    lines = Lines(ribbons=cloth.ribbons)
    scale = MILLIMETRES / sheet.scale  # mm on paper in a metre
    sides, problems = _sides(
        kerbs=_kerbs(
            sheet=sheet, stops=stops, calls=calls, routes=routes,
            near=settings.place,
        ),
        lines=lines,
        reach=settings.reach * scale,
    )
    clear = _clear(sheet=sheet, cloth=cloth)
    marks = [
        StopMark(name=name, dots=tuple(
            dot
            for dot in _dots(
                side=side, lines=lines, reach=settings.reach * scale,
            )
            if clear.contains(Point(dot.x, dot.y))
        ), stops=tuple(sorted(side.kerbs)))
        for (_, name), found in sides.items()
        for side in _merged(sides=found, near=settings.side * scale)
    ]
    return [mark for mark in marks if mark.dots], problems


def _clear(*, sheet: Sheet, cloth: Cloth) -> BaseGeometry:
    """Find where a dot can be.

    Parameters
    ----------
    sheet : Sheet
        The sheet.
    cloth : Cloth
        The lines and boxes on it.

    Returns
    -------
    BaseGeometry
        The inside of the frame without the boxes, in mm.
    """
    return shapely.difference(
        shapely.box(*sheet.frame).buffer(-FRAME_MARGIN, join_style='mitre'),
        shapely.union_all([
            outline.buffer(BOX_MARGIN) for outline in cloth.outlines.values()
        ]),
    )


def _kerbs(
    *,
    sheet: Sheet,
    stops: gpd.GeoDataFrame,
    calls: pd.DataFrame,
    routes: Mapping[str, str],
    near: float,
) -> list[Kerb]:
    """List the calls on the sheet.

    Parameters
    ----------
    sheet : Sheet
        The sheet.
    stops : gpd.GeoDataFrame
        ``stop_id``, ``name`` and a point.
    calls : pd.DataFrame
        ``pattern_id``, ``stop_id`` and ``gateway``.
    routes : Mapping[str, str]
        Route of each pattern.
    near : float
        Distance in metres within which kerbs of one name are one stop.

    Returns
    -------
    list[Kerb]
        Each route at each kerb once, in order. Coaches are left out.
    """
    local = calls[~calls['gateway']]
    pairs = sorted({
        (stop, routes[pattern])
        for pattern, stop in zip(
            local['pattern_id'], local['stop_id'], strict=True,
        )
        if routes[pattern] != COACH_ROUTE
    })
    used = stops[stops['stop_id'].isin({stop for stop, _ in pairs})]
    used = used.sort_values('stop_id').reset_index(drop=True)
    numbers = _numbers(stops=used, near=near)
    frame = shapely.box(*sheet.frame)
    places = {
        stop: (number, name, point)
        for stop, number, name, point in zip(
            used['stop_id'], numbers, used['name'],
            sheet.to_paper(geometry=MultiPoint(list(used.geometry))).geoms
            if len(used) else [],
            strict=True,
        )
        if frame.contains(point)
    }
    return [
        Kerb(*places[stop], route, stop)
        for stop, route in pairs
        if stop in places
    ]


def _numbers(*, stops: gpd.GeoDataFrame, near: float) -> list[int]:
    """Number the stops that kerbs are part of.

    Parameters
    ----------
    stops : gpd.GeoDataFrame
        ``name`` and the point of each kerb.
    near : float
        Distance in metres within which kerbs of one name are one stop.

    Returns
    -------
    list[int]
        The number for each kerb.
    """
    points = list(stops.geometry)
    if not points:
        return []
    names = stops['name'].tolist()
    pairs = [
        (one, other)
        for one, other in STRtree(points).query(
            points, predicate='dwithin', distance=near,
        ).T.tolist()
        if names[one] == names[other]
    ]
    ones, others = zip(*pairs, strict=True)
    _, numbers = connected_components(coo_array(
        (np.ones(len(pairs)), (ones, others)),
        shape=(len(points), len(points)),
    ), directed=False)
    return [int(number) for number in numbers]


def _sides(
    *, kerbs: Iterable[Kerb], lines: Lines, reach: float,
) -> tuple[dict[tuple[int, str], list[Side]], list[str]]:
    """Put the calls of each stop together by street.

    Parameters
    ----------
    kerbs : Iterable[Kerb]
        The calls.
    lines : Lines
        The lines.
    reach : float
        Farthest that a kerb can be from its line, in mm.

    Returns
    -------
    tuple[dict[tuple[int, str], list[Side]], list[str]]
        The streets of each stop, by its number and name, with the most
        calls first, and one problem for each route that is too far.
    """
    found: defaultdict[tuple[int, str, int], list[Kerb]] = defaultdict(list)
    problems = []
    for kerb in kerbs:
        ribbon = lines.nearest(route=kerb.route, point=kerb.point)
        if ribbon is None:
            continue
        if ribbon.line.distance(kerb.point) > reach:
            problems.append(
                f'{kerb.route} calls at {kerb.name}, but its line is too '
                'far from there for a dot',
            )
            continue
        street = ribbon.tips[0][0][0]
        found[kerb.stop, kerb.name, street].append(kerb)
    sides: defaultdict[tuple[int, str], list[Side]] = defaultdict(list)
    sizes = Counter({place: len(calls) for place, calls in found.items()})
    for place in sorted(found, key=lambda place: (-sizes[place], place)):
        number, name, _ = place
        sides[number, name].append(Side(
            middle=_middle(points={
                (kerb.point.x, kerb.point.y) for kerb in found[place]
            }),
            routes=frozenset(kerb.route for kerb in found[place]),
            kerbs=frozenset(kerb.kerb for kerb in found[place]),
        ))
    return dict(sorted(sides.items())), sorted(set(problems))


def _middle(*, points: Collection[tuple[float, float]]) -> Point:
    """Return the mean of some points.

    Parameters
    ----------
    points : Collection[tuple[float, float]]
        The points.

    Returns
    -------
    Point
        Their mean.
    """
    return Point(np.mean(sorted(points), axis=0))


def _merged(*, sides: Sequence[Side], near: float) -> list[Side]:
    """Give the streets of a stop that are near each other the same dots.

    Parameters
    ----------
    sides : Sequence[Side]
        The streets, with the most calls first.
    near : float
        How near they have to be, in mm.

    Returns
    -------
    list[Side]
        The busier ones, with the routes and kerbs of those near them.
    """
    kept: list[Side] = []
    for side in sides:
        for place, other in enumerate(kept):
            if other.middle.distance(side.middle) < near:
                kept[place] = other._replace(
                    routes=other.routes | side.routes,
                    kerbs=other.kerbs | side.kerbs,
                )
                break
        else:
            kept.append(side)
    return kept


def _dots(*, side: Side, lines: Lines, reach: float) -> list[Dot]:
    """Put a dot on each line that calls.

    Parameters
    ----------
    side : Side
        The calls.
    lines : Lines
        The lines.
    reach : float
        Farthest that a dot can be from the middle of the stop, in mm.

    Returns
    -------
    list[Dot]
        The dots, one for the routes that share a line.
    """
    dots: dict[tuple[Frequency, float, float], Dot] = {}
    for route in sorted(side.routes):
        ribbon = lines.nearest(route=route, point=side.middle)
        if ribbon is None or ribbon.line.distance(side.middle) > reach:
            continue
        spot = _on_line(line=ribbon.line, point=side.middle)
        place = (ribbon.kind, round(spot.x, 1), round(spot.y, 1))
        dots.setdefault(place, Dot(
            x=spot.x, y=spot.y, kind=ribbon.kind, width=ribbon.width,
        ))
    return list(dots.values())


def _on_line(*, line: LineString, point: Point) -> Point:
    """Find the place on a line that is nearest to a point.

    Parameters
    ----------
    line : LineString
        The line.
    point : Point
        The point.

    Returns
    -------
    Point
        The place.
    """
    return line.interpolate(line.project(point))
