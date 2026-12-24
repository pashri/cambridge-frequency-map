"""Places on the streets where a bus can stop, pass or leave the map."""
import math
from collections.abc import Iterable
from dataclasses import dataclass
from operator import attrgetter
from typing import Final

import numpy as np
import shapely
from shapely import LineString, Point

from cfm.settings import StopSettings
from cfm.streets import Graph, Step

BEARINGS: Final[dict[str, float]] = {
    'N': 0, 'NE': 45, 'E': 90, 'SE': 135,
    'S': 180, 'SW': 225, 'W': 270, 'NW': 315,
}  # degrees clockwise from grid north
SPAN: Final[float] = 1  # metres of street each way that give its heading


@dataclass(frozen=True, kw_only=True)
class Spot:
    """A place on a street, facing one way.

    Attributes
    ----------
    step : Step
        The edge and the direction of travel.
    offset : float
        Metres from where the step begins.
    cost : float
        Cost of using the spot, in metres.
    """

    step: Step
    offset: float
    cost: float


def spots_at(
    *, graph: Graph, point: Point, bearing: str, settings: StopSettings,
) -> list[Spot]:
    """Find where a bus could be when it calls at a stop.

    Parameters
    ----------
    graph : Graph
        The streets.
    point : Point
        Position of the stop.
    bearing : str
        Compass point that traffic heads for past the stop, such as
        ``SE``, or ``''`` when it is not known.
    settings : StopSettings
        Reach and costs.

    Returns
    -------
    list[Spot]
        The cheapest spots, cheapest first. Empty when no street is near.
    """
    spots = []
    for spot in _nearby(graph=graph, point=point, settings=settings):
        line = graph.tree.geometries[spot.step[0]]
        heading, on_right = _view(line=line, spot=spot, point=point)
        cost = spot.cost
        if on_right and line.distance(point) > settings.kerb:
            cost += settings.wrong_side
        if bearing in BEARINGS and _angle(
            first=heading, second=BEARINGS[bearing],
        ) > settings.bearing_limit:
            cost += settings.wrong_bearing
        spots.append(Spot(step=spot.step, offset=spot.offset, cost=cost))
    return _ranked(spots=spots)[:settings.spots]


def via_spots(
    *, graph: Graph, point: Point, settings: StopSettings,
) -> list[Spot]:
    """Find where a bus could be when it passes a point.

    Parameters
    ----------
    graph : Graph
        The streets.
    point : Point
        The point.
    settings : StopSettings
        Reach and cost of the distance.

    Returns
    -------
    list[Spot]
        The nearest spots, nearest first, in each direction that a bus can
        travel. Empty when no street is near.
    """
    spots = _nearby(graph=graph, point=point, settings=settings)
    return _ranked(spots=spots)[:settings.spots]


def gateway_spots(*, graph: Graph, far: Point, inbound: bool) -> list[Spot]:
    """Find where a bus could cross the edge of the area.

    Parameters
    ----------
    graph : Graph
        The streets.
    far : Point
        Position of the stop beyond the area.
    inbound : bool
        Whether the bus comes from that stop, not goes to it.

    Returns
    -------
    list[Spot]
        One spot per way across, at its gateway. The cost is the straight
        distance from the gateway to the stop, least first.
    """
    area = shapely.box(*graph.area)
    spots = []
    touching = np.argwhere(np.isin(graph.ends, list(graph.gateways)))
    for row, end in touching.tolist():
        step = row, bool(end) != inbound
        inner = shapely.get_point(graph.tree.geometries[row], end - 1)
        if step in _steps(graph=graph, row=row) and area.covers(inner):
            gateway = graph.gateways[graph.ends.item(row, end)]
            spots.append(Spot(
                step=step,
                offset=0 if inbound else graph.lengths.item(row),
                cost=gateway.distance(far),
            ))
    return _ranked(spots=spots)


def _nearby(
    *, graph: Graph, point: Point, settings: StopSettings,
) -> list[Spot]:
    """Find the spots nearest to a point on each street within reach.

    Parameters
    ----------
    graph : Graph
        The streets.
    point : Point
        The point.
    settings : StopSettings
        Reach and cost of the distance.

    Returns
    -------
    list[Spot]
        One spot per edge and direction. The cost is that of the distance.
    """
    rows = graph.tree.query(point, 'dwithin', settings.reach)
    if not rows.size:
        rows = graph.tree.query(point, 'dwithin', settings.far_reach)
    spots = []
    for row in rows.tolist():
        line = graph.tree.geometries[row]
        along = line.project(point)
        cost = settings.gap_cost * line.distance(point)
        for step in _steps(graph=graph, row=row):
            offset = along if step[1] else line.length - along
            spots.append(Spot(step=step, offset=offset, cost=cost))
    return spots


def _steps(*, graph: Graph, row: int) -> list[Step]:
    """List the ways a bus can travel along an edge.

    Parameters
    ----------
    graph : Graph
        The streets.
    row : int
        Row of the edge.

    Returns
    -------
    list[Step]
        One or two steps.
    """
    start, end = graph.ends[row].tolist()
    return [
        step
        for node, step in ((start, (row, True)), (end, (row, False)))
        if step in graph.outgoing[node]
    ]


def _view(
    *, line: LineString, spot: Spot, point: Point,
) -> tuple[float, bool]:
    """Look at a point from a bus at a spot.

    Parameters
    ----------
    line : LineString
        The edge of the spot.
    spot : Spot
        The spot.
    point : Point
        The point.

    Returns
    -------
    tuple[float, bool]
        Heading of the bus in degrees clockwise from grid north, and
        whether the point is on its right.
    """
    travel = line if spot.step[1] else line.reverse()
    behind = travel.interpolate(max(spot.offset - SPAN, 0))
    ahead = travel.interpolate(spot.offset + SPAN)
    east, north = ahead.x - behind.x, ahead.y - behind.y
    across = east * (point.y - behind.y) - north * (point.x - behind.x)
    return math.degrees(math.atan2(east, north)), across < 0


def _angle(*, first: float, second: float) -> float:
    """Measure the angle between two headings.

    Parameters
    ----------
    first, second : float
        The headings in degrees.

    Returns
    -------
    float
        Degrees, from 0 to 180.
    """
    return abs((first - second + 180) % 360 - 180)


def _ranked(*, spots: Iterable[Spot]) -> list[Spot]:
    """Put spots in order of cost.

    Parameters
    ----------
    spots : Iterable[Spot]
        The spots.

    Returns
    -------
    list[Spot]
        The spots, cheapest first. Equal costs are in order of the step.
    """
    return sorted(spots, key=attrgetter('cost', 'step'))
