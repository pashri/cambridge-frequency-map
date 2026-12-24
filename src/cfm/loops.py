"""Loops and groups of junctions that are drawn as one node."""
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Final

import geopandas as gpd
import networkx as nx
import numpy as np
import shapely
from shapely import LineString, Point, Polygon
from shapely.geometry.base import BaseGeometry

from cfm.corrections import Corrections, Join, Loop
from cfm.draft import Edge, Hub, Line, merge_nodes, street_lines
from cfm.twins import average_twins

ROUND_RADIUS: Final[float] = 36  # metres
ROUND_EDGE: Final[float] = 360  # metres
ROAD_EDGE: Final[float] = 960  # metres
ROAD_REACH: Final[float] = 16  # metres
ROAD_SHARE: Final[float] = 0.5  # of the edge of a loop
ROAD_KINDS: Final[tuple[str, ...]] = (
    'motorway', 'motorway_link', 'trunk', 'trunk_link', 'primary_link',
)
COLLAPSE_EDGE: Final[float] = 1200  # metres
RING_REACH: Final[float] = 1.5  # metres
RING_SHARE: Final[float] = 0.9  # of a street, to be part of a loop
SHRUNK_LOOP: Final[float] = 200  # metres; a shorter one left over goes

SAME_LOOP: Final[float] = 0.4  # of the ground in either of two loops

JOIN_REACH: Final[float] = 60  # metres
JOINED_LOOP: Final[float] = 250  # metres; a shorter one left over goes


def shrink_loops(
    *,
    graph: nx.MultiDiGraph,
    streets: gpd.GeoDataFrame,
    corrections: Corrections,
) -> tuple[list[str], dict[Loop, Polygon]]:
    """Make a node of each roundabout and interchange.

    Streets that run side by side to such a node become one street before
    the next loop is looked at.

    Parameters
    ----------
    graph : nx.MultiDiGraph
        The graph, changed in place.
    streets : gpd.GeoDataFrame
        Streets with their ``kind``, to tell where the main roads are.
    corrections : Corrections
        Its collapses are each used for one loop at most, the one that
        their point is in at first. A loop that holds a keep stays.

    Returns
    -------
    tuple[list[str], dict[Loop, Polygon]]
        One problem for each collapse that shrank nothing, and each keep
        that saved nothing. Then the ground in the first loop that each
        other keep saved.
    """
    main = streets.geometry[streets['kind'].isin(ROAD_KINDS)]
    roads = shapely.union_all(shapely.buffer(main.to_numpy(), ROAD_REACH))
    unused = {
        **dict.fromkeys(corrections.collapses, Polygon()),
        **{
            place: loop
            for loop in _all_loops(lines=street_lines(graph=graph).values())
            for place in _held(loop=loop, places=corrections.collapses)
        },
    }
    saved: dict[Loop, Polygon] = {}
    while True:
        free = []
        for loop, ring in _small_loops(
            graph=graph, roads=roads, wanted=list(unused.values()),
        ):
            keeps = _held(loop=loop, places=corrections.keeps)
            saved = {**dict.fromkeys(keeps, loop), **saved}
            if not keeps:
                free.append((loop, ring))
        if not free:
            break
        loop, ring = free[0]
        unused = {
            place: ground
            for place, ground in unused.items()
            if not _is_same(first=ground, second=loop)
        }
        for edge in ring:
            graph.remove_edge(*edge)
        merge_nodes(
            graph=graph,
            nodes={node for edge in ring for node in edge[:2]},
            place=_middle(loop=loop),
            hub=Hub.LOOP,
            shortest=SHRUNK_LOOP,
        )
        average_twins(graph=graph)
    return [
        *(f'collapse "{place.name}": no loop to shrink' for place in unused),
        *(
            f'keep "{keep.name}": no loop to save'
            for keep in corrections.keeps
            if keep not in saved
        ),
    ], saved


def lost_keeps(
    *, graph: nx.MultiDiGraph, saved: Mapping[Loop, Polygon],
) -> list[str]:
    """Find the loops that went although a correction saved them.

    Parameters
    ----------
    graph : nx.MultiDiGraph
        The graph, after the last cleaning.
    saved : Mapping[Loop, Polygon]
        The ground in the loop that each keep saved in `shrink_loops`.

    Returns
    -------
    list[str]
        One problem for each keep when no loop now covers much the same
        ground as the one it saved.
    """
    loops = _all_loops(lines=street_lines(graph=graph).values())
    return [
        f'keep "{keep.name}": its loop went in the tidying'
        for keep, ground in saved.items()
        if not any(_is_same(first=ground, second=loop) for loop in loops)
    ]


def _is_same(*, first: Polygon, second: Polygon) -> bool:
    """Decide if two loops are one loop before and after a change.

    Parameters
    ----------
    first : Polygon
        The ground in the loop before.
    second : Polygon
        The ground in the loop after.

    Returns
    -------
    bool
        True when they share enough of the ground that they cover.
    """
    shared = first.intersection(second).area
    return bool(shared >= SAME_LOOP * first.union(second).area)


def _all_loops(*, lines: Iterable[Line]) -> list[Polygon]:
    """Find the ground inside every loop.

    Parameters
    ----------
    lines : Iterable[Line]
        Lines of the streets.

    Returns
    -------
    list[Polygon]
        The ground, the shortest loop first.
    """
    drawn = shapely.union_all([LineString(line) for line in lines])
    return sorted(
        shapely.get_parts(shapely.polygonize([drawn])),
        key=lambda loop: loop.length,
    )


def _held(*, loop: Polygon, places: Sequence[Loop]) -> list[Loop]:
    """List the corrections whose point is inside a loop.

    Parameters
    ----------
    loop : Polygon
        The ground in the loop.
    places : Sequence[Loop]
        The corrections.

    Returns
    -------
    list[Loop]
        Those inside.
    """
    return [place for place in places if loop.contains(place.inside)]


def _middle(*, loop: Polygon) -> Line:
    """Return the place that a loop shrinks to.

    Parameters
    ----------
    loop : Polygon
        The ground in the loop.

    Returns
    -------
    Line
        Its centre of gravity, or a point inside when that is outside.
    """
    centre = loop.centroid
    inside = centre if loop.contains(centre) else loop.representative_point()
    return np.array(inside.coords[0])


def _small_loops(
    *,
    graph: nx.MultiDiGraph,
    roads: BaseGeometry,
    wanted: Sequence[Polygon],
) -> Iterator[tuple[Polygon, list[Edge]]]:
    """Find the loops that should be one node.

    Parameters
    ----------
    graph : nx.MultiDiGraph
        The graph.
    roads : BaseGeometry
        Ground near main roads.
    wanted : Sequence[Polygon]
        The ground in each loop that a correction shrinks.

    Yields
    ------
    tuple[Polygon, list[Edge]]
        The ground in a loop and the streets around it, the shortest loop
        first.
    """
    lines = {
        edge: LineString(line)
        for edge, line in street_lines(graph=graph).items()
    }
    for loop in _all_loops(lines=street_lines(graph=graph).values()):
        if not _shrinks(loop=loop, roads=roads, wanted=wanted):
            continue
        edge = loop.boundary.buffer(RING_REACH)
        ring = [
            street
            for street, line in lines.items()
            if line.intersection(edge).length > RING_SHARE * line.length
        ]
        if ring:
            yield loop, ring


def _shrinks(
    *, loop: Polygon, roads: BaseGeometry, wanted: Sequence[Polygon],
) -> bool:
    """Decide if a loop should be one node.

    Parameters
    ----------
    loop : Polygon
        The ground in the loop.
    roads : BaseGeometry
        Ground near main roads.
    wanted : Sequence[Polygon]
        The ground in each loop that a correction shrinks.

    Returns
    -------
    bool
        True when it is small and round, mostly main road, or corrected.
    """
    if loop.length < COLLAPSE_EDGE and any(
        _is_same(first=ground, second=loop) for ground in wanted
    ):
        return True
    if loop.length > ROAD_EDGE:
        return False
    radius = shapely.maximum_inscribed_circle(loop, tolerance=1).length
    if loop.length <= ROUND_EDGE and radius <= ROUND_RADIUS:
        return True
    beside = loop.boundary.intersection(roads).length
    return bool(beside > ROAD_SHARE * loop.length)


def join_nodes(
    *, graph: nx.MultiDiGraph, joins: Sequence[Join],
) -> list[str]:
    """Make the junctions of each join one.

    Parameters
    ----------
    graph : nx.MultiDiGraph
        The graph, changed in place.
    joins : Sequence[Join]
        The joins.

    Returns
    -------
    list[str]
        One problem for each join that has a point far from any junction,
        or whose points are all at one.
    """
    problems = []
    for join in joins:
        found = [_node_near(graph=graph, point=point) for point in join.points]
        nodes = sorted({node for node in found if node is not None})
        if None in found:
            problems.append(
                f'join "{join.name}": a point has no junction within '
                f'{JOIN_REACH:g} m',
            )
        elif len(nodes) < 2:
            problems.append(
                f'join "{join.name}": its points are at one junction',
            )
        if len(nodes) >= 2:
            merge_nodes(
                graph=graph,
                nodes=nodes,
                place=np.mean(
                    [graph.nodes[node]['xy'] for node in nodes], axis=0,
                ),
                hub=Hub.JOIN,
                shortest=JOINED_LOOP,
            )
    return problems


def _node_near(*, graph: nx.MultiDiGraph, point: Point) -> int | None:
    """Find the junction that a join means.

    Parameters
    ----------
    graph : nx.MultiDiGraph
        The graph.
    point : Point
        A point of the join.

    Returns
    -------
    int | None
        The nearest node, or None when it is too far away.
    """
    distance, node = min(
        (
            (point.distance(Point(graph.nodes[node]['xy'])), node)
            for node in graph
        ),
        default=(np.inf, None),
    )
    return node if distance <= JOIN_REACH else None
