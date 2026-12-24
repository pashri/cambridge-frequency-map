"""Raw centre lines, tidied into a network of junctions and streets."""
from collections.abc import Sequence
from typing import Final

import geopandas as gpd
import networkx as nx
import numpy as np
import shapely
from scipy.ndimage import gaussian_filter1d
from shapely import LineString, Point
from shapely.ops import substring

from cfm.corrections import Corrections
from cfm.draft import (
    Edge,
    Hub,
    Line,
    distances_along,
    draft_graph,
    edges_at,
    line_length,
    merge_nodes,
    spaced,
    street_lines,
)
from cfm.loops import join_nodes, lost_keeps, shrink_loops
from cfm.network import Network, Piece, Street
from cfm.twins import average_twins

TURNS: Final[tuple[tuple[float, float], ...]] = (  # metres: arm, and gap
    (70, 22),
    (160, 25),
    (260, 25),
)
TURN_STEP: Final[float] = 5  # metres between samples of a path
CLUSTER: Final[float] = 50  # metres between route points

ROUNDS: Final[int] = 12  # of tidying, at most
SPUR: Final[float] = 45  # metres; a shorter dead end goes
SPUR_REACH: Final[float] = 20  # metres from a dead end to a route point
LOOSE_LOOP: Final[float] = 150  # metres; a shorter loop at one node goes
LINK: Final[float] = 30  # metres; a shorter street becomes a node

END_REACH: Final[float] = 60  # metres from a route point to its street
END_ROOM: Final[float] = 60  # metres from a route point to a node
HUB_END_ROOM: Final[float] = 130  # metres, to a shrunk loop or a join

SMOOTH_STEP: Final[float] = 4  # metres
SMOOTH_REACH: Final[int] = 4  # standard deviations


def route_points(*, pieces: Sequence[Piece]) -> list[Point]:
    """Find where routes end or turn back.

    Parameters
    ----------
    pieces : Sequence[Piece]
        The pieces of every run.

    Returns
    -------
    list[Point]
        The ends of the pieces, then the places where one turns back along
        itself. A place close to an earlier one is left out.
    """
    lines = [shapely.get_coordinates(piece.line) for piece in pieces]
    places = [
        *(line[end] for line in lines for end in (0, -1)),
        *(
            place
            for samples in (_sampled(line=line) for line in lines)
            for arm, gap in TURNS
            for place in _turns(samples=samples, arm=arm, gap=gap)
        ),
    ]
    found: list[Point] = []
    for point in map(Point, places):
        if all(point.distance(other) > CLUSTER for other in found):
            found.append(point)
    return found


def _sampled(*, line: Line) -> Line:
    """Place points along a path, ``TURN_STEP`` apart.

    Parameters
    ----------
    line : Line
        The path.

    Returns
    -------
    Line
        The points, from the start of the path.
    """
    along = distances_along(line=line)
    wanted = np.arange(0, along[-1], TURN_STEP)
    return np.column_stack([
        np.interp(wanted, along, axis) for axis in line.T
    ])


def _turns(*, samples: Line, arm: float, gap: float) -> list[Line]:
    """Find where a path turns back along itself.

    Parameters
    ----------
    samples : Line
        Points of the path, ``TURN_STEP`` apart.
    arm : float
        Metres before and after a turn that are compared.
    gap : float
        Metres between the two, below which the path has turned.

    Returns
    -------
    list[Line]
        Position of each turn.
    """
    reach = int(arm / TURN_STEP)
    gaps = np.hypot(*(samples[2 * reach:] - samples[:-2 * reach]).T)
    found = []
    after = 0
    for close in np.flatnonzero(gaps < gap):
        if close < after:
            continue
        apart = np.flatnonzero(gaps[close:] >= gap)
        stop = close + apart[0] if apart.size else gaps.size
        found.append(samples[close + gaps[close:stop].argmin() + reach])
        after = stop + reach
    return found


def build_network(
    *,
    raw: nx.MultiGraph,
    points: Sequence[Point],
    streets: gpd.GeoDataFrame,
    corrections: Corrections,
    smooth: float,
) -> tuple[Network, list[str]]:
    """Tidy raw centre lines into junctions and streets.

    Parameters
    ----------
    raw : nx.MultiGraph
        The graph of `centre_lines`.
    points : Sequence[Point]
        Where routes end or turn back.
    streets : gpd.GeoDataFrame
        Streets with their ``kind``, to tell where the main roads are.
    corrections : Corrections
        The corrections. Joins, collapses and keeps are used.
    smooth : float
        Standard deviation of the smoothing of each line, in metres.

    Returns
    -------
    tuple[Network, list[str]]
        The network, in which every street joins two different nodes, and
        one problem for each correction that found nothing, or whose loop
        went all the same.
    """
    graph = draft_graph(raw=raw)
    _clean(graph=graph, points=points)
    problems, saved = shrink_loops(
        graph=graph, streets=streets, corrections=corrections,
    )
    _clean(graph=graph, points=points)
    problems += join_nodes(graph=graph, joins=corrections.joins)
    _clean(graph=graph, points=points)
    problems += lost_keeps(graph=graph, saved=saved)
    _add_ends(graph=graph, points=points)
    _split_loops(graph=graph)
    return _numbered(graph=graph, smooth=smooth), problems


def _clean(*, graph: nx.MultiDiGraph, points: Sequence[Point]) -> None:
    """Remove what is too small to draw, until nothing more is.

    Parameters
    ----------
    graph : nx.MultiDiGraph
        The graph, changed in place.
    points : Sequence[Point]
        Route points. A dead end at one stays.
    """
    for _ in range(ROUNDS):
        before = graph.number_of_nodes(), graph.number_of_edges()
        _drop_spurs(graph=graph, points=points)
        _join_two_way(graph=graph)
        _drop_loose_loops(graph=graph)
        average_twins(graph=graph)
        _contract_links(graph=graph)
        if before == (graph.number_of_nodes(), graph.number_of_edges()):
            break


def _drop_spurs(
    *, graph: nx.MultiDiGraph, points: Sequence[Point],
) -> None:
    """Remove short dead ends, and nodes with no streets.

    Parameters
    ----------
    graph : nx.MultiDiGraph
        The graph, changed in place.
    points : Sequence[Point]
        Route points. A dead end at one stays.
    """
    for node in sorted(graph):
        if graph.degree(node) != 1:
            continue
        [edge] = edges_at(graph=graph, nodes=[node])
        tip = Point(graph.nodes[node]['xy'])
        if line_length(line=graph.edges[edge]['xy']) < SPUR and not any(
            tip.distance(point) <= SPUR_REACH for point in points
        ):
            graph.remove_node(node)
    graph.remove_nodes_from(list(nx.isolates(graph)))


def _join_two_way(*, graph: nx.MultiDiGraph) -> None:
    """Join the two streets of every node that has two.

    Parameters
    ----------
    graph : nx.MultiDiGraph
        The graph, changed in place.
    """
    for node in sorted(graph):
        edges = edges_at(graph=graph, nodes=[node])
        if graph.degree(node) != 2 or len(edges) != 2:
            continue
        # Both lines are turned to run away from the node.
        (first, before), (last, after) = (
            (end, graph.edges[start, end, key]['xy'])
            if start == node
            else (start, graph.edges[start, end, key]['xy'][::-1])
            for start, end, key in edges
        )
        graph.remove_node(node)
        graph.add_edge(first, last, xy=np.vstack([before[::-1], after[1:]]))


def _drop_loose_loops(*, graph: nx.MultiDiGraph) -> None:
    """Remove short streets that start and end at one node.

    Parameters
    ----------
    graph : nx.MultiDiGraph
        The graph, changed in place.
    """
    for edge, line in street_lines(graph=graph).items():
        if edge[0] == edge[1] and line_length(line=line) < LOOSE_LOOP:
            graph.remove_edge(*edge)


def _contract_links(*, graph: nx.MultiDiGraph) -> None:
    """Make a node of each very short street, the shortest first.

    Parameters
    ----------
    graph : nx.MultiDiGraph
        The graph, changed in place. Dead ends stay.
    """
    while links := [
        (length, edge)
        for edge, line in street_lines(graph=graph).items()
        if edge[0] != edge[1]
        and (length := line_length(line=line)) < LINK
        and min(graph.degree(node) for node in edge[:2]) > 1
    ]:
        _, edge = min(links)
        ends = [graph.nodes[node] for node in edge[:2]]
        graph.remove_edge(*edge)
        merge_nodes(
            graph=graph,
            nodes=edge[:2],
            place=np.average(
                [end['xy'] for end in ends],
                axis=0,
                weights=[end['weight'] for end in ends],
            ),
            hub=max(end['hub'] for end in ends),
            shortest=LOOSE_LOOP,
        )


def _add_ends(*, graph: nx.MultiDiGraph, points: Sequence[Point]) -> None:
    """Put a node where a route ends partway along a street.

    Parameters
    ----------
    graph : nx.MultiDiGraph
        The graph, changed in place.
    points : Sequence[Point]
        Route points. One close to a node, or far from every street, adds
        nothing.
    """
    for point in points if graph.number_of_edges() else []:
        distance, edge = min(
            (point.distance(LineString(line)), edge)
            for edge, line in street_lines(graph=graph).items()
        )
        line = LineString(graph.edges[edge]['xy'])
        along = line.project(point)
        start_room, end_room = (
            END_ROOM
            if graph.nodes[node]['hub'] is Hub.NONE
            else HUB_END_ROOM
            for node in edge[:2]
        )
        if (
            distance <= END_REACH
            and along > start_room
            and line.length - along > end_room
        ):
            _split(graph=graph, edge=edge, along=along)


def _split_loops(*, graph: nx.MultiDiGraph) -> None:
    """Put a node halfway along each street that ends where it starts.

    Parameters
    ----------
    graph : nx.MultiDiGraph
        The graph, changed in place.
    """
    for edge, line in street_lines(graph=graph).items():
        if edge[0] == edge[1]:
            _split(graph=graph, edge=edge, along=line_length(line=line) / 2)


def _split(*, graph: nx.MultiDiGraph, edge: Edge, along: float) -> None:
    """Put a node partway along a street.

    Parameters
    ----------
    graph : nx.MultiDiGraph
        The graph, changed in place.
    edge : Edge
        The street.
    along : float
        Metres from its start to the node.
    """
    start, end, _ = edge
    line = LineString(graph.edges[edge]['xy'])
    before, after = (
        np.array(substring(line, *part).coords)
        for part in ((0, along), (along, line.length))
    )
    after[0] = before[-1]
    node = max(graph) + 1
    graph.remove_edge(*edge)
    graph.add_node(node, xy=before[-1], weight=1, hub=Hub.NONE)
    graph.add_edge(start, node, xy=before)
    graph.add_edge(node, end, xy=after)


def _smoothed(*, line: Line, smooth: float) -> Line:
    """Round the corners of a line.

    Parameters
    ----------
    line : Line
        The line.
    smooth : float
        Standard deviation of the smoothing in metres.

    Returns
    -------
    Line
        The line, with points a few metres apart and the same ends.
    """
    count = max(round(line_length(line=line) / SMOOTH_STEP), 1)
    placed = spaced(line=line, count=count)
    spread = smooth / SMOOTH_STEP
    pad = int(np.ceil(SMOOTH_REACH * spread)) + 1
    longer = np.pad(
        placed,
        pad_width=((pad, pad), (0, 0)),
        mode='reflect',
        reflect_type='odd',
    )
    rounded = gaussian_filter1d(
        longer, sigma=spread, axis=0, truncate=SMOOTH_REACH,
    )[pad:-pad]
    rounded[[0, -1]] = line[[0, -1]]
    return rounded


def _numbered(*, graph: nx.MultiDiGraph, smooth: float) -> Network:
    """Number the nodes and streets, and smooth the lines.

    Parameters
    ----------
    graph : nx.MultiDiGraph
        The graph.
    smooth : float
        Standard deviation of the smoothing in metres.

    Returns
    -------
    Network
        Nodes from north to south, then from west to east. Streets by their
        nodes, each starting at the smaller number.
    """
    places = {node: graph.nodes[node]['xy'] for node in graph}
    ordered = sorted(
        places, key=lambda node: (-places[node][1], places[node][0]),
    )
    numbers = {node: number for number, node in enumerate(ordered)}
    streets = []
    for (start, end, _), line in street_lines(graph=graph).items():
        ends = numbers[start], numbers[end]
        smoothed = _smoothed(line=line, smooth=smooth)
        streets.append(
            (*ends, smoothed)
            if ends[0] <= ends[1]
            else (*ends[::-1], smoothed[::-1]),
        )
    streets.sort(key=lambda street: (*street[:2], *street[2][1]))
    return Network(
        nodes={
            number: Point(places[node])
            for number, node in enumerate(ordered)
        },
        streets={
            number: Street(start=start, end=end, line=LineString(line))
            for number, (start, end, line) in enumerate(streets)
        },
    )
