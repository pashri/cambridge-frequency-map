"""A graph of streets that is still being changed."""
from collections.abc import Collection
from enum import IntEnum
from typing import Final

import networkx as nx
import numpy as np
import shapely
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter1d
from shapely import LineString

FADE: Final[float] = 60  # metres over which a street follows its node
SMOOTH_STEP: Final[float] = 4  # metres
SMOOTH_REACH: Final[int] = 4  # standard deviations

type Line = NDArray[np.float64]  # one row per point, in metres
type Edge = tuple[int, int, int]  # start, end and key


class Hub(IntEnum):
    """What a node was made from."""

    NONE = 0
    JOIN = 1
    LOOP = 2


def draft_graph(*, raw: nx.MultiGraph) -> nx.MultiDiGraph:
    """Copy raw centre lines into a graph that can be changed.

    Parameters
    ----------
    raw : nx.MultiGraph
        The graph of `centre_lines`.

    Returns
    -------
    nx.MultiDiGraph
        Each node has its place in `xy`, how many raw nodes it stands for
        in `weight`, and its `hub`. The `xy` of each edge runs from the
        start of the edge to its end.
    """
    graph: nx.MultiDiGraph = nx.MultiDiGraph()
    for node in sorted(raw):
        graph.add_node(
            node, xy=raw.nodes[node]['xy'], weight=1, hub=Hub.NONE,
        )
    for start, end, data in raw.edges(data=True):
        xy = data['xy']
        gaps = np.hypot(*(xy[[0, -1]] - raw.nodes[start]['xy']).T)
        graph.add_edge(start, end, xy=xy if gaps[0] <= gaps[1] else xy[::-1])
    return graph


def distances_along(*, line: Line) -> NDArray[np.float64]:
    """Measure how far along a line each of its points is.

    Parameters
    ----------
    line : Line
        The line.

    Returns
    -------
    NDArray[np.float64]
        Metres from its start.
    """
    return np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]


def line_length(*, line: Line) -> float:
    """Measure a line.

    Parameters
    ----------
    line : Line
        The line.

    Returns
    -------
    float
        Its length in metres.
    """
    return float(distances_along(line=line)[-1])


def street_lines(*, graph: nx.MultiDiGraph) -> dict[Edge, Line]:
    """Return the line of every street.

    Parameters
    ----------
    graph : nx.MultiDiGraph
        The graph.

    Returns
    -------
    dict[Edge, Line]
        The lines by edge.
    """
    return {
        (start, end, key): data['xy']
        for start, end, key, data in graph.edges(keys=True, data=True)
    }


def edges_at(
    *, graph: nx.MultiDiGraph, nodes: Collection[int],
) -> list[Edge]:
    """List the edges that touch any of some nodes.

    Parameters
    ----------
    graph : nx.MultiDiGraph
        The graph.
    nodes : Collection[int]
        The nodes.

    Returns
    -------
    list[Edge]
        The edges, sorted, each there once.
    """
    return sorted({
        *graph.in_edges(nodes, keys=True),
        *graph.out_edges(nodes, keys=True),
    })


def spaced(*, line: Line, count: int) -> Line:
    """Place points evenly along a line.

    Parameters
    ----------
    line : Line
        The line.
    count : int
        Steps between its ends.

    Returns
    -------
    Line
        One point more than there are steps, with both ends as they were.
    """
    placed = shapely.get_coordinates(shapely.line_interpolate_point(
        LineString(line), np.linspace(0, 1, count + 1), normalized=True,
    ))
    placed[[0, -1]] = line[[0, -1]]
    return placed


def smoothed(*, line: Line, smooth: float) -> Line:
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


def moved_ends(
    *, line: Line, start: Line, end: Line, fade: float = FADE,
) -> Line:
    """Move the ends of a line, and less and less of what follows them.

    Parameters
    ----------
    line : Line
        The line.
    start : Line
        Where it should start.
    end : Line
        Where it should end.
    fade : float
        Metres from each end over which the line moves. A shorter line
        moves all along.

    Returns
    -------
    Line
        The line between the new ends.
    """
    along = distances_along(line=line)
    fade = min(fade, along[-1])
    near_start = (1 - along / fade).clip(min=0)[:, None]
    near_end = (1 - (along[-1] - along) / fade).clip(min=0)[:, None]
    moved = (
        line
        + near_start * (start - line[0])
        + near_end * (end - line[-1])
    )
    moved[[0, -1]] = start, end  # exact, so that lines still touch
    return moved


def merge_nodes(
    *,
    graph: nx.MultiDiGraph,
    nodes: Collection[int],
    place: Line,
    hub: Hub,
    shortest: float,
) -> None:
    """Make several nodes one, and bring their streets to it.

    Parameters
    ----------
    graph : nx.MultiDiGraph
        The graph, changed in place. The smallest of the nodes stays.
    nodes : Collection[int]
        The nodes.
    place : Line
        Where the one node goes.
    hub : Hub
        What the node is made from.
    shortest : float
        Shortest loop from the node to itself that stays, in metres.
    """
    kept = min(nodes)
    weight = sum(graph.nodes[node]['weight'] for node in nodes)
    lines = [
        (*edge[:2], graph.edges[edge]['xy'])
        for edge in edges_at(graph=graph, nodes=nodes)
    ]
    graph.remove_nodes_from(nodes)
    graph.add_node(kept, xy=place, weight=weight, hub=hub)
    for *ends, line in lines:
        start, end = (kept if node in nodes else node for node in ends)
        if start == end and line_length(line=line) < shortest:
            continue
        graph.add_edge(start, end, xy=moved_ends(
            line=line,
            start=graph.nodes[start]['xy'],
            end=graph.nodes[end]['xy'],
        ))
