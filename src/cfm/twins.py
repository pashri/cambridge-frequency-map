"""Streets that run side by side between the same two nodes."""
from itertools import combinations
from typing import Final

import networkx as nx
import shapely
from shapely import LineString, Polygon

from cfm.draft import Edge, Hub, Line, edges_at, line_length, spaced

TWIN_GAP: Final[float] = 22  # metres
LOOP_TWIN_GAP: Final[float] = 90  # metres, beside a loop that was shrunk
TWIN_STEP: Final[float] = 6  # metres between points of an averaged street


def average_twins(*, graph: nx.MultiDiGraph) -> None:
    """Make one street of two that run side by side between two nodes.

    Parameters
    ----------
    graph : nx.MultiDiGraph
        The graph, changed in place.
    """
    pairs = sorted({
        (min(start, end), max(start, end))
        for start, end in graph.edges()
        if start != end
    })
    for start, end in pairs:
        hubs = [graph.nodes[node]['hub'] for node in (start, end)]
        gap = LOOP_TWIN_GAP if Hub.LOOP in hubs else TWIN_GAP
        lines = _lines_between(graph=graph, start=start, end=end)
        for first, second in combinations(list(lines), 2):
            if first not in lines or second not in lines:
                continue
            if _are_twins(first=lines[first], second=lines[second], gap=gap):
                line = _average(first=lines[first], second=lines[second])
                lines[first] = line
                graph.edges[first]['xy'] = (
                    line if first[0] == start else line[::-1]
                )
                del lines[second]
                graph.remove_edge(*second)


def _lines_between(
    *, graph: nx.MultiDiGraph, start: int, end: int,
) -> dict[Edge, Line]:
    """Return the lines of the streets between two nodes.

    Parameters
    ----------
    graph : nx.MultiDiGraph
        The graph.
    start : int
        One node.
    end : int
        The other.

    Returns
    -------
    dict[Edge, Line]
        The lines by edge, each running from ``start`` to ``end``.
    """
    return {
        edge: graph.edges[edge]['xy'][::1 if edge[0] == start else -1]
        for edge in edges_at(graph=graph, nodes=[start])
        if set(edge[:2]) == {start, end}
    }


def _are_twins(*, first: Line, second: Line, gap: float) -> bool:
    """Decide if two streets run side by side all the way.

    Parameters
    ----------
    first : Line
        One street.
    second : Line
        A street with the same start and end.
    gap : float
        Metres between them that is too wide.

    Returns
    -------
    bool
        True when they do.
    """
    apart = LineString(first).hausdorff_distance(LineString(second))
    if apart >= 2 * gap:
        return False
    between = shapely.make_valid(Polygon([*first, *second[::-1]]))
    return bool(between.buffer(-gap / 2).is_empty)


def _average(*, first: Line, second: Line) -> Line:
    """Return the line halfway between two streets.

    Parameters
    ----------
    first : Line
        One street.
    second : Line
        A street with the same start and end.

    Returns
    -------
    Line
        The line, from the same start to the same end.
    """
    shorter = min(line_length(line=first), line_length(line=second))
    count = max(int(shorter / TWIN_STEP), 1)
    middle = (
        spaced(line=first, count=count) + spaced(line=second, count=count)
    ) / 2
    middle[[0, -1]] = first[[0, -1]]
    return middle
