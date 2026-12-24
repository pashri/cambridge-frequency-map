"""Tests for the centre lines of streets."""
from collections.abc import Sequence
from dataclasses import replace
from typing import Final

import geopandas as gpd
import networkx as nx
import numpy as np
import pytest
from shapely import LineString, Point, box

from cfm.osm import GRID
from cfm.settings import Box, NetworkSettings, Settings
from cfm.skeleton import centre_lines

AREA: Final[Box] = (0, 0, 1000, 1000)


@pytest.fixture(scope='module')
def network(map_settings: Settings) -> NetworkSettings:
    """Return the network settings of map.toml.

    Parameters
    ----------
    map_settings : Settings
        Every setting.

    Returns
    -------
    NetworkSettings
        The settings.
    """
    return map_settings.network


def merge(
    *, lines: Sequence[LineString], settings: NetworkSettings,
) -> nx.MultiGraph:
    """Merge lines in the test area.

    Parameters
    ----------
    lines : Sequence[LineString]
        The streets.
    settings : NetworkSettings
        How they are merged.

    Returns
    -------
    nx.MultiGraph
        Their centre lines.
    """
    return centre_lines(
        streets=gpd.GeoSeries(lines, crs=GRID),
        area=AREA,
        settings=settings,
    )


def pair(*, gap: float) -> list[LineString]:
    """Return two parallel streets, 600 m long, either side of y = 500.

    Parameters
    ----------
    gap : float
        Distance between them in metres.

    Returns
    -------
    list[LineString]
        The streets.
    """
    return [
        LineString([(200, y), (800, y)])
        for y in (500 - gap / 2, 500 + gap / 2)
    ]


def loop(*, width: float) -> LineString:
    """Return a closed rectangle, 600 m long, centred on y = 500.

    Parameters
    ----------
    width : float
        Its size from south to north in metres.

    Returns
    -------
    LineString
        The street.
    """
    return LineString(
        box(200, 500 - width / 2, 800, 500 + width / 2).exterior.coords,
    )


def listing(*, graph: nx.MultiGraph) -> tuple[list[object], ...]:
    """List everything in a graph, in its own order.

    Parameters
    ----------
    graph : nx.MultiGraph
        Centre lines.

    Returns
    -------
    tuple[list[object], ...]
        The nodes, then the edges, with their coordinates.
    """
    return (
        [
            (node, data['xy'].tolist())
            for node, data in graph.nodes(data=True)
        ],
        [
            (start, end, data['xy'].tolist())
            for start, end, data in graph.edges(data=True)
        ],
    )


def test_centre_lines_dual_carriageway_is_one_street(
    network: NetworkSettings,
) -> None:
    """Two carriageways become one line between them."""
    graph = merge(lines=pair(gap=18), settings=network)

    assert graph.number_of_nodes() == 2
    [(start, end, data)] = graph.edges(data=True)
    line = data['xy']
    assert line.dtype == np.float64
    assert np.array_equal(line[0], graph.nodes[start]['xy'])
    assert np.array_equal(line[-1], graph.nodes[end]['xy'])
    assert abs(line[-1, 0] - line[0, 0]) > 570
    off = np.abs(line[:, 1] - 500)
    along = line[:, 0]
    inner = (along > along.min() + 20) & (along < along.max() - 20)
    assert off.max() <= 5
    assert off[inner].max() <= 3


def test_centre_lines_separate_streets_stay_apart(
    network: NetworkSettings,
) -> None:
    """Streets far enough apart keep a line each."""
    graph = merge(lines=pair(gap=60), settings=network)

    middles = sorted(
        float(np.median(data['xy'][:, 1]))
        for *_, data in graph.edges(data=True)
    )
    assert middles == pytest.approx([470, 530], abs=3)


def test_centre_lines_fills_narrow_gap(network: NetworkSettings) -> None:
    """Carriageways that join at their ends become one line."""
    graph = merge(lines=[loop(width=36)], settings=network)

    assert graph.number_of_nodes() == 2
    [(*_, data)] = graph.edges(data=True)
    assert np.abs(data['xy'][:, 1] - 500).max() <= 5


def test_centre_lines_keeps_wide_gap(network: NetworkSettings) -> None:
    """Streets around a wide gap stay a loop."""
    graph = merge(lines=[loop(width=60)], settings=network)

    assert graph.number_of_nodes() == 1
    [(start, end, data)] = graph.edges(data=True)
    assert start == end
    assert LineString(data['xy']).length > 1200


def test_centre_lines_opening_removes_thin_ground(
    network: NetworkSettings,
) -> None:
    """Ground narrower than twice the opening is dropped."""
    street = [LineString([(200, 500), (800, 500)])]
    wide = replace(network, opening=network.reach - 1)
    thin = replace(network, opening=network.reach + 1)

    assert merge(lines=street, settings=wide).number_of_edges() == 1
    assert merge(lines=street, settings=thin).number_of_nodes() == 0


def test_centre_lines_crossroads(network: NetworkSettings) -> None:
    """Two streets that cross meet at one node."""
    graph = merge(
        lines=[
            LineString([(200, 500), (800, 500)]),
            LineString([(500, 200), (500, 800)]),
        ],
        settings=network,
    )

    assert sorted(dict(graph.degree).values()) == [1, 1, 1, 1, 4]
    [middle] = [node for node, count in graph.degree if count == 4]
    assert np.hypot(*(graph.nodes[middle]['xy'] - 500)) <= 5


def test_centre_lines_ring(network: NetworkSettings) -> None:
    """A closed ring has one node, where its only edge starts and ends."""
    ring = LineString(Point(500, 500).buffer(100).exterior.coords)
    graph = merge(lines=[ring], settings=network)

    [node] = graph.nodes
    [(start, end, data)] = graph.edges(data=True)
    line = data['xy']
    assert start == end == node
    assert np.array_equal(line[0], line[-1])
    assert np.array_equal(line[0], graph.nodes[node]['xy'])
    distances = np.hypot(*(line - 500).T)
    assert distances == pytest.approx(100, abs=5)
    assert LineString(line).length > 600


def test_centre_lines_island_in_ring(network: NetworkSettings) -> None:
    """A street inside a ring that it does not touch is kept."""
    ring = LineString(Point(500, 500).buffer(200).exterior.coords)
    island = LineString([(450, 500), (550, 500)])
    graph = merge(lines=[island, ring], settings=network)

    assert graph.number_of_edges() == 2
    assert nx.number_connected_components(graph) == 2


def test_centre_lines_clips_to_area(network: NetworkSettings) -> None:
    """Streets are cut at the edge, and one just outside is dropped."""
    graph = merge(
        lines=[
            LineString([(-2000, 500), (3000, 500)]),
            LineString([(200, -10), (800, -10)]),
        ],
        settings=network,
    )

    [(*_, data)] = graph.edges(data=True)
    line = data['xy']
    assert line.min() >= -network.reach
    assert line.max() <= 1000 + network.reach
    assert np.ptp(line[:, 0]) > 980


def test_centre_lines_same_for_any_row_order(
    network: NetworkSettings,
) -> None:
    """The order of the rows changes nothing."""
    lines = [
        LineString([
            (500, 500),
            (500 + 400 * np.cos(turn), 500 + 400 * np.sin(turn)),
        ])
        for turn in np.linspace(0.1, 6, 9)
    ] + pair(gap=18)

    assert listing(graph=merge(lines=lines, settings=network)) == listing(
        graph=merge(lines=lines[::-1], settings=network),
    )


def test_centre_lines_without_streets(network: NetworkSettings) -> None:
    """Streets that are all outside the area give an empty graph."""
    graph = merge(
        lines=[LineString([(2000, 0), (3000, 0)])], settings=network,
    )

    assert graph.number_of_nodes() == 0
