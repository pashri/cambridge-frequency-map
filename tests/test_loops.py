"""Tests for the loops that are drawn as one node."""
from collections.abc import Mapping, Sequence
from typing import Final

import geopandas as gpd
import networkx as nx
import numpy as np
import pytest
from shapely import LineString, Point

from cfm.corrections import Corrections, Loop
from cfm.network import Network
from cfm.osm import GRID
from cfm.tidy import build_network

RADIUS: Final[float] = 25  # metres
MEET: Final[tuple[float, float]] = (375, 0)
# Two slip roads from the roundabout to the place where they meet.
SLIPS: Final[list[LineString]] = [
    LineString([(25, 0), (100, -20), (300, -20), MEET]),
    LineString([(0, 25), (100, 30), (300, 30), MEET]),
]


def roundabout(
    *,
    places: Mapping[int, tuple[float, float]],
    links: Sequence[tuple[int, int, LineString]],
) -> nx.MultiGraph:
    """Make a roundabout at (0, 0) with streets around it.

    Parameters
    ----------
    places : Mapping[int, tuple[float, float]]
        Position by node of the other junctions, from 4 on. Nodes 0 to 3
        are on the roundabout, to its east, north, west and south.
    links : Sequence[tuple[int, int, LineString]]
        Start, end and line of each street.

    Returns
    -------
    nx.MultiGraph
        The centre lines. Two more streets leave the roundabout, to the
        west and south.
    """
    ring = {
        0: (RADIUS, 0), 1: (0, RADIUS), 2: (-RADIUS, 0), 3: (0, -RADIUS),
    }
    ends = {98: (-325, 0), 99: (0, -325)}
    turns = np.linspace(0, np.pi / 2, 10)[1:-1]
    graph: nx.MultiGraph = nx.MultiGraph()
    for node, place in {**ring, **places, **ends}.items():
        graph.add_node(node, xy=np.array(place, dtype=float))
    for side in range(4):
        angles = turns + side * np.pi / 2
        graph.add_edge(side, (side + 1) % 4, xy=np.array([
            ring[side],
            *RADIUS * np.c_[np.cos(angles), np.sin(angles)],
            ring[(side + 1) % 4],
        ]))
    for start, end, line in (
        *links,
        (2, 98, LineString([ring[2], ends[98]])),
        (3, 99, LineString([ring[3], ends[99]])),
    ):
        graph.add_edge(start, end, xy=np.array(line.coords))
    return graph


@pytest.fixture
def slip_graph() -> nx.MultiGraph:
    """Return a roundabout at (0, 0) with a pair of slip roads.

    Returns
    -------
    nx.MultiGraph
        The centre lines. Three other streets leave the roundabout, and
        two leave the place where the slip roads meet, which is node 4.
    """
    places: dict[int, tuple[float, float]] = {
        4: MEET, 5: (0, 325), 6: (700, 200), 7: (700, -200),
    }
    return roundabout(
        places=places,
        links=[
            *((start, 4, slip) for start, slip in enumerate(SLIPS)),
            (1, 5, LineString([(0, RADIUS), places[5]])),
            (4, 6, LineString([MEET, places[6]])),
            (4, 7, LineString([MEET, places[7]])),
        ],
    )


def build(
    *,
    raw: nx.MultiGraph,
    keeps: tuple[Loop, ...] = (),
    collapses: tuple[Loop, ...] = (),
) -> tuple[Network, list[str]]:
    """Build a network in which only the slip roads are trunk road.

    Parameters
    ----------
    raw : nx.MultiGraph
        The centre lines.
    keeps : tuple[Loop, ...]
        Loops to leave.
    collapses : tuple[Loop, ...]
        Loops to shrink.

    Returns
    -------
    tuple[Network, list[str]]
        The network and the problems.
    """
    return build_network(
        raw=raw,
        points=[],
        streets=gpd.GeoDataFrame(
            {'kind': ['trunk_link'] * len(SLIPS)}, geometry=SLIPS, crs=GRID,
        ),
        corrections=Corrections(
            joins=(),
            collapses=collapses,
            keeps=keeps,
            boxes=(),
            areas=(),
            shared=(),
        ),
        smooth=14,
    )


def test_shrink_loops_keeps_a_roundabout_in_place(
    slip_graph: nx.MultiGraph,
) -> None:
    """A roundabout beside two slip roads is one node at its centre."""
    network, problems = build(raw=slip_graph)

    [centre] = [
        node
        for node, place in network.nodes.items()
        if place.distance(Point(0, 0)) < 1
    ]
    [meet] = [
        node
        for node, place in network.nodes.items()
        if place.distance(Point(MEET)) < 1
    ]
    between = [
        street
        for street in network.at(node=centre)
        if network.other(street=street, node=centre) == meet
    ]
    assert len(between) == 1
    assert (len(network.nodes), len(network.streets)) == (7, 6)
    assert not problems


def test_shrink_loops_reports_a_keep_between_slip_roads(
    slip_graph: nx.MultiGraph,
) -> None:
    """A keep between slip roads that become one street is named."""
    keep = Loop(name='The Slips', inside=Point(200, 5))

    network, problems = build(raw=slip_graph, keeps=(keep,))

    assert (len(network.nodes), len(network.streets)) == (7, 6)
    [problem] = problems
    assert 'The Slips' in problem


@pytest.mark.parametrize(('start', 'line', 'inside'), [
    (1, [(0, 25), (30, 130), (345, 130), MEET], (200, 20)),
    (3, [(0, -25), (30, -130), (345, -130), MEET], (200, 2)),
    (3, [(0, -25), (30, -130), (345, -130), MEET], (200, -12)),
])
def test_shrink_loops_does_not_collapse_the_loop_beside(
    slip_graph: nx.MultiGraph,
    start: int,
    line: list[tuple[float, float]],
    inside: tuple[float, float],
) -> None:
    """A collapse whose loop has gone is named, and shrinks no other."""
    slip_graph.add_edge(start, 4, xy=np.array(line, dtype=float))
    collapse = Loop(name='The Slips', inside=Point(inside))

    network, problems = build(raw=slip_graph, collapses=(collapse,))

    assert (len(network.nodes), len(network.streets)) == (7, 7)
    [problem] = problems
    assert 'The Slips' in problem


def test_shrink_loops_collapses_a_loop_beside_a_roundabout() -> None:
    """A collapse still finds a loop that a shrunk roundabout changed."""
    raw = roundabout(
        places={4: (200, 200), 5: (500, 500)},
        links=[
            (1, 4, LineString([(0, 25), (0, 200), (200, 200)])),
            (0, 4, LineString([(25, 0), (200, 0), (200, 200)])),
            (4, 5, LineString([(200, 200), (500, 500)])),
        ],
    )
    collapse = Loop(name='The Block', inside=Point(100, 100))

    network, problems = build(raw=raw, collapses=(collapse,))

    assert (len(network.nodes), len(network.streets)) == (4, 3)
    assert not problems
