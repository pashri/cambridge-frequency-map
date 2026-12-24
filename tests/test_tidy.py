"""Tests for tidying raw centre lines into a network."""
from collections.abc import Mapping, Sequence
from itertools import pairwise
from typing import Final

import geopandas as gpd
import networkx as nx
import numpy as np
import pytest
from shapely import LineString, MultiLineString, Point

from cfm.corrections import Corrections, Join, Loop
from cfm.network import Network, Piece
from cfm.osm import GRID
from cfm.settings import Box, Settings
from cfm.skeleton import centre_lines
from cfm.streets import Graph
from cfm.tidy import build_network, route_points

SMOOTH: Final[float] = 14  # metres
CORNERS: Final[int] = 36  # points on a ring

type Places = Mapping[int, tuple[float, float]]
type Way = tuple[int, int, LineString]
type Links = Sequence[tuple[int, int] | Way]


def raw_graph(*, nodes: Places, links: Links) -> nx.MultiGraph:
    """Make raw centre lines.

    Parameters
    ----------
    nodes : Places
        Position by node.
    links : Links
        Start and end of each edge, and its line when it is not straight.
        The line of every second edge is stored from its end to its start.

    Returns
    -------
    nx.MultiGraph
        The centre lines.
    """
    graph: nx.MultiGraph = nx.MultiGraph()
    for node, place in nodes.items():
        graph.add_node(node, xy=np.array(place, dtype=float))
    for number, (start, end, *lines) in enumerate(links):
        [line] = lines or [LineString([nodes[start], nodes[end]])]
        xy = np.array(line.coords)
        graph.add_edge(start, end, xy=xy[::-1] if number % 2 else xy)
    return graph


def ring_graph(*, radius: float, arm: float = 300) -> nx.MultiGraph:
    """Make a ring around (0, 0) with four arms.

    Parameters
    ----------
    radius : float
        Radius of the ring in metres.
    arm : float
        Length of each arm in metres.

    Returns
    -------
    nx.MultiGraph
        The centre lines. Nodes 0 to 3 are on the ring.
    """
    turns = np.linspace(0, 2 * np.pi, CORNERS + 1)
    ring = np.c_[np.cos(turns), np.sin(turns)]
    ring[-1] = ring[0]
    quarter = CORNERS // 4
    ways = [ring[quarter * side] for side in range(4)]
    return raw_graph(
        nodes={
            **{side: tuple(way * radius) for side, way in enumerate(ways)},
            **{
                side + 4: tuple(way * (radius + arm))
                for side, way in enumerate(ways)
            },
        },
        links=[
            *(
                (
                    side,
                    (side + 1) % 4,
                    LineString(
                        ring[quarter * side:quarter * (side + 1) + 1]
                        * radius,
                    ),
                )
                for side in range(4)
            ),
            *((side, side + 4) for side in range(4)),
        ],
    )


def corrections_of(
    *,
    joins: Sequence[Join] = (),
    collapses: Sequence[Loop] = (),
    keeps: Sequence[Loop] = (),
) -> Corrections:
    """Make corrections to the network alone.

    Parameters
    ----------
    joins : Sequence[Join]
        Junctions to draw as one.
    collapses : Sequence[Loop]
        Loops to shrink.
    keeps : Sequence[Loop]
        Loops to leave.

    Returns
    -------
    Corrections
        The corrections.
    """
    return Corrections(
        joins=tuple(joins),
        collapses=tuple(collapses),
        keeps=tuple(keeps),
        boxes=(),
        areas=(),
        shared=(),
    )


def build(
    *,
    raw: nx.MultiGraph,
    points: Sequence[tuple[float, float]] = (),
    corrections: Corrections | None = None,
    kind: str = 'residential',
    roads: Sequence[LineString] | None = None,
) -> tuple[Network, list[str]]:
    """Build a network, with streets of one kind near it.

    Parameters
    ----------
    raw : nx.MultiGraph
        The centre lines.
    points : Sequence[tuple[float, float]]
        Route points.
    corrections : Corrections | None
        The corrections, none by default.
    kind : str
        Kind of every street.
    roads : Sequence[LineString] | None
        The streets, by default the centre lines.

    Returns
    -------
    tuple[Network, list[str]]
        The network and the problems.
    """
    lines = roads or [
        LineString(data['xy']) for *_, data in raw.edges(data=True)
    ]
    return build_network(
        raw=raw,
        points=[Point(point) for point in points],
        streets=gpd.GeoDataFrame(
            {'kind': [kind] * len(lines)}, geometry=lines, crs=GRID,
        ),
        corrections=corrections or corrections_of(),
        smooth=SMOOTH,
    )


def loops(*, network: Network) -> int:
    """Count the loops of a network that is in one part.

    Parameters
    ----------
    network : Network
        The network.

    Returns
    -------
    int
        How many streets could go before it falls apart.
    """
    return len(network.streets) - len(network.nodes) + 1


def counts(*, network: Network) -> list[int]:
    """Count the streets at each node.

    Parameters
    ----------
    network : Network
        The network.

    Returns
    -------
    list[int]
        The counts, smallest first.
    """
    return sorted(len(network.at(node=node)) for node in network.nodes)


def nearest(*, network: Network, place: tuple[float, float]) -> float:
    """Measure how far the nearest node is.

    Parameters
    ----------
    network : Network
        The network.
    place : tuple[float, float]
        Where to measure from.

    Returns
    -------
    float
        The distance in metres.
    """
    return min(
        node.distance(Point(place)) for node in network.nodes.values()
    )


def spur_graph() -> nx.MultiGraph:
    """Make a 1 km street with a 30 m dead end halfway.

    Returns
    -------
    nx.MultiGraph
        The centre lines. The tip is at (500, 30).
    """
    return raw_graph(
        nodes={0: (0, 0), 1: (500, 0), 2: (1000, 0), 3: (500, 30)},
        links=[(0, 1), (1, 2), (1, 3)],
    )


def corner_graph(
    *, gap: float = 80, links: Links = (),
) -> nx.MultiGraph:
    """Make two junctions with a street between them and two more at each.

    Parameters
    ----------
    gap : float
        Metres between the junctions.
    links : Links
        More streets. The junctions are nodes 0 and 1.

    Returns
    -------
    nx.MultiGraph
        The centre lines. The junctions are at (0, 0) and (gap, 0), and
        there is nothing north of them.
    """
    return raw_graph(
        nodes={
            0: (0, 0), 1: (gap, 0),
            2: (-400, 0), 3: (0, -400), 4: (gap + 400, 0), 5: (gap, -400),
        },
        links=[(0, 1), (0, 2), (0, 3), (1, 4), (1, 5), *links],
    )


def detour(
    *,
    start: tuple[float, float],
    end: tuple[float, float],
    length: float,
) -> LineString:
    """Make three sides of a rectangle, to the left of the straight way.

    Parameters
    ----------
    start : tuple[float, float]
        Where it starts.
    end : tuple[float, float]
        Where it ends.
    length : float
        Its length in metres.

    Returns
    -------
    LineString
        The line.
    """
    straight = np.subtract(end, start)
    gap = np.hypot(*straight)
    out = np.array([-straight[1], straight[0]]) / gap * (length - gap) / 2
    return LineString([start, start + out, end + out, end])


def arc(*, radius: float, share: float) -> LineString:
    """Make a part of a ring around (0, 0).

    Parameters
    ----------
    radius : float
        Radius of the ring in metres.
    share : float
        How much of the ring it is, from 0 to 1.

    Returns
    -------
    LineString
        The line.
    """
    turns = np.linspace(0, 2 * np.pi * share, CORNERS + 1)
    return LineString(radius * np.c_[np.cos(turns), np.sin(turns)])


def grid_graph(*, size: int, side: float) -> nx.MultiGraph:
    """Make a square grid of blocks from (0, 0).

    Parameters
    ----------
    size : int
        Blocks along each side.
    side : float
        Length of a block in metres.

    Returns
    -------
    nx.MultiGraph
        The centre lines.
    """
    wide = size + 1
    spots = [(column, row) for row in range(wide) for column in range(wide)]
    return raw_graph(
        nodes={
            row * wide + column: (column * side, row * side)
            for column, row in spots
        },
        links=[
            *(
                (row * wide + column, row * wide + column + 1)
                for column, row in spots
                if column < size
            ),
            *(
                (row * wide + column, (row + 1) * wide + column)
                for column, row in spots
                if row < size
            ),
        ],
    )


def test_route_points_finds_a_turn_back() -> None:
    """The ends of a path and the place where it turns are found."""
    points = route_points(pieces=[
        Piece(
            pattern_id='P1',
            run=0,
            piece=0,
            begin=0,
            line=LineString([(0, 0), (500, 0), (0, 0)]),
        ),
    ])

    assert len(points) == 2
    assert points[0].distance(Point(0, 0)) == 0
    assert points[1].distance(Point(500, 0)) < 15


def test_route_points_finds_a_turn_around_a_block() -> None:
    """A path that goes round a block and back turns at its far side."""
    turns = np.linspace(np.pi, 3 * np.pi, CORNERS + 1)
    block = np.c_[564 + 64 * np.cos(turns), 64 * np.sin(turns)]
    line = LineString([(0, 0), *block, (0, 0)])

    points = route_points(pieces=[
        Piece(pattern_id='P1', run=0, piece=0, begin=0, line=line),
    ])

    assert len(points) == 2
    assert points[1].distance(Point(628, 0)) < 15


def test_route_points_straight_path_has_two() -> None:
    """A path that does not turn gives its ends alone, once each."""
    line = LineString([(0, 0), (900, 0)])
    pieces = [
        Piece(pattern_id='P1', run=run, piece=0, begin=0, line=line)
        for run in range(2)
    ]

    assert route_points(pieces=pieces) == [Point(0, 0), Point(900, 0)]


def test_build_network_drops_a_short_spur() -> None:
    """A short dead end goes unless a route point is at its tip."""
    without, _ = build(raw=spur_graph())
    held, _ = build(raw=spur_graph(), points=[(500, 30)])

    assert (len(without.nodes), len(without.streets)) == (2, 1)
    assert (len(held.nodes), len(held.streets)) == (4, 3)


@pytest.mark.parametrize(('away', 'nodes'), [(15, 4), (25, 3)])
def test_build_network_holds_a_spur_near_a_route_point(
    away: float, nodes: int,
) -> None:
    """A short dead end stays when a route point is within 20 m of it."""
    network, _ = build(raw=spur_graph(), points=[(500 + away, 30)])

    assert len(network.nodes) == nodes


def test_build_network_leaves_a_link_at_a_dead_end() -> None:
    """A very short dead end at a route point is not made a node."""
    raw = raw_graph(
        nodes={0: (0, 0), 1: (500, 0), 2: (1000, 0), 3: (500, 20)},
        links=[(0, 1), (1, 2), (1, 3)],
    )

    network, _ = build(raw=raw, points=[(500, 20)])

    assert len(network.nodes) == 4
    assert nearest(network=network, place=(500, 0)) == 0


def test_build_network_drops_a_tiny_loop_on_a_stub() -> None:
    """A loop a few metres across goes, with the stub it hangs from."""
    raw = raw_graph(
        nodes={0: (0, 0), 1: (500, 0), 2: (1000, 0), 3: (500, 9)},
        links=[
            (0, 1),
            (1, 2),
            (1, 3),
            (3, 3, LineString([
                (500, 9), (502, 12), (500, 15), (498, 12), (500, 9),
            ])),
        ],
    )

    network, _ = build(raw=raw)

    assert (len(network.nodes), len(network.streets)) == (2, 1)


@pytest.mark.parametrize(('gap', 'streets'), [(20, 1), (40, 2)])
def test_build_network_averages_twins(gap: float, streets: int) -> None:
    """Two streets between the same nodes become one when close."""
    raw = raw_graph(
        nodes={0: (0, 0), 1: (300, 0), 2: (900, 0), 3: (1200, 0)},
        links=[
            (0, 1),
            (1, 2, LineString([(300, 0), (350, gap), (850, gap), (900, 0)])),
            (1, 2, LineString([(300, 0), (900, 0)])),
            (2, 3),
        ],
    )

    network, _ = build(raw=raw)

    assert loops(network=network) == streets - 1
    if streets == 1:
        [street] = network.streets.values()
        middle = street.line.interpolate(0.5, normalized=True)
        assert middle.y == pytest.approx(gap / 2, abs=1)


def test_build_network_contracts_links() -> None:
    """Junctions a few metres apart become one at their weighted mean."""
    raw = raw_graph(
        nodes={
            0: (0, 0), 1: (10, 0), 2: (34, 0),
            3: (-500, 0), 4: (0, 500), 5: (10, -500), 6: (534, 0),
            7: (34, 500),
        },
        links=[(0, 1), (1, 2), (3, 0), (0, 4), (1, 5), (2, 6), (2, 7)],
    )

    network, _ = build(raw=raw)

    assert counts(network=network) == [1, 1, 1, 1, 1, 5]
    assert nearest(network=network, place=(44 / 3, 0)) < 0.01


def test_build_network_contracts_the_shortest_link_first() -> None:
    """Of two links at one node, the longer can grow too long to go."""
    raw = raw_graph(
        nodes={
            0: (0, 0), 1: (20, 0), 2: (45, 0),
            3: (-500, 0), 4: (0, 500), 5: (20, -500), 6: (545, 0),
            7: (45, 500),
        },
        links=[(0, 1), (1, 2), (3, 0), (0, 4), (1, 5), (2, 6), (2, 7)],
    )

    network, _ = build(raw=raw)

    assert nearest(network=network, place=(10, 0)) < 0.01
    assert nearest(network=network, place=(45, 0)) < 0.01


def test_build_network_fades_the_move_of_a_street() -> None:
    """A street moves with its node, less and less over 60 m."""
    north = LineString([(0, y) for y in range(0, 501, 5)])
    raw = raw_graph(
        nodes={
            0: (0, 0), 1: (20, 0),
            2: (-500, 0), 3: (0, 500), 4: (520, 0), 5: (20, -500),
        },
        links=[(0, 1), (0, 2), (0, 3, north), (1, 4), (1, 5)],
    )

    network, _ = build(raw=raw)

    [street] = [
        street
        for street in network.streets.values()
        if street.line.distance(Point(0, 500)) < 0.01
    ]
    offsets = {
        round(y): x for x, y in np.array(street.line.coords).tolist()
    }
    assert offsets[0] == pytest.approx(10)
    assert offsets[min(offsets, key=lambda y: abs(y - 30))] == (
        pytest.approx(5, abs=0.7)
    )
    assert max(abs(x) for y, x in offsets.items() if y > 120) < 0.01


@pytest.mark.parametrize(('radius', 'nodes'), [(35, 5), (40, 8)])
def test_build_network_shrinks_up_to_a_radius(
    radius: float, nodes: int,
) -> None:
    """A ring wider than a roundabout stays, however short its edge."""
    network, _ = build(raw=ring_graph(radius=radius))

    assert len(network.nodes) == nodes


def test_build_network_shrinks_a_roundabout() -> None:
    """A small ring becomes one node that keeps its arms."""
    network, problems = build(raw=ring_graph(radius=25))

    assert counts(network=network) == [1, 1, 1, 1, 4]
    assert len(network.streets) == 4
    assert nearest(network=network, place=(0, 0)) < 1
    assert not problems


def test_build_network_keeps_a_big_loop() -> None:
    """A big loop shrinks on request, and a small one can be saved."""
    inside = Loop(name='The Ring', inside=Point(5, 5))
    big, _ = build(raw=ring_graph(radius=100))
    shrunk, shrunk_problems = build(
        raw=ring_graph(radius=100),
        corrections=corrections_of(collapses=[inside]),
    )
    saved, saved_problems = build(
        raw=ring_graph(radius=25),
        corrections=corrections_of(keeps=[inside]),
    )

    assert counts(network=big) == [1, 1, 1, 1, 3, 3, 3, 3]
    assert counts(network=shrunk) == [1, 1, 1, 1, 4]
    assert counts(network=saved) == [1, 1, 1, 1, 3, 3, 3, 3]
    assert not shrunk_problems + saved_problems


@pytest.mark.parametrize(('arm', 'size'), [([], 2), ([(0, 1)], 3)])
def test_build_network_gives_a_ring_two_nodes(
    arm: list[tuple[int, int]], size: int,
) -> None:
    """A big ring with one arm, or none, is two streets, not one."""
    turns = np.linspace(0, 2 * np.pi, CORNERS + 1)
    ring = np.c_[100 * np.cos(turns), 100 * np.sin(turns)]
    ring[-1] = ring[0]
    raw = raw_graph(
        nodes={0: (100, 0), **{end: (400, 0) for _, end in arm}},
        links=[(0, 0, LineString(ring)), *arm],
    )

    network, _ = build(raw=raw)

    streets = network.streets.values()
    assert len(network.nodes) == len(streets) == size
    assert all(street.start != street.end for street in streets)
    assert nearest(network=network, place=(-100, 0)) < 5
    drawn = MultiLineString([street.line for street in streets])
    assert max(drawn.distance(Point(place)) for place in ring) < 5


@pytest.mark.parametrize('around', [
    [],
    [(1, 9, LineString([(0, 25), (0, 280), (500, 280), (500, 0)]))],
    [(1, 8, LineString([(0, 25), (0, 110), (145, 110), (145, 0)]))],
])
def test_build_network_reports_a_keep_whose_loop_goes(
    around: Sequence[Way],
) -> None:
    """A kept loop that becomes one street is named, whatever is round it."""
    raw = ring_graph(radius=25)
    raw.remove_node(4)
    raw.add_node(8, xy=np.array([145, 0]))
    raw.add_node(9, xy=np.array([500, 0]))
    for side in (30, -30):
        raw.add_edge(0, 8, xy=np.array([
            (25, 0), (40, side), (130, side), (145, 0),
        ]))
    raw.add_edge(8, 9, xy=np.array([(145, 0), (500, 0)]))
    for start, end, line in around:
        raw.add_edge(start, end, xy=np.array(line.coords))
    keep = Loop(name='Long Green', inside=Point(85, 10))

    network, problems = build(
        raw=raw, corrections=corrections_of(keeps=[keep]),
    )

    assert loops(network=network) == len(around)
    [problem] = problems
    assert 'Long Green' in problem


@pytest.mark.parametrize('inside', [(2, 3), (18, 10)])
@pytest.mark.parametrize(('joined', 'count'), [
    ([(25, 0), (-25, 0)], 1),
    ([(25, 0), (0, 25), (-25, 0), (0, -25)], 1),
    ([(25, 0), (0, 25)], 0),
    ([], 0),
])
def test_build_network_judges_a_keep_by_its_own_loop(
    joined: list[tuple[int, int]],
    count: int,
    inside: tuple[int, int],
) -> None:
    """In a block, a kept ring is named only when a join removes it."""
    raw = ring_graph(radius=25)
    for start, end in ((4, 5), (5, 6), (6, 7), (7, 4)):
        raw.add_edge(start, end, xy=np.array([
            raw.nodes[node]['xy'] for node in (start, end)
        ]))
    join = Join(name='Corner', points=tuple(map(Point, joined)))

    _, problems = build(raw=raw, corrections=corrections_of(
        keeps=[Loop(name='The Ring', inside=Point(inside))],
        joins=[join] if joined else [],
    ))

    assert len(problems) == count
    assert all('The Ring' in problem for problem in problems)


def test_build_network_keeps_a_loop_of_any_size() -> None:
    """A keep that saves a big loop of main roads is not reported."""
    network, problems = build(
        raw=ring_graph(radius=100),
        kind='trunk',
        corrections=corrections_of(
            keeps=[Loop(name='The Ring', inside=Point(5, 5))],
        ),
    )

    assert loops(network=network) == 1
    assert not problems


@pytest.mark.parametrize(('kind', 'nodes'), [
    ('motorway', 5),
    ('motorway_link', 5),
    ('trunk', 5),
    ('trunk_link', 5),
    ('primary_link', 5),
    ('primary', 8),
    ('secondary_link', 8),
])
def test_build_network_shrinks_an_interchange(kind: str, nodes: int) -> None:
    """A loop too big for a roundabout goes when it is of main roads."""
    network, _ = build(raw=ring_graph(radius=100), kind=kind)

    assert len(network.nodes) == nodes


@pytest.mark.parametrize(('share', 'nodes'), [(0.4, 8), (0.55, 5)])
def test_build_network_shrinks_a_loop_mostly_of_main_road(
    share: float, nodes: int,
) -> None:
    """A big loop goes only when over half its edge is main road."""
    network, _ = build(
        raw=ring_graph(radius=100),
        kind='trunk',
        roads=[arc(radius=100, share=share)],
    )

    assert len(network.nodes) == nodes


@pytest.mark.parametrize(('radius', 'nodes'), [(185, 5), (195, 8)])
def test_build_network_collapse_has_a_limit(
    radius: float, nodes: int,
) -> None:
    """A loop of 1,200 m or more stays, and its collapse is named."""
    network, problems = build(
        raw=ring_graph(radius=radius),
        corrections=corrections_of(
            collapses=[Loop(name='The Ring', inside=Point(5, 5))],
        ),
    )

    assert len(network.nodes) == nodes
    assert len(problems) == (nodes == 8)


@pytest.mark.parametrize(('length', 'count'), [(195, 0), (205, 1)])
def test_build_network_drops_a_short_loop_left_by_a_shrink(
    length: float, count: int,
) -> None:
    """A second way round goes with its roundabout when under 200 m."""
    raw = ring_graph(radius=25)
    way = detour(start=(0, 25), end=(25, 0), length=length)
    raw.add_edge(1, 0, xy=np.array(way.coords))

    network, problems = build(
        raw=raw,
        corrections=corrections_of(
            keeps=[Loop(name='The Way', inside=Point(60, 60))],
        ),
    )

    assert loops(network=network) == count
    assert len(problems) == 1 - count


@pytest.mark.parametrize(('length', 'count'), [(245, 0), (255, 1)])
def test_build_network_drops_a_short_loop_left_by_a_join(
    length: float, count: int,
) -> None:
    """A second way between joined junctions goes when under 250 m."""
    way = detour(start=(0, 0), end=(150, 0), length=length)
    join = Join(name='Corner', points=(Point(0, 0), Point(150, 0)))

    network, _ = build(
        raw=corner_graph(gap=150, links=[(0, 1, way)]),
        corrections=corrections_of(joins=[join]),
    )

    assert loops(network=network) == count


def test_build_network_collapse_is_used_once() -> None:
    """One correction shrinks one block and leaves those around it."""
    network, problems = build(
        raw=grid_graph(size=3, side=150),
        corrections=corrections_of(
            collapses=[Loop(name='Block', inside=Point(225, 225))],
        ),
    )

    assert loops(network=network) == 8
    assert max(counts(network=network)) == 8
    assert not problems


def test_build_network_join() -> None:
    """Two junctions become one, and the street between them goes."""
    join = Join(name='Corner', points=(Point(5, 5), Point(85, 5)))

    network, problems = build(
        raw=corner_graph(), corrections=corrections_of(joins=[join]),
    )

    assert counts(network=network) == [1, 1, 1, 1, 4]
    assert nearest(network=network, place=(40, 0)) < 0.01
    assert not problems


def test_build_network_ends_mid_street() -> None:
    """A route point far from both ends of a street gets a node."""
    raw = raw_graph(nodes={0: (0, 0), 1: (1000, 0)}, links=[(0, 1)])

    network, _ = build(raw=raw, points=[(300, 10), (950, 0), (500, 70)])

    assert (len(network.nodes), len(network.streets)) == (3, 2)
    assert nearest(network=network, place=(300, 0)) < 0.01


@pytest.mark.parametrize(('along', 'nodes'), [(120, 5), (140, 6)])
def test_build_network_ends_near_a_shrunk_loop(
    along: float, nodes: int,
) -> None:
    """A street is not split close to a loop that was shrunk."""
    network, _ = build(raw=ring_graph(radius=25), points=[(along, 0)])

    assert len(network.nodes) == nodes


@pytest.mark.parametrize(('along', 'nodes'), [(160, 5), (180, 6)])
def test_build_network_ends_near_a_join(along: float, nodes: int) -> None:
    """A street is not split close to a join, which is at (40, 0)."""
    join = Join(name='Corner', points=(Point(0, 0), Point(80, 0)))

    network, _ = build(
        raw=corner_graph(),
        points=[(along, 0)],
        corrections=corrections_of(joins=[join]),
    )

    assert len(network.nodes) == nodes


@pytest.mark.parametrize(('radius', 'count'), [(25, 0), (100, 2)])
def test_build_network_averages_wider_twins_beside_a_shrunk_loop(
    radius: float, count: int,
) -> None:
    """Two arms to one place become one when their loop is shrunk."""
    raw = ring_graph(radius=radius)
    tip = (radius + 300, 0)
    raw.add_edge(1, 4, xy=np.array([(0, radius), (60, 60), (250, 60), tip]))
    raw.add_node(8, xy=np.array([900, 0]))
    raw.add_edge(4, 8, xy=np.array([tip, (900, 0)]))

    network, _ = build(raw=raw)

    assert loops(network=network) == count


def test_build_network_reports_stale_corrections() -> None:
    """Corrections that find nothing are named, and the rest is built."""
    corrections = corrections_of(
        collapses=[Loop(name='Old Loop', inside=Point(5000, 5000))],
        keeps=[Loop(name='Old Ring', inside=Point(6000, 5000))],
        joins=[
            Join(name='Old Corner', points=(Point(0, 825), Point(9, 825))),
        ],
    )

    network, problems = build(
        raw=ring_graph(radius=25), corrections=corrections,
    )

    assert len(network.streets) == 4
    assert len(problems) == 3
    for name in ('Old Loop', 'Old Ring', 'Old Corner'):
        assert sum(name in problem for problem in problems) == 1


@pytest.mark.parametrize('points', [
    (Point(0, 325),),
    (Point(0, 325), Point(5, 320)),
])
def test_build_network_reports_a_join_of_one_junction(
    points: tuple[Point, ...],
) -> None:
    """A join whose points are all at one junction is named."""
    _, problems = build(
        raw=ring_graph(radius=25),
        corrections=corrections_of(joins=[Join(name='One', points=points)]),
    )

    [problem] = problems
    assert 'One' in problem


def test_build_network_joins_what_it_can() -> None:
    """A join with one far point still joins the others."""
    join = Join(
        name='Corner',
        points=(Point(0, 0), Point(80, 0), Point(5000, 5000)),
    )

    network, problems = build(
        raw=corner_graph(), corrections=corrections_of(joins=[join]),
    )

    assert counts(network=network) == [1, 1, 1, 1, 4]
    [problem] = problems
    assert 'Corner' in problem


def test_build_network_numbers_from_the_north() -> None:
    """Nodes run north to south, then west to east; streets follow."""
    network, _ = build(raw=ring_graph(radius=25))

    places = [
        (-round(node.y), round(node.x)) for node in network.nodes.values()
    ]
    assert list(network.nodes) == list(range(5))
    assert places == sorted(places)
    ends = [
        (street.start, street.end) for street in network.streets.values()
    ]
    assert list(network.streets) == list(range(4))
    assert ends == sorted(ends)
    assert all(start < end for start, end in ends)


def test_build_network_smooths_corners() -> None:
    """A right angle is rounded, and the ends stay where they are."""
    raw = raw_graph(
        nodes={0: (0, 0), 1: (300, 300)},
        links=[(0, 1, LineString([(0, 0), (300, 0), (300, 300)]))],
    )

    network, _ = build(raw=raw)

    [street] = network.streets.values()
    assert 5 < street.line.distance(Point(300, 0)) < 20
    xy = np.array(street.line.coords)
    headings = np.unwrap(np.arctan2(*np.diff(xy, axis=0).T[::-1]))
    assert np.abs(np.diff(headings)).max() < 0.25


def test_build_network_without_streets() -> None:
    """No centre lines give an empty network, and stale corrections."""
    join = Join(name='Gone', points=(Point(0, 0), Point(80, 0)))

    network, problems = build(
        raw=nx.MultiGraph(), corrections=corrections_of(joins=[join]),
    )

    assert not network.nodes
    assert not network.streets
    assert len(problems) == 1


def test_build_network_streets_meet_their_nodes(
    centre_graph: Graph, centre_box: Box, map_settings: Settings,
) -> None:
    """On real streets every line runs from its start to its end."""
    streets = centre_graph.edges
    raw = centre_lines(
        streets=streets.geometry,
        area=centre_box,
        settings=map_settings.network,
    )

    network, _ = build_network(
        raw=raw,
        points=[],
        streets=streets,
        corrections=corrections_of(),
        smooth=map_settings.network.smooth,
    )

    assert len(network.streets) > 50
    for street in network.streets.values():
        first, last = (Point(street.line.coords[end]) for end in (0, -1))
        assert first.distance(network.nodes[street.start]) < 0.01
        assert last.distance(network.nodes[street.end]) < 0.01
        assert street.start != street.end
    assert all(
        earlier < later for earlier, later in pairwise(network.nodes)
    )
