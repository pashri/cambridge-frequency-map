"""Tests for following paths along the merged streets."""
from collections.abc import Callable, Sequence
from itertools import pairwise
from random import Random
from typing import Final

import pytest
from shapely import LineString, Point

from cfm.matching import match_pieces, turn_backs
from cfm.network import Network, Piece, Street, StreetChain, Visit

BLOCK: Final[int] = 200  # metres
SIDE: Final[int] = 5  # nodes along each side of the grid
WALKS: Final[int] = 40
WALK: Final[int] = 12  # streets in each walk
SHIFT: Final[int] = 12  # metres from the centre line to the path

type Place = tuple[float, float]


def piece_of(*, places: Sequence[Place], begin: float = 0) -> Piece:
    """Make a piece of a run.

    Parameters
    ----------
    places : Sequence[Place]
        Points of its path.
    begin : float
        Metres along the run where it starts.

    Returns
    -------
    Piece
        The piece, of pattern ``P1``.
    """
    return Piece(
        pattern_id='P1',
        run=2,
        piece=3,
        begin=begin,
        line=LineString(places),
    )


def visits_of(
    *, network: Network, places: Sequence[Place], begin: float = 0,
) -> tuple[Visit, ...]:
    """Match one path that has a chain.

    Parameters
    ----------
    network : Network
        The network.
    places : Sequence[Place]
        Points of the path.
    begin : float
        Metres along the run where the path starts.

    Returns
    -------
    tuple[Visit, ...]
        The visits of its chain.
    """
    chains, problems = match_pieces(
        network=network, pieces=[piece_of(places=places, begin=begin)],
    )
    assert not problems
    assert len(chains) == 1
    chain = chains[0]
    assert (chain.pattern_id, chain.run, chain.piece) == ('P1', 2, 3)
    return chain.visits


def ways_of(*, visits: Sequence[Visit]) -> list[tuple[int, bool]]:
    """List the street and direction of each visit.

    Parameters
    ----------
    visits : Sequence[Visit]
        The visits.

    Returns
    -------
    list[tuple[int, bool]]
        Street, and True when it is followed forward.
    """
    return [(visit.street, visit.forward) for visit in visits]


def is_connected(*, network: Network, visits: Sequence[Visit]) -> bool:
    """Check that each visit leaves from where the last one ended.

    Parameters
    ----------
    network : Network
        The network.
    visits : Sequence[Visit]
        The visits.

    Returns
    -------
    bool
        True when they all do, both in place and in metres.
    """
    ends = [
        (street.start, street.end)[::1 if visit.forward else -1]
        for visit in visits
        for street in [network.streets[visit.street]]
    ]
    return all(
        before[1] == after[0] for before, after in pairwise(ends)
    ) and all(
        before.begin <= before.end == after.begin <= after.end
        for before, after in pairwise(visits)
    )


@pytest.fixture(scope='module')
def row(make_network: Callable[..., Network]) -> Network:
    """Return three streets in a row, with a side street.

    Parameters
    ----------
    make_network : Callable[..., Network]
        Makes the network.

    Returns
    -------
    Network
        Streets 0 to 2 run east, 300 m each. Street 3 runs 300 m north
        from the end of street 0.
    """
    return make_network(
        nodes={
            0: (0, 0),
            1: (300, 0),
            2: (600, 0),
            3: (900, 0),
            4: (300, 300),
        },
        streets={0: (0, 1), 1: (1, 2), 2: (2, 3), 3: (1, 4)},
    )


@pytest.fixture(scope='module')
def grid(make_network: Callable[..., Network]) -> Network:
    """Return a grid of square blocks.

    Parameters
    ----------
    make_network : Callable[..., Network]
        Makes the network.

    Returns
    -------
    Network
        Node ``SIDE * row + column`` is at that row and column.
    """
    count = SIDE ** 2
    links = [
        *((node, node + 1) for node in range(count) if (node + 1) % SIDE),
        *((node, node + SIDE) for node in range(count - SIDE)),
    ]
    return make_network(
        nodes={
            node: (BLOCK * (node % SIDE), BLOCK * (node // SIDE))
            for node in range(count)
        },
        streets=dict(enumerate(links)),
    )


def random_walk(
    *, network: Network, random: Random,
) -> tuple[list[tuple[int, bool]], list[Place]]:
    """Walk along random streets, to the left of their centre.

    Parameters
    ----------
    network : Network
        The network.
    random : Random
        Source of the choices.

    Returns
    -------
    tuple[list[tuple[int, bool]], list[Place]]
        Street and direction of each step, and the path.
    """
    node = random.choice(list(network.nodes))
    steps: list[tuple[int, bool]] = []
    places: list[Place] = []
    for _ in range(WALK):
        number = random.choice(network.at(node=node))
        street = network.streets[number]
        after = network.other(street=number, node=node)
        start, end = network.nodes[node], network.nodes[after]
        east, north = (
            (end.x - start.x) / BLOCK * SHIFT,
            (end.y - start.y) / BLOCK * SHIFT,
        )
        places += [
            (point.x - north, point.y + east) for point in (start, end)
        ]
        steps.append((number, street.start == node))
        node = after
    return steps, places


def test_match_line_straight(row: Network) -> None:
    """A path beside streets in a row follows them, end to end."""
    visits = visits_of(network=row, places=[(0, 10), (900, 10)])
    assert ways_of(visits=visits) == [(0, True), (1, True), (2, True)]
    assert visits[0].begin == 0
    assert is_connected(network=row, visits=visits)
    assert [visit.end for visit in visits] == pytest.approx(
        [300, 600, 900], abs=15,
    )


def test_match_line_against_the_street(row: Network) -> None:
    """A path the other way follows each street backward."""
    visits = visits_of(network=row, places=[(900, 10), (0, 10)])
    assert ways_of(visits=visits) == [(2, False), (1, False), (0, False)]


def test_match_line_out_and_back(row: Network) -> None:
    """A side street that a path goes up and down is there twice."""
    visits = visits_of(
        network=row,
        places=[(0, 0), (300, 0), (300, 290), (300, 0), (900, 0)],
    )
    assert ways_of(visits=visits) == [
        (0, True), (3, True), (3, False), (1, True), (2, True),
    ]
    assert visits[1].end == pytest.approx(590, abs=15)


@pytest.mark.parametrize(('dip', 'count'), [(60, 0), (130, 0), (170, 2)])
def test_match_line_brushes_a_side_street(
    row: Network, dip: float, count: int,
) -> None:
    """A path that turns before half of a side street does not visit it."""
    visits = visits_of(
        network=row,
        places=[(0, 0), (300, 0), (300, dip), (300, 0), (900, 0)],
    )
    assert [visit.street for visit in visits].count(3) == count
    assert is_connected(network=row, visits=visits)
    assert visits[-1].end == pytest.approx(900 + 2 * dip)


@pytest.mark.parametrize(
    ('start', 'stop', 'streets'),
    [(130, 770, [0, 1, 2]), (170, 730, [1])],
)
def test_match_line_covers_little_of_an_end_street(
    row: Network, start: float, stop: float, streets: list[int],
) -> None:
    """A first or last street covered under half is left out."""
    visits = visits_of(network=row, places=[(start, 0), (stop, 0)])
    assert [visit.street for visit in visits] == streets


@pytest.mark.parametrize(
    ('start', 'stop', 'streets'),
    [
        (160, 448, {0, 2}),
        (160, 430, {0}),
        (180, 448, {2}),
        (448, 180, {2}),
    ],
)
def test_match_line_covers_little_of_both_end_streets(
    make_network: Callable[..., Network],
    start: float,
    stop: float,
    streets: set[int],
) -> None:
    """A path with only a filled-in street left keeps its longest stretch."""
    network = make_network(
        nodes={0: (0, 0), 1: (300, 0), 2: (308, 0), 3: (608, 0)},
        streets={0: (0, 1), 1: (1, 2), 2: (2, 3)},
    )
    found, = visits_of(network=network, places=[(start, 0), (stop, 0)])
    assert found.street in streets
    assert found.forward == (start < stop)
    assert (found.begin, found.end) == (0, abs(stop - start))


@pytest.mark.parametrize(
    ('places', 'ways'),
    [
        (
            [(100, 0), (380, 0), (140, 140), (600, 20)],
            [(0, True), (0, False), (0, True), (1, True)],
        ),
        (
            [(0, 0), (420, 80), (520, 240), (600, 0)],
            [(0, True), (1, True)],
        ),
    ],
)
def test_match_line_away_from_the_street(
    row: Network, places: list[Place], ways: list[tuple[int, bool]],
) -> None:
    """A long way back is followed, and a swing to the side is not."""
    assert ways_of(visits=visits_of(network=row, places=places)) == ways


def test_match_line_one_sample_on_each_street(
    make_network: Callable[..., Network],
) -> None:
    """A visit that is the only one left spans the whole path."""
    network = make_network(
        nodes={0: (0, 0), 1: (60.4, 0), 2: (82.9, 0), 3: (139, 0)},
        streets={0: (0, 1), 1: (1, 2), 2: (2, 3)},
    )

    visits = visits_of(
        network=network, places=[(53.1, 0), (96.2, 0)], begin=100,
    )

    assert ways_of(visits=visits) == [(1, True)]
    assert visits[0].begin == 100
    assert visits[0].end == pytest.approx(143.1)


def test_match_line_ends_in_a_short_dip(row: Network) -> None:
    """A path that ends partway back from a short dip does not visit it."""
    visits = visits_of(
        network=row, places=[(0, 0), (300, 0), (300, 130), (300, 60)],
    )
    assert ways_of(visits=visits) == [(0, True)]


@pytest.mark.parametrize(
    ('places', 'ends'),
    [
        ([(0, 0), (400, 0), (330, 0), (900, 0)], [300, 740, 1040]),
        ([(0, 0), (570, 0), (500, 0), (900, 0)], [300, 740, 1040]),
        ([(100, 0), (200, 0), (130, 0), (900, 0)], [340, 640, 940]),
        ([(0, 0), (160, 0), (120, 60), (900, 0)], [414, 714, 1014]),
        ([(0, 0), (800, 0), (730, 0), (900, 0)], [300, 600, 1040]),
    ],
)
def test_match_line_slips_back(
    row: Network, places: list[Place], ends: list[float],
) -> None:
    """A path that goes back a little and on again visits a street once."""
    visits = visits_of(network=row, places=places)
    assert ways_of(visits=visits) == [(0, True), (1, True), (2, True)]
    assert [visit.end for visit in visits] == pytest.approx(ends, abs=15)


def test_match_line_stays_in_one_street(row: Network) -> None:
    """A path within one street still visits it."""
    visits = visits_of(network=row, places=[(100, 0), (140, 0)])
    assert visits == (Visit(street=0, forward=True, begin=0, end=40),)


def test_match_line_cuts_a_corner(
    make_network: Callable[..., Network],
) -> None:
    """A street between two samples is filled in, the shorter of a pair."""
    network = make_network(
        nodes={0: (0, 0), 1: (300, 0), 2: (300, 8), 3: (600, 8)},
        streets={0: (0, 1), 1: (1, 2), 2: (2, 3)},
    )
    longer = Street(
        start=1, end=2, line=LineString([(300, 0), (310, 4), (300, 8)]),
    )
    network = Network(
        nodes=network.nodes, streets={**network.streets, 3: longer},
    )
    visits = visits_of(network=network, places=[(0, 4), (600, 4)])
    assert ways_of(visits=visits) == [(0, True), (1, True), (2, True)]
    assert is_connected(network=network, visits=visits)
    assert visits[1].begin < visits[1].end


@pytest.mark.parametrize(
    'places',
    [
        [(0, 0), (297, -3), (0, 0)],
        [(0, 0), (291, -15), (291, 15), (0, 0)],
    ],
)
def test_match_line_touches_a_stub(
    make_network: Callable[..., Network], places: list[Place],
) -> None:
    """A stub that a path only touches is not visited."""
    network = make_network(
        nodes={0: (0, 0), 1: (300, 0), 2: (300, 6), 3: (300, -6)},
        streets={0: (0, 1), 1: (1, 2), 2: (1, 3)},
    )
    visits = visits_of(network=network, places=places)
    assert ways_of(visits=visits) == [(0, True), (0, False)]


def test_match_pieces_chains_are_connected(grid: Network) -> None:
    """The streets of a random walk are found, in order."""
    random = Random(5)
    for _ in range(WALKS):
        steps, places = random_walk(network=grid, random=random)
        visits = visits_of(network=grid, places=places)
        assert ways_of(visits=visits) == steps
        assert is_connected(network=grid, visits=visits)


def test_match_pieces_begin_counts_from_the_run(row: Network) -> None:
    """Metres are counted from the start of the run."""
    visits = visits_of(
        network=row, places=[(0, 10), (900, 10)], begin=1000,
    )
    assert visits[0].begin == 1000
    assert visits[-1].end == 1900


def test_match_pieces_far_from_any_street(row: Network) -> None:
    """A path far from every street is a problem, and the rest go on."""
    chains, problems = match_pieces(
        network=row,
        pieces=[
            piece_of(places=[(0, 1200), (900, 1200)]),
            piece_of(places=[(0, 10), (900, 10)]),
        ],
    )
    assert len(chains) == 1
    assert len(problems) == 1
    assert 'P1' in problems[0]
    assert '100 m' in problems[0]


def test_match_pieces_with_no_streets() -> None:
    """A network with no streets gives problems only."""
    chains, problems = match_pieces(
        network=Network(nodes={}, streets={}),
        pieces=[piece_of(places=[(0, 0), (900, 0)])],
    )
    assert not chains
    assert len(problems) == 1


@pytest.mark.parametrize(('link', 'count'), [(680, 1), (720, 0)])
def test_match_pieces_hop_has_a_limit(
    make_network: Callable[..., Network], link: float, count: int,
) -> None:
    """A path between streets that do not join up is a problem."""
    network = make_network(
        nodes={
            0: (0, 0),
            1: (300, 0),
            2: (330, 0),
            3: (630, 0),
            4: (315 - link / 2, -200),
            5: (315 + link / 2, -200),
        },
        streets={0: (0, 1), 1: (2, 3), 2: (1, 4), 3: (4, 5), 4: (5, 2)},
    )
    chains, problems = match_pieces(
        network=network, pieces=[piece_of(places=[(0, 0), (630, 0)])],
    )
    assert len(chains) == count
    assert len(problems) == 1 - count
    assert all('P1' in problem for problem in problems)
    assert all(
        is_connected(network=network, visits=chain.visits)
        for chain in chains
    )


def test_turn_backs_gives_the_node(row: Network) -> None:
    """A turn is at the node between two visits of one street."""
    ways = [(0, True), (3, True), (3, False), (0, False), (0, True)]
    chain = StreetChain(
        pattern_id='P1',
        run=0,
        piece=0,
        visits=tuple(
            Visit(street=street, forward=forward, begin=0, end=0)
            for street, forward in ways
        ),
    )
    assert turn_backs(network=row, chains=[chain]) == [
        ('P1', Point(300, 300)), ('P1', Point(0, 0)),
    ]
