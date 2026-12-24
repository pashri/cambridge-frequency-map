"""Tests for making room between junctions."""
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from itertools import pairwise
from random import Random
from typing import Final

import numpy as np
import pytest
import shapely
from shapely import LineString, Point

from cfm.corrections import BusBox
from cfm.network import Network, Street, StreetChain, Visit
from cfm.room import Ground, fold_stubs, make_room, merge_box

MAIN: Final[int] = 25000  # ground distance over paper distance
INSET: Final[int] = 10000  # ground distance over paper distance
SMOOTH: Final[float] = 14  # metres
LABEL: Final[tuple[str, ...]] = ('Bus', 'Station')
SIDE: Final[int] = 6  # nodes along each side of a random network

type Place = tuple[float, float]


def chain_of(*, ways: Sequence[int]) -> StreetChain:
    """Make a chain with 100 m along the run for each visit.

    Parameters
    ----------
    ways : Sequence[int]
        Streets that are followed forward.

    Returns
    -------
    StreetChain
        The chain.
    """
    return StreetChain(
        pattern_id='P1',
        run=0,
        piece=0,
        visits=tuple(
            Visit(street=way, forward=True, begin=begin, end=begin + 100)
            for begin, way in zip(range(0, 9999, 100), ways, strict=False)
        ),
    )


def ground_of(
    *, network: Network, chains: Sequence[Sequence[int]] = (),
) -> Ground:
    """Put chains on a network that has no boxes.

    Parameters
    ----------
    network : Network
        The network.
    chains : Sequence[Sequence[int]]
        Streets of each chain, all followed forward.

    Returns
    -------
    Ground
        The ground.
    """
    return Ground(
        network=network,
        chains=tuple(chain_of(ways=ways) for ways in chains),
        boxes={},
    )


def box_at(*, places: Sequence[Place]) -> BusBox:
    """Make a box.

    Parameters
    ----------
    places : Sequence[Place]
        Its points.

    Returns
    -------
    BusBox
        The box, named ``Bus Station``.
    """
    return BusBox(
        name='Bus Station',
        label=LABEL,
        points=tuple(Point(place) for place in places),
        views=('main',),
    )


def streets_of(*, chain: StreetChain) -> list[int]:
    """List the streets of a chain.

    Parameters
    ----------
    chain : StreetChain
        The chain.

    Returns
    -------
    list[int]
        The streets in order of travel.
    """
    return [visit.street for visit in chain.visits]


def faults(*, ground: Ground) -> list[str]:
    """Find streets and chains that do not hold together.

    Parameters
    ----------
    ground : Ground
        The ground.

    Returns
    -------
    list[str]
        One entry per fault, empty when fine.
    """
    network = ground.network
    found = [
        f'street {number}'
        for number, street in network.streets.items()
        if street.start == street.end
        or not np.isfinite(shapely.get_coordinates(street.line)).all()
        or [Point(street.line.coords[place]) for place in (0, -1)]
        != [network.nodes[street.start], network.nodes[street.end]]
    ]
    for chain in ground.chains:
        ends = [
            (street.start, street.end)[::1 if visit.forward else -1]
            for visit in chain.visits
            for street in [network.streets[visit.street]]
        ]
        if not ends or any(
            before[1] != after[0] for before, after in pairwise(ends)
        ):
            found.append(f'chain {chain.pattern_id}')
    return found + [
        f'box {node}' for node in ground.boxes if node not in network.nodes
    ]


def lost_visits(*, before: Ground, after: Ground) -> list[str]:
    """Find chains that changed by more than the streets that went.

    Parameters
    ----------
    before : Ground
        The ground as it was.
    after : Ground
        The ground with some of the streets.

    Returns
    -------
    list[str]
        Patterns of the chains, empty when fine.
    """
    kept = {chain.pattern_id: chain.visits for chain in after.chains}
    return [
        chain.pattern_id
        for chain in before.chains
        if kept.get(chain.pattern_id, ()) != tuple(
            visit
            for visit in chain.visits
            if visit.street in after.network.streets
        )
    ]


def bent_street(
    *, random: Random, nodes: Mapping[int, Point], start: int, end: int,
) -> Street:
    """Join two nodes with a street that has a bend.

    Parameters
    ----------
    random : Random
        Source of the bend.
    nodes : Mapping[int, Point]
        Position by node id.
    start : int
        Node where it starts.
    end : int
        Node where it ends.

    Returns
    -------
    Street
        The street.
    """
    middle = shapely.centroid(shapely.MultiPoint([nodes[start], nodes[end]]))
    bend = Point(
        middle.x + random.uniform(-15, 15), middle.y + random.uniform(-15, 15),
    )
    return Street(
        start=start,
        end=end,
        line=LineString([nodes[start], bend, nodes[end]]),
    )


def random_ground(*, seed: int) -> Ground:
    """Make a town of short streets, with stubs, twins and walks through it.

    Parameters
    ----------
    seed : int
        Seed of the town.

    Returns
    -------
    Ground
        The ground, with 30 chains and no boxes.
    """
    random = Random(seed)
    nodes = {
        number: Point(
            number % SIDE * 90 + random.uniform(-40, 40),
            number // SIDE * 90 + random.uniform(-40, 40),
        )
        for number in range(SIDE * SIDE)
    }
    pairs = [
        pair
        for node in nodes
        for pair in ((node, node + 1), (node + SIDE, node))
        if max(pair) in nodes
        and abs(pair[0] % SIDE - pair[1] % SIDE) < 2
        and random.random() < 0.75
    ]
    pairs += random.sample(pairs, k=4)
    streets = {
        number: bent_street(
            random=random, nodes=nodes, start=start, end=end,
        )
        for number, (start, end) in enumerate(pairs)
    }
    network = Network(nodes=nodes, streets=streets)
    return Ground(
        network=network,
        chains=tuple(
            random_chain(random=random, network=network, name=f'P{number}')
            for number in range(30)
        ),
        boxes={},
    )


def random_chain(
    *, random: Random, network: Network, name: str,
) -> StreetChain:
    """Walk along a network, now and then back the same way.

    Parameters
    ----------
    random : Random
        Source of the choices.
    network : Network
        The network.
    name : str
        Pattern id of the chain.

    Returns
    -------
    StreetChain
        A chain of 12 visits.
    """
    node = network.streets[random.choice(sorted(network.streets))].start
    visits = []
    for place in range(12):
        number = random.choice(network.at(node=node))
        visits.append(Visit(
            street=number,
            forward=network.streets[number].start == node,
            begin=place * 50,
            end=place * 50 + 50,
        ))
        node = network.other(street=number, node=node)
    return StreetChain(pattern_id=name, run=0, piece=0, visits=tuple(visits))


@pytest.fixture(name='station')
def _station(make_network: Callable[..., Network]) -> Ground:
    """Return four nodes 60 m apart, each with a street to the outside.

    Parameters
    ----------
    make_network : Callable[..., Network]
        Makes the network.

    Returns
    -------
    Ground
        Streets 0 to 3 go round the square and 4 to 7 lead away from its
        nodes 0 to 3. The chain comes in by 4 and leaves by 6.
    """
    network = make_network(
        nodes={
            0: (0, 0), 1: (60, 0), 2: (60, 60), 3: (0, 60),
            4: (-500, 0), 5: (560, 0), 6: (560, 60), 7: (-500, 60),
        },
        streets={
            0: (0, 1), 1: (1, 2), 2: (2, 3), 3: (3, 0),
            4: (4, 0), 5: (1, 5), 6: (2, 6), 7: (3, 7),
        },
    )
    return ground_of(network=network, chains=[[4, 0, 1, 6]])


@pytest.fixture(name='pair')
def _pair(make_network: Callable[..., Network]) -> Callable[[float], Ground]:
    """Give a function that makes two crossings joined by a link.

    Parameters
    ----------
    make_network : Callable[..., Network]
        Makes the network.

    Returns
    -------
    Callable[[float], Ground]
        Takes the length of the link in metres. Street 0 is the link, from
        node 0 to node 1. Streets 1 and 2 cross it at node 0, and 3 and 4
        at node 1, each 1 km long. The chain is 1, 0 and 4.
    """
    def build(gap: float) -> Ground:
        """Make the ground.

        Parameters
        ----------
        gap : float
            Length of the link in metres.

        Returns
        -------
        Ground
            The ground.
        """
        network = make_network(
            nodes={
                0: (0, 0), 1: (gap, 0),
                2: (0, 1000), 3: (0, -1000),
                4: (gap, 1000), 5: (gap, -1000),
            },
            streets={
                0: (0, 1), 1: (2, 0), 2: (0, 3), 3: (4, 1), 4: (1, 5),
            },
        )
        return ground_of(network=network, chains=[[1, 0, 4], [0]])

    return build


def test_merge_box(station: Ground) -> None:
    """The nodes at the points become one, with the outside streets."""
    ground, problems = merge_box(
        ground=station,
        box=box_at(places=[(0, 0), (60, 5), (60, 60), (0, 50)]),
        smooth=SMOOTH,
    )

    assert not problems
    assert ground.boxes == {0: LABEL}
    assert ground.network.nodes[0] == Point(30, 30)
    assert set(ground.network.nodes) == {0, 4, 5, 6, 7}
    assert ground.network.at(node=0) == [4, 5, 6, 7]
    assert not faults(ground=ground)
    assert ground.chains == (
        replace(
            station.chains[0],
            visits=(station.chains[0].visits[0], station.chains[0].visits[3]),
        ),
    )


def test_merge_box_ends_follow(station: Ground) -> None:
    """A street bends to the box near its end and stays put farther off."""
    streets = {
        number: replace(street, line=street.line.segmentize(4))
        for number, street in station.network.streets.items()
    }
    ground, _ = merge_box(
        ground=replace(
            station, network=replace(station.network, streets=streets),
        ),
        box=box_at(places=[(0, 0), (60, 0), (60, 60), (0, 60)]),
        smooth=SMOOTH,
    )

    line = ground.network.streets[4].line
    assert line.distance(Point(-250, 0)) < 0.01
    assert line.distance(Point(-55, 15)) < 0.01  # half way, 70 m from the end


@pytest.mark.parametrize('smooth', [4, 40])
def test_merge_box_smooths_as_told(station: Ground, smooth: float) -> None:
    """A street that follows its box is as smooth as the setting asks."""
    bent = LineString([(-300, 0), (-150, 60), (0, 0)])
    street = replace(station.network.streets[4], line=bent)
    ground, _ = merge_box(
        ground=replace(station, network=replace(
            station.network,
            streets={**station.network.streets, 4: street},
        )),
        box=box_at(places=[(0, 0), (60, 0)]),
        smooth=smooth,
    )
    corner = ground.network.streets[4].line.distance(Point(-150, 60))
    assert (corner > 6) == (smooth > 14)


def test_merge_box_leaves_its_input(station: Ground) -> None:
    """The ground that is passed in does not change."""
    merge_box(
        ground=station,
        box=box_at(places=[(0, 0), (60, 60)]),
        smooth=SMOOTH,
    )
    assert len(station.network.nodes) == len(station.network.streets) == 8
    assert station.boxes == {}
    assert streets_of(chain=station.chains[0]) == [4, 0, 1, 6]


def test_merge_box_far_point_is_a_problem(station: Ground) -> None:
    """A point away from any node is named and left out."""
    ground, problems = merge_box(
        ground=station, box=box_at(places=[(0, 0), (60, 0), (30, 560)]),
        smooth=SMOOTH,
    )

    problem, = problems
    assert 'Bus Station' in problem
    assert '30, 560' in problem
    assert ground.boxes == {0: LABEL}
    assert ground.network.nodes[0] == Point(30, 0)
    assert not faults(ground=ground)


def test_merge_box_two_points_at_one_node_is_a_problem(
    station: Ground,
) -> None:
    """A point at a junction that the box has already is named."""
    ground, problems = merge_box(
        ground=station, box=box_at(places=[(0, 0), (60, 0), (55, 5)]),
        smooth=SMOOTH,
    )
    assert problems == [
        'box "Bus Station": the point 55, 5 is at the same junction as '
        'another of its points',
    ]
    assert ground.boxes == {0: LABEL}


@pytest.mark.parametrize('places', [
    [(0, 0), (30, 560)],
    [(0, 0), (5, 0)],
    [(30, 560)],
])
def test_merge_box_with_one_node_is_a_problem(
    station: Ground, places: list[Place],
) -> None:
    """A box needs two nodes."""
    ground, problems = merge_box(
        ground=station, box=box_at(places=places), smooth=SMOOTH,
    )
    assert ground == station
    assert 'Bus Station' in problems[-1]


def test_merge_box_with_a_long_street_inside_is_a_problem(
    make_network: Callable[..., Network],
) -> None:
    """A street of 300 m or more cannot go, so there is no box."""
    before = ground_of(network=make_network(
        nodes={0: (0, 0), 1: (300, 0)}, streets={0: (0, 1)},
    ))
    ground, problems = merge_box(
        ground=before, box=box_at(places=[(0, 0), (300, 0)]),
        smooth=SMOOTH,
    )
    assert ground == before
    problem, = problems
    assert 'Bus Station' in problem
    assert '150, 0' in problem


def test_merge_box_leaves_another_box(station: Ground) -> None:
    """A point at another box is named, and takes no other node instead."""
    first, _ = merge_box(
        ground=station, box=box_at(places=[(0, 0), (0, 60)]),
        smooth=SMOOTH,
    )
    ground, problems = merge_box(
        ground=first, box=box_at(places=[(20, 20), (60, 0), (60, 60)]),
        smooth=SMOOTH,
    )
    assert problems == [
        'box "Bus Station": the junction at 20, 20 is in another box',
    ]
    assert set(ground.boxes) == {0, 1}
    assert not faults(ground=ground)


def test_make_room_pushes_junctions_apart(
    pair: Callable[[float], Ground],
) -> None:
    """Junctions too near for their bundles move, up to 3 mm on paper."""
    before = pair(100)
    ground = make_room(
        ground=before, widths=dict.fromkeys(range(5), 6), scale=MAIN,
        smooth=SMOOTH,
    )

    nodes, homes = ground.network.nodes, before.network.nodes
    assert set(ground.network.streets) == set(before.network.streets)
    assert nodes[0].distance(nodes[1]) > 140
    assert nodes[0].x < 0 < 100 < nodes[1].x
    assert all(nodes[node].distance(homes[node]) < 75.001 for node in homes)
    assert not faults(ground=ground)
    assert ground.chains == before.chains


def test_make_room_moves_no_farther_than_the_limit(
    pair: Callable[[float], Ground],
) -> None:
    """Bundles far too wide still leave a node within 3 mm of its home."""
    before = pair(300)
    ground = make_room(
        ground=before, widths=dict.fromkeys(range(5), 20), scale=MAIN,
        smooth=SMOOTH,
    )
    moved = ground.network.nodes[0].distance(before.network.nodes[0])
    assert moved == pytest.approx(75)


def test_make_room_moves_as_far_as_it_needs(
    pair: Callable[[float], Ground],
) -> None:
    """A street stops growing at the room it wants."""
    ground = make_room(
        ground=pair(100), widths=dict.fromkeys(range(5), 4), scale=MAIN,
        smooth=SMOOTH,
    )
    length = ground.network.streets[0].line.length
    assert 115 < length <= 130.1  # 1.2 mm and half of 4 mm at each end


@pytest.mark.parametrize(('turn', 'moves'), [(0, True), (180, False)])
def test_make_room_counts_the_angle(
    make_network: Callable[..., Network], turn: int, moves: bool,
) -> None:
    """A bundle straight on takes no room, and one beside takes it all."""
    before = ground_of(network=make_network(
        nodes={
            0: (0, 0),
            1: (100, 0),
            2: (1000 * np.cos(np.radians(turn)), 60),
            3: (1100, 0),
        },
        streets={0: (0, 1), 1: (0, 2), 2: (1, 3)},
    ))
    ground = make_room(
        ground=before, widths=dict.fromkeys(range(3), 6), scale=MAIN,
        smooth=SMOOTH,
    )
    assert (ground.network.nodes[0] != before.network.nodes[0]) == moves


def test_make_room_leaves_open_road_alone(
    make_network: Callable[..., Network],
) -> None:
    """Junctions far apart stay where they are, and so do their streets."""
    before = ground_of(
        network=make_network(
            nodes={0: (0, 0), 1: (2000, 0), 2: (0, 2000), 3: (2000, 2000)},
            streets={0: (0, 1), 1: (0, 2), 2: (1, 3)},
        ),
        chains=[[1], [0, 2]],
    )
    assert make_room(
        ground=before, widths=dict.fromkeys(range(3), 1), scale=MAIN,
        smooth=SMOOTH,
    ) == before


def test_make_room_shrinks_a_hopeless_link(
    pair: Callable[[float], Ground],
) -> None:
    """A link far too short becomes a node at its middle."""
    ground = make_room(
        ground=pair(20), widths=dict.fromkeys(range(5), 6), scale=MAIN,
        smooth=SMOOTH,
    )

    assert set(ground.network.nodes) == {0, 2, 3, 4, 5}
    assert ground.network.nodes[0] == Point(10, 0)
    assert ground.network.at(node=0) == [1, 2, 3, 4]
    chain, = ground.chains
    assert streets_of(chain=chain) == [1, 4]
    assert [visit.begin for visit in chain.visits] == [0, 200]
    assert not faults(ground=ground)


def test_make_room_keeps_a_dead_end(
    make_network: Callable[..., Network],
) -> None:
    """The end of a route stays, however little room it has."""
    before = ground_of(network=make_network(
        nodes={0: (0, 0), 1: (20, 0), 2: (0, 900), 3: (0, -900)},
        streets={0: (0, 1), 1: (0, 2), 2: (0, 3)},
    ))
    ground = make_room(
        ground=before, widths=dict.fromkeys(range(3), 6), scale=MAIN,
        smooth=SMOOTH,
    )
    assert set(ground.network.streets) == {0, 1, 2}
    assert ground.network.nodes[1].x > 40
    assert not faults(ground=ground)


def test_make_room_needs_no_room_without_lines(
    pair: Callable[[float], Ground],
) -> None:
    """A street that nothing is drawn on does not shrink or push."""
    before = pair(20)
    assert make_room(
        ground=before, widths=dict.fromkeys(range(1, 5), 6), scale=MAIN,
        smooth=SMOOTH,
    ) == before


def test_make_room_keeps_a_link_beside_a_twin(
    make_network: Callable[..., Network],
) -> None:
    """Two streets between the same nodes stay, however short."""
    before = ground_of(network=make_network(
        nodes={0: (0, 0), 1: (20, 0), 2: (0, 900), 3: (20, 900)},
        streets={0: (0, 1), 1: (0, 1), 2: (0, 2), 3: (1, 3)},
    ))
    ground = make_room(
        ground=before, widths=dict.fromkeys(range(4), 6), scale=MAIN,
        smooth=SMOOTH,
    )
    assert set(ground.network.streets) == {0, 1, 2, 3}
    assert not faults(ground=ground)


@pytest.mark.parametrize('gap', [20, 100])
def test_make_room_never_moves_a_box(
    pair: Callable[[float], Ground], gap: float,
) -> None:
    """A box stays, with its streets, and its neighbour moves instead."""
    before = replace(pair(gap), boxes={0: LABEL})
    ground = make_room(
        ground=before, widths=dict.fromkeys(range(5), 6), scale=MAIN,
        smooth=SMOOTH,
    )

    assert ground.boxes == before.boxes
    assert ground.network.nodes[0] == before.network.nodes[0]
    assert set(ground.network.streets) == set(before.network.streets)
    assert ground.network.nodes[1].x > gap + 20
    assert not faults(ground=ground)


@pytest.mark.parametrize(('scale', 'folds'), [(MAIN, True), (INSET, False)])
def test_fold_stubs(
    make_network: Callable[..., Network], scale: int, folds: bool,
) -> None:
    """A stub at the end of a route goes when it is short on paper."""
    before = ground_of(
        network=make_network(
            nodes={0: (0, 0), 1: (1000, 0), 2: (1050, 0), 3: (1000, 900)},
            streets={0: (0, 1), 1: (1, 2), 2: (1, 3)},
        ),
        chains=[[0, 1], [1]],
    )
    ground = fold_stubs(
        ground=before, widths=dict.fromkeys(range(3), 3), scale=scale,
        smooth=SMOOTH,
    )

    if not folds:
        assert ground == before
        return
    assert set(ground.network.streets) == {0, 2}
    assert ground.network.nodes[1] == Point(1000, 0)
    assert [streets_of(chain=chain) for chain in ground.chains] == [[0]]
    assert not faults(ground=ground)


@pytest.mark.parametrize(
    ('gap', 'width', 'sides', 'folds'),
    [
        (79, 6, 1, True),
        (81, 6, 1, False),
        (59, 2.5, 2, True),
        (59, 2.7, 2, False),
        (61, 2.5, 2, False),
    ],
)
def test_fold_stubs_between_junctions(
    make_network: Callable[..., Network],
    gap: float,
    width: float,
    sides: int,
    folds: bool,
) -> None:
    """A link goes at a two-way node, or when its bundle is thin too."""
    nodes = {0: (0, 0), 1: (gap, 0), 2: (0, 900), 3: (0, -900), 4: (gap, 900)}
    streets = {0: (0, 1), 1: (0, 2), 2: (0, 3), 3: (1, 4)}
    if sides == 2:
        nodes[5], streets[4] = (gap, -900), (1, 5)
    ground = fold_stubs(
        ground=ground_of(network=make_network(nodes=nodes, streets=streets)),
        widths={**dict.fromkeys(streets, 6), 0: width},
        scale=MAIN,
        smooth=SMOOTH,
    )
    assert (0 not in ground.network.streets) == folds
    assert ground.network.nodes[0] == Point(0, 0)
    assert not faults(ground=ground)


def test_fold_stubs_never_touches_a_box(
    make_network: Callable[..., Network],
) -> None:
    """A short street at a box stays."""
    before = replace(
        ground_of(network=make_network(
            nodes={0: (0, 0), 1: (30, 0), 2: (0, 900)},
            streets={0: (0, 1), 1: (0, 2)},
        )),
        boxes={0: LABEL},
    )
    assert fold_stubs(
        ground=before, widths={0: 1, 1: 1}, scale=MAIN, smooth=SMOOTH,
    ) == before


def test_fold_stubs_keeps_a_street_on_its_own(
    make_network: Callable[..., Network],
) -> None:
    """A short street that meets no other stays."""
    before = ground_of(
        network=make_network(
            nodes={0: (0, 0), 1: (30, 0)}, streets={0: (0, 1)},
        ),
        chains=[[0]],
    )
    assert fold_stubs(
        ground=before, widths={0: 1}, scale=MAIN, smooth=SMOOTH,
    ) == before


@pytest.mark.parametrize('scale', [MAIN, INSET])
@pytest.mark.parametrize('seed', range(12))
def test_ground_holds_together(seed: int, scale: int) -> None:
    """After every step the streets meet their nodes and chains join up."""
    before = random_ground(seed=seed)
    assert not faults(ground=before)
    random = Random(seed)
    widths = {
        number: random.choice([0, 0.4, 1.5, 3, 6.5])
        for number in before.network.streets
    }
    middle = SIDE * SIDE // 2
    boxed, problems = merge_box(ground=before, box=box_at(places=[
        (before.network.nodes[node].x, before.network.nodes[node].y)
        for node in (middle, middle + 1)
    ]), smooth=SMOOTH)
    folded = fold_stubs(
        ground=boxed, widths=widths, scale=scale, smooth=SMOOTH,
    )
    roomy = make_room(
        ground=folded, widths=widths, scale=scale, smooth=SMOOTH,
    )

    assert not problems
    node, = boxed.boxes
    for ground, earlier in pairwise([roomy, folded, boxed, before]):
        assert not faults(ground=ground)
        assert not lost_visits(before=earlier, after=ground)
    if scale == MAIN:
        assert len(roomy.network.streets) < len(boxed.network.streets)
    for ground in (folded, roomy):
        assert ground.boxes == boxed.boxes
        assert ground.network.nodes[node] == boxed.network.nodes[node]
        assert ground.network.at(node=node) == boxed.network.at(node=node)
