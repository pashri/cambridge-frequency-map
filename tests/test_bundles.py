"""Tests for choosing the lines on each street."""
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import replace
from itertools import combinations, pairwise, product
from math import cos, radians, sin, sqrt
from random import Random
from typing import Final

import pytest
from shapely import LineString, Point

from cfm.bundles import (
    Kinds,
    Strand,
    Turns,
    Weave,
    area_modes,
    build_weave,
    bundle_width,
    choose_modes,
    class_strands,
    own_strands,
    route_turns,
)
from cfm.corrections import Area
from cfm.frequency import RANK, Frequency
from cfm.network import Network, Street, StreetChain, Visit
from cfm.room import Ground
from cfm.settings import LineSettings, Settings

FREQUENT: Final = Frequency.FREQUENT
REGULAR: Final = Frequency.REGULAR
HOURLY: Final = Frequency.HOURLY
FEW: Final = Frequency.FEW
LETTERS: Final[dict[str, Frequency]] = {
    'F': FREQUENT, 'R': REGULAR, 'H': HOURLY, 'W': FEW,
}

type NetworkMaker = Callable[..., Network]
type Town = tuple[Ground, dict[str, str], dict[int, dict[str, Frequency]]]


@pytest.fixture(name='lines', scope='module')
def _lines(map_settings: Settings) -> LineSettings:
    """Return the line settings of map.toml.

    Parameters
    ----------
    map_settings : Settings
        Every setting.

    Returns
    -------
    LineSettings
        The settings.
    """
    return map_settings.lines


def ground_of(
    *, network: Network, walks: Mapping[str, Sequence[int]],
) -> Ground:
    """Put chains on a network that has no boxes.

    Parameters
    ----------
    network : Network
        The network.
    walks : Mapping[str, Sequence[int]]
        Nodes that each pattern passes, in order. Between two of them it
        takes the first street.

    Returns
    -------
    Ground
        The ground.
    """
    chains = []
    for name, nodes in walks.items():
        visits = []
        for place, (start, end) in enumerate(pairwise(nodes)):
            number = next(
                number
                for number, street in network.streets.items()
                if {street.start, street.end} == {start, end}
            )
            visits.append(Visit(
                street=number,
                forward=network.streets[number].start == start,
                begin=place * 50,
                end=place * 50 + 50,
            ))
        chains.append(StreetChain(
            pattern_id=name, run=0, piece=0, visits=tuple(visits),
        ))
    return Ground(network=network, chains=tuple(chains), boxes={})


def same_kinds(
    *, ground: Ground, kinds: Mapping[str, Frequency],
) -> dict[int, dict[str, Frequency]]:
    """Give each route of the chains one class all along its way.

    Parameters
    ----------
    ground : Ground
        The ground, where each pattern has the name of its route.
    kinds : Mapping[str, Frequency]
        Class by route.

    Returns
    -------
    dict[int, dict[str, Frequency]]
        Street to route to class.
    """
    found: dict[int, dict[str, Frequency]] = {}
    for chain in ground.chains:
        for visit in chain.visits:
            found.setdefault(visit.street, {})[chain.pattern_id] = kinds[
                chain.pattern_id
            ]
    return found


def turns_of(*, ground: Ground, kinds: Kinds) -> Turns:
    """Find the turns where each pattern has the name of its route.

    Parameters
    ----------
    ground : Ground
        The ground.
    kinds : Kinds
        Street to route to class.

    Returns
    -------
    Turns
        The turns.
    """
    names = {chain.pattern_id: chain.pattern_id for chain in ground.chains}
    return route_turns(ground=ground, routes=names, kinds=kinds)


def row_modes(
    *,
    make_network: NetworkMaker,
    lines: LineSettings,
    lengths: Sequence[float],
    routes: Sequence[Mapping[str, Frequency]],
) -> list[bool]:
    """Choose the modes of streets that lie end to end.

    Parameters
    ----------
    make_network : NetworkMaker
        Makes the network.
    lines : LineSettings
        The settings.
    lengths : Sequence[float]
        Length of each street in metres.
    routes : Sequence[Mapping[str, Frequency]]
        Class by route of each street. A route on two neighbours goes on
        from one to the other.

    Returns
    -------
    list[bool]
        Whether each street is by class.
    """
    ends = [0.0]
    for length in lengths:
        ends.append(ends[-1] + length)
    network = make_network(
        nodes={node: (end, 0) for node, end in enumerate(ends)},
        streets={
            street: (street, street + 1) for street in range(len(lengths))
        },
    )
    modes = choose_modes(
        ground=Ground(network=network, chains=(), boxes={}),
        kinds=dict(enumerate(routes)),
        turns={
            node: {(node - 1, node): frozenset(before) & frozenset(after)}
            for node, (before, after) in enumerate(pairwise(routes), start=1)
            if set(before) & set(after)
        },
        settings=lines,
    )
    return [modes[street] for street in range(len(lengths))]


def lettered(*, bundle: str) -> dict[str, Frequency]:
    """Name the routes of a bundle.

    Parameters
    ----------
    bundle : str
        The class of each route, one of ``LETTERS``. The same route is on
        two bundles when both have as many of its letter.

    Returns
    -------
    dict[str, Frequency]
        Class by route.
    """
    return {
        f'{letter}:{number}': kind
        for letter, kind in LETTERS.items()
        for number in range(bundle.count(letter))
    }


def star(
    *, make_network: NetworkMaker, angles: Sequence[float],
) -> Network:
    """Make streets of 200 m that all start at node 0.

    Parameters
    ----------
    make_network : NetworkMaker
        Makes the network.
    angles : Sequence[float]
        Which way each street leaves, in degrees.

    Returns
    -------
    Network
        Streets from 0, in the order of the angles. Street ``n`` ends at
        node ``n + 1``.
    """
    return make_network(
        nodes={0: (0, 0)} | {
            node: (200 * cos(radians(angle)), 200 * sin(radians(angle)))
            for node, angle in enumerate(angles, start=1)
        },
        streets={street: (0, street + 1) for street in range(len(angles))},
    )


def random_town(*, seed: int, make_network: NetworkMaker) -> Town:
    """Make a town with walks through it.

    Parameters
    ----------
    seed : int
        Seed of the town.
    make_network : NetworkMaker
        Makes the network.

    Returns
    -------
    Town
        The ground, the route of each pattern, and the class of each route
        on each street. Two patterns make one route.
    """
    random = Random(seed)
    nodes = {
        number: (
            number % 5 * 400 + random.uniform(-150, 150),
            number // 5 * 400 + random.uniform(-150, 150),
        )
        for number in range(25)
    }
    pairs = [
        (node, near)
        for node in nodes
        for near in (node + 1, node + 5)
        if near in nodes and (near == node + 5 or near % 5)
        and random.random() < 0.8
    ]
    network = make_network(nodes=nodes, streets=dict(enumerate(pairs)))
    walks = {}
    for number in range(30):
        walk = [random.choice(pairs)[0]]
        for _ in range(9):
            walk.append(network.other(
                street=random.choice(network.at(node=walk[-1])),
                node=walk[-1],
            ))
        walks[f'P{number}'] = walk
    ground = ground_of(network=network, walks=walks)
    routes = {f'P{number}': f'A:{number // 2}' for number in range(30)}
    kinds: dict[int, dict[str, Frequency]] = {}
    for chain in ground.chains:
        for visit in chain.visits:
            kinds.setdefault(visit.street, {})[
                routes[chain.pattern_id]
            ] = random.choice(list(Frequency))
    return ground, routes, kinds


def cut_cost(
    *,
    ground: Ground,
    kinds: Kinds,
    turns: Turns,
    settings: LineSettings,
    by_class: Collection[int],
) -> float:
    """Work out what a choice of modes costs.

    Parameters
    ----------
    ground : Ground
        The ground.
    kinds : Kinds
        Street to route to class.
    turns : Turns
        The turns.
    settings : LineSettings
        The settings.
    by_class : Collection[int]
        Streets that are by class.

    Returns
    -------
    float
        The cost, infinite when the choice is not allowed.
    """
    cost = 0.0
    for number, routes in kinds.items():
        length = min(ground.network.streets[number].line.length, 1500)
        width = sum(settings.widths[kind] for kind in routes.values())
        width += settings.gap * (len(routes) - 1)
        chosen = number in by_class
        if width > settings.cap and not chosen:
            cost += (width - settings.cap) * length
            if width > settings.hard:
                return float('inf')
        elif width <= settings.cap and chosen:
            cost += (settings.cap - width + 0.3) * length
            if len(routes) < 2:
                return float('inf')
    return cost + sum(
        settings.flip * sqrt(len(names))
        for pairs in turns.values()
        for (one, two), names in pairs.items()
        if (one in by_class) != (two in by_class)
    )


def test_own_strands_best_class_first() -> None:
    """Each route has a strand, by class and then by name."""
    strands = own_strands(kinds={
        'A:9': REGULAR, 'A:3': FEW, 'A:2': REGULAR, 'A:5': FREQUENT,
    })
    assert strands == (
        Strand(name='A:5', kind=FREQUENT, routes=('A:5',)),
        Strand(name='A:2', kind=REGULAR, routes=('A:2',)),
        Strand(name='A:9', kind=REGULAR, routes=('A:9',)),
        Strand(name='A:3', kind=FEW, routes=('A:3',)),
    )


def test_class_strands_merges_each_class() -> None:
    """Three routes in two classes are two strands, best class first.

    A class with one route keeps the name of the route.
    """
    strands = class_strands(kinds={
        'A:9': REGULAR, 'A:2': REGULAR, 'A:5': FEW,
    })
    assert strands == (
        Strand(name='regular', kind=REGULAR, routes=('A:2', 'A:9')),
        Strand(name='A:5', kind=FEW, routes=('A:5',)),
    )


def test_class_strands_ranks_classes() -> None:
    """The classes are in the order of ``RANK``, not of their text."""
    strands = class_strands(
        kinds={f'A:{kind}': kind for kind in reversed(Frequency)},
    )
    assert [strand.kind for strand in strands] == list(Frequency)


@pytest.mark.parametrize(
    ('kinds', 'width'),
    [
        ([FREQUENT, REGULAR], 2.75),
        ([HOURLY], 0.7),
        ([], 0),
        ([REGULAR] * 4 + [FEW], 5.5),
    ],
)
def test_bundle_width(
    lines: LineSettings, kinds: Sequence[Frequency], width: float,
) -> None:
    """A bundle is its lines and the gaps between them."""
    strands = own_strands(
        kinds={f'A:{number}': kind for number, kind in enumerate(kinds)},
    )
    assert bundle_width(strands=strands, settings=lines) == width


def test_bundle_width_has_no_rounding_error(lines: LineSettings) -> None:
    """Four lines and three gaps of 0.1 mm are 0.7 mm to the last digit."""
    thin = replace(lines, gap=0.1, widths={**lines.widths, 'rare': 0.1})
    strands = own_strands(
        kinds=dict.fromkeys(['A:1', 'A:2', 'A:3', 'A:4'], Frequency.RARE),
    )
    assert bundle_width(strands=strands, settings=thin) == 0.7


@pytest.mark.parametrize(
    ('lengths', 'bundles', 'expected'),
    [
        ([1000], ['RRRRRR'], [True]),  # 7.3 mm
        ([1000], ['FFWWWW'], [True]),  # 6 mm
        ([1000], ['FRR'], [False]),  # 4 mm
        ([2000, 60, 2000], ['FFFFF', 'FRR', 'FFFFF'], [True] * 3),
        ([2000, 100, 2000], ['FRR', 'FRRWW', 'FRR'], [False] * 3),
        (
            [2000, 100, 2000],
            ['FRR', 'RRRRRR', 'FRR'],
            [False, True, False],
        ),
        ([2000, 60, 2000], ['FFFFF', 'F', 'FFFFF'], [True, False, True]),
    ],
)
def test_choose_modes_of_a_row(
    make_network: NetworkMaker,
    lines: LineSettings,
    lengths: Sequence[float],
    bundles: Sequence[str],
    expected: Sequence[bool],
) -> None:
    """Short streets follow their neighbours, and wide ones never do.

    A street with one route has nothing to join.
    """
    assert row_modes(
        make_network=make_network,
        lines=lines,
        lengths=lengths,
        routes=[lettered(bundle=bundle) for bundle in bundles],
    ) == expected


def test_choose_modes_counts_long_streets_as_1500_metres(
    make_network: NetworkMaker, lines: LineSettings,
) -> None:
    """A longer street over the cap does not cost more to leave alone.

    The street is 0.35 mm over the cap, which costs 525 at 1,500 m. Two
    changes of three routes cost 866.
    """
    assert row_modes(
        make_network=make_network,
        lines=lines,
        lengths=[2000, 9000, 2000],
        routes=[
            lettered(bundle=bundle) for bundle in ('RRR', 'RRRHH', 'RRR')
        ],
    ) == [False, False, False]


def test_choose_modes_a_full_bundle_fits(
    make_network: NetworkMaker, lines: LineSettings,
) -> None:
    """A bundle of exactly 5 mm is not over the cap."""
    routes = lettered(bundle='FFHH')
    assert bundle_width(strands=own_strands(kinds=routes), settings=lines) == 5
    assert row_modes(
        make_network=make_network, lines=lines, lengths=[900], routes=[routes],
    ) == [False]


def test_choose_modes_adds_up_changes_at_both_ends(
    make_network: NetworkMaker, lines: LineSettings,
) -> None:
    """Two streets that meet at both ends change twice.

    The narrow one is 1 mm under the cap and 300 m long, which costs 390 by
    class. One change of a route costs 250.
    """
    network = make_network(
        nodes={0: (0, 0), 1: (300, 0)}, streets={0: (0, 1), 1: (0, 1)},
    )
    turn = {(0, 1): frozenset({'F:0'})}
    modes = [
        choose_modes(
            ground=Ground(network=network, chains=(), boxes={}),
            kinds={0: lettered(bundle='FFFFF'), 1: lettered(bundle='FRR')},
            turns=turns,
            settings=lines,
        )
        for turns in ({0: turn}, {0: turn, 1: turn})
    ]
    assert modes == [{0: True, 1: False}, {0: True, 1: True}]


def test_choose_modes_street_without_routes(
    make_network: NetworkMaker, lines: LineSettings,
) -> None:
    """A street that no route is on is not by class."""
    assert row_modes(
        make_network=make_network, lines=lines, lengths=[900], routes=[{}],
    ) == [False]


@pytest.mark.parametrize('seed', range(12))
def test_choose_modes_costs_the_least(
    make_network: NetworkMaker, lines: LineSettings, seed: int,
) -> None:
    """No other choice for five streets in a ring costs less."""
    random = Random(seed)
    network = make_network(
        nodes={
            0: (0, 0), 1: (400, 0), 2: (900, 50), 3: (600, 420), 4: (90, 300),
        },
        streets={street: (street, (street + 1) % 5) for street in range(5)},
    )
    ground = Ground(network=network, chains=(), boxes={})
    kinds = {
        street: {
            f'A:{number}': random.choice([FREQUENT, REGULAR, HOURLY])
            for number in range(8)
            if random.random() < 0.55
        } or {'A:0': FEW}
        for street in network.streets
    }
    turns = {
        node: {(one, two): frozenset(kinds[one]) & frozenset(kinds[two])}
        for node in network.nodes
        for one, two in [network.at(node=node)]
        if set(kinds[one]) & set(kinds[two])
    }
    modes = choose_modes(
        ground=ground, kinds=kinds, turns=turns, settings=lines,
    )
    costs = [
        cut_cost(
            ground=ground,
            kinds=kinds,
            turns=turns,
            settings=lines,
            by_class=chosen,
        )
        for size in range(6)
        for chosen in combinations(range(5), size)
    ]
    assert cut_cost(
        ground=ground,
        kinds=kinds,
        turns=turns,
        settings=lines,
        by_class=[street for street, chosen in modes.items() if chosen],
    ) == pytest.approx(min(costs))


def test_choose_modes_equal_costs_keep_own_lines(
    make_network: NetworkMaker, lines: LineSettings,
) -> None:
    """Where both choices cost the same, each route keeps its line.

    The middle street is 1 mm over the cap and 500 m long, which costs as
    much as two changes of one route.
    """
    assert row_modes(
        make_network=make_network,
        lines=lines,
        lengths=[900, 500, 900],
        routes=[lettered(bundle=bundle) for bundle in ('F', 'FFWWWW', 'F')],
    ) == [False, False, False]


def test_area_modes(make_network: NetworkMaker) -> None:
    """Short streets with their middle in the circle are by class."""
    network = make_network(
        nodes={
            0: (0, 0), 1: (400, 0), 2: (0, 499), 3: (0, -500), 4: (404, 0),
            5: (802, 0), 6: (0, 900),
        },
        streets={
            0: (0, 1), 1: (0, 2), 2: (0, 3), 3: (4, 1), 4: (4, 5), 5: (2, 6),
        },
    )
    area = Area(
        name='Middle', centre=Point(0, 0), radius=402, views=('centre',),
    )
    far = Area(
        name='Far', centre=Point(603, 1), radius=5, views=('centre',),
    )
    assert area_modes(network=network, areas=[area]) == {
        0: True, 1: True, 2: False, 3: True, 4: False, 5: False,
    }
    assert area_modes(network=network, areas=[area, far])[4]
    assert not any(area_modes(network=network, areas=[]).values())


def test_route_turns_follows_chains(make_network: NetworkMaker) -> None:
    """Two routes turn at a node, each in its own way or both the same.

    A bus that goes back along its street does not turn there.
    """
    network = star(make_network=make_network, angles=[0, 90, 180])
    ground = ground_of(
        network=network,
        walks={'A:1': [1, 0, 3, 0, 1], 'A:2': [3, 0, 1], 'A:3': [2, 0, 3]},
    )
    kinds = same_kinds(
        ground=ground,
        kinds={'A:1': REGULAR, 'A:2': REGULAR, 'A:3': REGULAR},
    )
    assert turns_of(ground=ground, kinds=kinds) == {0: {
        (0, 2): frozenset({'A:1', 'A:2'}), (1, 2): frozenset({'A:3'}),
    }}


def test_route_turns_names_the_route(make_network: NetworkMaker) -> None:
    """Patterns of one route turn as the route."""
    network = star(make_network=make_network, angles=[0, 180])
    ground = ground_of(
        network=network, walks={'P1': [1, 0, 2], 'P2': [2, 0, 1]},
    )
    assert route_turns(
        ground=ground,
        routes={'P1': 'A:1', 'P2': 'A:1'},
        kinds={0: {'A:1': REGULAR}, 1: {'A:1': REGULAR}},
    ) == {0: {(0, 1): frozenset({'A:1'})}}


def test_route_turns_joins_one_way_ends(make_network: NetworkMaker) -> None:
    """Two directions that end at a node on two streets are joined.

    It does not matter how close together the streets leave.
    """
    network = star(make_network=make_network, angles=[0, 30])
    ground = ground_of(network=network, walks={'P1': [0, 1], 'P2': [2, 0]})
    assert route_turns(
        ground=ground,
        routes={'P1': 'A:1', 'P2': 'A:1'},
        kinds={0: {'A:1': REGULAR}, 1: {'A:1': REGULAR}},
    ) == {0: {(0, 1): frozenset({'A:1'})}}


@pytest.mark.parametrize(
    ('angles', 'other'),
    [
        ([0, 180, 100], 0),
        ([0, 180, 80], 1),
        ([0, 90, 45], None),
        ([0, 40, 65], 0),
        ([0, 340, 30], None),
    ],
)
def test_route_turns_joins_a_loose_branch(
    make_network: NetworkMaker, angles: Sequence[float], other: int | None,
) -> None:
    """A branch no bus turns off is joined to the straightest other street.

    Not where that one leaves the node within 60 degrees of it.
    """
    network = star(make_network=make_network, angles=angles)
    ground = ground_of(network=network, walks={'P1': [1, 0, 2], 'P2': [3, 0]})
    through = {(0, 1): frozenset({'A:1'})}
    assert route_turns(
        ground=ground,
        routes={'P1': 'A:1', 'P2': 'A:1'},
        kinds={street: {'A:1': REGULAR} for street in range(3)},
    ) == {0: through if other is None else {
        **through, (other, 2): frozenset({'A:1'}),
    }}


def test_route_turns_looks_past_a_bend_at_the_node() -> None:
    """The way a street leaves is taken 90 m along it."""
    network = Network(
        nodes={0: Point(0, 0), 1: Point(200, 0), 2: Point(30, 300)},
        streets={
            0: Street(
                start=0, end=1, line=LineString([(0, 0), (200, 0)]),
            ),
            1: Street(
                start=0, end=2, line=LineString([(0, 0), (30, 0), (30, 300)]),
            ),
            2: Street(
                start=1, end=0, line=LineString([(200, 0), (100, 9), (0, 0)]),
            ),
        },
    )
    ground = Ground(network=network, boxes={}, chains=(
        StreetChain(pattern_id='A:1', run=0, piece=0, visits=(
            Visit(street=0, forward=False, begin=0, end=200),
            Visit(street=2, forward=False, begin=200, end=400),
        )),
    ))
    kinds = {street: {'A:1': REGULAR} for street in range(3)}
    assert (0, 1) in turns_of(ground=ground, kinds=kinds)[0]


def test_route_turns_needs_the_route_on_both_streets(
    make_network: NetworkMaker,
) -> None:
    """A route with no class on a street does not turn there."""
    network = star(make_network=make_network, angles=[0, 180])
    ground = ground_of(network=network, walks={'A:1': [1, 0, 2]})
    assert not turns_of(ground=ground, kinds={0: {'A:1': REGULAR}, 1: {}})


def test_route_turns_leaves_three_loose_ends(
    make_network: NetworkMaker,
) -> None:
    """Three branches that no bus turns between stay apart."""
    network = star(make_network=make_network, angles=[0, 120, 240])
    ground = ground_of(
        network=network, walks={'P1': [0, 1], 'P2': [0, 2], 'P3': [0, 3]},
    )
    assert not route_turns(
        ground=ground,
        routes={'P1': 'A:1', 'P2': 'A:1', 'P3': 'A:1'},
        kinds={street: {'A:1': REGULAR} for street in range(3)},
    )


def test_build_weave_joins_own_and_class_strands(
    make_network: NetworkMaker,
) -> None:
    """A route's own strand is linked to the class strand that has it."""
    network = star(make_network=make_network, angles=[0, 180])
    kinds = {'A:1': REGULAR, 'A:2': REGULAR, 'A:3': FEW}
    ground = ground_of(
        network=network, walks={name: [1, 0, 2] for name in kinds},
    )
    streets = same_kinds(ground=ground, kinds=kinds)
    weave = build_weave(
        ground=ground,
        kinds=streets,
        turns=turns_of(ground=ground, kinds=streets),
        by_class={0: False, 1: True},
    )
    assert weave.strands == {
        0: own_strands(kinds=kinds), 1: class_strands(kinds=kinds),
    }
    assert weave.links == {0: (
        ((0, 'A:1'), (1, 'regular')),
        ((0, 'A:2'), (1, 'regular')),
        ((0, 'A:3'), (1, 'A:3')),
    )}


def test_build_weave_links_only_routes_that_turn(
    make_network: NetworkMaker,
) -> None:
    """Class strands with a route in common are apart if it does not turn."""
    network = star(make_network=make_network, angles=[0, 180])
    ground = ground_of(network=network, walks={'A:1': [1, 0, 2]})
    both = {'A:1': FEW, 'A:2': REGULAR, 'A:3': REGULAR}
    weave = build_weave(
        ground=ground,
        kinds={0: both, 1: both},
        turns={0: {(0, 1): frozenset({'A:1'})}},
        by_class={0: True, 1: True},
    )
    assert weave.links == {0: (((0, 'A:1'), (1, 'A:1')),)}


def test_build_weave_street_without_routes(
    make_network: NetworkMaker,
) -> None:
    """A street that no route is on has no strands."""
    ground = ground_of(
        network=star(make_network=make_network, angles=[0]), walks={},
    )
    weave = build_weave(
        ground=ground, kinds={}, turns={}, by_class={0: False},
    )
    assert weave.strands == {0: ()}
    assert not weave.links


def woven(*, town: Town, settings: LineSettings, chosen: str) -> Weave:
    """Weave the lines of a town.

    Parameters
    ----------
    town : Town
        The town.
    settings : LineSettings
        The settings.
    chosen : str
        ``own`` or ``class`` for every street, or ``cut`` to choose.

    Returns
    -------
    Weave
        The weave.
    """
    ground, routes, kinds = town
    turns = route_turns(ground=ground, routes=routes, kinds=kinds)
    return build_weave(
        ground=ground,
        kinds=kinds,
        turns=turns,
        by_class=choose_modes(
            ground=ground, kinds=kinds, turns=turns, settings=settings,
        ) if chosen == 'cut' else dict.fromkeys(
            ground.network.streets, chosen == 'class',
        ),
    )


def broken_ways(*, weave: Weave, routes: Mapping[str, str]) -> list[str]:
    """Find where a bus goes on and no link has its route.

    Parameters
    ----------
    weave : Weave
        The weave.
    routes : Mapping[str, str]
        Route of each pattern.

    Returns
    -------
    list[str]
        One entry per place, empty when fine.
    """
    carried = {
        (street, strand.name): set(strand.routes)
        for street, strands in weave.strands.items()
        for strand in strands
    }
    streets = weave.ground.network.streets
    found = []
    for chain in weave.ground.chains:
        route = routes[chain.pattern_id]
        for before, after in pairwise(chain.visits):
            ends = streets[before.street]
            node = ends.end if before.forward else ends.start
            if before.street != after.street and not any(
                {one[0], two[0]} == {before.street, after.street}
                and route in carried[one] & carried[two]
                for one, two in weave.links.get(node, ())
            ):
                found.append(f'{route} at {node}')
    return found


CHOICES: Final = list(product(range(8), ('cut', 'own', 'class')))


@pytest.mark.parametrize(('seed', 'chosen'), CHOICES)
def test_weave_has_every_route_once(
    make_network: NetworkMaker, lines: LineSettings, seed: int, chosen: str,
) -> None:
    """Every route of a street is on one of its strands."""
    town = random_town(seed=seed, make_network=make_network)
    weave = woven(town=town, settings=lines, chosen=chosen)
    assert set(weave.strands) == set(town[0].network.streets)
    for street, strands in weave.strands.items():
        assert all(strand.routes for strand in strands)
        assert len({strand.name for strand in strands}) == len(strands)
        assert sorted(
            route for strand in strands for route in strand.routes
        ) == sorted(town[2].get(street, {}))
        ranks = [RANK[strand.kind] for strand in strands]
        assert ranks == sorted(ranks)


@pytest.mark.parametrize(('seed', 'chosen'), CHOICES)
def test_weave_links_go_on(
    make_network: NetworkMaker, lines: LineSettings, seed: int, chosen: str,
) -> None:
    """Links are between strands at the node, wherever a bus goes on."""
    town = random_town(seed=seed, make_network=make_network)
    weave = woven(town=town, settings=lines, chosen=chosen)
    names = {
        (street, strand.name)
        for street, strands in weave.strands.items()
        for strand in strands
    }
    for node, links in weave.links.items():
        assert links
        assert len(set(links)) == len(links)
        for one, two in links:
            assert {one, two} <= names
            assert {one[0], two[0]} <= set(town[0].network.at(node=node))
            assert one[0] < two[0]
    assert not broken_ways(weave=weave, routes=town[1])


@pytest.mark.parametrize('seed', range(4))
def test_weave_same_for_any_input_order(
    make_network: NetworkMaker, lines: LineSettings, seed: int,
) -> None:
    """The order of the streets, routes and chains changes nothing."""
    ground, routes, kinds = random_town(seed=seed, make_network=make_network)
    turned = Ground(
        network=Network(
            nodes=dict(reversed(list(ground.network.nodes.items()))),
            streets=dict(reversed(list(ground.network.streets.items()))),
        ),
        chains=ground.chains[::-1],
        boxes={},
    )
    first, second = (
        woven(town=town, settings=lines, chosen='cut')
        for town in (
            (ground, routes, kinds),
            (turned, routes, {
                street: dict(reversed(names.items()))
                for street, names in reversed(kinds.items())
            }),
        )
    )
    assert list(first.strands.items()) == list(second.strands.items())
    assert list(first.links.items()) == list(second.links.items())
