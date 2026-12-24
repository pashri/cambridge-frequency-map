"""Tests for ordering the lines on each street."""
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import replace
from itertools import combinations, pairwise, permutations, product
from math import atan2, cos, sin
from random import Random
from typing import Final

import pytest
from shapely import LineString, Point

from cfm.bundles import Kinds, Strand, Weave, build_weave, route_turns
from cfm.frequency import Frequency
from cfm.network import Network, Street, StreetChain, Visit
from cfm.order import OrderError, cross, crossings, order_strands
from cfm.room import Ground

REGULAR: Final = Frequency.REGULAR
CORNERS: Final[tuple[tuple[float, float], ...]] = (
    (0, 0), (600, 0), (600, 600), (0, 600),
)

type NetworkMaker = Callable[..., Network]
type Orders = tuple[tuple[Strand, ...], ...]


def weave_of(
    *,
    network: Network,
    walks: Mapping[str, Sequence[Sequence[int]]],
    kinds: Mapping[str, Frequency] | None = None,
    boxes: Sequence[int] = (),
) -> Weave:
    """Weave one line per route.

    Parameters
    ----------
    network : Network
        The network, with one street at most between two nodes.
    walks : Mapping[str, Sequence[Sequence[int]]]
        Walks of each route, each a list of nodes.
    kinds : Mapping[str, Frequency] | None
        Class of each route. They are regular without it.
    boxes : Sequence[int]
        Nodes that are boxes.

    Returns
    -------
    Weave
        The weave, in the order that it is built in.
    """
    numbers = {
        frozenset((street.start, street.end)): number
        for number, street in network.streets.items()
    }
    chains: list[StreetChain] = []
    streets: dict[int, dict[str, Frequency]] = {}
    for route, nodes in (
        (route, nodes) for route, ways in walks.items() for nodes in ways
    ):
        visits = [
            Visit(
                street=numbers[frozenset(step)],
                forward=network.streets[numbers[frozenset(step)]].start
                == step[0],
                begin=0,
                end=1,
            )
            for step in pairwise(nodes)
        ]
        chains.append(StreetChain(
            pattern_id=route, run=0, piece=len(chains), visits=tuple(visits),
        ))
        for visit in visits:
            streets.setdefault(visit.street, {})[route] = (
                kinds or {}
            ).get(route, REGULAR)
    return own_weave(
        ground=Ground(
            network=network,
            chains=tuple(chains),
            boxes=dict.fromkeys(boxes, ('Box',)),
        ),
        kinds=streets,
    )


def own_weave(*, ground: Ground, kinds: Kinds) -> Weave:
    """Weave one line per route, each pattern named after its route.

    Parameters
    ----------
    ground : Ground
        The ground.
    kinds : Kinds
        Class of each route on each street.

    Returns
    -------
    Weave
        The weave.
    """
    return build_weave(
        ground=ground,
        kinds=kinds,
        turns=route_turns(
            ground=ground,
            routes={
                chain.pattern_id: chain.pattern_id for chain in ground.chains
            },
            kinds=kinds,
        ),
        by_class=dict.fromkeys(ground.network.streets, False),
    )


def names(*, weave: Weave, street: int) -> list[str]:
    """List the strands of a street from left to right.

    Parameters
    ----------
    weave : Weave
        The weave.
    street : int
        The street.

    Returns
    -------
    list[str]
        Their names.
    """
    return [strand.name for strand in weave.strands[street]]


def total(*, weave: Weave) -> int:
    """Count every crossing.

    Parameters
    ----------
    weave : Weave
        The weave.

    Returns
    -------
    int
        The count.
    """
    return sum(crossings(weave=weave, node=node) for node in weave.links)


def drawn_crossings(*, weave: Weave, node: int, orders: Orders) -> int:
    """Count the crossings at a node by drawing it.

    Parameters
    ----------
    weave : Weave
        The weave, on straight streets.
    node : int
        The node.
    orders : Orders
        Strands of each street at the node, by its number, from left to
        right when looking from its start.

    Returns
    -------
    int
        Pairs of straight lines that cross in a circle round the node. Two
        with the same routes do not count.
    """
    network = weave.ground.network
    middle, spots, routes = network.nodes[node], {}, {}
    for number, strands in zip(network.at(node=node), orders, strict=True):
        far = network.nodes[network.other(street=number, node=node)]
        angle = atan2(far.y - middle.y, far.x - middle.x)
        side = -1 if network.streets[number].start == node else 1
        for place, strand in enumerate(strands):
            turned = angle + side * (place - 1) / 100
            spots[number, strand.name] = (cos(turned), sin(turned))
            routes[number, strand.name] = strand.routes
    return sum(
        LineString([spots[a], spots[b]]).crosses(
            LineString([spots[c], spots[d]]),
        )
        and len({routes[end] for end in (a, b, c, d)}) > 1
        for (a, b), (c, d) in combinations(weave.links[node], 2)
    )


def fewest_crossings(*, weave: Weave) -> tuple[int, int]:
    """Try every order of the strands.

    Parameters
    ----------
    weave : Weave
        The weave.

    Returns
    -------
    tuple[int, int]
        The fewest and the most crossings.
    """
    network = weave.ground.network
    streets = sorted(network.streets)
    tables = {
        node: (
            [streets.index(number) for number in network.at(node=node)],
            {
                orders: drawn_crossings(weave=weave, node=node, orders=orders)
                for orders in product(*(
                    permutations(weave.strands[number])
                    for number in network.at(node=node)
                ))
            },
        )
        for node in weave.links
    }
    totals = [
        sum(
            table[tuple(orders[place] for place in places)]
            for places, table in tables.values()
        )
        for orders in product(*(
            permutations(weave.strands[number]) for number in streets
        ))
    ]
    return min(totals), max(totals)


def random_weave(
    *, make_network: NetworkMaker, seed: int, by_class: bool,
) -> Weave:
    """Weave 4 streets between 4 nodes.

    Parameters
    ----------
    make_network : NetworkMaker
        Makes the network.
    seed : int
        Seed of the weave.
    by_class : bool
        Whether two of the streets have a line per class.

    Returns
    -------
    Weave
        The weave, with 3 strands at most on each street. Each route goes
        on between one or two pairs of its streets at each node.
    """
    random = Random(seed)
    pairs = random.sample(list(permutations(range(4), 2)), 12)
    chosen = {frozenset(pair): pair for pair in pairs}
    network = make_network(
        nodes={
            node: (x + random.uniform(-90, 90), y + random.uniform(-90, 90))
            for node, (x, y) in enumerate(CORNERS)
        },
        streets=dict(enumerate(list(chosen.values())[:4])),
    )
    merged = {street: by_class and street < 2 for street in range(4)}
    kinds = {
        street: {
            f'A:{route}': random.choice(list(Frequency)[:3])
            for route in random.sample(range(5), 5 if merged[street] else 3)
        }
        for street in range(4)
    }
    turns: dict[int, dict[tuple[int, int], frozenset[str]]] = {}
    for node, route in product(range(4), range(5)):
        ways = list(combinations(
            [
                street
                for street in network.at(node=node)
                if f'A:{route}' in kinds[street]
            ],
            2,
        ))
        for pair in random.sample(ways, min(len(ways), 2)):
            at = turns.setdefault(node, {})
            at[pair] = at.get(pair, frozenset()) | {f'A:{route}'}
    return build_weave(
        ground=Ground(network=network, chains=(), boxes={}),
        kinds=kinds,
        turns=turns,
        by_class=merged,
    )


@pytest.mark.parametrize('trunk', [(0, 1), (1, 0)])
@pytest.mark.parametrize(
    ('left', 'right'), [('A:1', 'A:2'), ('A:2', 'A:1')],
)
def test_order_strands_fork(
    make_network: NetworkMaker, trunk: tuple[int, int], left: str, right: str,
) -> None:
    """The route that leaves on the left lies on the left."""
    ordered = order_strands(weave=weave_of(
        network=make_network(
            nodes={0: (0, 0), 1: (0, 500), 2: (-400, 900), 3: (400, 900)},
            streets={0: trunk, 1: (1, 2), 2: (1, 3)},
        ),
        walks={left: [[0, 1, 2]], right: [[0, 1, 3]]},
    ))
    expected = [left, right]
    assert names(weave=ordered, street=0) == (
        expected if trunk == (0, 1) else expected[::-1]
    )
    assert crossings(weave=ordered, node=1) == 0


@pytest.mark.parametrize('seed', range(30))
def test_order_strands_matches_brute_force(
    make_network: NetworkMaker, seed: int,
) -> None:
    """No order of the strands has fewer crossings."""
    weave = random_weave(
        make_network=make_network, seed=seed, by_class=seed % 2 == 1,
    )
    assert max(map(len, weave.strands.values())) <= 3
    fewest, most = fewest_crossings(weave=weave)
    assert fewest < most
    ordered = order_strands(weave=weave)
    assert total(weave=ordered) == fewest
    assert sum(
        drawn_crossings(weave=ordered, node=node, orders=tuple(
            ordered.strands[number]
            for number in ordered.ground.network.at(node=node)
        ))
        for node in ordered.links
    ) == fewest


def test_order_strands_three_in_a_cycle(make_network: NetworkMaker) -> None:
    """Three strands whose pairs cannot all have their way get an order.

    Pair by pair, 1 would lie left of 2, 2 of 3, and 3 of 1. The first of
    these costs the least to give up.
    """
    west = {node: (-500, 1400 - node * 60) for node in (2, 3, 4)}
    south = {
        node: (x, -700)
        for node, x in zip(range(6, 11), (-600, -300, 0, 300, 600))
    }
    ends = (*west, 5, *south)
    weave = weave_of(
        network=make_network(
            nodes={0: (0, 0), 1: (0, 1000), 5: (500, 1400)} | west | south,
            streets={0: (0, 1)} | {
                end: (1 if end < 6 else 0, end) for end in ends
            },
        ),
        walks={
            'A:1': [[2, 1, 0, 10], [3, 1, 0], [4, 1, 0]],
            'A:2': [[5, 1, 0, 6], [0, 7]],
            'A:3': [[1, 0, 8], [0, 9]],
        },
    )
    weave = replace(weave, links={
        1: tuple(((0, 'A:1'), (end, 'A:1')) for end in west) + (
            ((0, 'A:2'), (5, 'A:2')),
        ),
        0: tuple(
            ((0, route), (end, route))
            for end, route in zip(
                south, ('A:2', 'A:2', 'A:3', 'A:3', 'A:1'),
            )
        ),
    })
    costs = {
        order: sum(
            crossings(
                weave=replace(weave, strands={**weave.strands, 0: order}),
                node=node,
            )
            for node in (0, 1)
        )
        for order in permutations(weave.strands[0])
    }
    assert sorted(costs.values())[:2] == [3, 4]
    ordered = order_strands(weave=weave)
    assert names(weave=ordered, street=0) == ['A:2', 'A:3', 'A:1']
    assert costs[ordered.strands[0]] == 3


def test_order_strands_counts_every_branch(
    make_network: NetworkMaker,
) -> None:
    """A route with two branches on the left has its way over one crossing."""
    ordered = order_strands(weave=weave_of(
        network=make_network(
            nodes={
                0: (0, 0), 1: (0, 500), 2: (-400, 600), 3: (-400, 900),
                4: (400, 900), 5: (-400, -400), 6: (400, -400),
            },
            streets={
                0: (0, 1), 2: (1, 2), 3: (1, 3), 4: (1, 4), 5: (0, 5),
                6: (0, 6),
            },
        ),
        walks={
            'A:1': [[5, 0, 1, 4]], 'A:2': [[6, 0, 1, 2], [6, 0, 1, 3]],
        },
    ))
    assert names(weave=ordered, street=0) == ['A:2', 'A:1']


@pytest.mark.parametrize('kind', [Frequency.FREQUENT, Frequency.FEW])
@pytest.mark.parametrize(
    'ends', list(product([(2, 3), (3, 2)], [(4, 5), (5, 4)])),
)
def test_order_strands_two_streets_that_meet_twice(
    kind: Frequency, ends: tuple[tuple[int, int], tuple[int, int]],
) -> None:
    """A swap between two streets costs a crossing at both of their ends."""
    places = {
        0: (0, 0), 1: (0, 600), 2: (-300, -400), 3: (300, -400),
        4: (-300, 1000), 5: (300, 1000),
    }
    lines = {
        0: (0, 1, [(0, 0), (-300, 300), (0, 600)]),
        1: (0, 1, [(0, 0), (300, 300), (0, 600)]),
    } | {node: (node // 4, node, [
        places[node // 4], places[node],
    ]) for node in range(2, 6)}
    both = {'A:1': REGULAR, 'A:2': REGULAR}
    weave = build_weave(
        ground=Ground(
            network=Network(
                nodes={node: Point(place) for node, place in places.items()},
                streets={
                    number: Street(start=start, end=end, line=LineString(line))
                    for number, (start, end, line) in lines.items()
                },
            ),
            chains=(),
            boxes={},
        ),
        kinds={0: both, 1: {'A:1': kind, 'A:2': REGULAR}} | {
            end: {f'A:{place}': REGULAR}
            for pair in ends
            for place, end in enumerate(pair, start=1)
        },
        turns={
            node: {(0, 1): frozenset(both)} | {
                (node, end): frozenset({f'A:{place}'})
                for place, end in enumerate(pair, start=1)
            }
            for node, pair in enumerate(ends)
        },
        by_class=dict.fromkeys(lines, False),
    )
    assert total(weave=order_strands(weave=weave)) == min(
        total(weave=replace(weave, strands={**weave.strands, 0: one, 1: two}))
        for one, two in product(
            permutations(weave.strands[0]), permutations(weave.strands[1]),
        )
    )


@pytest.mark.parametrize(
    ('end', 'forward'),
    [
        ((0, 900), True),
        ((900, 1), True),
        ((900, 0), True),
        ((-900, 0), False),
        ((900, -1), False),
        ((0, -900), False),
    ],
)
def test_order_strands_keeps_reference_order_on_ties(
    make_network: NetworkMaker, end: tuple[float, float], forward: bool,
) -> None:
    """Best class first, then by route, facing the northern end."""
    kinds = {
        'A:4': Frequency.FEW,
        'A:2': REGULAR,
        'A:9': Frequency.FREQUENT,
        'A:1': Frequency.COACH,
        'A:10': REGULAR,
    }
    weave = weave_of(
        network=make_network(nodes={0: (0, 0), 1: end}, streets={0: (0, 1)}),
        walks={route: [[0, 1]] for route in kinds},
        kinds=kinds,
    )
    expected = ['A:9', 'A:10', 'A:2', 'A:4', 'A:1']
    assert names(weave=order_strands(weave=weave), street=0) == (
        expected if forward else expected[::-1]
    )


def shuffled_weaves(
    *, make_network: NetworkMaker, seed: int,
) -> Iterator[Weave]:
    """Weave one town from its tables in two orders.

    Parameters
    ----------
    make_network : NetworkMaker
        Makes the network.
    seed : int
        Seed of the town.

    Yields
    ------
    Weave
        The town as it is, then with its nodes, streets, chains, classes,
        strands and links shuffled.
    """
    random = Random(seed)
    nodes = {
        node: (node % 4 * 400 + random.uniform(-90, 90), node // 4 * 400.0)
        for node in range(16)
    }
    network = make_network(nodes=nodes, streets=dict(enumerate(
        (node, near)
        for node in nodes
        for near in (node + 1, node + 4)
        if near in nodes and (near == node + 4 or near % 4)
    )))
    walks = {}
    for route in range(9):
        walk = [random.choice(list(nodes))]
        for _ in range(7):
            walk.append(network.other(
                street=random.choice(network.at(node=walk[-1])),
                node=walk[-1],
            ))
        walks[f'A:{route}'] = [walk]
    weave = weave_of(network=network, walks=walks)
    yield weave
    kinds = {
        street: {strand.name: strand.kind for strand in strands}
        for street, strands in weave.strands.items()
    }
    turned = own_weave(
        ground=Ground(
            network=Network(
                nodes=dict(mixed(network.nodes.items(), random=random)),
                streets=dict(mixed(network.streets.items(), random=random)),
            ),
            chains=tuple(mixed(weave.ground.chains, random=random)),
            boxes={},
        ),
        kinds={
            street: dict(mixed(routes.items(), random=random))
            for street, routes in mixed(kinds.items(), random=random)
        },
    )
    yield replace(
        turned,
        strands={
            street: tuple(mixed(strands, random=random))
            for street, strands in mixed(
                turned.strands.items(), random=random,
            )
        },
        links={
            node: tuple(mixed(links, random=random))
            for node, links in mixed(turned.links.items(), random=random)
        },
    )


def mixed[T](items: Iterable[T], *, random: Random) -> list[T]:
    """Shuffle some items.

    Parameters
    ----------
    items : Iterable[T]
        The items.
    random : Random
        Where the chance comes from.

    Returns
    -------
    list[T]
        The items in another order.
    """
    found = list(items)
    random.shuffle(found)
    return found


@pytest.mark.parametrize('seed', range(6))
def test_order_strands_same_for_any_input_order(
    make_network: NetworkMaker, seed: int,
) -> None:
    """The order of the tables, strands and links changes nothing."""
    first, second = (
        order_strands(weave=weave)
        for weave in shuffled_weaves(make_network=make_network, seed=seed)
    )
    assert total(weave=first) > 0
    assert list(first.strands.items()) == list(second.strands.items())


@pytest.mark.parametrize('box', [1, 2, 3])
def test_order_strands_prefers_a_crossing_at_a_box(
    make_network: NetworkMaker, box: int,
) -> None:
    """Two routes that have to cross once do so at the box."""
    ordered = order_strands(weave=weave_of(
        network=make_network(
            nodes={
                0: (-400, -400), 9: (400, -400),
                1: (0, 0), 2: (0, 500), 3: (0, 1000),
                4: (-400, 1400), 8: (400, 1400),
            },
            streets={
                0: (0, 1), 1: (9, 1), 2: (1, 2), 3: (3, 2), 4: (3, 4),
                5: (3, 8),
            },
        ),
        walks={'A:1': [[0, 1, 2, 3, 8]], 'A:2': [[9, 1, 2, 3, 4]]},
        boxes=[box],
    ))
    assert {
        node: crossings(weave=ordered, node=node) for node in (1, 2, 3)
    } == {node: int(node == box) for node in (1, 2, 3)}


@pytest.mark.parametrize(('length', 'place'), [(230, 2), (210, 3)])
def test_order_strands_swaps_away_from_a_short_street(
    make_network: NetworkMaker, length: float, place: int,
) -> None:
    """Two routes that have to cross do not swap beside a short street.

    They go over a hilltop at 2, where the reference order turns round.
    """
    ordered = order_strands(weave=weave_of(
        network=make_network(
            nodes={
                0: (-400, -400), 9: (400, -400),
                1: (0, 0), 2: (0, 500), 3: (length, 499),
                4: (length + 400, 900), 8: (length + 400, 100),
            },
            streets={
                0: (0, 1), 1: (9, 1), 2: (1, 2), 3: (2, 3), 4: (3, 4),
                5: (3, 8),
            },
        ),
        walks={'A:1': [[0, 1, 2, 3, 8]], 'A:2': [[9, 1, 2, 3, 4]]},
    ))
    assert {
        node: crossings(weave=ordered, node=node) for node in (1, 2, 3)
    } == {node: int(node == place) for node in (1, 2, 3)}


def test_order_strands_changes_only_the_order(
    make_network: NetworkMaker,
) -> None:
    """Every street keeps its strands, and the rest is as it was."""
    weave = random_weave(make_network=make_network, seed=3, by_class=True)
    ordered = order_strands(weave=weave)
    assert replace(ordered, strands=weave.strands) == weave
    assert list(ordered.strands) == list(weave.strands)
    for street, strands in weave.strands.items():
        assert len(ordered.strands[street]) == len(strands)
        assert set(ordered.strands[street]) == set(strands)


def test_order_strands_street_without_routes(
    make_network: NetworkMaker,
) -> None:
    """A street that no route is on still has no strands."""
    ordered = order_strands(weave=weave_of(
        network=make_network(
            nodes={0: (0, 0), 1: (0, 500)}, streets={0: (0, 1)},
        ),
        walks={},
    ))
    assert ordered.strands == {0: ()}


def test_order_strands_out_of_time(
    make_network: NetworkMaker, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A solver that stops at its limit is an error with a place."""
    monkeypatch.setattr('cfm.order.TIME_LIMIT', 0)
    with pytest.raises(OrderError, match=r'near -?\d+, -?\d+: Time'):
        order_strands(
            weave=random_weave(
                make_network=make_network, seed=1, by_class=False,
            ),
        )


def test_crossings(make_network: NetworkMaker) -> None:
    """Two lines cross at a crossroads, and one does not cross itself."""
    network = make_network(
        nodes={0: (0, 0), 1: (0, 9), 2: (9, 0), 3: (0, -9), 4: (-9, 0)},
        streets={1: (0, 1), 2: (2, 0), 3: (0, 3), 4: (4, 0)},
    )
    for walks, expected in (
        ({'A:1': [[1, 0, 3]], 'A:2': [[2, 0, 4]]}, 1),
        ({'A:1': [[1, 0, 2]], 'A:2': [[3, 0, 4]]}, 0),
        ({'A:1': [[1, 0, 3], [2, 0, 4]]}, 0),
        ({'A:1': [[1, 0, 3], [1, 0, 2]]}, 0),
    ):
        weave = weave_of(network=network, walks=walks)
        assert crossings(weave=weave, node=0) == expected
        assert crossings(weave=weave, node=1) == 0


@pytest.mark.parametrize(('one', 'expected'), [('A:1', 0), ('A:3', 1)])
def test_crossings_of_lines_by_class(
    make_network: NetworkMaker, one: str, expected: int,
) -> None:
    """Lines of one class cross when they do not carry the same routes."""
    weave = build_weave(
        ground=Ground(
            network=make_network(
                nodes={
                    0: (0, 0), 1: (0, 9), 2: (9, 0), 3: (0, -9), 4: (-9, 0),
                },
                streets={1: (0, 1), 2: (0, 2), 3: (0, 3), 4: (0, 4)},
            ),
            chains=(),
            boxes={},
        ),
        kinds={
            street: {(one if street % 2 else 'A:1'): REGULAR, 'A:2': REGULAR}
            for street in range(1, 5)
        },
        turns={0: {
            (1, 3): frozenset({'A:2'}), (2, 4): frozenset({'A:2'}),
        }},
        by_class=dict.fromkeys(range(1, 5), True),
    )
    assert crossings(weave=weave, node=0) == expected


def test_crossings_looks_past_a_bend_at_the_node() -> None:
    """The way a street leaves is taken 90 m along it."""
    network = Network(
        nodes={
            0: Point(0, 0), 1: Point(0, 300), 2: Point(300, 30),
            3: Point(0, -300), 4: Point(-300, 0),
        },
        streets={
            1: Street(start=0, end=1, line=LineString([(0, 0), (0, 300)])),
            2: Street(start=0, end=2, line=LineString(
                [(0, 0), (-30, 30), (300, 30)],
            )),
            3: Street(start=0, end=3, line=LineString([(0, 0), (0, -300)])),
            4: Street(start=0, end=4, line=LineString([(0, 0), (-300, 0)])),
        },
    )
    weave = weave_of(
        network=network, walks={'A:1': [[1, 0, 3]], 'A:2': [[2, 0, 4]]},
    )
    assert crossings(weave=weave, node=0) == 1


@pytest.mark.parametrize(('one', 'two', 'expected'), [
    ('AC', 'BD', True),
    ('CA', 'BD', True),
    ('AB', 'CD', False),
    ('AD', 'BC', False),
    ('AC', 'CD', False),
])
def test_cross(one: str, two: str, expected: bool) -> None:
    """Links cross when their ends take turns round the node."""
    spots = {(1, name): spot for spot, name in enumerate('ABCD')}
    assert cross(
        one=((1, one[0]), (1, one[1])),
        two=((1, two[0]), (1, two[1])),
        spots=spots,
    ) is expected
