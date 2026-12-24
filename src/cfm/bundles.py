"""The lines side by side on each street, and which go on at a junction."""
from collections import defaultdict
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import groupby, pairwise
from math import sqrt
from operator import itemgetter
from typing import Final

import networkx as nx

from cfm.corrections import Area
from cfm.draft import Line
from cfm.frequency import RANK, Frequency
from cfm.network import Network, StreetChain
from cfm.room import Ground, street_headings
from cfm.settings import LineSettings

TURN_REACH: Final[float] = 90  # metres from a node, to find the heading
SAME_WAY: Final[float] = 0.5  # cosine of the angle between two such streets
LONGEST: Final[float] = 1500  # metres; a longer street costs no more
SPARE: Final[float] = 0.3  # mm; added to the room left when by class
AREA_STREET: Final[float] = 600  # metres; a longer street is in no area
UNIT: Final[int] = 1000  # whole numbers in the cut for a cost of 1
OWN: Final[str] = 'own'  # side of the cut with a line per route
BY_CLASS: Final[str] = 'by class'  # side of the cut with a line per class

type End = tuple[int, str]  # street and name of a strand
type Kinds = Mapping[int, Mapping[str, Frequency]]  # by street and route
type Pair = tuple[int, int]  # two streets, the smaller first
type Turn = tuple[int, Pair, str]  # node, its two streets, and a route
type Turns = Mapping[int, Mapping[Pair, frozenset[str]]]


@dataclass(frozen=True, kw_only=True)
class Strand:
    """One line on one street.

    Attributes
    ----------
    name : str
        The route, or the class when it carries several.
    kind : Frequency
        Its class.
    routes : tuple[str, ...]
        The routes it carries, sorted.
    """

    name: str
    kind: Frequency
    routes: tuple[str, ...]


@dataclass(frozen=True, kw_only=True)
class Weave:
    """The lines of one view, and how they go on at the junctions.

    Attributes
    ----------
    ground : Ground
        What the lines are laid on.
    strands : Mapping[int, tuple[Strand, ...]]
        Strands of each street, from left to right when looking from its
        start. A street that no route is on has none.
    links : Mapping[int, tuple[tuple[End, End], ...]]
        Strands that go on into each other, by node. The street with the
        smaller number is first.
    """

    ground: Ground
    strands: Mapping[int, tuple[Strand, ...]]
    links: Mapping[int, tuple[tuple[End, End], ...]]


def own_strands(*, kinds: Mapping[str, Frequency]) -> tuple[Strand, ...]:
    """Give each route a line.

    Parameters
    ----------
    kinds : Mapping[str, Frequency]
        Class of each route.

    Returns
    -------
    tuple[Strand, ...]
        One strand per route, by class with the best first, then by route.
    """
    return tuple(
        Strand(name=route, kind=kinds[route], routes=(route,))
        for route in sorted(
            kinds, key=lambda route: (RANK[kinds[route]], route),
        )
    )


def class_strands(*, kinds: Mapping[str, Frequency]) -> tuple[Strand, ...]:
    """Give each class a line.

    Parameters
    ----------
    kinds : Mapping[str, Frequency]
        Class of each route.

    Returns
    -------
    tuple[Strand, ...]
        One strand per class, best first. One with a single route has the
        name of the route.
    """
    groups: defaultdict[Frequency, list[str]] = defaultdict(list)
    for route in sorted(kinds):
        groups[kinds[route]].append(route)
    return tuple(
        Strand(
            name=routes[0] if len(routes) == 1 else kind.value,
            kind=kind,
            routes=tuple(routes),
        )
        for kind, routes in sorted(
            groups.items(), key=lambda group: RANK[group[0]],
        )
    )


def bundle_width(
    *, strands: Sequence[Strand], settings: LineSettings,
) -> float:
    """Measure the lines of a street side by side.

    Parameters
    ----------
    strands : Sequence[Strand]
        The strands.
    settings : LineSettings
        Width of each class, and the gap between lines.

    Returns
    -------
    float
        The width in mm, to a millionth. It is 0 without strands.
    """
    lines = sum(settings.widths[strand.kind] for strand in strands)
    return round(lines + settings.gap * max(len(strands) - 1, 0), 6)


def route_turns(
    *, ground: Ground, routes: Mapping[str, str], kinds: Kinds,
) -> dict[int, dict[Pair, frozenset[str]]]:
    """Find which routes go from one street to another at each node.

    Parameters
    ----------
    ground : Ground
        The ground.
    routes : Mapping[str, str]
        Route of each pattern.
    kinds : Kinds
        Class of each route on each street.

    Returns
    -------
    dict[int, dict[Pair, frozenset[str]]]
        Routes by node and pair of streets, all sorted. A route also joins
        its two streets where no bus turns: where each of two ends there,
        or where one does and the straightest other leaves another way.
    """
    turns = {
        (node, pair, routes[chain.pattern_id])
        for chain in ground.chains
        for node, pair in _chain_turns(network=ground.network, chain=chain)
        if all(
            routes[chain.pattern_id] in kinds.get(street, {})
            for street in pair
        )
    }
    turns.update(
        _loose_turns(network=ground.network, kinds=kinds, turns=turns),
    )
    found: dict[int, dict[Pair, frozenset[str]]] = {}
    for (node, pair), group in groupby(sorted(turns), key=itemgetter(0, 1)):
        found.setdefault(node, {})[pair] = frozenset(
            route for *_, route in group
        )
    return found


def _chain_turns(
    *, network: Network, chain: StreetChain,
) -> Iterator[tuple[int, Pair]]:
    """List where a chain goes from one street to another.

    Parameters
    ----------
    network : Network
        The network.
    chain : StreetChain
        The chain.

    Yields
    ------
    tuple[int, Pair]
        The node, and the two streets with the smaller first.
    """
    for before, after in pairwise(chain.visits):
        if before.street != after.street:
            street = network.streets[before.street]
            yield (
                street.end if before.forward else street.start,
                _pair(one=before.street, two=after.street),
            )


def _pair(*, one: int, two: int) -> Pair:
    """Put two streets in order.

    Parameters
    ----------
    one, two : int
        The streets.

    Returns
    -------
    Pair
        The smaller first.
    """
    return min(one, two), max(one, two)


def _loose_turns(
    *, network: Network, kinds: Kinds, turns: Collection[Turn],
) -> list[Turn]:
    """Join a route's streets at the nodes where no bus turns off them.

    Parameters
    ----------
    network : Network
        The network.
    kinds : Kinds
        Class of each route on each street.
    turns : Collection[Turn]
        The turns that buses make.

    Returns
    -------
    list[Turn]
        The new turns.
    """
    turned = {
        (node, street, route)
        for node, pair, route in turns
        for street in pair
    }
    found = []
    for node, headings in street_headings(
        network=network, reach=TURN_REACH,
    ).items():
        for route, streets in _route_streets(
            streets=headings, kinds=kinds,
        ).items():
            pair = _loose_pair(
                headings={street: headings[street] for street in streets},
                loose=[
                    street
                    for street in streets
                    if (node, street, route) not in turned
                ],
            )
            if pair:
                found.append((node, pair, route))
    return found


def _route_streets(
    *, streets: Collection[int], kinds: Kinds,
) -> dict[str, list[int]]:
    """List the streets of each route.

    Parameters
    ----------
    streets : Collection[int]
        The streets to look at.
    kinds : Kinds
        Class of each route on each street.

    Returns
    -------
    dict[str, list[int]]
        Streets by route, sorted.
    """
    found: defaultdict[str, list[int]] = defaultdict(list)
    for street in sorted(streets):
        for route in kinds.get(street, {}):
            found[route].append(street)
    return found


def _loose_pair(
    *, headings: Mapping[int, Line], loose: Sequence[int],
) -> Pair | None:
    """Choose the two streets of a route to join at a node.

    Parameters
    ----------
    headings : Mapping[int, Line]
        Which way each street of the route leaves the node.
    loose : Sequence[int]
        Those that no bus turns off.

    Returns
    -------
    Pair | None
        The two that are loose, or the one that is and the straightest
        other. None when there is no such pair, or when that other leaves
        almost the same way.
    """
    if len(loose) == 2:
        return _pair(one=loose[0], two=loose[1])
    if len(loose) != 1 or len(headings) < 2:
        return None
    cosines = {
        street: float(heading @ headings[loose[0]])
        for street, heading in headings.items()
        if street != loose[0]
    }
    other = min(cosines, key=cosines.__getitem__)
    if cosines[other] >= SAME_WAY:
        return None
    return _pair(one=loose[0], two=other)


def choose_modes(
    *, ground: Ground, kinds: Kinds, turns: Turns, settings: LineSettings,
) -> dict[int, bool]:
    """Choose between a line per route and a line per class on each street.

    Parameters
    ----------
    ground : Ground
        The ground.
    kinds : Kinds
        Class of each route on each street.
    turns : Turns
        Routes that go from one street to another, from `route_turns`.
    settings : LineSettings
        The widths, the limits and the cost of a change.

    Returns
    -------
    dict[int, bool]
        True for each street with a line per class. All streets are chosen
        together for the lowest cost, with as few by class as that allows.
    """
    graph: nx.DiGraph = nx.DiGraph()
    graph.add_nodes_from((OWN, BY_CLASS))
    for number, street in sorted(ground.network.streets.items()):
        strands = own_strands(kinds=kinds.get(number, {}))
        width = bundle_width(strands=strands, settings=settings)
        length = min(street.line.length, LONGEST)
        if width > settings.hard:
            graph.add_edge(number, BY_CLASS)
        elif width > settings.cap:
            graph.add_edge(number, BY_CLASS, capacity=_units(
                cost=(width - settings.cap) * length,
            ))
        elif len(strands) > 1:
            graph.add_edge(OWN, number, capacity=_units(
                cost=(settings.cap - width + SPARE) * length,
            ))
        else:
            graph.add_edge(OWN, number)
    for (one, two), cost in _change_costs(turns=turns, flip=settings.flip):
        graph.add_edge(one, two, capacity=cost)
        graph.add_edge(two, one, capacity=cost)
    _, (_, merged) = nx.minimum_cut(graph, OWN, BY_CLASS)
    return {
        number: number in merged for number in sorted(ground.network.streets)
    }


def _units(*, cost: float) -> int:
    """Turn a cost into a whole number, so that equal costs stay equal.

    Parameters
    ----------
    cost : float
        The cost in mm times metres.

    Returns
    -------
    int
        The cost in the units of the cut.
    """
    return round(cost * UNIT)


def _change_costs(
    *, turns: Turns, flip: float,
) -> list[tuple[Pair, int]]:
    """Work out what it costs when two streets are not drawn the same way.

    Parameters
    ----------
    turns : Turns
        Routes that go from one street to another.
    flip : float
        Cost of the change for one route.

    Returns
    -------
    list[tuple[Pair, int]]
        Pairs of streets, sorted, and their cost in the units of the cut.
    """
    costs: defaultdict[Pair, int] = defaultdict(int)
    for pairs in turns.values():
        for pair, names in pairs.items():
            costs[pair] += _units(cost=flip * sqrt(len(names)))
    return sorted(costs.items())


def area_modes(
    *, network: Network, areas: Sequence[Area],
) -> dict[int, bool]:
    """Choose a line per class for the streets inside some areas.

    Parameters
    ----------
    network : Network
        The network.
    areas : Sequence[Area]
        The areas of the view.

    Returns
    -------
    dict[int, bool]
        True for each short street with its middle in an area.
    """
    return {
        number: street.line.length < AREA_STREET and any(
            street.line.interpolate(0.5, normalized=True).distance(
                area.centre,
            ) <= area.radius
            for area in areas
        )
        for number, street in sorted(network.streets.items())
    }


def build_weave(
    *,
    ground: Ground,
    kinds: Kinds,
    turns: Turns,
    by_class: Mapping[int, bool],
) -> Weave:
    """Give every street its lines and link them at the junctions.

    Parameters
    ----------
    ground : Ground
        The ground.
    kinds : Kinds
        Class of each route on each street.
    turns : Turns
        Routes that go from one street to another, from `route_turns`.
    by_class : Mapping[int, bool]
        Whether each street has a line per class.

    Returns
    -------
    Weave
        The strands, best class first on every street, and a link for each
        two strands with a route that goes from one to the other.
    """
    strands = {
        number: (class_strands if by_class[number] else own_strands)(
            kinds=kinds.get(number, {}),
        )
        for number in sorted(ground.network.streets)
    }
    return Weave(
        ground=ground,
        strands=strands,
        links={
            node: tuple(
                ((one, left.name), (two, right.name))
                for (one, two), names in sorted(pairs.items())
                for left in strands[one]
                for right in strands[two]
                if names.intersection(left.routes).intersection(right.routes)
            )
            for node, pairs in sorted(turns.items())
        },
    )
