"""The order of the lines on each street, with the fewest crossings."""
from collections import defaultdict
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import combinations
from math import atan2, inf
from typing import Final

import networkx as nx
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array

from cfm.bundles import TURN_REACH, End, Strand, Weave
from cfm.frequency import RANK
from cfm.network import Network, Street
from cfm.room import street_headings

AT_BOX: Final[float] = 0.05  # cost of a crossing at a box; 1 elsewhere
BY_SHORT: Final[float] = 0.04  # more, for a swap beside a short street
SHORT: Final[float] = 220  # metres; a street under this is short
UNLIKE: Final[float] = 0.00001  # cost of a pair not in reference order
GAP: Final[float] = 1e-6  # share of the cost that may be left to gain
TIME_LIMIT: Final[float] = 60  # seconds, for each run of the solver

type Link = tuple[End, End]
type Pair = tuple[int, int, int]  # street, and two places on it
type Places = Mapping[int, Mapping[str, int]]  # in reference order
type Row = tuple[tuple[int, int, int], tuple[int, int, int], int]
# three columns, their factors, and the least that they add up to


class OrderError(Exception):
    """The solver finds no order for the lines."""


@dataclass(frozen=True, kw_only=True)
class Costs:
    """What it costs to swap pairs of strands.

    A pair is swapped when it is not in reference order.

    Attributes
    ----------
    alone : defaultdict[tuple[Pair, bool], float]
        Cost when a pair is swapped, or when it is not.
    together : defaultdict[tuple[Pair, Pair, bool], float]
        Cost when both or neither of two pairs are swapped (True), or when
        just one is (False).
    """

    alone: defaultdict[tuple[Pair, bool], float] = field(
        default_factory=lambda: defaultdict(float),
    )
    together: defaultdict[tuple[Pair, Pair, bool], float] = field(
        default_factory=lambda: defaultdict(float),
    )


def order_strands(*, weave: Weave) -> Weave:
    """Put the strands of every street in the order with fewest crossings.

    Parameters
    ----------
    weave : Weave
        The weave. The order of its strands does not matter.

    Returns
    -------
    Weave
        The same weave with its strands in order.

    Raises
    ------
    OrderError
        When the solver finds no order, or not in time.
    """
    streets = weave.ground.network.streets
    lines = {
        street: _reference(strands=strands)
        for street, strands in sorted(weave.strands.items())
    }
    places = {
        street: {strand.name: place for place, strand in enumerate(strands)}
        for street, strands in lines.items()
    }
    costs = _swap_costs(weave=weave, places=places)
    swapped: set[Pair] = set()
    for group in _components(places=places, costs=costs):
        try:
            swapped |= _solve(streets=group, places=places, costs=costs)
        except OrderError as error:
            spot = streets[group[0]].line.interpolate(0.5, normalized=True)
            raise OrderError(
                f'{len(group)} streets with one near {spot.x:.0f}, '
                f'{spot.y:.0f}: {error}',
            ) from error
    return replace(weave, strands={
        street: _placed(
            street=street,
            strands=strands,
            swapped=swapped,
            rises=_rises(street=streets[street]),
        )
        for street, strands in lines.items()
    })


def crossings(*, weave: Weave, node: int) -> int:
    """Count the crossings at a node.

    Parameters
    ----------
    weave : Weave
        The weave.
    node : int
        The node.

    Returns
    -------
    int
        Pairs of links that cross. A line does not cross itself, so two
        links that carry the same routes at all ends do not count.
    """
    routes = ends_round(weave=weave, node=node)
    spots = {end: spot for spot, end in enumerate(routes)}
    found = 0
    for one, two in combinations(weave.links.get(node, ()), 2):
        found += (
            cross(one=one, two=two, spots=spots)
            and len({routes[end] for end in (*one, *two)}) > 1
        )
    return found


def cross(*, one: Link, two: Link, spots: Mapping[End, int]) -> bool:
    """Tell whether two links at a node have to cross.

    Parameters
    ----------
    one, two : tuple[End, End]
        The links.
    spots : Mapping[End, int]
        Place of each strand, clockwise round the node.

    Returns
    -------
    bool
        Whether they do. Links from the same strand never have to.
    """
    low, high = sorted(spots[end] for end in one)
    sides = {low < spots[end] < high for end in two}
    return set(one).isdisjoint(two) and len(sides) == 2


def ends_round(*, weave: Weave, node: int) -> dict[End, tuple[str, ...]]:
    """List the ends of the strands at a node clockwise.

    Parameters
    ----------
    weave : Weave
        The weave.
    node : int
        The node.

    Returns
    -------
    dict[End, tuple[str, ...]]
        The routes of each end.
    """
    streets = weave.ground.network.streets
    return {
        (street, strand.name): strand.routes
        for street in _clockwise(network=weave.ground.network, node=node)
        for strand in weave.strands[street][
            ::1 if streets[street].start == node else -1
        ]
    }


def _clockwise(*, network: Network, node: int) -> list[int]:
    """List the streets at a node clockwise.

    Parameters
    ----------
    network : Network
        The network.
    node : int
        The node.

    Returns
    -------
    list[int]
        The streets. Those that leave the same way are in number order.
    """
    headings = street_headings(
        network=replace(network, streets={
            number: network.streets[number]
            for number in network.at(node=node)
        }),
        reach=TURN_REACH,
    )
    around = headings.get(node, {})
    return sorted(
        around, key=lambda street: (
            -atan2(around[street][1], around[street][0]), street,
        ),
    )


def _rises(*, street: Street) -> bool:
    """Say whether a street ends north of its start, or level and east.

    Parameters
    ----------
    street : Street
        The street.

    Returns
    -------
    bool
        True when it does.
    """
    (west, south), (east, north) = (
        street.line.coords[place][:2] for place in (0, -1)
    )
    return (north, east) > (south, west)


def _reference(*, strands: Collection[Strand]) -> tuple[Strand, ...]:
    """Put the strands of a street in reference order.

    Parameters
    ----------
    strands : Collection[Strand]
        The strands.

    Returns
    -------
    tuple[Strand, ...]
        The strands by class with the best first, and then by name. This
        is from left to right when facing the northern end.
    """
    return tuple(sorted(
        strands, key=lambda strand: (RANK[strand.kind], strand.name),
    ))


def _swap_costs(*, weave: Weave, places: Places) -> Costs:
    """Work out what each swap costs in crossings.

    Parameters
    ----------
    weave : Weave
        The weave.
    places : Places
        Place of each strand of each street.

    Returns
    -------
    Costs
        The costs.
    """
    costs = Costs()
    for node in sorted(weave.links):
        _add_costs(costs=costs, weave=weave, node=node, places=places)
    return costs


def _add_costs(
    *, costs: Costs, weave: Weave, node: int, places: Places,
) -> None:
    """Add what the crossings at a node cost.

    Parameters
    ----------
    costs : Costs
        Where the costs are added.
    weave : Weave
        The weave.
    node : int
        The node.
    places : Places
        Place of each strand of each street.
    """
    streets = weave.ground.network.streets
    around = _clockwise(network=weave.ground.network, node=node)
    outward = {
        street: (streets[street].start == node)
        == _rises(street=streets[street])
        for street in around
    }
    price = AT_BOX if node in weave.ground.boxes else 1
    for one, two in combinations(weave.links[node], 2):
        sides = _shared(one=one, two=two, places=places, outward=outward)
        if len(sides) == 1:
            pair, first = sides[0]
            costs.alone[pair, first == _turns_first(
                around=around, shared=pair[0], one=one, two=two,
            )] += price
        elif sides:
            (pair, first), (other, second) = sides
            costs.together[pair, other, first == second] += price + (
                BY_SHORT if min(
                    streets[pair[0]].line.length,
                    streets[other[0]].line.length,
                ) < SHORT else 0
            )


def _shared(
    *, one: Link, two: Link, places: Places, outward: Mapping[int, bool],
) -> list[tuple[Pair, bool]]:
    """Find the streets that two links are both on.

    Parameters
    ----------
    one, two : Link
        The links.
    places : Places
        Place of each strand of each street.
    outward : Mapping[int, bool]
        Whether each street leaves the node towards its northern end.

    Returns
    -------
    list[tuple[Pair, bool]]
        Their pair of strands on each such street, and whether that pair is
        swapped when the first link comes before the second clockwise round
        the node. There are none when the links share a strand.
    """
    others = dict(two)
    if not set(one).isdisjoint(two):
        return []
    found = []
    for street, name in one:
        if street in others:
            first = places[street][name]
            second = places[street][others[street]]
            found.append((
                (street, min(first, second), max(first, second)),
                outward[street] != (first < second),
            ))
    return found


def _turns_first(
    *, around: Sequence[int], shared: int, one: Link, two: Link,
) -> bool:
    """Say which of two links from one street leaves first clockwise.

    Parameters
    ----------
    around : Sequence[int]
        Streets at the node, clockwise.
    shared : int
        The street that both are on.
    one, two : Link
        The links.

    Returns
    -------
    bool
        True when the first link does, going round from the shared street.
    """
    start = around.index(shared)
    first, second = (
        next(
            (around.index(street) - start) % len(around)
            for street, _ in link
            if street != shared
        )
        for link in (one, two)
    )
    return first < second


def _components(*, places: Places, costs: Costs) -> list[list[int]]:
    """Group the streets that have to be solved together.

    Parameters
    ----------
    places : Places
        Place of each strand of each street.
    costs : Costs
        The costs.

    Returns
    -------
    list[list[int]]
        Groups of streets with two or more strands, all sorted.
    """
    graph: nx.Graph = nx.Graph()
    graph.add_nodes_from(
        street for street, strands in places.items() if len(strands) > 1
    )
    graph.add_edges_from((one[0], two[0]) for one, two, _ in costs.together)
    return sorted(map(sorted, nx.connected_components(graph)))


def _solve(
    *, streets: Sequence[int], places: Places, costs: Costs,
) -> set[Pair]:
    """Choose which pairs to swap on some streets.

    Parameters
    ----------
    streets : Sequence[int]
        The streets.
    places : Places
        Place of each strand of each street.
    costs : Costs
        The costs.

    Returns
    -------
    set[Pair]
        The pairs to swap. Together they give each street an order.
    """
    columns = {
        pair: column
        for column, pair in enumerate(
            (street, one, two)
            for street in streets
            for one, two in combinations(range(len(places[street])), 2)
        )
    }
    links = [
        (columns[one], columns[two], alike, cost)
        for (one, two, alike), cost in sorted(costs.together.items())
        if one in columns
    ]
    prices = np.array([
        UNLIKE + costs.alone.get((pair, True), 0)
        - costs.alone.get((pair, False), 0)
        for pair in columns
    ] + [cost for *_, cost in links])
    rows = [
        row
        for column, (one, two, alike, _) in enumerate(links, len(columns))
        for row in _link_rows(column=column, one=one, two=two, alike=alike)
    ]
    while True:
        swapped = _run(prices=prices, whole=len(columns), rows=rows)
        found = {pair for pair, column in columns.items() if swapped[column]}
        broken = list(_broken_rows(columns=columns, swapped=found))
        if not broken:
            return found
        rows += broken


def _link_rows(
    *, column: int, one: int, two: int, alike: bool,
) -> tuple[Row, Row]:
    """Make a column at least 1 when two pairs are both or neither swapped.

    Parameters
    ----------
    column : int
        The column.
    one, two : int
        Columns of the pairs.
    alike : bool
        False to make it 1 when just one of them is swapped instead.

    Returns
    -------
    tuple[Row, Row]
        The rows.
    """
    places = (column, one, two)
    if alike:
        return (places, (1, 1, 1), 1), (places, (1, -1, -1), -1)
    return (places, (1, 1, -1), 0), (places, (1, -1, 1), 0)


def _run(
    *, prices: NDArray[np.float64], whole: int, rows: Sequence[Row],
) -> list[bool]:
    """Run the solver once.

    Parameters
    ----------
    prices : NDArray[np.float64]
        Cost of each column.
    whole : int
        How many of the columns are pairs. These come first.
    rows : Sequence[Row]
        The rows.

    Returns
    -------
    list[bool]
        Whether each pair is swapped.

    Raises
    ------
    OrderError
        When there is no proven answer in time.
    """
    places = np.array([row[0] for row in rows], dtype=int).reshape(-1, 3)
    factors = np.array([row[1] for row in rows], dtype=float).reshape(-1, 3)
    result = milp(
        prices,
        integrality=(np.arange(len(prices)) < whole).astype(np.int64),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(
            coo_array(
                (
                    factors.ravel(),
                    (np.repeat(np.arange(len(rows)), 3), places.ravel()),
                ),
                shape=(len(rows), len(prices)),
            ).tocsr(),
            [row[2] for row in rows],
            inf,
        ) if rows else (),
        options={'time_limit': TIME_LIMIT, 'mip_rel_gap': GAP},
    )
    if not result.success:
        raise OrderError(result.message)
    return [bool(value > 0.5) for value in result.x[:whole]]


def _broken_rows(
    *, columns: Mapping[Pair, int], swapped: Collection[Pair],
) -> Iterator[Row]:
    """Forbid each three strands that go round in a circle.

    Parameters
    ----------
    columns : Mapping[Pair, int]
        Column of each pair.
    swapped : Collection[Pair]
        The pairs that are swapped.

    Yields
    ------
    Row
        The row for each three that are not in any order.
    """
    for street, one, three in columns:
        for two in range(one + 1, three):
            pairs = (street, one, two), (street, two, three)
            near, far = (pair in swapped for pair in pairs)
            if near == far != ((street, one, three) in swapped):
                places = (
                    columns[pairs[0]],
                    columns[pairs[1]],
                    columns[street, one, three],
                )
                yield (
                    (places, (-1, -1, 1), -1)
                    if near
                    else (places, (1, 1, -1), 0)
                )


def _placed(
    *,
    street: int,
    strands: Sequence[Strand],
    swapped: Collection[Pair],
    rises: bool,
) -> tuple[Strand, ...]:
    """Put the strands of a street in their new order.

    Parameters
    ----------
    street : int
        The street.
    strands : Sequence[Strand]
        Its strands in reference order.
    swapped : Collection[Pair]
        The pairs that are swapped.
    rises : bool
        Whether its northern end is where it ends.

    Returns
    -------
    tuple[Strand, ...]
        The strands from left to right when looking from its start.
    """
    places = range(len(strands))
    order = sorted(places, key=lambda place: sum(
        (street, place, other) in swapped
        if other > place
        else (street, other, place) not in swapped
        for other in places
        if other != place
    ))
    return tuple(strands[place] for place in order[::1 if rises else -1])
