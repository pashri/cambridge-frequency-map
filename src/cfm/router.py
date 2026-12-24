"""Cheapest paths along the streets, from stop to stop."""
import math
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from heapq import heapify, heappop, heappush
from itertools import pairwise
from typing import Final

import numpy as np
from numpy.typing import NDArray

from cfm.snap import Spot
from cfm.streets import Graph, Step

NOWHERE: Final[Step] = (-1, True)  # comes before the first step entered


@dataclass(frozen=True, kw_only=True)
class Leg:
    """A path from one spot to the next.

    Attributes
    ----------
    steps : tuple[Step, ...]
        Edges in order, from the step of the first spot to the step of the
        last.
    cost : float
        Cost of the travel, without the costs of the spots.
    """

    steps: tuple[Step, ...]
    cost: float


@dataclass(frozen=True, kw_only=True)
class Chain:
    """A path through a list of places.

    Attributes
    ----------
    spots : tuple[Spot, ...]
        The spot used at each place.
    legs : tuple[Leg, ...]
        The path between each pair of spots.
    """

    spots: tuple[Spot, ...]
    legs: tuple[Leg, ...]


# id of the cost array, start, ends. An id is only unique while its array
# is alive.
type LegCache = dict[tuple[int, Spot, tuple[Spot, ...]], list[Leg | None]]
type Entries = dict[Step, tuple[float, Step]]  # cost to enter, step before


def best_legs(
    *,
    graph: Graph,
    costs: NDArray[np.float64],
    start: Spot,
    ends: Sequence[Spot],
    u_turn: float,
) -> list[Leg | None]:
    """Find the cheapest path from one spot to each of several.

    Parameters
    ----------
    graph : Graph
        The streets.
    costs : NDArray[np.float64]
        Cost per metre of each edge, above zero.
    start : Spot
        Where the paths start.
    ends : Sequence[Spot]
        Where they end.
    u_turn : float
        Cost of turning back along the edge just used.

    Returns
    -------
    list[Leg | None]
        One leg per end, or None where there is no way.
    """
    entries = _search(
        graph=graph,
        costs=costs,
        start=start,
        wanted={
            end.step for end in ends if not _is_ahead(start=start, end=end)
        },
        u_turn=u_turn,
    )
    return [
        _leg(
            entries=entries,
            start=start,
            end=end,
            rate=costs.item(end.step[0]),
        )
        for end in ends
    ]


def chain(
    *,
    graph: Graph,
    costs: Sequence[NDArray[np.float64]],
    places: Sequence[Sequence[Spot]],
    u_turn: float,
    cache: LegCache | None = None,
) -> Chain | None:
    """Find the cheapest path through a list of places.

    Parameters
    ----------
    graph : Graph
        The streets.
    costs : Sequence[NDArray[np.float64]]
        Cost per metre of each edge, one array per leg.
    places : Sequence[Sequence[Spot]]
        The spots that can be used at each place, for at least one place.
    u_turn : float
        Cost of turning back along the edge just used.
    cache : LegCache | None
        Legs already found with this graph and ``u_turn``. New ones are
        added. Keep every cost array alive as long as the cache.

    Returns
    -------
    Chain | None
        The chain, or None when there is no way through. A bus leaves each
        place in the direction it arrived.
    """
    if not all(places):
        return None
    cache = {} if cache is None else cache
    totals = [spot.cost for spot in places[0]]
    arrivals: list[list[tuple[int, Leg | None]]] = []
    for (starts, ends), rates in zip(pairwise(places), costs, strict=True):
        keys = [(id(rates), start, tuple(ends)) for start in starts]
        for key in keys:
            if key not in cache:
                cache[key] = best_legs(
                    graph=graph,
                    costs=rates,
                    start=key[1],
                    ends=key[2],
                    u_turn=u_turn,
                )
        totals, arrival = _arrive(
            totals=totals, table=[cache[key] for key in keys], ends=ends,
        )
        arrivals.append(arrival)
    if min(totals) == math.inf:
        return None
    return _follow(
        places=places, arrivals=arrivals, last=totals.index(min(totals)),
    )


def _is_ahead(*, start: Spot, end: Spot) -> bool:
    """Decide if a bus reaches a spot without leaving its edge.

    Parameters
    ----------
    start : Spot
        Where the bus is.
    end : Spot
        The other spot.

    Returns
    -------
    bool
        True when the end is on the same step and not behind.
    """
    return end.step == start.step and end.offset >= start.offset


def _leg(
    *, entries: Entries, start: Spot, end: Spot, rate: float,
) -> Leg | None:
    """Make the leg to one end.

    Parameters
    ----------
    entries : Entries
        The steps entered in a search from the start.
    start : Spot
        Where the leg starts.
    end : Spot
        Where it ends.
    rate : float
        Cost per metre of the edge it ends on.

    Returns
    -------
    Leg | None
        The leg, or None where there is no way.
    """
    if _is_ahead(start=start, end=end):
        return Leg(
            steps=(start.step,), cost=(end.offset - start.offset) * rate,
        )
    if end.step not in entries:
        return None
    return Leg(
        steps=(start.step, *_trace(entries=entries, last=end.step)),
        cost=entries[end.step][0] + end.offset * rate,
    )


def _search(
    *,
    graph: Graph,
    costs: NDArray[np.float64],
    start: Spot,
    wanted: Collection[Step],
    u_turn: float,
) -> Entries:
    """Spread out from a spot until every wanted step is entered.

    Parameters
    ----------
    graph : Graph
        The streets.
    costs : NDArray[np.float64]
        Cost per metre of each edge.
    start : Spot
        Where to start.
    wanted : Collection[Step]
        Steps to enter.
    u_turn : float
        Cost of turning back along the edge just used.

    Returns
    -------
    Entries
        The least cost to reach the beginning of each step entered. A
        wanted step that is not there cannot be reached.
    """
    weights = graph.lengths * costs
    left = set(wanted)
    entries: Entries = {}
    row = start.step[0]
    cost = weights.item(row) - start.offset * costs.item(row)
    queue = [
        (cost + turn, step, NOWHERE)
        for step, turn in _onward(graph=graph, step=start.step, u_turn=u_turn)
    ]
    heapify(queue)
    while queue and left:
        cost, step, before = heappop(queue)
        if step in entries:
            continue
        entries[step] = cost, before
        left.discard(step)
        cost += weights.item(step[0])
        for after, turn in _onward(graph=graph, step=step, u_turn=u_turn):
            if after not in entries:
                heappush(queue, (cost + turn, after, step))
    return entries


def _onward(
    *, graph: Graph, step: Step, u_turn: float,
) -> list[tuple[Step, float]]:
    """List the steps that can follow a step.

    Parameters
    ----------
    graph : Graph
        The streets.
    step : Step
        The step.
    u_turn : float
        Cost of turning back along the edge just used.

    Returns
    -------
    list[tuple[Step, float]]
        Each step with the cost of turning into it.
    """
    back = step[0], not step[1]
    return [
        (after, u_turn if after == back else 0)
        for after in graph.outgoing[graph.head(step=step)]
    ]


def _trace(*, entries: Entries, last: Step) -> list[Step]:
    """List the steps that lead to a step.

    Parameters
    ----------
    entries : Entries
        The steps entered.
    last : Step
        One of them.

    Returns
    -------
    list[Step]
        The steps in order, without the one the search started on.
    """
    steps = []
    while last != NOWHERE:
        steps.append(last)
        last = entries[last][1]
    return steps[::-1]


def _arrive(
    *,
    totals: Sequence[float],
    table: Sequence[Sequence[Leg | None]],
    ends: Sequence[Spot],
) -> tuple[list[float], list[tuple[int, Leg | None]]]:
    """Find the cheapest way to reach each spot of a place.

    Parameters
    ----------
    totals : Sequence[float]
        Least cost to reach each spot of the place before.
    table : Sequence[Sequence[Leg | None]]
        Legs from each of those spots to each spot of this place.
    ends : Sequence[Spot]
        Spots of this place.

    Returns
    -------
    tuple[list[float], list[tuple[int, Leg | None]]]
        Least cost to reach each spot, infinite when there is no way, and
        the position of the spot before with the leg from it.
    """
    costs: list[float] = []
    arrivals: list[tuple[int, Leg | None]] = []
    for place, end in enumerate(ends):
        legs = [row[place] for row in table]
        ways = [
            math.inf if leg is None else total + leg.cost
            for total, leg in zip(totals, legs)
        ]
        best = ways.index(min(ways))
        costs.append(ways[best] + end.cost)
        arrivals.append((best, legs[best]))
    return costs, arrivals


def _follow(
    *,
    places: Sequence[Sequence[Spot]],
    arrivals: Sequence[Sequence[tuple[int, Leg | None]]],
    last: int,
) -> Chain:
    """Walk back from the last spot of the cheapest chain.

    Parameters
    ----------
    places : Sequence[Sequence[Spot]]
        The spots of each place.
    arrivals : Sequence[Sequence[tuple[int, Leg | None]]]
        How each spot of each place but the first was reached.
    last : int
        Position of the last spot.

    Returns
    -------
    Chain
        The chain.
    """
    spots = [places[-1][last]]
    legs: list[Leg] = []
    for starts, arrival in zip(reversed(places[:-1]), reversed(arrivals)):
        last, leg = arrival[last]
        assert leg is not None
        legs.append(leg)
        spots.append(starts[last])
    return Chain(spots=tuple(reversed(spots)), legs=tuple(reversed(legs)))
