"""Tests for the paths between stops."""
from collections.abc import Callable, Sequence
from itertools import pairwise
from pathlib import Path
from typing import Final

import numpy as np
import pytest
from conftest import graph_of_streets
from numpy.typing import NDArray
from shapely import Point

from cfm.router import Chain, Leg, LegCache, best_legs, chain
from cfm.settings import Box, StopSettings, StreetSettings
from cfm.snap import Spot, gateway_spots, spots_at
from cfm.streets import Graph

U_TURN: Final[float] = 300  # metres
AREA: Final[Box] = (-50, -50, 250, 250)
# 7 8 9
# 4 5 6
# 1 2 3
GRID_NODES: Final[dict[int, tuple[float, float]]] = {
    node: ((node - 1) % 3 * 100, (node - 1) // 3 * 100)
    for node in range(1, 10)
}
GRID_STREETS: Final[list[tuple[int, int]]] = [
    (1, 2), (2, 3), (4, 5), (5, 6), (7, 8), (8, 9),
    (1, 4), (4, 7), (5, 2), (5, 8), (3, 6), (6, 9),
]
STREET_PAIRS: Final[list[tuple[str, str]]] = [
    ('0500CCITY321', '0500CCITY495'),
    ('0500CCITY109', '0500CCITY488'),
]

type Route = Callable[..., Chain]


def grid_graph(*, one_way: tuple[int, int], folder: Path) -> Graph:
    """Make the graph of the grid, with streets 100 m long.

    Parameters
    ----------
    one_way : tuple[int, int]
        The one-way street, of `GRID_STREETS`.
    folder : Path
        Where its table goes.

    Returns
    -------
    Graph
        The graph.
    """
    return graph_of_streets(
        nodes=GRID_NODES,
        streets=[(*street, street != one_way) for street in GRID_STREETS],
        area=AREA,
        folder=folder,
    )


def spot_on(
    *, start: int, end: int, offset: float = 50, cost: float = 0,
) -> Spot:
    """Make a spot on a street of the grid.

    Parameters
    ----------
    start, end : int
        Nodes of the street, in the order of travel.
    offset : float
        Metres from ``start``.
    cost : float
        Cost of the spot.

    Returns
    -------
    Spot
        The spot.
    """
    forward = (start, end) in GRID_STREETS
    street = (start, end) if forward else (end, start)
    return Spot(
        step=(GRID_STREETS.index(street), forward), offset=offset, cost=cost,
    )


def nodes_of(*, graph: Graph, leg: Leg | None) -> list[int]:
    """List the nodes that a leg arrives at.

    Parameters
    ----------
    graph : Graph
        The graph.
    leg : Leg | None
        A leg that was found.

    Returns
    -------
    list[int]
        Head of each step.
    """
    assert leg is not None
    return [graph.head(step=step) for step in leg.steps]


@pytest.fixture(scope='module')
def centre_costs(
    centre_graph: Graph, street_settings: StreetSettings,
) -> NDArray[np.float64]:
    """Return the costs of the centre's streets for a local bus.

    Parameters
    ----------
    centre_graph : Graph
        The streets.
    street_settings : StreetSettings
        Street costs.

    Returns
    -------
    NDArray[np.float64]
        Cost per metre.
    """
    return centre_graph.costs(
        settings=street_settings, coach=False, guideway=False,
    )


@pytest.fixture(scope='module')
def route(
    centre_graph: Graph,
    centre_costs: NDArray[np.float64],
    stop_at: Callable[..., tuple[Point, str]],
    stop_settings: StopSettings,
) -> Route:
    """Give a function that routes between stops of the centre.

    Parameters
    ----------
    centre_graph : Graph
        The streets.
    centre_costs : NDArray[np.float64]
        Their costs.
    stop_at : Callable[..., tuple[Point, str]]
        Looks up a stop.
    stop_settings : StopSettings
        How stops are matched.

    Returns
    -------
    Route
        Takes ``stops``, ids in order, and returns the chain.
    """
    def build(*, stops: Sequence[str]) -> Chain:
        """Route between the stops.

        Parameters
        ----------
        stops : Sequence[str]
            Ids in order.

        Returns
        -------
        Chain
            The chain.
        """
        found = chain(
            graph=centre_graph,
            costs=[centre_costs] * (len(stops) - 1),
            places=[
                spots_at(
                    graph=centre_graph,
                    point=point,
                    bearing=bearing,
                    settings=stop_settings,
                )
                for point, bearing in (stop_at(stop=stop) for stop in stops)
            ],
            u_turn=U_TURN,
        )
        assert found is not None
        return found

    return build


@pytest.fixture(scope='module')
def through(route: Route) -> Chain:
    """Return a chain through four stops of the centre.

    Parameters
    ----------
    route : Route
        Routes between stops.

    Returns
    -------
    Chain
        The chain.
    """
    return route(stops=[
        '0500CCITY109', '0500CCITY488', '0500CCITY321', '0500CCITY495',
    ])


def test_best_legs_matches_hand_worked_grid(tmp_path: Path) -> None:
    """The one-way street from 5 to 2 sends the bus round the far block."""
    graph = grid_graph(one_way=(5, 2), folder=tmp_path)
    costs = np.ones(len(GRID_STREETS))
    costs[0] = 2  # the street from 1 to 2
    along, against = best_legs(
        graph=graph,
        costs=costs,
        start=spot_on(start=1, end=2),
        ends=[spot_on(start=5, end=6, offset=40), spot_on(start=6, end=5)],
        u_turn=U_TURN,
    )
    assert along is not None and against is not None
    assert nodes_of(graph=graph, leg=along) == [2, 3, 6, 9, 8, 5, 6]
    assert along.cost == 100 + 500 + 40
    assert nodes_of(graph=graph, leg=against) == [2, 3, 6, 5]
    assert against.cost == 100 + 200 + 50


def test_best_legs_stop_ahead_on_the_same_edge(tmp_path: Path) -> None:
    """The leg is one step and costs the distance between the stops."""
    graph = grid_graph(one_way=(5, 2), folder=tmp_path)
    start = spot_on(start=1, end=2, offset=20)
    assert best_legs(
        graph=graph,
        costs=np.full(len(GRID_STREETS), 2.0),
        start=start,
        ends=[spot_on(start=1, end=2, offset=80)],
        u_turn=U_TURN,
    ) == [Leg(steps=(start.step,), cost=120)]


def test_best_legs_stop_behind_on_a_one_way_edge(tmp_path: Path) -> None:
    """The bus goes round the block and enters the street again."""
    graph = grid_graph(one_way=(1, 2), folder=tmp_path)
    leg, = best_legs(
        graph=graph,
        costs=np.ones(len(GRID_STREETS)),
        start=spot_on(start=1, end=2, offset=80),
        ends=[spot_on(start=1, end=2, offset=20)],
        u_turn=U_TURN,
    )
    assert leg is not None
    assert nodes_of(graph=graph, leg=leg) == [2, 5, 4, 1, 2]
    assert leg.cost == 20 + 300 + 20


@pytest.mark.parametrize(('u_turn', 'nodes', 'cost'), [
    (300, [2, 1], 400),
    (450, [2, 3, 6, 5, 2, 1], 500),
])
def test_best_legs_turning_back_costs_a_u_turn(
    tmp_path: Path, u_turn: float, nodes: list[int], cost: float,
) -> None:
    """A bus turns back only when that is cheaper than going round."""
    graph = grid_graph(one_way=(5, 2), folder=tmp_path)
    leg, = best_legs(
        graph=graph,
        costs=np.ones(len(GRID_STREETS)),
        start=spot_on(start=1, end=2),
        ends=[spot_on(start=2, end=1)],
        u_turn=u_turn,
    )
    assert leg is not None
    assert nodes_of(graph=graph, leg=leg) == nodes
    assert leg.cost == cost


def test_best_legs_unreachable(tmp_path: Path) -> None:
    """An end that no street leads to has no leg, and the others do."""
    graph = graph_of_streets(
        nodes=GRID_NODES,
        streets=[(1, 2, True), (2, 3, False), (7, 8, True)],
        area=AREA,
        folder=tmp_path,
    )
    ends = [
        Spot(step=(row, True), offset=50, cost=0) for row in (2, 1, 0)
    ]
    island, ahead, behind = best_legs(
        graph=graph,
        costs=np.ones(3),
        start=ends[1],
        ends=ends,
        u_turn=U_TURN,
    )
    assert island is None and behind is None
    assert ahead == Leg(steps=((1, True),), cost=0)


def test_chain_uses_contraflow(centre_graph: Graph, route: Route) -> None:
    """A bus goes against a one-way street that is open to buses."""
    found = route(stops=['0500CCITY321', '0500CCITY495'])
    ids = centre_graph.edges['edge_id']
    assert ('43407810:104522-104521', False) in [
        (ids[row], forward) for row, forward in found.legs[0].steps
    ]


def test_chain_uses_bus_gate(centre_graph: Graph, route: Route) -> None:
    """A bus goes through a gate that is closed to cars."""
    found = route(stops=['0500CCITY109', '0500CCITY488'])
    ids = centre_graph.edges['edge_id']
    assert '3986763:14959448-20823653' in [
        ids[row] for row, _ in found.legs[0].steps
    ]


def test_chain_arrives_and_leaves_in_one_direction(through: Chain) -> None:
    """Each leg ends on the step of its stop, and the next starts there."""
    assert len(through.spots) == 4 and len(through.legs) == 3
    assert through.legs[0].steps[0] == through.spots[0].step
    assert through.legs[-1].steps[-1] == through.spots[-1].step
    for (before, after), spot in zip(
        pairwise(through.legs), through.spots[1:-1], strict=True,
    ):
        assert before.steps[-1] == spot.step == after.steps[0]


def test_chain_steps_join_up(centre_graph: Graph, through: Chain) -> None:
    """Each step starts where the one before it arrived."""
    for leg in through.legs:
        assert len(leg.steps) > 1
        for before, after in pairwise(leg.steps):
            assert after in centre_graph.outgoing[
                centre_graph.head(step=before)
            ]


def test_chain_weighs_the_whole_way(tmp_path: Path) -> None:
    """A dearer spot wins when it saves more on the leg."""
    graph = grid_graph(one_way=(5, 2), folder=tmp_path)
    good = spot_on(start=1, end=2, cost=100)
    end = spot_on(start=2, end=3)
    assert chain(
        graph=graph,
        costs=[np.ones(len(GRID_STREETS))],
        places=[[spot_on(start=2, end=1), good], [end]],
        u_turn=U_TURN,
    ) == Chain(
        spots=(good, end),
        legs=(Leg(steps=(good.step, end.step), cost=100),),
    )


def test_chain_uses_the_costs_of_each_leg(tmp_path: Path) -> None:
    """Each leg has its own costs, with and without a cache."""
    graph = grid_graph(one_way=(5, 2), folder=tmp_path)
    here, there = spot_on(start=1, end=2), spot_on(start=2, end=3)
    back = spot_on(start=3, end=2)
    places: list[list[Spot]] = [[here], [there], [back], [there]]
    flat = np.ones(len(GRID_STREETS))
    costs = [flat, flat * 2, flat * 3]
    cache: LegCache = {}
    plain, first, second = (
        chain(
            graph=graph,
            costs=costs,
            places=places,
            u_turn=0,
            cache=store,
        )
        for store in (None, cache, cache)
    )
    assert plain is not None
    assert [leg.cost for leg in plain.legs] == [100, 200, 300]
    assert plain == first == second
    assert set(cache) == {
        (id(cost), start, (end,))
        for cost, (start,), (end,) in zip(costs, places, places[1:])
    }


def test_chain_takes_legs_from_the_cache(tmp_path: Path) -> None:
    """A leg in the cache is not looked for again."""
    graph = grid_graph(one_way=(5, 2), folder=tmp_path)
    start, end = spot_on(start=1, end=2), spot_on(start=2, end=3)
    costs = np.ones(len(GRID_STREETS))
    kept = Leg(steps=(start.step, end.step), cost=7)
    found = chain(
        graph=graph,
        costs=[costs],
        places=[[start], [end]],
        u_turn=U_TURN,
        cache={(id(costs), start, (end,)): [kept]},
    )
    assert found == Chain(spots=(start, end), legs=(kept,))


def test_chain_without_a_way(tmp_path: Path) -> None:
    """There is no chain to a stop that is cut off."""
    graph = graph_of_streets(
        nodes=GRID_NODES,
        streets=[(1, 2, True), (7, 8, True)],
        area=AREA,
        folder=tmp_path,
    )
    assert chain(
        graph=graph,
        costs=[np.ones(2)],
        places=[
            [Spot(step=(row, True), offset=50, cost=0)] for row in (1, 0)
        ],
        u_turn=U_TURN,
    ) is None


def test_chain_needs_a_spot_at_every_place(tmp_path: Path) -> None:
    """There is no chain through a stop with no spot."""
    graph = grid_graph(one_way=(5, 2), folder=tmp_path)
    here = [spot_on(start=1, end=2)]
    assert chain(
        graph=graph,
        costs=[np.ones(len(GRID_STREETS))] * 2,
        places=[here, [], here],
        u_turn=U_TURN,
    ) is None


@pytest.mark.parametrize('inbound', [False, True])
def test_gateway_spots_take_the_way_towards_the_far_stop(
    tmp_path: Path, inbound: bool,
) -> None:
    """The southern gateway is used, though the northern one is nearer."""
    graph = graph_of_streets(
        nodes={1: (0, -100), 2: (0, 0), 3: (0, 100), 4: (0, 200)},
        streets=[(1, 2, True), (2, 3, True), (3, 4, True)],
        area=(-50, -50, 50, 150),
        folder=tmp_path,
    )
    stop = [
        Spot(step=(1, forward), offset=90 if forward else 10, cost=0)
        for forward in (True, False)
    ]
    beyond = gateway_spots(
        graph=graph, far=Point(0, -5000), inbound=inbound,
    )
    found = chain(
        graph=graph,
        costs=[np.ones(3)],
        places=[beyond, stop] if inbound else [stop, beyond],
        u_turn=U_TURN,
    )
    assert found is not None
    assert found.legs[0].steps == (
        ((0, True), (1, True)) if inbound else ((1, False), (0, False))
    )
