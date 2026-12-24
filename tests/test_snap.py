"""Tests for matching stops to streets."""
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from typing import Final

import pytest
from conftest import graph_of_streets
from shapely import Point

from cfm.settings import Box, StopSettings
from cfm.snap import Spot, gateway_spots, spots_at, via_spots
from cfm.streets import Graph

REGENT: Final[str] = '44366388:2350926006-20922153'
AREA: Final[Box] = (-50, -50, 50, 150)
ROAD: Final[dict[int, tuple[float, float]]] = {
    1: (0, -100), 2: (0, 0), 3: (0, 100), 4: (0, 200),
}

type Named = tuple[str, bool]


@pytest.fixture
def road(tmp_path: Path) -> Graph:
    """Return a road that runs north through the area and out both ends.

    Parameters
    ----------
    tmp_path : Path
        Where its table goes.

    Returns
    -------
    Graph
        Its graph.
    """
    return graph_of_streets(
        nodes=ROAD,
        streets=[(1, 2, True), (2, 3, True), (3, 4, True)],
        area=AREA,
        folder=tmp_path,
    )


def named(*, graph: Graph, spot: Spot) -> Named:
    """Name the edge and direction of a spot.

    Parameters
    ----------
    graph : Graph
        The graph.
    spot : Spot
        The spot.

    Returns
    -------
    Named
        Edge id, and whether travel is along the edge.
    """
    row, forward = spot.step
    return graph.edges['edge_id'][row], forward


@pytest.mark.parametrize(('stop', 'expected'), [
    ('0500CCITY320', (REGENT, True)),
    ('0500CCITY321', (REGENT, False)),
])
def test_spots_at_opposite_kerbs(
    centre_graph: Graph,
    stop_at: Callable[..., tuple[Point, str]],
    stop_settings: StopSettings,
    stop: str,
    expected: Named,
) -> None:
    """Stops that face each other get opposite ways, bearing or not."""
    point, bearing = stop_at(stop=stop)
    assert bearing
    for given in (bearing, ''):
        spots = spots_at(
            graph=centre_graph,
            point=point,
            bearing=given,
            settings=stop_settings,
        )
        assert named(graph=centre_graph, spot=spots[0]) == expected


@pytest.mark.parametrize(('stop', 'expected', 'ignored'), [
    pytest.param(
        (Point(546002.0, 258587.0), 'NE'),
        ('54624698:687657962-687658021', True),
        'wrong_bearing',
        id='0500CCITY372 Grafton Centre',
    ),
    pytest.param(
        (Point(545684.0, 258063.0), 'SW'),
        ('52614856:20823589-20823590', False),
        'wrong_side',
        id='0500CCITY371 Gonville Place',
    ),
])
def test_spots_at_needs_bearing_and_kerb(
    centre_graph: Graph,
    stop_settings: StopSettings,
    stop: tuple[Point, str],
    expected: Named,
    ignored: str,
) -> None:
    """The answer differs when the bearing or the kerb side is ignored."""
    point, bearing = stop
    without = StopSettings(**{**asdict(stop_settings), ignored: 0})
    best, other = (
        named(
            graph=centre_graph,
            spot=spots_at(
                graph=centre_graph,
                point=point,
                bearing=bearing,
                settings=settings,
            )[0],
        )
        for settings in (stop_settings, without)
    )
    assert best == expected
    assert other != expected


def test_spots_at_one_way_street_has_no_backward_spot(
    centre_graph: Graph, stop_settings: StopSettings,
) -> None:
    """A one-way street gives a spot along it only."""
    edges = centre_graph.edges
    one_way = edges[edges['forward'] & ~edges['backward']]
    row = one_way.length.idxmax()
    spots = spots_at(
        graph=centre_graph,
        point=one_way.geometry[row].interpolate(0.5, normalized=True),
        bearing='',
        settings=stop_settings,
    )
    assert [spot.step for spot in spots if spot.step[0] == row] == [
        (row, True),
    ]


def test_spots_at_nothing_near(
    centre_graph: Graph, stop_settings: StopSettings,
) -> None:
    """A stop far from every street has no spot."""
    assert not spots_at(
        graph=centre_graph,
        point=Point(0, 0),
        bearing='N',
        settings=stop_settings,
    )


@pytest.mark.parametrize(('point', 'bearing', 'expected'), [
    ((-5, 30), 'N', [((1, True), 30, 20), ((1, False), 70, 110)]),
    ((-5, 30), '', [((1, True), 30, 20), ((1, False), 70, 50)]),
    ((-5, 30), 'E', [((1, True), 30, 20), ((1, False), 70, 50)]),
    ((5, 30), 'N', [((1, True), 30, 50), ((1, False), 70, 80)]),
    ((0.5, 30), '', [((1, False), 70, 2), ((1, True), 30, 2)]),
    ((-149, 30), '', [((1, True), 30, 596), ((1, False), 70, 626)]),
    ((-151, 30), '', []),
])
def test_spots_at_costs(
    tmp_path: Path,
    stop_settings: StopSettings,
    point: tuple[float, float],
    bearing: str,
    expected: list[tuple[tuple[int, bool], float, float]],
) -> None:
    """Distance, kerb side and bearing each add their cost."""
    graph = graph_of_streets(
        nodes={1: (0, -900), 2: (0, -800), 3: (0, 0), 4: (0, 100)},
        streets=[(1, 2, True), (3, 4, True)],
        area=AREA,
        folder=tmp_path,
    )
    assert spots_at(
        graph=graph,
        point=Point(point),
        bearing=bearing,
        settings=stop_settings,
    ) == [
        Spot(step=step, offset=offset, cost=cost)
        for step, offset, cost in expected
    ]


@pytest.mark.parametrize(('kerb', 'cost'), [(4, 50), (6, 20)])
def test_spots_at_kerb_setting(
    road: Graph, stop_settings: StopSettings, kerb: float, cost: float,
) -> None:
    """A stop closer to the street than the setting has no wrong side."""
    spots = spots_at(
        graph=road,
        point=Point(5, 50),
        bearing='',
        settings=replace(stop_settings, kerb=kerb),
    )
    assert {spot.step: spot.cost for spot in spots}[(1, True)] == cost


def test_spots_keeps_the_cheapest(
    road: Graph, stop_settings: StopSettings,
) -> None:
    """No more spots than the setting, the cheapest of them."""
    few = replace(stop_settings, spots=1)
    point = Point(-5, 90)
    assert [
        spot.step
        for spot in spots_at(
            graph=road, point=point, bearing='N', settings=few,
        )
    ] == [(1, True)]
    assert len(via_spots(graph=road, point=point, settings=few)) == 1


def test_via_spots_cost_both_directions_the_same(
    road: Graph, stop_settings: StopSettings,
) -> None:
    """The side of the road does not matter to a via point."""
    assert via_spots(
        graph=road, point=Point(5, 50), settings=stop_settings,
    ) == [
        Spot(step=(1, False), offset=50, cost=20),
        Spot(step=(1, True), offset=50, cost=20),
    ]


@pytest.mark.parametrize(('inbound', 'expected'), [
    (False, [((0, False), 100, 900), ((2, True), 100, 1200)]),
    (True, [((0, True), 0, 900), ((2, False), 0, 1200)]),
])
def test_gateway_spots(
    road: Graph,
    inbound: bool,
    expected: list[tuple[tuple[int, bool], float, float]],
) -> None:
    """A spot is where the road meets the gateway, facing the right way."""
    assert gateway_spots(
        graph=road, far=Point(0, -1000), inbound=inbound,
    ) == [
        Spot(step=step, offset=offset, cost=cost)
        for step, offset, cost in expected
    ]


def test_gateway_spots_only_where_a_bus_can_cross(tmp_path: Path) -> None:
    """One-way roads and roads wholly outside are left out."""
    graph = graph_of_streets(
        nodes={**ROAD, 5: (0, 300)},
        streets=[(1, 2, False), (2, 3, True), (3, 4, True), (4, 5, True)],
        area=AREA,
        folder=tmp_path,
    )
    outbound = gateway_spots(graph=graph, far=Point(0, 0), inbound=False)
    assert [spot.step for spot in outbound] == [(2, True)]
    inbound = gateway_spots(graph=graph, far=Point(0, 0), inbound=True)
    assert [spot.step for spot in inbound] == [(0, True), (2, False)]
