"""Tests for the network of junctions and streets."""
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Final

import geopandas as gpd
import pandas as pd
import pytest
from shapely import LineString

from cfm.network import (
    Network,
    Piece,
    StreetChain,
    Visit,
    chain_table,
    chains_from,
    load_network,
    route_pieces,
    save_network,
)
from cfm.osm import GRID
from cfm.settings import Box

AREA: Final[Box] = (-100, -100, 700, 100)
# Two streets end to end along y = 0. The second runs from east to west.
EDGES: Final[dict[str, LineString]] = {
    'near': LineString([(0, 0), (400, 0)]),
    'far': LineString([(1000, 0), (400, 0)]),
}
CHAINS: Final[list[StreetChain]] = [
    StreetChain(
        pattern_id='P2',
        run=0,
        piece=1,
        visits=(
            Visit(street=1, forward=True, begin=12.5, end=112.5),
            Visit(street=1, forward=False, begin=112.5, end=212.5),
        ),
    ),
    StreetChain(
        pattern_id='P1',
        run=2,
        piece=0,
        visits=(Visit(street=0, forward=False, begin=0, end=100),),
    ),
]


@pytest.fixture
def corner(make_network: Callable[..., Network]) -> Network:
    """Return three nodes joined by two streets.

    Parameters
    ----------
    make_network : Callable[..., Network]
        Joins nodes with streets.

    Returns
    -------
    Network
        The network. Its streets are not in order.
    """
    return make_network(
        nodes={0: (0, 100), 1: (0, 0), 2: (100, 0)},
        streets={1: (1, 2), 0: (0, 1)},
    )


def pieces_of(
    *,
    steps: Sequence[tuple[str, bool]],
    first: float,
    last: float,
    area: Box = AREA,
) -> list[Piece]:
    """Cut one run on the test streets to an area.

    Parameters
    ----------
    steps : Sequence[tuple[str, bool]]
        Edge and forward, in order of travel.
    first : float
        Metres along the first edge, as travelled, where the run starts.
    last : float
        Metres along the last edge, as travelled, where the run ends.
    area : Box
        The area.

    Returns
    -------
    list[Piece]
        The pieces.
    """
    edges, forwards = zip(*steps, strict=True)
    return route_pieces(
        steps=pd.DataFrame({
            'pattern_id': 'P1',
            'run': 0,
            'leg': 0,
            'seq': range(len(steps)),
            'edge_id': edges,
            'forward': forwards,
        }),
        calls=pd.DataFrame({
            'pattern_id': 'P1',
            'run': 0,
            'seq': [0, 1],
            'offset': [first, last],
        }),
        streets=gpd.GeoDataFrame(
            {'edge_id': list(EDGES)}, geometry=list(EDGES.values()), crs=GRID,
        ),
        area=area,
    )


def test_network_at_is_sorted(corner: Network) -> None:
    """The streets at a node come in the order of their numbers."""
    assert corner.at(node=1) == [0, 1]
    assert corner.at(node=2) == [1]


def test_network_other(corner: Network) -> None:
    """Each end of a street leads to the other."""
    assert corner.other(street=1, node=1) == 2
    assert corner.other(street=1, node=2) == 1


def test_load_network_round_trip(corner: Network, tmp_path: Path) -> None:
    """A network is the same after it is written and read."""
    save_network(network=corner, folder=tmp_path)

    assert load_network(folder=tmp_path) == corner
    nodes = gpd.read_parquet(tmp_path / 'nodes.parquet')
    streets = gpd.read_parquet(tmp_path / 'network.parquet')
    assert list(nodes.columns) == ['node', 'geometry']
    assert list(streets.columns) == ['street', 'start', 'end', 'geometry']
    assert nodes.crs == streets.crs == GRID


@pytest.mark.parametrize('chains', [CHAINS, []])
def test_chains_from_round_trip(
    chains: list[StreetChain], tmp_path: Path,
) -> None:
    """Chains are the same, in the same order, after a round trip."""
    path = tmp_path / 'chains.parquet'
    chain_table(chains=chains).to_parquet(path)
    table = pd.read_parquet(path)

    assert chains_from(table=table) == chains
    assert list(table.columns) == [
        'pattern_id', 'run', 'piece', 'seq',
        'street', 'forward', 'begin', 'end',
    ]


def test_route_pieces_out_and_back() -> None:
    """A path that retraces itself keeps both passes."""
    [piece] = pieces_of(
        steps=[('near', True), ('near', False)], first=0, last=400,
    )

    assert piece.line.length == pytest.approx(800)
    assert piece.begin == 0
    assert list(piece.line.coords) == [(0, 0), (400, 0), (0, 0)]


def test_route_pieces_leaves_and_returns() -> None:
    """A path that leaves the area gives a piece before and one after."""
    before, after = pieces_of(
        steps=[
            ('near', True), ('far', False), ('far', True), ('near', False),
        ],
        first=100,
        last=300,
    )

    assert (before.pattern_id, before.run) == ('P1', 0)
    assert (before.piece, after.piece) == (0, 1)
    assert before.begin == 0
    assert before.line.length == pytest.approx(600)
    assert after.begin - before.line.length == pytest.approx(600)
    assert list(before.line.coords) == [(100, 0), (400, 0), (700, 0)]
    assert list(after.line.coords) == [(700, 0), (400, 0), (100, 0)]


def test_route_pieces_starts_outside() -> None:
    """A piece begins where the run comes into the area."""
    [piece] = pieces_of(
        steps=[('far', True), ('near', False)], first=100, last=400,
    )

    assert piece.begin == pytest.approx(200)
    assert piece.line.length == pytest.approx(700)


def test_route_pieces_crosses_between_points() -> None:
    """A segment with both ends outside the area is still cut to it."""
    [piece] = pieces_of(
        steps=[('near', True)], first=0, last=400, area=(100, -50, 200, 50),
    )

    assert piece.begin == pytest.approx(100)
    assert list(piece.line.coords) == [(100, 0), (200, 0)]


def test_route_pieces_drops_short_pieces() -> None:
    """A piece under 30 m is left out."""
    steps = [('near', True)]

    assert not pieces_of(
        steps=steps, first=0, last=400, area=(100, -50, 129, 50),
    )
    assert len(pieces_of(
        steps=steps, first=0, last=400, area=(100, -50, 131, 50),
    )) == 1
