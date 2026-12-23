"""Tests for the street graph."""
from collections.abc import Sequence
from pathlib import Path
from typing import Final

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from geopandas.testing import assert_geodataframe_equal
from shapely import LineString, Point, box

from cfm.osm import Extract
from cfm.settings import Box, StreetSettings, load_settings
from cfm.streets import (
    KINDS,
    Graph,
    build_streets,
    bus_access,
    directions,
    load_graph,
)

CONFIG: Final[Path] = Path(__file__).parents[1] / 'config'
PRIVATE: Final[float] = 4.0
COLUMNS: Final[list[str]] = [
    'edge_id', 'way_id', 'start', 'end', 'kind', 'name', 'forward',
    'backward', 'factor', 'geometry',
]
NODES: Final[dict[int, tuple[float, float]]] = {
    1: (0, 0), 2: (100, 0), 3: (200, 0), 4: (100, 100), 5: (100, -100),
}
FRAME: Final[Box] = (-50, -50, 150, 150)

type Way = tuple[dict[str, str], tuple[int, ...]]


@pytest.fixture(scope='module')
def street_settings() -> StreetSettings:
    """Return the street settings of map.toml.

    Returns
    -------
    StreetSettings
        The settings.
    """
    return load_settings(path=CONFIG / 'map.toml').streets


@pytest.fixture(scope='module')
def centre_streets(
    centre_extract: Extract, street_settings: StreetSettings,
) -> gpd.GeoDataFrame:
    """Return the street edges of the centre piece.

    Parameters
    ----------
    centre_extract : Extract
        Its features.
    street_settings : StreetSettings
        Street costs.

    Returns
    -------
    gpd.GeoDataFrame
        The edges.
    """
    return build_streets(
        lines=centre_extract.lines, settings=street_settings,
    )


@pytest.fixture(scope='module')
def south_graph(
    tmp_path_factory: pytest.TempPathFactory,
    south_extract: Extract,
    south_box: Box,
    street_settings: StreetSettings,
) -> Graph:
    """Return the street graph of the south piece.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Where its table goes.
    south_extract : Extract
        Its features.
    south_box : Box
        Its ground.
    street_settings : StreetSettings
        Street costs.

    Returns
    -------
    Graph
        The graph.
    """
    path = tmp_path_factory.mktemp('south') / 'streets.parquet'
    build_streets(
        lines=south_extract.lines, settings=street_settings,
    ).to_parquet(path)
    return load_graph(path=path, area=south_box)


def lines_of(*, ways: Sequence[Way]) -> gpd.GeoDataFrame:
    """Make the lines of an extract from ways over `NODES`.

    Parameters
    ----------
    ways : Sequence[Way]
        Tags and node ids of each way. The way ids count from 1.

    Returns
    -------
    gpd.GeoDataFrame
        The lines.
    """
    return gpd.GeoDataFrame(
        {
            'osm_id': range(1, len(ways) + 1),
            'osm_type': 'way',
            'tags': pd.Series([tags for tags, _ in ways], dtype=object),
            'nodes': pd.Series([nodes for _, nodes in ways], dtype=object),
        },
        geometry=[
            LineString([NODES[node] for node in nodes]) for _, nodes in ways
        ],
        crs='EPSG:27700',
    )


def graph_of(
    *, ways: Sequence[Way], settings: StreetSettings, folder: Path,
) -> Graph:
    """Make a graph from ways over `NODES`, with `FRAME` as its area.

    Parameters
    ----------
    ways : Sequence[Way]
        Tags and node ids of each way.
    settings : StreetSettings
        Street costs.
    folder : Path
        Where its table goes.

    Returns
    -------
    Graph
        The graph.
    """
    path = folder / 'streets.parquet'
    build_streets(
        lines=lines_of(ways=ways), settings=settings,
    ).to_parquet(path)
    return load_graph(path=path, area=FRAME)


@pytest.mark.parametrize(
    ('tags', 'factor'),
    [
        ({'highway': 'residential'}, 1.0),
        ({'highway': 'residential', 'access': 'no', 'psv': 'yes'}, 1.0),
        (
            {
                'highway': 'unclassified',
                'motor_vehicle': 'no',
                'psv': 'yes',
            },
            1.0,
        ),
        ({'highway': 'service', 'access': 'no'}, None),
        ({'highway': 'service', 'bus': 'no'}, None),
        ({'highway': 'service', 'bus': 'no', 'psv': 'yes'}, None),
        ({'highway': 'service', 'access': 'private'}, PRIVATE),
        (
            {
                'highway': 'service',
                'motor_vehicle': 'yes',
                'access': 'private',
            },
            1.0,
        ),
        ({'highway': 'pedestrian'}, None),
        (
            {'highway': 'pedestrian', 'psv': 'yes', 'motor_vehicle': 'no'},
            1.0,
        ),
        ({'highway': 'bus_guideway', 'access': 'no'}, 1.0),
        ({'highway': 'construction'}, None),
        ({'highway': 'construction', 'bus': 'designated'}, None),
        ({'highway': 'footway', 'psv': 'permissive'}, None),
        ({'highway': 'trunk_link'}, 1.0),
        ({'railway': 'rail'}, None),
    ],
)
def test_bus_access(tags: dict[str, str], factor: float | None) -> None:
    """The tags say if a bus may use a way, and at what factor."""
    assert bus_access(tags=tags, private=PRIVATE) == factor


@pytest.mark.parametrize(
    ('tags', 'expected'),
    [
        ({'highway': 'primary'}, (True, True)),
        ({'highway': 'primary', 'oneway': 'yes'}, (True, False)),
        ({'highway': 'primary', 'oneway': '-1'}, (False, True)),
        (
            {'highway': 'residential', 'oneway': 'yes', 'oneway:bus': 'no'},
            (True, True),
        ),
        (
            {'highway': 'primary', 'oneway': 'yes', 'oneway:psv': 'no'},
            (True, True),
        ),
        ({'highway': 'primary', 'junction': 'roundabout'}, (True, False)),
        ({'highway': 'secondary', 'junction': 'circular'}, (True, False)),
        ({'highway': 'motorway'}, (True, False)),
        ({'highway': 'motorway', 'oneway': 'no'}, (True, True)),
        (
            {'highway': 'bus_guideway', 'oneway': 'alternating'},
            (True, True),
        ),
    ],
)
def test_directions(
    tags: dict[str, str], expected: tuple[bool, bool],
) -> None:
    """The tags say which ways a bus may travel."""
    assert directions(tags=tags) == expected


def test_kinds_have_a_cost(street_settings: StreetSettings) -> None:
    """Every kind of street a bus can use has a factor in map.toml."""
    assert KINDS == street_settings.factors.keys()


def test_build_streets_real_edges(centre_streets: gpd.GeoDataFrame) -> None:
    """The contraflow and the bus gate are there, and ids are unique."""
    edge = centre_streets.set_index('edge_id')
    assert edge.loc['43407810:104522-104521', ['forward', 'backward']].all()
    assert '3986763:14959448-20823653' in edge.index
    assert centre_streets['edge_id'].is_unique
    assert list(centre_streets) == COLUMNS
    assert centre_streets.crs == 'EPSG:27700'


def test_build_streets_keeps_whole_ways(
    centre_streets: gpd.GeoDataFrame, centre_extract: Extract,
) -> None:
    """The edges of a way add up to the way."""
    lengths = centre_streets.length.groupby(centre_streets['way_id']).sum()
    ways = centre_extract.lines.set_index('osm_id').length
    np.testing.assert_allclose(lengths, ways[lengths.index])


def test_edge_ids_ignore_input_order(
    centre_extract: Extract,
    centre_streets: gpd.GeoDataFrame,
    street_settings: StreetSettings,
) -> None:
    """Shuffled lines give the same edges."""
    shuffled = centre_extract.lines.sample(frac=1, random_state=1)
    assert_geodataframe_equal(
        build_streets(lines=shuffled, settings=street_settings),
        centre_streets,
    )


def test_ways_join_at_a_shared_node(street_settings: StreetSettings) -> None:
    """Two ways are cut where they share a node."""
    road = {'highway': 'primary', 'name': 'High Street'}
    edges = build_streets(
        lines=lines_of(ways=[(road, (1, 2, 3)), (road, (4, 2, 5))]),
        settings=street_settings,
    )
    assert edges['edge_id'].tolist() == ['1:1-2', '1:2-3', '2:4-2', '2:2-5']
    assert edges['start'].tolist() == [1, 2, 4, 2]
    assert edges['end'].tolist() == [2, 3, 2, 5]
    assert set(edges['name']) == {'High Street'}
    assert edges.geometry.iloc[1] == LineString([NODES[2], NODES[3]])


def test_ways_crossing_without_a_shared_node_do_not_join(
    street_settings: StreetSettings,
) -> None:
    """A bridge does not join the road below it."""
    road = {'highway': 'primary'}
    edges = build_streets(
        lines=lines_of(ways=[(road, (1, 3)), (road, (4, 5))]),
        settings=street_settings,
    )
    assert edges['edge_id'].tolist() == ['1:1-3', '2:4-5']


def test_closed_way_does_not_cut(street_settings: StreetSettings) -> None:
    """A way closed to buses is dropped before the rest are cut."""
    ways: list[Way] = [
        ({'highway': 'primary'}, (1, 2, 3)),
        ({'highway': 'service', 'access': 'no'}, (4, 2, 5)),
        ({'highway': 'cycleway'}, (4, 2)),
    ]
    edges = build_streets(
        lines=lines_of(ways=ways), settings=street_settings,
    )
    assert edges['edge_id'].tolist() == ['1:1-3']


def test_outline_of_an_area_is_not_a_street(
    street_settings: StreetSettings,
) -> None:
    """The outline of a paved area gives no edge and cuts no street."""
    ways: list[Way] = [
        ({'highway': 'residential'}, (1, 2, 3)),
        ({'highway': 'residential', 'area': 'yes'}, (2, 4, 5, 2)),
    ]
    edges = build_streets(
        lines=lines_of(ways=ways), settings=street_settings,
    )
    assert edges['edge_id'].tolist() == ['1:1-3']


def test_way_that_meets_itself_is_cut(
    street_settings: StreetSettings,
) -> None:
    """A way that passes a node twice is cut there."""
    edges = build_streets(
        lines=lines_of(ways=[({'highway': 'service'}, (1, 2, 3, 4, 2))]),
        settings=street_settings,
    )
    assert edges['edge_id'].tolist() == ['1:1-2', '1:2-2']


def test_way_that_repeats_a_node_pair_gets_a_suffix(
    street_settings: StreetSettings,
) -> None:
    """A second edge between the same nodes has its own id."""
    ways: list[Way] = [
        ({'highway': 'service'}, (1, 2, 3, 1, 2, 4, 1, 2)),
        ({'highway': 'service'}, (3, 5)),
        ({'highway': 'service'}, (4, 5)),
    ]
    edges = build_streets(
        lines=lines_of(ways=ways), settings=street_settings,
    )
    assert edges['edge_id'].tolist() == [
        '1:1-2', '1:2-3', '1:3-1', '1:1-2.2', '1:2-4', '1:4-1', '1:1-2.3',
        '2:3-5', '3:4-5',
    ]


def test_node_given_twice_in_a_row(street_settings: StreetSettings) -> None:
    """A node repeated in place adds no edge."""
    edges = build_streets(
        lines=lines_of(ways=[({'highway': 'service'}, (1, 1, 2, 2, 3))]),
        settings=street_settings,
    )
    assert edges['edge_id'].tolist() == ['1:1-3']


def test_graph_steps(
    tmp_path: Path, street_settings: StreetSettings,
) -> None:
    """Steps leave a node only in the directions a bus may travel."""
    ways: list[Way] = [
        ({'highway': 'primary'}, (1, 2)),
        ({'highway': 'primary', 'oneway': 'yes'}, (2, 3)),
        ({'highway': 'primary', 'oneway': '-1'}, (2, 4)),
    ]
    graph = graph_of(ways=ways, settings=street_settings, folder=tmp_path)
    assert graph.outgoing == {
        1: [(0, True)], 2: [(0, False), (1, True)], 3: [], 4: [(2, False)],
    }
    assert graph.head(step=(0, True)) == 2
    assert graph.head(step=(0, False)) == 1
    assert graph.lengths.tolist() == [100, 100, 100]
    assert graph.tree.query(Point(190, 1), 'dwithin', 5).tolist() == [1]


def test_gateways_lie_outside_the_area(
    tmp_path: Path,
    centre_streets: gpd.GeoDataFrame,
    centre_box: Box,
) -> None:
    """Roads that leave the area end at a gateway."""
    path = tmp_path / 'streets.parquet'
    centre_streets.to_parquet(path)
    graph = load_graph(path=path, area=centre_box)
    assert graph.gateways
    area = box(*centre_box)
    assert not any(area.covers(point) for point in graph.gateways.values())


def test_gateways_only_on_main_roads(
    tmp_path: Path, street_settings: StreetSettings,
) -> None:
    """A minor road that leaves the area has no gateway."""
    ways: list[Way] = [
        ({'highway': 'tertiary_link'}, (1, 2, 3)),
        ({'highway': 'unclassified'}, (2, 5)),
        ({'highway': 'primary'}, (2, 4)),
    ]
    graph = graph_of(ways=ways, settings=street_settings, folder=tmp_path)
    assert graph.gateways == {3: Point(NODES[3])}


def test_costs_guideway(
    south_graph: Graph, street_settings: StreetSettings,
) -> None:
    """The guideway is dear for routes that do not use it."""
    on_guideway = (south_graph.edges['kind'] == 'bus_guideway').to_numpy()
    assert on_guideway.any()
    used, unused = (
        south_graph.costs(
            settings=street_settings, coach=False, guideway=guideway,
        )
        for guideway in (True, False)
    )
    np.testing.assert_allclose(used[on_guideway], 0.9)
    np.testing.assert_allclose(unused[on_guideway], 9.0)
    np.testing.assert_array_equal(used[~on_guideway], unused[~on_guideway])


def test_costs_by_kind(
    tmp_path: Path, street_settings: StreetSettings,
) -> None:
    """A link costs what its parent does, and coaches prefer main roads."""
    ways: list[Way] = [
        ({'highway': 'trunk_link'}, (1, 2)),
        ({'highway': 'residential', 'access': 'private'}, (2, 3)),
    ]
    graph = graph_of(ways=ways, settings=street_settings, folder=tmp_path)
    bus, coach = (
        graph.costs(settings=street_settings, coach=coach, guideway=False)
        for coach in (False, True)
    )
    np.testing.assert_allclose(bus, [1.0, 1.35 * PRIVATE])
    np.testing.assert_allclose(coach, [0.55, 1.35 * PRIVATE])
