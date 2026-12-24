"""Tests for drawing the network."""
import re
from collections.abc import Callable
from typing import Final
from xml.etree.ElementTree import Element

import geopandas as gpd
import pandas as pd
import pytest
from shapely import LineString, Point

from cfm.corrections import Area, BusBox, Corrections, Join, Loop
from cfm.drawing import CREDIT, Tables
from cfm.linework import draw_network
from cfm.network import Network
from cfm.osm import GRID
from cfm.settings import Settings
from cfm.sheet import Sheet, sheet_from

NODES: Final[dict[int, tuple[float, float]]] = {
    1: (545000.4, 258000.6), 2: (545500, 258000), 3: (545500, 258500),
}
CORRECTIONS: Final[Corrections] = Corrections(
    joins=(
        Join(
            name='Two',
            points=(Point(545000, 258100), Point(545100, 258100)),
        ),
    ),
    collapses=(Loop(name='Round', inside=Point(545000, 258200)),),
    keeps=(Loop(name='Square', inside=Point(545000, 258300)),),
    boxes=(
        BusBox(
            name='Stand',
            label=('Stand',),
            points=(Point(545000, 258400), Point(545100, 258400)),
            views=('main',),
        ),
    ),
    areas=(
        Area(
            name='Middle',
            centre=Point(545000, 258500),
            radius=100,
            views=('centre',),
        ),
    ),
    shared=(),
)


@pytest.fixture
def sheet(map_settings: Settings) -> Sheet:
    """Return the sheet of map.toml.

    Parameters
    ----------
    map_settings : Settings
        The settings.

    Returns
    -------
    Sheet
        The sheet.
    """
    return sheet_from(settings=map_settings)


@pytest.fixture
def network(make_network: Callable[..., Network]) -> Network:
    """Return two streets that meet at a corner.

    Parameters
    ----------
    make_network : Callable[..., Network]
        Joins nodes with straight streets.

    Returns
    -------
    Network
        The network.
    """
    return make_network(nodes=NODES, streets={1: (1, 2), 2: (2, 3)})


@pytest.fixture
def page(sheet: Sheet, network: Network) -> Element:
    """Return the check page of the corner.

    Parameters
    ----------
    sheet : Sheet
        The sheet.
    network : Network
        The network.

    Returns
    -------
    Element
        The root of the drawing. Two patterns turn back at node 3.
    """
    empty = pd.DataFrame()
    lines = [
        LineString([(545000, 258005), (545500, 258005)]),
        LineString([(545505, 258000), (545505, 258500)]),
    ]
    tables = Tables(
        base=gpd.GeoDataFrame(
            {'layer': ['residential']}, geometry=lines[:1], crs=GRID,
        ),
        places=gpd.GeoDataFrame(
            {'kind': ['city'], 'name': ['Cambridge']},
            geometry=[Point(544873, 258482)],
            crs=GRID,
        ),
        streets=gpd.GeoDataFrame(
            {'edge_id': ['1', '2']}, geometry=lines, crs=GRID,
        ),
        stops=gpd.GeoDataFrame(),
        patterns=empty,
        week={'monday': '', 'feed_version': '', 'extract_time': ''},
        steps=empty,
        calls=empty,
        checks=empty,
    )
    turn = network.nodes[3]
    return draw_network(
        sheet=sheet,
        tables=tables,
        network=network,
        corrections=CORRECTIONS,
        turns=[('b', turn), ('a', turn), ('a', turn)],
    )


def layer(*, root: Element, name: str) -> Element:
    """Find a layer of the page.

    Parameters
    ----------
    root : Element
        The root of the drawing.
    name : str
        Id of the layer.

    Returns
    -------
    Element
        The layer.
    """
    group = root.find(f".//g[@id='{name}']")
    assert group is not None
    return group


def titles(*, group: Element) -> list[str]:
    """List the titles in a layer.

    Parameters
    ----------
    group : Element
        The layer.

    Returns
    -------
    list[str]
        Their text, in order.
    """
    return [title.text or '' for title in group.iter('title')]


def test_draw_network_layer_order(page: Element) -> None:
    """The network is over the used streets, and the dots are on top."""
    names = [group.get('id') for group in page.iter('g')]
    assert names[-6:] == [
        'places', 'used-streets', 'network', 'corrections', 'turn-backs',
        'nodes',
    ]


def test_draw_network_lines(page: Element) -> None:
    """There is a path for the used streets and one for each street."""
    assert len(layer(root=page, name='used-streets').findall('path')) == 1
    paths = layer(root=page, name='network').findall('path')
    assert [path.get('d') for path in paths] == [
        'M247.02 314.98L267 315', 'M267 315L267 295',
    ]


def test_draw_network_node_titles(page: Element) -> None:
    """Every node has a dot whose title is its place in whole metres."""
    group = layer(root=page, name='nodes')
    assert len(group.findall('circle')) == len(NODES)
    assert [
        [int(number) for number in re.findall(r'\d+', title)]
        for title in titles(group=group)
    ] == [[545000, 258001], [545500, 258000], [545500, 258500]]


def test_draw_network_one_ring_per_place(page: Element) -> None:
    """Patterns that turn back at one place share a ring that names them."""
    group = layer(root=page, name='turn-backs')
    ring, = group.findall('circle')
    assert (ring.get('cx'), ring.get('cy')) == ('267', '295')
    assert titles(group=group) == ['a, b']


def test_draw_network_cross_per_correction_point(page: Element) -> None:
    """Every point of every correction has a cross with its name."""
    assert titles(group=layer(root=page, name='corrections')) == [
        'join "Two"', 'join "Two"', 'collapse "Round"', 'keep "Square"',
        'box "Stand"', 'box "Stand"', 'by_class "Middle"',
    ]


def test_draw_network_true_size_with_credit(
    page: Element, sheet: Sheet,
) -> None:
    """The page has the size of the sheet, a clip and the credit."""
    assert page.get('width') == f'{sheet.width}mm'
    assert page.find("g[@clip-path='url(#frame)']") is not None
    assert [text.text for text in page.findall('text')] == [CREDIT]
