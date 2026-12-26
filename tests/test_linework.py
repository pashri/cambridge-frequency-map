"""Tests for drawing the lines and the network."""
import re
from collections.abc import Callable
from pathlib import Path
from typing import Final
from xml.etree.ElementTree import Element

import geopandas as gpd
import pandas as pd
import pytest
from shapely import LineString, Point, Polygon, box

from cfm.corrections import Area, BusBox, Corrections, Join, Loop
from cfm.drawing import CREDIT, Tables
from cfm.frequency import Frequency
from cfm.label_settings import load_labels
from cfm.lettering import Lettering
from cfm.linework import draw_boxes, draw_map, draw_network, draw_ribbons
from cfm.network import Network
from cfm.osm import GRID
from cfm.plan import View, views
from cfm.ribbons import Cloth, Ribbon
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
LETTERING: Final[Lettering] = Lettering(
    marks=(), signs={}, tags=(), places=(), streets=(), spots=(), stations=(),
        busway=(Polygon(), Polygon()),
        edge=None,
    labels=load_labels(
        path=Path(__file__).parents[1] / 'config' / 'labels.toml',
    ),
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
def tables() -> Tables:
    """Return two streets, a base layer and a place.

    Returns
    -------
    Tables
        The tables. Those of the timetable are empty.
    """
    empty = pd.DataFrame()
    lines = [
        LineString([(545000, 258005), (545500, 258005)]),
        LineString([(545505, 258000), (545505, 258500)]),
    ]
    return Tables(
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


@pytest.fixture
def page(sheet: Sheet, tables: Tables, network: Network) -> Element:
    """Return the check page of the corner.

    Parameters
    ----------
    sheet : Sheet
        The sheet.
    tables : Tables
        The tables.
    network : Network
        The network.

    Returns
    -------
    Element
        The root of the drawing. Two patterns turn back at node 3.
    """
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


def ribbon(
    *,
    kind: Frequency,
    line: LineString,
    street: int,
    routes: tuple[str, ...] = ('SCCM:1',),
) -> Ribbon:
    """Make the ribbon of a street.

    Parameters
    ----------
    kind : Frequency
        Its class.
    line : LineString
        Its line in mm.
    street : int
        The street.
    routes : tuple[str, ...]
        Its routes.

    Returns
    -------
    Ribbon
        The ribbon, 1 mm wide.
    """
    end = street, routes[0]
    return Ribbon(
        tips=((end, 0), (end, 1)), kind=kind, routes=routes, line=line,
        width=1,
    )


@pytest.fixture
def cloth() -> Cloth:
    """Return a frequent, a rare and a coach line, and a box.

    Returns
    -------
    Cloth
        The cloth.
    """
    return Cloth(
        ribbons=(
            ribbon(
                kind=Frequency.FREQUENT,
                line=LineString([(100, 100), (120, 100)]),
                street=1,
                routes=('SCCM:1', 'SCCM:2'),
            ),
            ribbon(
                kind=Frequency.RARE,
                line=LineString([(110, 90), (110, 110)]),
                street=2,
            ),
            ribbon(
                kind=Frequency.COACH,
                line=LineString([(115, 90), (115, 110)]),
                street=3,
            ),
        ),
        outlines={7: box(140, 100, 150, 108)},
        labels={7: ('Drummer', 'Street')},
        tight=(),
    )


def test_draw_ribbons_order_and_attributes(
    cloth: Cloth, map_settings: Settings,
) -> None:
    """Each line has its class and routes, over white, the best on top."""
    parent = Element('g')
    draw_ribbons(parent=parent, cloth=cloth, settings=map_settings.lines)
    paths = list(layer(root=parent, name='lines'))
    assert [path.get('class') for path in paths] == [
        'edge', 'coach', 'edge', 'rare', 'edge', 'frequent',
    ]
    assert [path.get('data-routes') for path in paths[1::2]] == [
        'SCCM:1', 'SCCM:1', 'SCCM:1 SCCM:2',
    ]
    assert [path.get('stroke') for path in paths[1::2]] == [
        '#1467B8', '#9C9C94', '#40106E',
    ]
    assert [path.get('stroke-dasharray') for path in paths[1::2]] == [
        '2.4 0.7 0.5 0.7', '1.1 0.5', None,
    ]
    assert {path.get('fill') for path in paths[::2]} == {'#FFFFFF'}
    assert paths[-1].get('d') == 'M100 100L120 100'
    assert paths[-1].get('stroke-linecap') is None
    numbers = re.findall(r'[\d.]+', paths[-2].get('d') or '')
    assert {float(number) for number in numbers[1::2]} == {99.3, 100.7}


@pytest.mark.parametrize('kind', [Frequency.RARE, Frequency.COACH])
def test_draw_ribbons_dashes_run_on(
    map_settings: Settings, kind: Frequency,
) -> None:
    """Where the routes of a dashed line change, its dashes go on."""
    long = ribbon(
        kind=kind, line=LineString([(0, 0), (10, 0)]), street=1,
        routes=('A', 'B'),
    )
    after = ribbon(
        kind=kind, line=LineString([(12, 0), (20, 0)]), street=2,
    )
    bend = Ribbon(
        tips=(long.tips[1], after.tips[0]),
        kind=kind,
        routes=after.routes,
        line=LineString([(10, 0), (12, 0)]),
        width=1,
    )
    parent = Element('g')
    draw_ribbons(
        parent=parent,
        cloth=Cloth(
            ribbons=(long, after, bend), outlines={}, labels={}, tight=(),
        ),
        settings=map_settings.lines,
    )
    edge, first, second = layer(root=parent, name='lines')
    assert edge.get('class') == 'edge'
    assert (first.get('d'), first.get('stroke-dashoffset')) == (
        'M0 0L10 0', '0',
    )
    assert (second.get('d'), second.get('stroke-dashoffset')) == (
        'M9.9 0L20 0', '9.9',
    )


def test_draw_ribbons_fills_specks(map_settings: Settings) -> None:
    """A tiny hole inside a line has the colour of its class."""
    parent = Element('g')
    ring = LineString([(0, 0), (1.2, 0), (1.2, 1.2), (0, 1.2), (0, 0)])
    draw_ribbons(
        parent=parent,
        cloth=Cloth(
            ribbons=(ribbon(kind=Frequency.REGULAR, line=ring, street=1),),
            outlines={},
            labels={},
            tight=(),
        ),
        settings=map_settings.lines,
    )
    speck = list(layer(root=parent, name='lines'))[-1]
    assert speck.get('class') == 'speck'
    assert speck.get('fill') == '#C2316B'


def test_draw_boxes_label(cloth: Cloth) -> None:
    """A box has an edge and one text per line of its label."""
    parent = Element('g')
    draw_boxes(parent=parent, cloth=cloth)
    group = layer(root=parent, name='boxes')
    shape, = group.findall('path')
    assert (shape.get('fill'), shape.get('stroke')) == ('#FFFFFF', '#2B2B2B')
    assert shape.get('stroke-width') == '0.45'
    texts = group.findall('text')
    assert [text.text for text in texts] == ['Drummer', 'Street']
    assert {text.get('x') for text in texts} == {'145'}
    assert {text.get('font-size') for text in texts} == {'1.9'}
    assert {text.get('font-weight') for text in texts} == {'bold'}
    heights = [float(text.get('y') or 0) for text in texts]
    assert sum(heights) / 2 == pytest.approx(104 + 0.35 * 1.9, abs=0.01)
    assert heights[1] - heights[0] == pytest.approx(1.9 * 1.15, abs=0.02)


@pytest.fixture(params=['main', 'centre', 'hospital'])
def view(request: pytest.FixtureRequest, map_settings: Settings) -> View:
    """Return each drawing in turn.

    Parameters
    ----------
    request : pytest.FixtureRequest
        Has the name of the drawing.
    map_settings : Settings
        The settings.

    Returns
    -------
    View
        The drawing.
    """
    return next(
        view
        for view in views(settings=map_settings)
        if view.name == request.param
    )


def test_draw_map_credit_is_on_the_page(
    view: View, tables: Tables, cloth: Cloth, map_settings: Settings,
) -> None:
    """The credit is under the frame, and on the paper."""
    root = draw_map(
        sheet=view.sheet,
        tables=tables,
        cloth=cloth,
        settings=map_settings.lines,
        lettering=LETTERING,
    )
    credit, = root.findall('text')
    assert credit.text == CREDIT
    bottom = view.sheet.frame[3]
    assert bottom + 2 < float(credit.get('y') or 0) < view.sheet.height - 1
    assert root.get('height') == f'{view.sheet.height}mm'


def test_draw_map_layer_order(
    sheet: Sheet, tables: Tables, cloth: Cloth, map_settings: Settings,
) -> None:
    """Lines, boxes and names are over the base, and cut at the frame."""
    root = draw_map(
        sheet=sheet,
        tables=tables,
        cloth=cloth,
        settings=map_settings.lines,
        lettering=LETTERING,
    )
    content = root.find("g[@clip-path='url(#frame)']")
    assert content is not None
    names = [group.get('id') for group in content.findall('g')]
    assert names[-8:] == [
        'rail', 'lines', 'stops', 'boxes', 'stations', 'street-names',
        'places', 'tags',
    ]
    assert layer(root=root, name='places').get('stroke') == '#FFFFFF'
