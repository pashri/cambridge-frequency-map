"""Tests for the tables of the map and its base."""
import json
from collections.abc import Sequence
from dataclasses import fields
from pathlib import Path
from typing import Final
from xml.etree.ElementTree import Element

import geopandas as gpd
import pandas as pd
import pytest
from shapely import LineString, Point, box

from cfm.drawing import (
    CREDIT,
    Tables,
    draw_base,
    draw_page,
    draw_places,
    load_tables,
    step_spans,
    write_svg,
)
from cfm.osm import GRID
from cfm.settings import Settings
from cfm.sheet import Sheet, sheet_from

WEST: Final[int] = 545000
SOUTH: Final[int] = 258000
# Edges 1, 2 and 3 run east end to end, 100 m each; 4 leaves 2 to the north.
STREETS: Final[dict[str, list[tuple[int, int]]]] = {
    '1': [(0, 0), (100, 0)],
    '2': [(100, 0), (200, 0)],
    '3': [(200, 0), (300, 0)],
    '4': [(200, 0), (200, 100)],
}

type Walk = Sequence[Sequence[tuple[str, bool]]]  # edge and forward, by leg


def line(*points: tuple[int, int]) -> LineString:
    """Make a line near the city centre.

    Parameters
    ----------
    *points : tuple[int, int]
        Metres east and north of the test streets' west end.

    Returns
    -------
    LineString
        The line on the National Grid.
    """
    return LineString([(WEST + east, SOUTH + north) for east, north in points])


def street_table() -> gpd.GeoDataFrame:
    """List the test streets.

    Returns
    -------
    gpd.GeoDataFrame
        Edge ids and geometry.
    """
    return gpd.GeoDataFrame(
        {'edge_id': list(STREETS)},
        geometry=[line(*points) for points in STREETS.values()],
        crs=GRID,
    )


def pattern_table(
    *patterns: tuple[str, str, str, bool],
) -> pd.DataFrame:
    """List some patterns.

    Parameters
    ----------
    *patterns : tuple[str, str, str, bool]
        Pattern id, operator, route and whether it is a coach.

    Returns
    -------
    pd.DataFrame
        The patterns.
    """
    return pd.DataFrame(
        patterns, columns=['pattern_id', 'operator', 'route', 'coach'],
    )


def run_tables(
    *, pattern_id: str, legs: Walk, ends: tuple[float, float], run: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """List the steps and calls of one run.

    Parameters
    ----------
    pattern_id : str
        The pattern.
    legs : Walk
        Steps of each leg.
    ends : tuple[float, float]
        Offset of the first and of the last call.
    run : int
        Number of the run.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        The steps, and a call at each end of every leg. Those between legs
        have an offset of 50.
    """
    steps = pd.DataFrame(
        [
            (pattern_id, run, leg, seq, edge, forward)
            for leg, found in enumerate(legs)
            for seq, (edge, forward) in enumerate(found)
        ],
        columns=['pattern_id', 'run', 'leg', 'seq', 'edge_id', 'forward'],
    )
    offsets = [ends[0], *(50.0 for _ in legs[1:]), ends[1]]
    calls = pd.DataFrame({
        'pattern_id': pattern_id,
        'run': run,
        'seq': range(len(offsets)),
        'offset': offsets,
    })
    return steps, calls


def spans_of(
    *, legs: Walk, ends: tuple[float, float],
) -> list[tuple[str, float, float]]:
    """List the parts of the streets that one run covers.

    Parameters
    ----------
    legs : Walk
        Steps of each leg.
    ends : tuple[float, float]
        Offset of the first and of the last call.

    Returns
    -------
    list[tuple[str, float, float]]
        Edge, start and stop, in order of travel.
    """
    steps, calls = run_tables(pattern_id='a', legs=legs, ends=ends)
    spans = step_spans(
        steps=steps,
        calls=calls,
        lengths=street_table().set_index('edge_id').geometry.length,
    )
    return list(zip(
        spans['edge_id'], spans['start'], spans['stop'], strict=True,
    ))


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
def tables() -> Tables:
    """Return small tables: two routes numbered 8 and a coach.

    Returns
    -------
    Tables
        The tables. The base has no wood, and Lode is beyond the extent.
    """
    square = box(WEST, SOUTH, WEST + 500, SOUTH + 500)
    layers = {
        'built': square,
        'green': square,
        'water': square,
        'airport': square,
        'river': line((0, 0), (500, 0)),
        'residential': line((0, 0), (500, 0)),
        'trunk': line((0, 0), (500, 0)),
        'guideway': line((0, 0), (500, 0)),
        'rail': line((0, 0), (0, 500)),
    }
    pairs = [
        run_tables(pattern_id=name, legs=[[('1', True)]], ends=(0, 100))
        for name in 'abc'
    ]
    return Tables(
        base=gpd.GeoDataFrame(
            {'layer': list(layers)}, geometry=list(layers.values()), crs=GRID,
        ),
        places=gpd.GeoDataFrame(
            {
                'kind': ['city', 'station', 'park_and_ride', 'village'],
                'name': ['Cambridge', 'Waterbeach', 'Milton P&R', 'Lode'],
            },
            geometry=[
                Point(544873, 258482),
                Point(550018, 264952.5),
                Point(546876, 262984),
                Point(553269, 262754),
            ],
            crs=GRID,
        ),
        streets=street_table(),
        stops=gpd.GeoDataFrame({'stop_id': ['S']}, geometry=[Point(0, 0)]),
        patterns=pattern_table(
            ('a', 'SESX', '8', False),
            ('b', 'NATX', '727', True),
            ('c', 'SCCM', '8', False),
        ),
        week={
            'monday': '2027-01-11',
            'feed_version': '1',
            'extract_time': '2026-12-22T21:20:00Z',
        },
        steps=pd.concat([steps for steps, _ in pairs]),
        calls=pd.concat([calls for _, calls in pairs]),
        checks=pd.DataFrame({'pattern_id': list('abc')}),
    )


@pytest.fixture
def svg(sheet: Sheet, tables: Tables) -> Element:
    """Return a page with the base map of the small tables.

    Parameters
    ----------
    sheet : Sheet
        The sheet.
    tables : Tables
        The tables.

    Returns
    -------
    Element
        The root of the drawing.
    """
    root, _ = draw_page(sheet=sheet, base=tables.base)
    return root


def found(*, root: Element, path: str) -> Element:
    """Return the first element at a path, which must exist.

    Parameters
    ----------
    root : Element
        Where to look.
    path : str
        An ElementTree path.

    Returns
    -------
    Element
        The element.
    """
    node = root.find(path)
    assert node is not None
    return node


def test_draw_page_true_size(svg: Element) -> None:
    """One unit of the drawing is a millimetre on A1."""
    assert svg.get('width') == '594mm' and svg.get('height') == '841mm'
    assert svg.get('viewBox') == '0 0 594 841'


def test_draw_page_clips_to_frame(svg: Element) -> None:
    """Every layer is in the group that is cut at the frame."""
    clip = found(root=svg, path='.//clipPath')
    rect = found(root=clip, path='rect')
    sides = [rect.get(key) for key in ('x', 'y', 'width', 'height')]
    assert sides == ['27', '27', '540', '572']
    content = found(
        root=svg, path=f'g[@clip-path="url(#{clip.get("id")})"]',
    )
    assert content.find('g[@id="built"]') is not None
    assert svg.findall('g') == [content]


def test_draw_page_layer_order(svg: Element) -> None:
    """Layers are drawn in a fixed order, those with no row included."""
    wanted = [
        'built', 'green', 'wood', 'airport', 'water', 'streets', 'rail',
    ]
    ids = [group.get('id') for group in svg.iterfind('g/g')]
    assert ids == wanted


def test_draw_page_credit_under_frame(svg: Element) -> None:
    """The credit is on the paper below the frame."""
    credit = found(root=svg, path='text')
    assert credit.text == CREDIT
    assert float(credit.get('y', '0')) > 599


def test_draw_base_styles(sheet: Sheet, tables: Tables) -> None:
    """The river is with the water, and main roads are drawn last."""
    parent = Element('g')
    draw_base(parent=parent, sheet=sheet, base=tables.base)
    water = found(root=parent, path='g[@id="water"]')
    assert [path.get('stroke-width') for path in water] == [None, '0.7']
    streets = found(root=parent, path='g[@id="streets"]')
    assert [
        (path.get('stroke'), path.get('stroke-width')) for path in streets
    ] == [('#D3D2CC', '0.18'), ('#C4C3BD', '0.42'), ('#B0AFA9', '0.8')]


def test_draw_places(sheet: Sheet, tables: Tables) -> None:
    """Stations and Park & Ride sites have a dot; outsiders are left out."""
    parent = Element('g')
    draw_places(parent=parent, sheet=sheet, places=tables.places)
    group = found(root=parent, path='g[@id="places"]')
    assert [name.text for name in group.iterfind('text')] == [
        'Cambridge', 'Waterbeach', 'Milton P&R',
    ]
    dots = group.findall('circle')
    assert len(dots) == 2
    assert (dots[0].get('cy'), dots[0].get('r')) == ('36.9', '0.6')
    assert group.get('stroke') is None


def test_draw_places_over_lines(sheet: Sheet, tables: Tables) -> None:
    """Names over lines have white round them, drawn under the letters."""
    parent = Element('g')
    draw_places(
        parent=parent, sheet=sheet, places=tables.places, over_lines=True,
    )
    group = found(root=parent, path='g[@id="places"]')
    assert (group.get('stroke'), group.get('paint-order')) == (
        '#FFFFFF', 'stroke',
    )
    assert group.get('stroke-width') == '0.8'
    city = found(root=group, path='text')
    assert (city.get('x'), city.get('text-anchor')) == ('241.92', 'middle')


@pytest.mark.parametrize(
    ('kind', 'east', 'north', 'wanted'),
    [
        ('village', 552990, 258000, ('566.6', '315.84', 'end')),
        ('village', 539510, 258000, ('27.4', '315.84', None)),
        ('station', 552990, 258000, ('565.4', '315.84', 'end')),
        ('station', 539510, 258000, ('28.6', '315.84', None)),
        ('village', 545000, 265190, ('247', '29.4', 'middle')),
        ('village', 545000, 250910, ('247', '598.16', 'middle')),
    ],
)
def test_draw_places_keeps_names_in_the_frame(
    *,
    sheet: Sheet,
    kind: str,
    east: float,
    north: float,
    wanted: tuple[str, str, str | None],
) -> None:
    """A name that the frame would cut moves in, clear of its own dot."""
    parent = Element('g')
    draw_places(
        parent=parent,
        sheet=sheet,
        places=gpd.GeoDataFrame(
            {'kind': [kind], 'name': ['Worsted Lodge']},
            geometry=[Point(east, north)],
            crs=GRID,
        ),
        over_lines=True,
    )
    name = found(root=parent, path='g/text')
    assert (name.get('x'), name.get('y'), name.get('text-anchor')) == wanted


def test_step_spans_shared_edge_is_there_once() -> None:
    """The edge that two legs share is with the first of them."""
    out = [('1', True), ('2', True)]
    back = [('2', True), ('2', False), ('1', False)]
    assert spans_of(legs=[out, back], ends=(0, 100)) == [
        ('1', 0, 100), ('2', 0, 100), ('2', 0, 100), ('1', 0, 100),
    ]


def test_step_spans_stops_at_the_first_and_last_call() -> None:
    """A run starts and ends part-way along its edges."""
    assert spans_of(
        legs=[[('1', True), ('2', True)], [('2', True), ('3', True)]],
        ends=(30, 60),
    ) == [('1', 30, 100), ('2', 0, 100), ('3', 0, 60)]


def test_step_spans_offset_against_the_edge() -> None:
    """Offsets count along travel, not along the edge."""
    assert spans_of(
        legs=[[('2', False), ('1', False)]], ends=(30, 60),
    ) == [('2', 0, 70), ('1', 40, 100)]


def test_step_spans_both_calls_on_one_edge() -> None:
    """A run within one edge is only the piece between its calls."""
    assert spans_of(legs=[[('1', True)]], ends=(20, 70)) == [('1', 20, 70)]


def test_step_spans_passes_its_first_edge_again() -> None:
    """An edge that starts a run is whole when the run later uses it all."""
    legs = [[('2', True), ('3', True), ('3', False), ('2', False)]]
    assert spans_of(legs=legs, ends=(50, 100)) == [
        ('2', 50, 100), ('3', 0, 100), ('3', 0, 100), ('2', 0, 100),
    ]


def test_load_tables_reads_every_file(tmp_path: Path, tables: Tables) -> None:
    """Each field is read from the file of its name."""
    for field in fields(Tables):
        table = getattr(tables, field.name)
        if field.name == 'week':
            (tmp_path / 'week.json').write_text(
                json.dumps(table), encoding='utf-8',
            )
        else:
            table.to_parquet(tmp_path / f'{field.name}.parquet')
    loaded = load_tables(folder=tmp_path)
    assert loaded.week == tables.week
    for name in ('base', 'places', 'streets', 'stops'):
        assert isinstance(getattr(loaded, name), gpd.GeoDataFrame)
        assert len(getattr(loaded, name)) == len(getattr(tables, name))
    for name in ('patterns', 'steps', 'calls', 'checks'):
        assert len(getattr(loaded, name)) == len(getattr(tables, name))


def test_write_svg(tmp_path: Path, svg: Element) -> None:
    """The file says what it is, and its folder is made."""
    path = tmp_path / 'out' / 'map.svg'
    write_svg(root=svg, path=path)
    text = path.read_bytes()
    assert text.startswith(b'<?xml')
    assert '©'.encode() in text
