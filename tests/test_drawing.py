"""Tests for drawing the map."""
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
    draw_map,
    load_tables,
    route_lines,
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


def one_route(*, legs: Walk, ends: tuple[float, float]) -> LineString:
    """Return the line of a route with one run.

    Parameters
    ----------
    legs : Walk
        Steps of each leg.
    ends : tuple[float, float]
        Offset of the first and of the last call.

    Returns
    -------
    LineString
        Its geometry.
    """
    steps, calls = run_tables(pattern_id='a', legs=legs, ends=ends)
    routes = route_lines(
        steps=steps,
        calls=calls,
        patterns=pattern_table(('a', 'SCCM', '8', False)),
        streets=street_table(),
    )
    assert len(routes) == 1
    return routes.geometry.iloc[0]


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
    """Return the map of the small tables.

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
    return draw_map(sheet=sheet, tables=tables)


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


def test_draw_map_true_size(svg: Element) -> None:
    """One unit of the drawing is a millimetre on A1."""
    assert svg.get('width') == '594mm' and svg.get('height') == '841mm'
    assert svg.get('viewBox') == '0 0 594 841'


def test_draw_map_one_path_per_route(svg: Element) -> None:
    """Operators sharing a number are apart, coloured in key order."""
    paths = found(root=svg, path='.//g[@id="routes"]').findall('path')
    assert [(path.get('id'), path.get('stroke')) for path in paths] == [
        ('route-NATX-727', '#40106E'),
        ('route-SCCM-8', '#C2316B'),
        ('route-SESX-8', '#F08A24'),
    ]


def test_draw_map_coach_is_dashed(svg: Element) -> None:
    """Only coaches are dashed."""
    dashes = {
        path.get('id'): path.get('stroke-dasharray')
        for path in found(root=svg, path='.//g[@id="routes"]')
    }
    assert dashes == {
        'route-NATX-727': '1.2 0.8',
        'route-SCCM-8': None,
        'route-SESX-8': None,
    }


def test_draw_map_clips_to_frame(svg: Element) -> None:
    """Every layer is in the group that is cut at the frame."""
    clip = found(root=svg, path='.//clipPath')
    rect = found(root=clip, path='rect')
    sides = [rect.get(key) for key in ('x', 'y', 'width', 'height')]
    assert sides == ['27', '27', '540', '572']
    content = found(
        root=svg, path=f'g[@clip-path="url(#{clip.get("id")})"]',
    )
    assert content.find('g[@id="routes"]') is not None
    assert content.find('g[@id="built"]') is not None
    assert svg.findall('g') == [content]


def test_draw_map_layer_order(svg: Element) -> None:
    """Layers are drawn in a fixed order, those with no row included."""
    wanted = [
        'built', 'green', 'wood', 'airport', 'water', 'streets', 'rail',
        'routes',
    ]
    ids = [group.get('id') for group in svg.iterfind('g/g')]
    assert [name for name in ids if name in wanted] == wanted


def test_draw_map_credit_under_frame(svg: Element) -> None:
    """The credit is on the paper below the frame."""
    credit = found(root=svg, path='text')
    assert credit.text == CREDIT
    assert float(credit.get('y', '0')) > 599


def test_draw_base_styles(sheet: Sheet, tables: Tables) -> None:
    """The river is with the water, and main roads are drawn last."""
    parent = Element('g')
    draw_base(
        parent=parent, sheet=sheet, base=tables.base, places=tables.places,
    )
    water = found(root=parent, path='g[@id="water"]')
    assert [path.get('stroke-width') for path in water] == [None, '0.7']
    streets = found(root=parent, path='g[@id="streets"]')
    assert [
        (path.get('stroke'), path.get('stroke-width')) for path in streets
    ] == [('#D3D2CC', '0.18'), ('#C4C3BD', '0.42'), ('#B0AFA9', '0.8')]


def test_draw_base_places(sheet: Sheet, tables: Tables) -> None:
    """Stations and Park & Ride sites have a dot; outsiders are left out."""
    parent = Element('g')
    draw_base(
        parent=parent, sheet=sheet, base=tables.base, places=tables.places,
    )
    group = found(root=parent, path='g[@id="places"]')
    assert [name.text for name in group.iterfind('text')] == [
        'Cambridge', 'Waterbeach', 'Milton P&R',
    ]
    dots = group.findall('circle')
    assert len(dots) == 2
    assert (dots[0].get('cy'), dots[0].get('r')) == ('36.9', '0.6')


def test_route_lines_edge_used_twice_is_drawn_once() -> None:
    """Going out and back along the same streets gives one line."""
    out = [('1', True), ('2', True)]
    back = [('2', True), ('2', False), ('1', False)]
    shape = one_route(legs=[out, back], ends=(0, 100))
    assert shape.geom_type == 'LineString'
    assert shape.length == pytest.approx(200)


def test_route_lines_stops_at_the_first_and_last_call() -> None:
    """The line starts and ends part-way along its edges."""
    shape = one_route(
        legs=[[('1', True), ('2', True)], [('2', True), ('3', True)]],
        ends=(30, 60),
    )
    assert shape.equals(line((30, 0), (260, 0)))


def test_route_lines_offset_against_the_edge() -> None:
    """Offsets count along travel, not along the edge."""
    shape = one_route(legs=[[('2', False), ('1', False)]], ends=(30, 60))
    assert shape.equals(line((40, 0), (170, 0)))


def test_route_lines_both_calls_on_one_edge() -> None:
    """A run within one edge is only the piece between its calls."""
    shape = one_route(legs=[[('1', True)]], ends=(20, 70))
    assert shape.equals(line((20, 0), (70, 0)))


def test_route_lines_passes_its_first_edge_again() -> None:
    """An edge that starts a run is whole when the run later uses it all."""
    legs = [[('2', True), ('3', True), ('3', False), ('2', False)]]
    shape = one_route(legs=legs, ends=(50, 100))
    assert shape.equals(line((100, 0), (300, 0)))


def test_route_lines_joins_the_patterns_of_a_route() -> None:
    """Runs of all patterns are in one row, with overlaps drawn once."""
    pairs = [
        run_tables(pattern_id='a', legs=[[('1', True)]], ends=(0, 60)),
        run_tables(
            pattern_id='a', legs=[[('3', True)]], ends=(0, 100), run=1,
        ),
        run_tables(pattern_id='b', legs=[[('1', False)]], ends=(0, 70)),
        run_tables(pattern_id='c', legs=[[('4', True)]], ends=(0, 100)),
    ]
    routes = route_lines(
        steps=pd.concat([steps for steps, _ in pairs]),
        calls=pd.concat([calls for _, calls in pairs]),
        patterns=pattern_table(
            ('a', 'SCCM', '8', False),
            ('b', 'SCCM', '8', False),
            ('c', 'FLIX', '8', True),
        ),
        streets=street_table(),
    )
    assert routes[['operator', 'route', 'coach']].to_numpy().tolist() == [
        ['FLIX', '8', True], ['SCCM', '8', False],
    ]
    assert routes.crs == GRID
    assert routes.length.tolist() == pytest.approx([100, 200])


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


def test_write_svg_same_bytes_twice(
    tmp_path: Path, sheet: Sheet, tables: Tables,
) -> None:
    """Drawing the same tables again gives the same file."""
    paths = [tmp_path / name / 'map.svg' for name in ('first', 'second')]
    for path in paths:
        write_svg(root=draw_map(sheet=sheet, tables=tables), path=path)
    first, second = (path.read_bytes() for path in paths)
    assert first == second
    assert first.startswith(b'<?xml')
    assert '©'.encode() in first
