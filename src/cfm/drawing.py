"""The tables of the map, and its base map at true size."""
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final, TypedDict
from xml.etree.ElementTree import Element, ElementTree

import geopandas as gpd
import pandas as pd
import shapely
from shapely import Point

from cfm.basemap import Layer
from cfm.elements import add, path_data
from cfm.settings import Box
from cfm.sheet import Sheet

GROUND: Final[str] = '#EEEDE6'
AREAS: Final[dict[Layer, str]] = {
    Layer.BUILT: '#FFFFFF',
    Layer.GREEN: '#DDE8D0',
    Layer.WOOD: '#D0DFC3',
    Layer.AIRPORT: '#E3E2DC',
    Layer.WATER: '#B9D6E6',
}
RIVER_WIDTH: Final[float] = 0.7  # mm
STREETS: Final[dict[Layer, tuple[str, float]]] = {  # colour, and width in mm
    Layer.RESIDENTIAL: ('#D3D2CC', 0.18),
    Layer.MINOR: ('#CBCAC4', 0.28),
    Layer.TERTIARY: ('#C4C3BD', 0.42),
    Layer.GUIDEWAY: ('#C4C3BD', 0.42),
    Layer.PRIMARY: ('#BCBBB5', 0.55),
    Layer.TRUNK: ('#B0AFA9', 0.8),
}
RAIL: Final[tuple[str, float]] = ('#8B8B8B', 0.8)  # width in mm
INK: Final[str] = '#2B2B2B'
WHITE: Final[str] = '#FFFFFF'
FONT: Final[str] = 'Helvetica, Arial, sans-serif'
NAME_SIZE: Final[float] = 2.4  # mm
LETTER: Final[float] = 0.55  # width of a letter over the size of the type
HALO: Final[float] = 0.4  # mm of white round a name that is over lines
BASELINE: Final[float] = 0.35  # of the size, from middle to baseline
DOT_KINDS: Final[frozenset[str]] = frozenset({'station', 'park_and_ride'})
DOT: Final[float] = 1.2  # mm across
CREDIT: Final[str] = (
    'Map data © OpenStreetMap contributors, openstreetmap.org/copyright'
)
CREDIT_DROP: Final[float] = 4  # mm from the frame to the baseline
ROUTE_KEY: Final[list[str]] = ['operator', 'route']


class TableError(Exception):
    """The tables come from different runs."""


class Week(TypedDict):
    """The week shown, and the versions of the data."""

    monday: str
    feed_version: str
    extract_time: str


@dataclass(frozen=True, kw_only=True)
class Tables:
    """Everything the build commands write, one attribute per file.

    Attributes
    ----------
    base : gpd.GeoDataFrame
        Layers of the base map.
    places : gpd.GeoDataFrame
        Settlements, stations and Park & Ride sites.
    streets : gpd.GeoDataFrame
        Edges of the street graph.
    stops : gpd.GeoDataFrame
        Stops of the timetable.
    patterns : pd.DataFrame
        Stop patterns.
    week : Week
        The week they run in.
    steps : pd.DataFrame
        Edges of every path.
    calls : pd.DataFrame
        Stops of every path.
    checks : pd.DataFrame
        How well each path fits.
    """

    base: gpd.GeoDataFrame
    places: gpd.GeoDataFrame
    streets: gpd.GeoDataFrame
    stops: gpd.GeoDataFrame
    patterns: pd.DataFrame
    week: Week
    steps: pd.DataFrame
    calls: pd.DataFrame
    checks: pd.DataFrame


def load_tables(*, folder: Path) -> Tables:
    """Read what the build commands wrote.

    Parameters
    ----------
    folder : Path
        The build folder.

    Returns
    -------
    Tables
        The tables.
    """
    return Tables(
        base=gpd.read_parquet(folder / 'base.parquet'),
        places=gpd.read_parquet(folder / 'places.parquet'),
        streets=gpd.read_parquet(folder / 'streets.parquet'),
        stops=gpd.read_parquet(folder / 'stops.parquet'),
        patterns=pd.read_parquet(folder / 'patterns.parquet'),
        week=json.loads((folder / 'week.json').read_text(encoding='utf-8')),
        steps=pd.read_parquet(folder / 'steps.parquet'),
        calls=pd.read_parquet(folder / 'calls.parquet'),
        checks=pd.read_parquet(folder / 'checks.parquet'),
    )


def pattern_problems(
    *, checks: pd.DataFrame, patterns: pd.DataFrame,
) -> list[str]:
    """Find if the paths are of other stop patterns.

    Parameters
    ----------
    checks : pd.DataFrame
        How well each path fits.
    patterns : pd.DataFrame
        The stop patterns.

    Returns
    -------
    list[str]
        One problem if they are. Empty when fine.
    """
    if set(checks['pattern_id']) != set(patterns['pattern_id']):
        return ['the paths are of other stop patterns']
    return []


def table_problems(*, tables: Tables) -> list[str]:
    """Find where the paths do not belong to the other tables.

    Parameters
    ----------
    tables : Tables
        The tables.

    Returns
    -------
    list[str]
        One problem if the paths are of other stop patterns, and one if they
        use streets that are not there. Empty when fine.
    """
    problems = pattern_problems(
        checks=tables.checks, patterns=tables.patterns,
    )
    if not tables.steps['edge_id'].isin(tables.streets['edge_id']).all():
        problems.append('the paths use streets that are not in the table')
    return problems


def load_drawable(*, folder: Path) -> Tables:
    """Load the tables to draw from.

    Parameters
    ----------
    folder : Path
        The build folder.

    Returns
    -------
    Tables
        The tables.

    Raises
    ------
    TableError
        If the paths were fitted to other tables.
    """
    tables = load_tables(folder=folder)
    problems = table_problems(tables=tables)
    if problems:
        raise TableError(f'{", ".join(problems)}; run cfm paths')
    return tables


def step_spans(
    *, steps: pd.DataFrame, calls: pd.DataFrame, lengths: pd.Series,
) -> pd.DataFrame:
    """Find the part of its edge that each step covers.

    Parameters
    ----------
    steps : pd.DataFrame
        Edges of every path.
    calls : pd.DataFrame
        Stops of every path.
    lengths : pd.Series
        Length of each edge in metres, by edge id.

    Returns
    -------
    pd.DataFrame
        ``pattern_id``, ``run``, ``leg``, ``edge_id``, ``forward``, and
        ``start`` and ``stop`` in metres along the edge, in order of travel.
        The edge that two legs share is there once, with the first of them.
    """
    run = ['pattern_id', 'run']
    ends = calls.sort_values([*run, 'seq']).groupby(run)['offset']
    limits = ends.agg(first='first', last='last').reset_index()
    repeated = steps['leg'].gt(0) & steps['seq'].eq(0)
    walk = (
        steps[~repeated]
        .sort_values([*run, 'leg', 'seq'])
        .merge(limits, on=run, how='left', validate='many_to_one')
    )
    length = walk['edge_id'].map(lengths).astype(float)
    start = walk['first'].where(~walk.duplicated(run), 0)
    stop = walk['last'].where(~walk.duplicated(run, keep='last'), length)
    return walk[[*run, 'leg', 'edge_id', 'forward']].assign(
        start=start.where(walk['forward'], length - stop),
        stop=stop.where(walk['forward'], length - start),
    )


def draw_base(
    *, parent: Element, sheet: Sheet, base: gpd.GeoDataFrame,
) -> None:
    """Draw the ground and its layers.

    Parameters
    ----------
    parent : Element
        The element to draw into. Layers run past the frame, so it needs a
        clip path.
    sheet : Sheet
        The sheet.
    base : gpd.GeoDataFrame
        ``layer`` and geometry. Layers may be missing.
    """
    paths = {
        layer: path_data(geometry=sheet.to_paper(geometry=shape))
        for layer, shape in zip(base['layer'], base.geometry, strict=True)
    }
    _frame_rect(parent=parent, sheet=sheet, fill=GROUND)
    for layer, colour in AREAS.items():
        group = add(parent, 'g', id=layer)
        if layer in paths:
            add(
                group, 'path', d=paths[layer], fill=colour,
                fill_rule='evenodd',
            )
        if layer is Layer.WATER:
            _draw_lines(
                parent=group,
                paths=paths,
                styles={Layer.RIVER: (colour, RIVER_WIDTH)},
            )
    _draw_lines(
        parent=add(parent, 'g', id='streets'), paths=paths, styles=STREETS,
    )
    _draw_lines(
        parent=add(parent, 'g', id=Layer.RAIL),
        paths=paths,
        styles={Layer.RAIL: RAIL},
    )


def draw_page(
    *, sheet: Sheet, base: gpd.GeoDataFrame,
) -> tuple[Element, Element]:
    """Start a drawing with the base map and the credit.

    Parameters
    ----------
    sheet : Sheet
        The sheet.
    base : gpd.GeoDataFrame
        Layers of the base map.

    Returns
    -------
    tuple[Element, Element]
        The root of the SVG, whose unit is 1 mm, and the group to draw
        into, which is cut at the frame.
    """
    root = Element('svg', {
        'xmlns': 'http://www.w3.org/2000/svg',
        'width': f'{sheet.width}mm',
        'height': f'{sheet.height}mm',
        'viewBox': f'0 0 {sheet.width} {sheet.height}',
        'font-family': FONT,
    })
    clip = add(add(root, 'defs'), 'clipPath', id='frame')
    _frame_rect(parent=clip, sheet=sheet)
    content = add(root, 'g', clip_path='url(#frame)')
    draw_base(parent=content, sheet=sheet, base=base)
    left, _, _, bottom = sheet.frame
    add(
        root, 'text', CREDIT, x=left, y=bottom + CREDIT_DROP,
        font_size=NAME_SIZE, fill=INK,
    )
    return root, content


def draw_places(
    *,
    parent: Element,
    sheet: Sheet,
    places: gpd.GeoDataFrame,
    over_lines: bool = False,
) -> None:
    """Name the places, with a dot at stations and Park & Ride sites.

    Parameters
    ----------
    parent : Element
        The element to draw into.
    sheet : Sheet
        The sheet.
    places : gpd.GeoDataFrame
        ``kind``, ``name`` and a point. Those off the sheet are left out.
    over_lines : bool
        Whether to put white round the names, and move those that the frame
        would cut.
    """
    white = {
        'stroke': WHITE,
        'stroke_width': 2 * HALO,
        'stroke_linejoin': 'round',
        'paint_order': 'stroke',
    } if over_lines else {}
    group = add(
        parent, 'g', id='places', fill=INK, font_size=NAME_SIZE, **white,
    )
    shown = places[places.within(shapely.box(*sheet.extent))]
    for kind, name, point in zip(
        shown['kind'], shown['name'], shown.geometry, strict=True,
    ):
        spot = sheet.to_paper(geometry=point)
        dotted = kind in DOT_KINDS
        if dotted:
            add(group, 'circle', cx=spot.x, cy=spot.y, r=DOT / 2)
        x, y = spot.x + (DOT if dotted else 0), spot.y + BASELINE * NAME_SIZE
        anchor = 'start' if dotted else 'middle'
        if over_lines:
            x, anchor = _kept_across(
                spot=spot, name=name, dotted=dotted, frame=sheet.frame,
            )
            y = min(
                max(y, sheet.frame[1] + NAME_SIZE),
                sheet.frame[3] - BASELINE * NAME_SIZE,
            )
        add(
            group, 'text', name, x=x, y=y,
            text_anchor=None if anchor == 'start' else anchor,
        )


def _kept_across(
    *, spot: Point, name: str, dotted: bool, frame: Box,
) -> tuple[float, str]:
    """Choose where a name goes so that the sides of the frame miss it.

    Parameters
    ----------
    spot : Point
        The place on paper.
    name : str
        The name.
    dotted : bool
        Whether the place has a dot, which the name goes beside.
    frame : Box
        Left, top, right and bottom of the frame in mm.

    Returns
    -------
    tuple[float, str]
        How far across it goes in mm, and which part of it goes there:
        ``start``, ``middle`` or ``end``.
    """
    width = len(name) * NAME_SIZE * LETTER
    left = spot.x + (DOT if dotted else -width / 2)
    if left + width > frame[2] - HALO:
        return (spot.x - DOT if dotted else frame[2] - HALO), 'end'
    if left < frame[0] + HALO:
        return frame[0] + HALO, 'start'
    return (left, 'start') if dotted else (spot.x, 'middle')


def write_svg(*, root: Element, path: Path) -> None:
    """Write a drawing to a file.

    Parameters
    ----------
    root : Element
        The root of the SVG.
    path : Path
        The file. Its folder is made if needed.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    ElementTree(root).write(path, encoding='utf-8', xml_declaration=True)


def _frame_rect(
    *, parent: Element, sheet: Sheet, fill: str | None = None,
) -> None:
    """Draw a rectangle that fills the map frame.

    Parameters
    ----------
    parent : Element
        The element to draw into.
    sheet : Sheet
        The sheet.
    fill : str | None
        Its colour.
    """
    left, top, right, bottom = sheet.frame
    add(
        parent, 'rect', x=left, y=top, width=right - left,
        height=bottom - top, fill=fill,
    )


def _draw_lines(
    *,
    parent: Element,
    paths: Mapping[str, str],
    styles: Mapping[Layer, tuple[str, float]],
) -> None:
    """Draw line layers, the first at the bottom.

    Parameters
    ----------
    parent : Element
        The element to draw into.
    paths : Mapping[str, str]
        Path data by layer. Layers may be missing.
    styles : Mapping[Layer, tuple[str, float]]
        Colour, and width in mm, by layer.
    """
    for layer, (colour, width) in styles.items():
        if layer in paths:
            add(
                parent,
                'path',
                d=paths[layer],
                fill='none',
                stroke=colour,
                stroke_width=width,
                stroke_linecap='round',
                stroke_linejoin='round',
            )
