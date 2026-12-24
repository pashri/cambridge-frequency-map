"""The map, drawn as an SVG at true size."""
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final, TypedDict, cast
from xml.etree.ElementTree import Element, ElementTree

import geopandas as gpd
import pandas as pd
import shapely
from shapely import LineString
from shapely.geometry.base import BaseGeometry
from shapely.ops import substring

from cfm.basemap import Layer
from cfm.elements import add, path_data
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
ROUTE_COLOURS: Final[tuple[str, ...]] = (
    '#40106E', '#C2316B', '#F08A24', '#1467B8',
    '#2C8C4A', '#7A4B2A', '#4FA3A0', '#57534A',
)
ROUTE_WIDTH: Final[float] = 0.35  # mm
COACH_DASH: Final[str] = '1.2 0.8'  # mm
INK: Final[str] = '#2B2B2B'
FONT: Final[str] = 'Helvetica, Arial, sans-serif'
NAME_SIZE: Final[float] = 2.4  # mm
BASELINE: Final[float] = 0.35  # of the size, from middle to baseline
DOT_KINDS: Final[frozenset[str]] = frozenset({'station', 'park_and_ride'})
DOT: Final[float] = 1.2  # mm across
CREDIT: Final[str] = (
    'Map data © OpenStreetMap contributors, openstreetmap.org/copyright'
)
CREDIT_DROP: Final[float] = 4  # mm from the frame to the baseline
ROUTE_KEY: Final[list[str]] = ['operator', 'route']

type Span = tuple[float, float]  # metres along an edge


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


def route_lines(
    *,
    steps: pd.DataFrame,
    calls: pd.DataFrame,
    patterns: pd.DataFrame,
    streets: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    """Merge the paths of each route into one geometry.

    Parameters
    ----------
    steps : pd.DataFrame
        Edges of every path. A leg starts on the edge the last one ended on.
    calls : pd.DataFrame
        Stops of every path. Each run is cut at its first and last.
    patterns : pd.DataFrame
        The stop patterns.
    streets : gpd.GeoDataFrame
        The street edges.

    Returns
    -------
    gpd.GeoDataFrame
        ``operator``, ``route``, ``coach`` and geometry, in the order of the
        first two. A stretch used more than once is there once, and a route
        with no path is left out.
    """
    shapes = streets.set_index('edge_id').geometry
    spans = step_spans(steps=steps, calls=calls, lengths=shapes.length).merge(
        patterns[['pattern_id', *ROUTE_KEY, 'coach']], on='pattern_id',
    )
    routes = [
        (
            *key,
            bool(group['coach'].iloc[0]),
            _merged(spans=group, shapes=shapes),
        )
        for key, group in spans.groupby(ROUTE_KEY)
    ]
    return gpd.GeoDataFrame(
        routes,
        columns=[*ROUTE_KEY, 'coach', 'geometry'],
        geometry='geometry',
        crs=streets.crs,
    )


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
    *,
    parent: Element,
    sheet: Sheet,
    base: gpd.GeoDataFrame,
    places: gpd.GeoDataFrame,
) -> None:
    """Draw the ground, its layers and the names of places.

    Parameters
    ----------
    parent : Element
        The element to draw into. Layers run past the frame, so it needs a
        clip path.
    sheet : Sheet
        The sheet.
    base : gpd.GeoDataFrame
        ``layer`` and geometry. Layers may be missing.
    places : gpd.GeoDataFrame
        ``kind``, ``name`` and a point. Those off the sheet are left out.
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
    _draw_places(parent=parent, sheet=sheet, places=places)


def draw_page(
    *, sheet: Sheet, base: gpd.GeoDataFrame, places: gpd.GeoDataFrame,
) -> tuple[Element, Element]:
    """Start a drawing with the base map and the credit.

    Parameters
    ----------
    sheet : Sheet
        The sheet.
    base : gpd.GeoDataFrame
        Layers of the base map.
    places : gpd.GeoDataFrame
        The places to name.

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
    draw_base(parent=content, sheet=sheet, base=base, places=places)
    left, _, _, bottom = sheet.frame
    add(
        root, 'text', CREDIT, x=left, y=bottom + CREDIT_DROP,
        font_size=NAME_SIZE, fill=INK,
    )
    return root, content


def draw_map(*, sheet: Sheet, tables: Tables) -> Element:
    """Draw the base map with a thin line for every route.

    Parameters
    ----------
    sheet : Sheet
        The sheet.
    tables : Tables
        The tables to draw.

    Returns
    -------
    Element
        The root of the SVG, whose unit is 1 mm.
    """
    root, content = draw_page(
        sheet=sheet, base=tables.base, places=tables.places,
    )
    routes = route_lines(
        steps=tables.steps,
        calls=tables.calls,
        patterns=tables.patterns,
        streets=tables.streets,
    )
    _draw_routes(parent=content, sheet=sheet, routes=routes)
    return root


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


def _merged(*, spans: pd.DataFrame, shapes: gpd.GeoSeries) -> BaseGeometry:
    """Join parts of edges into the longest lines possible.

    Parameters
    ----------
    spans : pd.DataFrame
        ``edge_id``, ``start`` and ``stop``. Parts may overlap.
    shapes : gpd.GeoSeries
        Lines by edge id.

    Returns
    -------
    BaseGeometry
        The lines.
    """
    pieces = [
        cast(LineString, substring(shapes[edge_id], start, stop))
        for edge_id, group in spans.groupby('edge_id')
        for start, stop in _joined(
            spans=zip(group['start'], group['stop'], strict=True),
        )
    ]
    return shapely.line_merge(shapely.MultiLineString(pieces))


def _joined(*, spans: Iterable[Span]) -> list[Span]:
    """Join spans that overlap or touch.

    Parameters
    ----------
    spans : Iterable[Span]
        The spans.

    Returns
    -------
    list[Span]
        Spans that are apart, in order. Those with no length are left out.
    """
    joined: list[Span] = []
    for start, stop in sorted(spans):
        if joined and start <= joined[-1][1]:
            joined[-1] = (joined[-1][0], max(stop, joined[-1][1]))
        elif stop > start:
            joined.append((start, stop))
    return joined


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


def _draw_places(
    *, parent: Element, sheet: Sheet, places: gpd.GeoDataFrame,
) -> None:
    """Name the places, with a dot at stations and Park & Ride sites.

    Parameters
    ----------
    parent : Element
        The element to draw into.
    sheet : Sheet
        The sheet.
    places : gpd.GeoDataFrame
        ``kind``, ``name`` and a point.
    """
    group = add(parent, 'g', id='places', fill=INK, font_size=NAME_SIZE)
    shown = places[places.within(shapely.box(*sheet.extent))]
    for kind, name, point in zip(
        shown['kind'], shown['name'], shown.geometry, strict=True,
    ):
        spot = sheet.to_paper(geometry=point)
        dotted = kind in DOT_KINDS
        if dotted:
            add(group, 'circle', cx=spot.x, cy=spot.y, r=DOT / 2)
        add(
            group,
            'text',
            name,
            x=spot.x + (DOT if dotted else 0),
            y=spot.y + BASELINE * NAME_SIZE,
            text_anchor=None if dotted else 'middle',
        )


def _draw_routes(
    *, parent: Element, sheet: Sheet, routes: gpd.GeoDataFrame,
) -> None:
    """Draw one path per route, with coaches dashed.

    Parameters
    ----------
    parent : Element
        The element to draw into.
    sheet : Sheet
        The sheet.
    routes : gpd.GeoDataFrame
        The routes, from `route_lines`.
    """
    group = add(
        parent, 'g', id='routes', fill='none', stroke_width=ROUTE_WIDTH,
        stroke_linejoin='round',
    )
    for index, route in enumerate(routes.itertuples()):
        add(
            group,
            'path',
            id=f'route-{route.operator}-{route.route}',
            d=path_data(geometry=sheet.to_paper(geometry=route.geometry)),
            stroke=ROUTE_COLOURS[index % len(ROUTE_COLOURS)],
            stroke_dasharray=COACH_DASH if route.coach else None,
        )
