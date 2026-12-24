"""A picture of one path on the base map."""
import math
from collections.abc import Iterator, Sequence
from typing import Final, NamedTuple, cast
from xml.etree.ElementTree import Element

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from numpy.typing import NDArray
from shapely import LineString, MultiLineString, Point
from shapely.geometry.base import BaseGeometry
from shapely.ops import substring

from cfm.drawing import (
    BASELINE,
    FONT,
    INK,
    Tables,
    draw_base,
    draw_places,
    step_spans,
)
from cfm.elements import add, path_data
from cfm.settings import Box
from cfm.sheet import MILLIMETRES, Sheet, grown

SURROUND: Final[float] = 500  # metres kept around a path
MARGIN: Final[float] = 10  # mm of paper around the map
FRAME_CLIP: Final[str] = 'url(#frame)'
PAPER: Final[str] = '#FFFFFF'
PATH: Final[str] = '#C2316B'
STRAY: Final[str] = '#1467B8'
PATH_WIDTH: Final[float] = 1  # mm
GRID_STEP: Final[int] = 1000  # metres
GRID_COLOUR: Final[str] = '#7F8C99'
GRID_WIDTH: Final[float] = 0.15  # mm
GRID_SIZE: Final[float] = 2.2  # mm
GRID_DROP: Final[float] = BASELINE * GRID_SIZE  # mm
GRID_GAP: Final[float] = 1  # mm from the frame to a label
ARROW_STEP: Final[float] = 20  # mm along the path
ARROW_REACH: Final[float] = 0.8  # mm either side, to find the direction
ARROW_SHIFT: Final[float] = 1.7  # mm to the left of the path
ARROW: Final[str] = 'M-1.6 -0.35H0.2V-1L1.8 0L0.2 1V0.35H-1.6Z'
ARROW_SIZE: Final[float] = 1.8  # mm from its middle to its tip
HALO: Final[float] = 0.6  # mm
STOP_DOT: Final[float] = 0.6  # mm, radius
NUMBER_SIZE: Final[float] = 2.8  # mm
NUMBER_WIDTH: Final[float] = 0.6  # of the size, for each digit
NUMBER_RINGS: Final[tuple[float, ...]] = (2.6, 3.8, 5.2, 7, 9, 12)  # mm
NUMBER_ANGLES: Final[int] = 16
LEADER_WIDTH: Final[float] = 0.2  # mm
HIDING: Final[float] = 1000  # cost of covering a dot, number or arrow
CROSSING: Final[float] = 3  # cost of covering the path


class Arrow(NamedTuple):
    """An arrow beside a path."""

    x: float  # mm
    y: float  # mm
    angle: float  # degrees clockwise from east


def draw_pattern(
    *, pattern_id: str, tables: Tables, extent: Box, scale: int,
) -> Element:
    """Draw the path of a pattern on the base map.

    Parameters
    ----------
    pattern_id : str
        The pattern. Part of its path is within the extent.
    tables : Tables
        The tables.
    extent : Box
        Ground the map shows, in metres.
    scale : int
        Ground distance over paper distance.

    Returns
    -------
    Element
        The root of an SVG whose unit is 1 mm.
    """
    pieces = leg_pieces(pattern_id=pattern_id, tables=tables)
    sheet = _crop(pieces=pieces, extent=extent, scale=scale)
    root, ground = _blank(sheet=sheet)
    draw_base(
        parent=ground,
        sheet=sheet,
        base=_cut(base=tables.base, box=sheet.extent),
    )
    draw_places(parent=ground, sheet=sheet, places=tables.places)
    _draw_grid(parent=root, sheet=sheet)
    # The path goes over the grid and is cut at the frame.
    over = add(root, 'g', clip_path=FRAME_CLIP)
    runs = _run_lines(pieces=pieces, sheet=sheet)
    _draw_path(parent=over, name='path', lines=runs, colour=PATH)
    strays = pieces.geometry[pieces['stray']]
    if not strays.empty:
        _draw_path(
            parent=over,
            name='stray',
            lines=[sheet.to_paper(geometry=line) for line in strays],
            colour=STRAY,
        )
    arrows = [
        arrow for run in runs for arrow in _arrows(line=run, sheet=sheet)
    ]
    _draw_arrows(parent=root, arrows=arrows)
    _draw_stops(
        parent=root,
        sheet=sheet,
        stops=numbered_stops(pattern_id=pattern_id, tables=tables),
        path=MultiLineString(runs),
        arrows=arrows,
    )
    return root


def _blank(*, sheet: Sheet) -> tuple[Element, Element]:
    """Start a drawing.

    Parameters
    ----------
    sheet : Sheet
        The sheet.

    Returns
    -------
    tuple[Element, Element]
        The root, and a group in it that is cut at the map frame.
    """
    width, height = f'{sheet.width:g}', f'{sheet.height:g}'
    root = Element('svg', {
        'xmlns': 'http://www.w3.org/2000/svg',
        'width': f'{width}mm',
        'height': f'{height}mm',
        'viewBox': f'0 0 {width} {height}',
        'font-family': FONT,
    })
    left, top, right, bottom = sheet.frame
    clip = add(add(root, 'defs'), 'clipPath', id='frame')
    add(clip, 'rect', x=left, y=top, width=right - left, height=bottom - top)
    add(root, 'rect', width=width, height=height, fill=PAPER)
    return root, add(root, 'g', clip_path=FRAME_CLIP)


def numbered_stops(*, pattern_id: str, tables: Tables) -> gpd.GeoDataFrame:
    """Number the calls of a pattern.

    Parameters
    ----------
    pattern_id : str
        The pattern.
    tables : Tables
        The tables.

    Returns
    -------
    gpd.GeoDataFrame
        ``run``, ``seq``, ``number``, ``stop_id``, ``name`` and the place of
        the stop, in order. Numbers count from 1. A run that starts at the
        stop where the one before ended keeps its number.
    """
    calls = tables.calls[tables.calls['pattern_id'].eq(pattern_id)]
    calls = calls.sort_values(['run', 'seq']).reset_index(drop=True)
    again = calls['seq'].eq(0) & calls['stop_id'].eq(
        calls['stop_id'].shift(),
    )
    stops = tables.stops.set_index('stop_id').loc[calls['stop_id']]
    return gpd.GeoDataFrame(
        {
            'run': calls['run'],
            'seq': calls['seq'],
            'number': (~again).cumsum(),
            'stop_id': calls['stop_id'],
            'name': stops['name'].to_numpy(),
        },
        geometry=stops.geometry.to_numpy(),
        crs=tables.stops.crs,
    )


def leg_pieces(*, pattern_id: str, tables: Tables) -> gpd.GeoDataFrame:
    """Cut a path into the part of each edge that each leg covers.

    Parameters
    ----------
    pattern_id : str
        The pattern.
    tables : Tables
        The tables.

    Returns
    -------
    gpd.GeoDataFrame
        ``run``, ``leg``, ``edge_id``, ``stray`` and a line that points along
        travel, in order. Parts with no length are left out.
    """
    streets = tables.streets.set_index('edge_id').geometry
    steps = tables.steps[tables.steps['pattern_id'].eq(pattern_id)]
    calls = tables.calls[tables.calls['pattern_id'].eq(pattern_id)]
    # Each leg goes to `step_spans` as a run with two calls.
    ends = pd.concat([
        calls.assign(leg=calls['seq'] - back) for back in (0, 1)
    ])
    spans = step_spans(
        steps=steps.assign(pattern_id=steps['run'], run=steps['leg'], leg=0),
        calls=ends.assign(pattern_id=ends['run'], run=ends['leg']),
        lengths=streets.length,
    ).drop(columns='leg').rename(columns={'pattern_id': 'run', 'run': 'leg'})
    spans = spans[spans['stop'].gt(spans['start'])]
    checked = tables.checks['pattern_id'].eq(pattern_id)
    strays = tables.checks.loc[checked, 'strays'].explode()
    lines = [
        cast(
            LineString,
            substring(streets[edge], *(
                (start, stop) if forward else (stop, start)
            )),
        )
        for edge, forward, start, stop in zip(
            spans['edge_id'],
            spans['forward'],
            spans['start'],
            spans['stop'],
            strict=True,
        )
    ]
    return gpd.GeoDataFrame(
        {
            'run': spans['run'].to_numpy(),
            'leg': spans['leg'].to_numpy(),
            'edge_id': spans['edge_id'].to_numpy(),
            'stray': spans['edge_id'].isin(strays).to_numpy(),
        },
        geometry=lines,
        crs=tables.streets.crs,
    )


def on_map(*, pieces: gpd.GeoDataFrame, extent: Box) -> pd.Series:
    """Tell which pieces of a path the map shows.

    Parameters
    ----------
    pieces : gpd.GeoDataFrame
        The path.
    extent : Box
        Ground the map shows, in metres.

    Returns
    -------
    pd.Series
        True for each piece with some length within the extent.
    """
    return pieces.geometry.clip_by_rect(*extent).length.gt(0)


def _crop(*, pieces: gpd.GeoDataFrame, extent: Box, scale: int) -> Sheet:
    """Make a sheet that shows a path and its surroundings.

    Parameters
    ----------
    pieces : gpd.GeoDataFrame
        The path.
    extent : Box
        Ground the map shows, in metres.
    scale : int
        Ground distance over paper distance.

    Returns
    -------
    Sheet
        The sheet, within the extent and in whole metres.
    """
    shown = pieces.geometry.clip_by_rect(*extent)
    near = grown(box=tuple(shown.total_bounds), margin=SURROUND)
    west, south = (
        math.floor(max(pair)) for pair in zip(near[:2], extent[:2])
    )
    east, north = (
        math.ceil(min(pair)) for pair in zip(near[2:], extent[2:])
    )
    return Sheet(
        width=(east - west) * MILLIMETRES / scale + 2 * MARGIN,
        height=(north - south) * MILLIMETRES / scale + 2 * MARGIN,
        extent=(west, south, east, north),
        scale=scale,
        origin=(MARGIN, MARGIN),
    )


def _cut(*, base: gpd.GeoDataFrame, box: Box) -> gpd.GeoDataFrame:
    """Keep the part of the base map in a box.

    Parameters
    ----------
    base : gpd.GeoDataFrame
        ``layer`` and geometry.
    box : Box
        The box, in metres.

    Returns
    -------
    gpd.GeoDataFrame
        The layers with a little ground around the box.
    """
    return base.set_geometry(
        base.geometry.clip_by_rect(*grown(box=box, margin=SURROUND)),
    )


def _run_lines(
    *, pieces: gpd.GeoDataFrame, sheet: Sheet,
) -> list[LineString]:
    """Join the pieces of each run into a line on paper.

    Parameters
    ----------
    pieces : gpd.GeoDataFrame
        The path.
    sheet : Sheet
        The sheet.

    Returns
    -------
    list[LineString]
        One line per run, in mm and along travel.
    """
    return [
        sheet.to_paper(
            geometry=LineString(
                np.concatenate([line.coords for line in group.geometry]),
            ),
        )
        for _, group in pieces.groupby('run')
    ]


def _arrows(*, line: LineString, sheet: Sheet) -> Iterator[Arrow]:
    """Place arrows along a line.

    Parameters
    ----------
    line : LineString
        The line, in mm and along travel.
    sheet : Sheet
        The sheet.

    Yields
    ------
    Arrow
        An arrow to the left of the line, inside the map frame.
    """
    frame = shapely.box(*sheet.frame)
    for place in np.arange(ARROW_STEP / 2, line.length, ARROW_STEP):
        start, end = (
            line.interpolate(max(place + reach, 0))
            for reach in (-ARROW_REACH, ARROW_REACH)
        )
        angle = math.atan2(end.y - start.y, end.x - start.x)
        middle = line.interpolate(place)
        if frame.covers(middle):
            yield Arrow(
                x=middle.x + ARROW_SHIFT * math.sin(angle),
                y=middle.y - ARROW_SHIFT * math.cos(angle),
                angle=math.degrees(angle),
            )


def _draw_grid(*, parent: Element, sheet: Sheet) -> None:
    """Draw kilometre lines with their eastings and northings.

    Parameters
    ----------
    parent : Element
        The element to draw into.
    sheet : Sheet
        The sheet.
    """
    west, south, east, north = sheet.extent
    group = add(
        parent,
        'g',
        class_='grid',
        fill=INK,
        stroke_width=GRID_WIDTH,
        font_size=GRID_SIZE,
    )
    for easting in _multiples(low=west, high=east):
        x = sheet.to_paper(geometry=Point(easting, north)).x
        _draw_easting(parent=group, sheet=sheet, x=x, text=str(easting))
    for northing in _multiples(low=south, high=north):
        y = sheet.to_paper(geometry=Point(west, northing)).y
        _draw_northing(parent=group, sheet=sheet, y=y, text=str(northing))


def _draw_easting(
    *, parent: Element, sheet: Sheet, x: float, text: str,
) -> None:
    """Draw a line down the map, labelled at both ends.

    Parameters
    ----------
    parent : Element
        The element to draw into.
    sheet : Sheet
        The sheet.
    x : float
        Its place, in mm.
    text : str
        Its label.
    """
    _, top, _, bottom = sheet.frame
    add(parent, 'path', d=f'M{x:g} {top:g}V{bottom:g}', stroke=GRID_COLOUR)
    for y in (top - GRID_GAP, bottom + GRID_GAP + 2 * GRID_DROP):
        add(parent, 'text', text, x=x, y=y, text_anchor='middle')


def _draw_northing(
    *, parent: Element, sheet: Sheet, y: float, text: str,
) -> None:
    """Draw a line across the map, labelled at both ends.

    Parameters
    ----------
    parent : Element
        The element to draw into.
    sheet : Sheet
        The sheet.
    y : float
        Its place, in mm.
    text : str
        Its label.
    """
    left, _, right, _ = sheet.frame
    add(parent, 'path', d=f'M{left:g} {y:g}H{right:g}', stroke=GRID_COLOUR)
    for x, anchor in ((left - GRID_GAP, 'end'), (right + GRID_GAP, 'start')):
        add(parent, 'text', text, x=x, y=y + GRID_DROP, text_anchor=anchor)


def _multiples(*, low: float, high: float) -> range:
    """List the grid lines between two sides.

    Parameters
    ----------
    low, high : float
        The sides, in metres.

    Returns
    -------
    range
        Every multiple of `GRID_STEP` from one side to the other.
    """
    first = math.ceil(low / GRID_STEP) * GRID_STEP
    return range(first, math.floor(high) + 1, GRID_STEP)


def _draw_path(
    *, parent: Element, name: str, lines: Sequence[LineString], colour: str,
) -> None:
    """Draw thick lines as one path.

    Parameters
    ----------
    parent : Element
        The element to draw into.
    name : str
        Its class.
    lines : Sequence[LineString]
        The lines, in mm.
    colour : str
        Its colour.
    """
    add(
        parent,
        'path',
        class_=name,
        d=path_data(geometry=MultiLineString(lines)),
        fill='none',
        stroke=colour,
        stroke_width=PATH_WIDTH,
        stroke_linejoin='round',
        stroke_linecap='round',
    )


def _draw_arrows(*, parent: Element, arrows: Sequence[Arrow]) -> None:
    """Draw arrows with a light edge.

    Parameters
    ----------
    parent : Element
        The element to draw into.
    arrows : Sequence[Arrow]
        The arrows.
    """
    group = add(
        parent,
        'g',
        class_='arrows',
        fill=INK,
        stroke=PAPER,
        stroke_width=HALO,
        paint_order='stroke',
    )
    for arrow in arrows:
        add(
            group,
            'path',
            d=ARROW,
            transform=(
                f'translate({arrow.x:.2f} {arrow.y:.2f}) '
                f'rotate({arrow.angle:.0f})'
            ),
        )


def _draw_stops(
    *,
    parent: Element,
    sheet: Sheet,
    stops: gpd.GeoDataFrame,
    path: MultiLineString,
    arrows: Sequence[Arrow],
) -> None:
    """Draw a dot at each stop, with its number beside it.

    Parameters
    ----------
    parent : Element
        The element to draw into.
    sheet : Sheet
        The sheet. Stops off it are left out.
    stops : gpd.GeoDataFrame
        The stops, from `numbered_stops`.
    path : MultiLineString
        The path, in mm.
    arrows : Sequence[Arrow]
        The arrows beside it.
    """
    shown = stops[stops.within(shapely.box(*sheet.extent))]
    shown = shown.drop_duplicates('number')
    dots = [sheet.to_paper(geometry=point) for point in shown.geometry]
    texts = [str(number) for number in shown['number']]
    spots = _place_numbers(
        texts=texts, dots=dots, sheet=sheet, path=path, arrows=arrows,
    )
    leaders = add(
        parent, 'g', class_='leaders', stroke=INK, stroke_width=LEADER_WIDTH,
    )
    circles = add(
        parent,
        'g',
        class_='stops',
        fill=PAPER,
        stroke=INK,
        stroke_width=LEADER_WIDTH * 2,
    )
    numbers = add(
        parent,
        'g',
        class_='numbers',
        fill=INK,
        stroke=PAPER,
        stroke_width=HALO,
        paint_order='stroke',
        font_size=NUMBER_SIZE,
        font_weight='bold',
        text_anchor='middle',
    )
    for text, dot, spot in zip(texts, dots, spots, strict=True):
        add(leaders, 'line', x1=dot.x, y1=dot.y, x2=spot.x, y2=spot.y)
        add(circles, 'circle', cx=dot.x, cy=dot.y, r=STOP_DOT)
        add(numbers, 'text', text, x=spot.x, y=spot.y + BASELINE * NUMBER_SIZE)


def _place_numbers(
    *,
    texts: Sequence[str],
    dots: Sequence[Point],
    sheet: Sheet,
    path: MultiLineString,
    arrows: Sequence[Arrow],
) -> list[Point]:
    """Find a clear place near its stop for each number.

    Parameters
    ----------
    texts : Sequence[str]
        The numbers.
    dots : Sequence[Point]
        The stops, in mm.
    sheet : Sheet
        The sheet.
    path : MultiLineString
        The path, in mm.
    arrows : Sequence[Arrow]
        The arrows beside it.

    Returns
    -------
    list[Point]
        The middle of each number. One that has no clear place covers as
        little as it can.
    """
    taken: list[BaseGeometry] = [
        *(dot.buffer(STOP_DOT) for dot in dots),
        *(Point(arrow.x, arrow.y).buffer(ARROW_SIZE) for arrow in arrows),
    ]
    band = path.buffer(PATH_WIDTH / 2)
    rings = _ring_offsets()
    spots = []
    for text, dot in zip(texts, dots, strict=True):
        places = rings[:, :2] + [dot.x, dot.y]
        boxes = _number_boxes(places=places, text=text)
        leaders = shapely.linestrings(
            [[[dot.x, dot.y], place] for place in places],
        )
        best = int(np.argmin(
            rings[:, 2]
            + CROSSING * shapely.intersects(boxes, band)
            + HIDING * _hidden(
                boxes=boxes, leaders=leaders, taken=taken, dot=dot,
            )
            + HIDING * ~shapely.covers(shapely.box(*sheet.frame), boxes),
        ))
        spots.append(Point(places[best]))
        taken += [boxes[best], leaders[best]]
    return spots


def _hidden(
    *,
    boxes: NDArray[np.object_],
    leaders: NDArray[np.object_],
    taken: Sequence[BaseGeometry],
    dot: Point,
) -> NDArray[np.int64]:
    """Count what each place for a number would hide.

    Parameters
    ----------
    boxes : NDArray[np.object_]
        The number at each place.
    leaders : NDArray[np.object_]
        The line from the stop to each place.
    taken : Sequence[BaseGeometry]
        Dots, arrows, and numbers that are placed.
    dot : Point
        The stop. Its line may cross what the stop itself is on.

    Returns
    -------
    NDArray[np.int64]
        0 to 2 for each place: one if the number covers something, and one
        if its line does.
    """
    others = [shape for shape in taken if not shape.intersects(dot)]
    return np.add(
        shapely.intersects(boxes, shapely.union_all(taken)),
        shapely.intersects(leaders, shapely.union_all(others)),
        dtype=np.int64,
    )


def _ring_offsets() -> NDArray[np.float64]:
    """List the places around a stop to try for its number.

    Returns
    -------
    NDArray[np.float64]
        Distance right, distance down and distance away in mm, one row per
        place.
    """
    turns = np.arange(NUMBER_ANGLES) * 2 * np.pi / NUMBER_ANGLES
    return np.array([
        (ring * np.cos(turn), ring * np.sin(turn), ring)
        for ring in NUMBER_RINGS
        for turn in turns
    ])


def _number_boxes(
    *, places: NDArray[np.float64], text: str,
) -> NDArray[np.object_]:
    """Outline a number at some places.

    Parameters
    ----------
    places : NDArray[np.float64]
        Middle of the number at each place in mm, one row per place.
    text : str
        The number.

    Returns
    -------
    NDArray[np.object_]
        One box per place.
    """
    half = [len(text) * NUMBER_WIDTH * NUMBER_SIZE / 2, NUMBER_SIZE / 2]
    return np.asarray(shapely.box(*(places - half).T, *(places + half).T))
