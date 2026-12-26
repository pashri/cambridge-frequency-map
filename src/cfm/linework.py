"""The lines of the map, and the page to check the network."""
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from typing import Final
from xml.etree.ElementTree import Element

import geopandas as gpd
import shapely
from shapely import LineString, Point

from cfm.basemap import Layer
from cfm.busway import draw_busway
from cfm.corrections import Corrections
from cfm.drawing import BASELINE, INK, WHITE, Tables, draw_page, draw_places
from cfm.elements import add, path_data
from cfm.frequency import Frequency
from cfm.lettering import Lettering, draw_names, draw_stops, draw_tags
from cfm.margin import depth, draw_edge
from cfm.network import Network
from cfm.railway import draw_railway, draw_stations
from cfm.ribbons import LEADING, TYPE, Cloth
from cfm.runs import Run, make_runs
from cfm.settings import LineSettings
from cfm.sheet import Sheet

DASHES: Final[Mapping[Frequency, str]] = {  # mm
    Frequency.RARE: '1.1 0.5',
    Frequency.COACH: '2.4 0.7 0.5 0.7',
}
BOX_EDGE: Final[float] = 0.45  # mm

USED: Final[tuple[str, float]] = ('#6F6F6F', 0.15)  # width in mm
NETWORK: Final[tuple[str, float]] = ('#C2316B', 0.4)  # width in mm
NODE_DOT: Final[float] = 0.5  # mm, radius
TURN: Final[tuple[str, float]] = ('#1467B8', 0.3)  # width in mm
TURN_RING: Final[float] = 1.3  # mm, radius
CORRECTION: Final[tuple[str, float]] = ('#2C8C4A', 0.35)  # width in mm
CROSS: Final[str] = 'M-1.2 -1.2L1.2 1.2M-1.2 1.2L1.2 -1.2'  # mm


def draw_map(
    *,
    sheet: Sheet,
    tables: Tables,
    cloth: Cloth,
    settings: LineSettings,
    lettering: Lettering,
    railway: Sequence[LineString] = (),
) -> Element:
    """Draw the lines over the base map.

    Parameters
    ----------
    sheet : Sheet
        The sheet.
    tables : Tables
        The base map and the places.
    cloth : Cloth
        The lines on that sheet.
    settings : LineSettings
        Colour of each class.
    lettering : Lettering
        What goes over the lines.
    railway : Sequence[LineString]
        The railway in metres.

    Returns
    -------
    Element
        The root of the SVG, whose unit is 1 mm.
    """
    base = tables.base
    root, content = draw_page(
        sheet=sheet,
        base=base[base['layer'] != Layer.RAIL],
        drop=depth(sheet=sheet, edge=lettering.edge) if lettering.edge else 0,
    )
    draw_railway(parent=content, sheet=sheet, lines=railway)
    draw_busway(parent=content, shapes=lettering.busway)
    draw_ribbons(parent=content, cloth=cloth, settings=settings)
    draw_stops(
        parent=content,
        marks=lettering.marks,
        settings=lettering.labels.stops,
        lines=settings,
    )
    draw_boxes(parent=content, cloth=cloth)
    draw_stations(parent=content, stations=lettering.stations)
    defs = root.find('defs')
    assert defs is not None
    draw_names(parent=content, defs=defs, lettering=lettering)
    draw_tags(
        parent=content,
        placed=lettering.tags,
        signs=lettering.signs,
        settings=lettering.labels.tags,
        lines=settings,
    )
    if lettering.edge:
        draw_edge(
            parent=root,
            sheet=sheet,
            edge=lettering.edge,
            signs=lettering.signs,
            settings=lettering.labels.tags,
            lines=settings,
        )
    return root


def draw_ribbons(
    *, parent: Element, cloth: Cloth, settings: LineSettings,
) -> None:
    """Draw the lines, each over a white edge, with the best class on top.

    Parameters
    ----------
    parent : Element
        The element to draw into.
    cloth : Cloth
        The lines.
    settings : LineSettings
        Colour of each class.
    """
    group = add(parent, 'g', id='lines', stroke_linejoin='round')
    for run in make_runs(ribbons=cloth.ribbons):
        if not run.edge.is_empty:
            add(
                group,
                'path',
                class_='edge',
                d=path_data(geometry=run.edge),
                fill=WHITE,
                fill_rule='evenodd',
            )
        colour = settings.colours[run.kind]
        _draw_run(parent=group, run=run, colour=colour)
        if not run.specks.is_empty:
            add(
                group,
                'path',
                class_='speck',
                d=path_data(geometry=run.specks),
                fill=colour,
            )


def _draw_run(*, parent: Element, run: Run, colour: str) -> None:
    """Draw a path for each part of a run.

    Parameters
    ----------
    parent : Element
        The element to draw into.
    run : Run
        The run. Its dashes run on from part to part.
    colour : str
        Its colour.
    """
    dashes = DASHES.get(run.kind)
    for part in run.parts:
        add(
            parent,
            'path',
            class_=run.kind.value,
            data_routes=' '.join(part.routes),
            d=path_data(geometry=part.line),
            fill='none',
            stroke=colour,
            stroke_width=run.width,
            stroke_dasharray=dashes,
            stroke_dashoffset=part.offset if dashes else None,
        )


def draw_boxes(*, parent: Element, cloth: Cloth) -> None:
    """Draw the boxes, each with its label in the middle.

    Parameters
    ----------
    parent : Element
        The element to draw into.
    cloth : Cloth
        The boxes.
    """
    group = add(parent, 'g', id='boxes')
    for node, outline in cloth.outlines.items():
        add(
            group,
            'path',
            d=path_data(geometry=outline),
            fill=WHITE,
            stroke=INK,
            stroke_width=BOX_EDGE,
            stroke_linejoin='round',
        )
        middle, label = outline.centroid, cloth.labels[node]
        top = middle.y - (len(label) - 1) / 2 * LEADING * TYPE
        for line, text in enumerate(label):
            add(
                group,
                'text',
                text,
                x=middle.x,
                y=top + (line * LEADING + BASELINE) * TYPE,
                font_size=TYPE,
                font_weight='bold',
                text_anchor='middle',
                fill=INK,
            )


def draw_network(
    *,
    sheet: Sheet,
    tables: Tables,
    network: Network,
    corrections: Corrections,
    turns: Sequence[tuple[str, Point]],
) -> Element:
    """Draw a page to check the network by eye.

    Parameters
    ----------
    sheet : Sheet
        The sheet.
    tables : Tables
        The base map and the places. All of its streets are drawn.
    network : Network
        The network.
    corrections : Corrections
        The corrections.
    turns : Sequence[tuple[str, Point]]
        Pattern id and place of each turn-back.

    Returns
    -------
    Element
        The root of the SVG, whose unit is 1 mm. A node's title is its
        easting and northing, as a point of ``layout.toml``.
    """
    root, content = draw_page(sheet=sheet, base=tables.base)
    draw_places(parent=content, sheet=sheet, places=tables.places)
    _draw_used(parent=content, sheet=sheet, streets=tables.streets)
    _draw_streets(parent=content, sheet=sheet, network=network)
    _draw_corrections(parent=content, sheet=sheet, corrections=corrections)
    _draw_turns(parent=content, sheet=sheet, turns=turns)
    _draw_nodes(parent=content, sheet=sheet, network=network)
    return root


def _draw_used(
    *, parent: Element, sheet: Sheet, streets: gpd.GeoDataFrame,
) -> None:
    """Draw the streets that buses use as one thin path.

    Parameters
    ----------
    parent : Element
        The element to draw into.
    sheet : Sheet
        The sheet.
    streets : gpd.GeoDataFrame
        The streets.
    """
    lines = shapely.MultiLineString(streets.geometry.tolist())
    add(
        _line_group(parent=parent, name='used-streets', style=USED),
        'path',
        d=path_data(geometry=sheet.to_paper(geometry=lines)),
    )


def _draw_streets(
    *, parent: Element, sheet: Sheet, network: Network,
) -> None:
    """Draw one path for each street of the network.

    Parameters
    ----------
    parent : Element
        The element to draw into.
    sheet : Sheet
        The sheet.
    network : Network
        The network.
    """
    group = _line_group(parent=parent, name='network', style=NETWORK)
    for street in network.streets.values():
        add(
            group,
            'path',
            d=path_data(geometry=sheet.to_paper(geometry=street.line)),
        )


def _draw_corrections(
    *, parent: Element, sheet: Sheet, corrections: Corrections,
) -> None:
    """Draw a cross at every point of every correction.

    Parameters
    ----------
    parent : Element
        The element to draw into.
    sheet : Sheet
        The sheet.
    corrections : Corrections
        The corrections. Shared routes have no place.
    """
    group = _line_group(parent=parent, name='corrections', style=CORRECTION)
    for title, point in _marks(corrections=corrections):
        spot = sheet.to_paper(geometry=point)
        cross = add(
            group,
            'path',
            d=CROSS,
            transform=f'translate({spot.x:.2f} {spot.y:.2f})',
        )
        add(cross, 'title', title)


def _marks(*, corrections: Corrections) -> Iterator[tuple[str, Point]]:
    """List the points of the corrections.

    Parameters
    ----------
    corrections : Corrections
        The corrections.

    Yields
    ------
    tuple[str, Point]
        Kind and name of the correction, and one of its points.
    """
    for join in corrections.joins:
        yield from ((f'join "{join.name}"', at) for at in join.points)
    for loop in corrections.collapses:
        yield f'collapse "{loop.name}"', loop.inside
    for loop in corrections.keeps:
        yield f'keep "{loop.name}"', loop.inside
    for box in corrections.boxes:
        yield from ((f'box "{box.name}"', at) for at in box.points)
    for area in corrections.areas:
        yield f'by_class "{area.name}"', area.centre


def _draw_turns(
    *, parent: Element, sheet: Sheet, turns: Sequence[tuple[str, Point]],
) -> None:
    """Draw a ring where patterns turn back.

    Parameters
    ----------
    parent : Element
        The element to draw into.
    sheet : Sheet
        The sheet.
    turns : Sequence[tuple[str, Point]]
        Pattern id and place of each turn. Those at one place share a ring,
        whose title is the patterns.
    """
    patterns: defaultdict[Point, set[str]] = defaultdict(set)
    for pattern_id, point in turns:
        patterns[point].add(pattern_id)
    group = _line_group(parent=parent, name='turn-backs', style=TURN)
    for point, found in patterns.items():
        spot = sheet.to_paper(geometry=point)
        ring = add(group, 'circle', cx=spot.x, cy=spot.y, r=TURN_RING)
        add(ring, 'title', ', '.join(sorted(found)))


def _draw_nodes(
    *, parent: Element, sheet: Sheet, network: Network,
) -> None:
    """Draw a dot at every node.

    Parameters
    ----------
    parent : Element
        The element to draw into.
    sheet : Sheet
        The sheet.
    network : Network
        The network.
    """
    group = add(parent, 'g', id='nodes', fill=INK)
    for point in network.nodes.values():
        spot = sheet.to_paper(geometry=point)
        dot = add(group, 'circle', cx=spot.x, cy=spot.y, r=NODE_DOT)
        add(dot, 'title', f'[{point.x:.0f}, {point.y:.0f}]')


def _line_group(
    *, parent: Element, name: str, style: tuple[str, float],
) -> Element:
    """Add a group of lines with no fill.

    Parameters
    ----------
    parent : Element
        The element to add to.
    name : str
        Id of the group.
    style : tuple[str, float]
        Colour, and width in mm.

    Returns
    -------
    Element
        The group.
    """
    colour, width = style
    return add(
        parent, 'g', id=name, fill='none', stroke=colour, stroke_width=width,
        stroke_linecap='round', stroke_linejoin='round',
    )
