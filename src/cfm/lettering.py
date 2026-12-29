"""Drawing the stops, the names and the tags over the lines."""
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final
from xml.etree.ElementTree import Element

import geopandas as gpd
import numpy as np
import shapely
from shapely import LineString, Point, Polygon
from shapely.geometry.base import BaseGeometry

from cfm.busway import casing
from cfm.cover import Cover
from cfm.drawing import BASELINE, DOT, INK, WHITE, Tables
from cfm.elements import add, path_data
from cfm.exits import EdgePlaces, exit_problems
from cfm.icon_marks import REACH, Icon, draw_icons, icon_items
from cfm.label_settings import (
    LabelSettings,
    NameSettings,
    StopMarkSettings,
    TagSettings,
)
from cfm.landmark_names import landmark_items
from cfm.margin import Edge, edge_of
from cfm.names import (
    GREEN,
    LANDMARK,
    LINE,
    SUBURB,
    PlaceName,
    park_and_ride_points,
    place_items,
)
from cfm.pieces import find_pieces, in_order, shown_routes
from cfm.placing import Item, Placed, place
from cfm.plan import LayoutTables, View
from cfm.railway import Station, place_stations
from cfm.ribbons import Cloth
from cfm.settings import LineSettings, Settings
from cfm.sheet import Sheet
from cfm.signs import Sign
from cfm.stop_marks import StopMark, place_stops
from cfm.street_names import Named, StreetName, street_items
from cfm.tag_drawing import draw_tag
from cfm.tags import Tag, tag_items
from cfm.typeface import unknown_letters

NAME_HALO: Final[Mapping[str, object]] = {  # white round a name
    'stroke': WHITE,
    'stroke_width': 0.7,  # mm, both sides together
    'stroke_linejoin': 'round',
    'paint_order': 'stroke',
}
STREET_INK: Final[str] = '#3A3A3A'
INKS: Final[Mapping[str, str]] = {  # of names by kind of place
    SUBURB: '#5A5A55', LANDMARK: '#7A5C3E', GREEN: '#4B6B3A',
}
SPARE: Final[float] = 6  # mm of line past each end of a street's name
SPOT_EDGE: Final[float] = 0.4  # mm of white round the dot of a Park & Ride
SPOT_ROOM: Final[float] = 0.7  # mm from its middle that is kept clear
SHOWN: Final[float] = 1  # mm of line in the frame for a route to need a tag


@dataclass(frozen=True, kw_only=True)
class Lettering:
    """What goes over the lines of a drawing.

    Attributes
    ----------
    marks : tuple[StopMark, ...]
        The stops.
    signs : Mapping[str, Sign]
        What the tag of each route says.
    tags : tuple[Placed[Tag], ...]
        The groups of tags.
    places : tuple[Placed[PlaceName] | Placed[Icon], ...]
        The names of the places and the landmarks, and the icons.
    streets : tuple[Placed[StreetName], ...]
        The names of the streets.
    spots : tuple[Point, ...]
        The dots of the Park & Rides, in mm.
    stations : tuple[Station, ...]
        The stations.
    busway : tuple[BaseGeometry, BaseGeometry]
        The edge and the white of the street under the lines on the Busway.
    edge : Edge | None
        What goes in the margin. None for an inset.
    labels : LabelSettings
        Sizes of everything.
    """

    marks: tuple[StopMark, ...]
    signs: Mapping[str, Sign]
    tags: tuple[Placed[Tag], ...]
    places: tuple[Placed[PlaceName] | Placed[Icon], ...]
    streets: tuple[Placed[StreetName], ...]
    spots: tuple[Point, ...]
    stations: tuple[Station, ...]
    busway: tuple[BaseGeometry, BaseGeometry]
    edge: Edge | None
    labels: LabelSettings


@dataclass(frozen=True, kw_only=True)
class LabelInputs:
    """What the stops, the names and the tags are made from.

    Attributes
    ----------
    layout : LayoutTables
        What the lines were made from.
    tables : Tables
        The stops, the places and the timetable.
    signs : Mapping[str, Sign]
        What the tag of each route says.
    labels : LabelSettings
        Sizes of everything.
    settings : Settings
        The map's settings.
    railway : Sequence[LineString]
        The railway in metres.
    names : Named
        The names along each street.
    places : EdgePlaces
        Where the lines go past the edge of the map.
    landmarks : gpd.GeoDataFrame
        The landmarks to name.
    icons : gpd.GeoDataFrame
        Where the icons are.
    """

    layout: LayoutTables
    tables: Tables
    signs: Mapping[str, Sign]
    labels: LabelSettings
    settings: Settings
    railway: Sequence[LineString]
    names: Named
    places: EdgePlaces
    landmarks: gpd.GeoDataFrame
    icons: gpd.GeoDataFrame


def letter_view(
    *, view: View, cloth: Cloth, inputs: LabelInputs,
) -> tuple[Lettering, list[str]]:
    """Find a place for everything that goes over the lines.

    Parameters
    ----------
    view : View
        The drawing.
    cloth : Cloth
        Its lines.
    inputs : LabelInputs
        What to make it from.

    Returns
    -------
    tuple[Lettering, list[str]]
        What to draw, and one problem for each thing with no place.
    """
    labels = inputs.labels
    marks, problems = place_stops(
        sheet=view.sheet,
        cloth=cloth,
        stops=inputs.tables.stops,
        calls=inputs.tables.calls,
        routes=inputs.layout.routes,
        settings=labels.stops,
    )
    places = inputs.tables.places
    spots = park_and_ride_points(sheet=view.sheet, places=places)
    stations = place_stations(
        sheet=view.sheet, places=places, lines=inputs.railway,
    )
    placed, left = place(
        items=_items(view=view, cloth=cloth, marks=marks, inputs=inputs),
        reserved=np.array([
            *(spot.buffer(SPOT_ROOM).bounds for spot in spots),
            *(station.outline.bounds for station in stations),
        ]).reshape((-1, 4)),
    )
    tags = _of_kind(kind=Tag, placed=placed)
    problems += tag_problems(
        sheet=view.sheet,
        cloth=cloth,
        placed=tags,
        left=[item for item in left if isinstance(item.thing, Tag)],
    )
    problems += name_problems(placed=placed, left=left)
    edge = _edge(view=view, cloth=cloth, inputs=inputs)
    if edge:
        problems += exit_problems(
            sheet=view.sheet, exits=edge.exits, places=inputs.places,
        )
    return Lettering(
        marks=tuple(marks),
        signs=inputs.signs,
        tags=tags,
        places=(
            *_of_kind(kind=PlaceName, placed=placed),
            *_of_kind(kind=Icon, placed=placed),
        ),
        streets=_of_kind(kind=StreetName, placed=placed),
        spots=tuple(spots),
        stations=tuple(stations),
        busway=casing(
            sheet=view.sheet,
            cloth=cloth,
            network=inputs.layout.network,
            names=inputs.names,
        ),
        edge=edge,
        labels=labels,
    ), [f'{view.name}: {problem}' for problem in problems]


def _edge(*, view: View, cloth: Cloth, inputs: LabelInputs) -> Edge | None:
    """Lay out the margin of the main map.

    Parameters
    ----------
    view : View
        The drawing.
    cloth : Cloth
        Its lines.
    inputs : LabelInputs
        What to make it from.

    Returns
    -------
    Edge | None
        The margin, or None for an inset.
    """
    if view.name != 'main':
        return None
    return edge_of(
        sheet=view.sheet,
        cloth=cloth,
        places=inputs.places,
        signs=inputs.signs,
        settings=inputs.labels.tags,
    )


def _items(
    *,
    view: View,
    cloth: Cloth,
    marks: Sequence[StopMark],
    inputs: LabelInputs,
) -> list[Item[Any]]:
    """List everything that needs a place.

    Parameters
    ----------
    view : View
        The drawing.
    cloth : Cloth
        Its lines.
    marks : Sequence[StopMark]
        Its stops.
    inputs : LabelInputs
        What to make it from.

    Returns
    -------
    list[Item[Any]]
        The tags, the icons, and the names of the places, landmarks and
        streets.
    """
    labels = inputs.labels
    cover = Cover(
        sheet=view.sheet, cloth=cloth, marks=marks, railway=inputs.railway,
    )
    return [
        *tag_items(
            view=view,
            cloth=cloth,
            pieces=find_pieces(
                view=view,
                cloth=cloth,
                centre=_centre(view=view, settings=inputs.settings),
                settings=labels.tags,
            ),
            signs=inputs.signs,
            cover=cover,
            settings=labels.tags,
        ),
        *place_items(
            sheet=view.sheet,
            cloth=cloth,
            places=inputs.tables.places,
            cover=cover,
            labels=labels,
        ),
        *landmark_items(
            sheet=view.sheet,
            cloth=cloth,
            landmarks=inputs.landmarks,
            cover=cover,
            size=labels.names.landmark,
        ),
        *icon_items(
            sheet=view.sheet,
            cloth=cloth,
            icons=inputs.icons,
            cover=cover,
            size=labels.names.icon,
            reach=REACH[view.name != 'main'],
        ),
        *street_items(
            view=view,
            cloth=cloth,
            layout=inputs.layout,
            names=inputs.names,
            cover=cover,
            settings=labels.names,
        ),
    ]


def _of_kind[T](
    *, kind: type[T], placed: Sequence[Placed[Any]],
) -> tuple[Placed[T], ...]:
    """Pick out the things of one kind.

    Parameters
    ----------
    kind : type[T]
        The kind.
    placed : Sequence[Placed[Any]]
        Everything with a place.

    Returns
    -------
    tuple[Placed[T], ...]
        Those of the kind.
    """
    return tuple(put for put in placed if isinstance(put.item.thing, kind))


def _centre(*, view: View, settings: Settings) -> Polygon | None:
    """Find the ground of the city centre's inset on the main map.

    Parameters
    ----------
    view : View
        The drawing.
    settings : Settings
        The map's settings.

    Returns
    -------
    Polygon | None
        The ground in mm, or None in an inset.
    """
    if view.name != 'main':
        return None
    return view.sheet.to_paper(
        geometry=shapely.box(*settings.insets.centre),
    )


def tag_problems(
    *,
    sheet: Sheet,
    cloth: Cloth,
    placed: Sequence[Placed[Tag]],
    left: Sequence[Item[Tag]],
) -> list[str]:
    """Find the routes without a tag and the tags without a place.

    Parameters
    ----------
    sheet : Sheet
        The sheet.
    cloth : Cloth
        The lines on it.
    placed : Sequence[Placed[Tag]]
        The groups with a place.
    left : Sequence[Item[Tag]]
        Those without.

    Returns
    -------
    list[str]
        One problem for each route, one for each group that has to be there,
        and one with the number of others. Empty when fine.
    """
    frame = shapely.box(*sheet.frame)
    shown = {
        route
        for ribbon in cloth.ribbons
        if ribbon.tips[0][0] == ribbon.tips[1][0]
        and ribbon.line.intersection(frame).length > SHOWN
        for routes in shown_routes(
            cloth=cloth, street=ribbon.tips[0][0][0], routes=ribbon.routes,
        )
        for route in routes
    }
    tagged = {route for tag in placed for route in tag.item.thing.routes}
    others = Counter(
        item.thing.reason.value for item in left if not item.must
    )
    return [
        *(f'no tag for {route}' for route in in_order(routes=shown - tagged)),
        *(f'no room for {item.name}' for item in left if item.must),
        *([
            'no room for some tags: ' + ', '.join(
                f'{count} {reason}'
                for reason, count in sorted(others.items())
            ),
        ] if others else []),
    ]


def name_problems(
    *, placed: Sequence[Placed[Any]], left: Sequence[Item[Any]],
) -> list[str]:
    """Find the names without a place, and those that may not fit.

    Parameters
    ----------
    placed : Sequence[Placed[Any]]
        Everything with a place.
    left : Sequence[Item[Any]]
        Everything without.

    Returns
    -------
    list[str]
        One problem for each place, one for all the landmarks, one for all
        the icons, one for all the streets, and one for each name with a
        letter whose width is a guess. Empty when fine.
    """
    names = [
        put.item.thing.name
        for put in placed
        if isinstance(put.item.thing, (PlaceName, StreetName))
    ]
    streets = sorted({
        item.name for item in left if isinstance(item.thing, StreetName)
    } - {put.item.name for put in placed})
    names_left = [item for item in left if isinstance(item.thing, PlaceName)]
    landmarks = [
        item for item in names_left if item.thing.kind in {LANDMARK, GREEN}
    ]
    icons = sorted(
        item.thing.name for item in left if isinstance(item.thing, Icon)
    )
    return [
        *(
            f'no room for {item.name}'
            for item in names_left
            if item.thing.kind not in {LANDMARK, GREEN}
        ),
        *([
            'no room to name the landmarks ' + ', '.join(
                sorted(item.thing.name for item in landmarks)
            ),
        ] if landmarks else []),
        *([f'no room for the icons of {", ".join(icons)}'] if icons else []),
        *([f'no room to name {", ".join(streets)}'] if streets else []),
        *(
            f'the width of {letters} in "{name}" is a guess'
            for name in sorted(set(names))
            if (letters := unknown_letters(text=name))
        ),
    ]


def draw_stops(
    *,
    parent: Element,
    marks: Sequence[StopMark],
    settings: StopMarkSettings,
    lines: LineSettings,
) -> None:
    """Draw the dots of each stop.

    Parameters
    ----------
    parent : Element
        The element to draw into.
    marks : Sequence[StopMark]
        The stops.
    settings : StopMarkSettings
        Sizes of the dots.
    lines : LineSettings
        Colour of each class.
    """
    group = add(parent, 'g', id='stops')
    for mark in marks:
        stop = add(
            group, 'g', data_stop=mark.name,
            data_kerbs=' '.join(mark.stops) or None,
        )
        for dot in mark.dots:
            thin = dot.width < settings.thin
            add(
                stop,
                'circle',
                cx=dot.x,
                cy=dot.y,
                r=settings.ringed if thin else settings.dot,
                fill=WHITE,
                stroke=lines.colours[dot.kind] if thin else None,
                stroke_width=settings.ring if thin else None,
            )


def draw_names(
    *, parent: Element, defs: Element, lettering: Lettering,
) -> None:
    """Draw the names of the streets and the places, and the icons.

    Parameters
    ----------
    parent : Element
        The element to draw into.
    defs : Element
        Where the lines that the streets' names are written along go.
    lettering : Lettering
        The names.
    """
    sizes = lettering.labels.names
    group = add(
        parent, 'g', id='street-names', font_size=sizes.street,
        font_style='italic', fill=STREET_INK,
    )
    for number, street in enumerate(lettering.streets):
        add(
            defs, 'path', id=f'street-{number}', d=path_data(
                geometry=_longer(line=street.item.thing.paths[street.choice]),
            ),
        )
    for style in (NAME_HALO, {}):
        layer = add(group, 'g', **style)
        for number, street in enumerate(lettering.streets):
            text = add(layer, 'text')
            add(
                text, 'textPath', street.item.thing.name,
                href=f'#street-{number}', startOffset='50%',
                text_anchor='middle',
            )
    draw_icons(
        parent=parent, placed=_of_kind(kind=Icon, placed=lettering.places),
    )
    group = add(
        parent, 'g', id='places', font_size=sizes.place, fill=INK,
        text_anchor='middle', **NAME_HALO,
    )
    for spot in lettering.spots:
        add(
            group, 'circle', cx=spot.x, cy=spot.y, r=DOT / 2,
            stroke_width=SPOT_EDGE,
        )
    for name in _of_kind(kind=PlaceName, placed=lettering.places):
        _draw_place(parent=group, placed=name, sizes=sizes)


def _longer(*, line: LineString) -> LineString:
    """Make the line that a name is written along longer.

    Parameters
    ----------
    line : LineString
        A point under each letter, in mm.

    Returns
    -------
    LineString
        The line, with room for a font that is wider.
    """
    points = shapely.get_coordinates(line)
    inner = min(2, len(points) - 1)
    first, last = points[0] - points[inner], points[-1] - points[-1 - inner]
    return LineString([
        points[0] + first / np.hypot(*first) * SPARE,
        *points,
        points[-1] + last / np.hypot(*last) * SPARE,
    ])


def _draw_place(
    *, parent: Element, placed: Placed[PlaceName], sizes: NameSettings,
) -> None:
    """Write the name of a place.

    Parameters
    ----------
    parent : Element
        The element to draw into.
    placed : Placed[PlaceName]
        The name.
    sizes : NameSettings
        Sizes of the type in mm.
    """
    place_name = placed.item.thing
    landmark = place_name.kind in {LANDMARK, GREEN}
    size = sizes.landmark if landmark else sizes.place
    left, top, right, bottom = placed.rects()[0].tolist()
    lines = place_name.lines[placed.choice]
    for number, text in enumerate(lines):
        down = (top + bottom) / 2 + size * (
            LINE * (number - (len(lines) - 1) / 2) + BASELINE
        )
        add(
            parent, 'text', text, x=(left + right) / 2, y=down,
            fill=INKS.get(place_name.kind),
            font_size=size if landmark else None,
        )


def draw_tags(
    *,
    parent: Element,
    placed: Sequence[Placed[Tag]],
    signs: Mapping[str, Sign],
    settings: TagSettings,
    lines: LineSettings,
) -> None:
    """Draw the route tags.

    Parameters
    ----------
    parent : Element
        The element to draw into.
    placed : Sequence[Placed[Tag]]
        The groups.
    signs : Mapping[str, Sign]
        What the tag of each route says.
    settings : TagSettings
        Sizes of the tags.
    lines : LineSettings
        Colour of each class.
    """
    group = add(parent, 'g', id='tags', font_weight='bold')
    for tags in placed:
        kind = tags.item.thing.kind
        for route, rect in zip(
            tags.item.thing.routes, tags.rects().tolist(), strict=True,
        ):
            draw_tag(
                parent=group,
                route=route,
                rect=rect,
                sign=signs[route],
                kind=kind,
                sizes=(settings, lines),
            )
