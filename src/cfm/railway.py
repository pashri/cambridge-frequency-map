"""The railway as single lines, and its stations."""
from collections.abc import Sequence
from typing import Final, NamedTuple
from xml.etree.ElementTree import Element

import geopandas as gpd
import networkx as nx
import numpy as np
import shapely
from scipy.ndimage import gaussian_filter1d
from shapely import LineString, MultiLineString, Point, Polygon, affinity
from shapely.ops import linemerge

from cfm.basemap import Layer
from cfm.elements import add, path_data
from cfm.settings import NetworkSettings
from cfm.sheet import Sheet
from cfm.skeleton import centre_lines

STUB: Final[float] = 60  # metres; a shorter piece is left out
STEP: Final[float] = 10  # metres between the points of a line
EVEN: Final[float] = 4  # steps that a line is smoothed over
REACH: Final[float] = 100  # metres from a station to its line
STROKES: Final[tuple[tuple[str, float, str | None], ...]] = (
    ('#FFFFFF', 1.1, None), ('#3A3A3A', 0.8, None),
    ('#FFFFFF', 0.48, '2.2 2.2'),
)  # colour, width in mm and dashes in mm, the first at the bottom
BOX: Final[tuple[float, float]] = (3, 1.6)  # mm across the track, and along
BOX_STYLE: Final[tuple[str, str, float]] = (
    '#FFFFFF', '#2B2B2B', 0.35,
)  # fill, edge and width of the edge in mm


class Station(NamedTuple):
    """A station on a drawing.

    Attributes
    ----------
    name : str
        Its name.
    spot : Point
        Its place on the line in mm.
    angle : float
        Which way the line goes there, in degrees.
    """

    name: str
    spot: Point
    angle: float

    @property
    def outline(self) -> Polygon:
        """Return its box, which lies across the line."""
        across, along = BOX
        return affinity.translate(
            affinity.rotate(
                shapely.box(-along / 2, -across / 2, along / 2, across / 2),
                self.angle, origin=(0, 0),
            ),
            self.spot.x, self.spot.y,
        )


def track_lines(
    *, base: gpd.GeoDataFrame, settings: NetworkSettings,
) -> list[LineString]:
    """Merge the tracks into one line for each stretch of railway.

    Parameters
    ----------
    base : gpd.GeoDataFrame
        ``layer`` and geometry, in metres.
    settings : NetworkSettings
        How lines side by side are merged.

    Returns
    -------
    list[LineString]
        The lines in metres. Those of a junction meet at one point.
    """
    tracks = gpd.GeoSeries(
        base.geometry[base['layer'] == Layer.RAIL],
    ).explode(ignore_index=True)
    if tracks.empty:
        return []
    area = shapely.box(*tracks.total_bounds).buffer(1).bounds
    graph = centre_lines(
        streets=tracks, area=area, settings=settings,
    )
    merged = linemerge(MultiLineString(_without_stubs(graph=graph)))
    return [
        _smoothed(line=line)
        for line in shapely.get_parts(shapely.normalize(merged))
    ]


def _without_stubs(*, graph: nx.MultiGraph) -> list[LineString]:
    """Fold the rings and the short links, and drop the short ends.

    Parameters
    ----------
    graph : nx.MultiGraph
        The lines, from `centre_lines`.

    Returns
    -------
    list[LineString]
        The long lines. The ends that a short link joined are one point.
    """
    lines = [
        (start, end, LineString(data['xy']))
        for start, end, data in graph.edges(data=True)
    ]
    short: nx.Graph = nx.Graph()
    short.add_nodes_from(graph)
    short.add_edges_from(
        (start, end)
        for start, end, line in lines
        if line.length < STUB
        and min(graph.degree(start), graph.degree(end)) > 1
    )
    places = {
        node: np.mean(
            [graph.nodes[one]['xy'] for one in sorted(group)], axis=0,
        )
        for group in nx.connected_components(short)
        for node in group
    }
    return [
        _moved(line=line, ends=(
            Point(graph.nodes[start]['xy']), Point(graph.nodes[end]['xy']),
        ), places=(Point(places[start]), Point(places[end])))
        for start, end, line in lines
        if line.length >= STUB
    ]


def _moved(
    *,
    line: LineString,
    ends: tuple[Point, Point],
    places: tuple[Point, Point],
) -> LineString:
    """Move the ends of a line.

    Parameters
    ----------
    line : LineString
        The line, which may run from either of its ends.
    ends : tuple[Point, Point]
        Where its ends are.
    places : tuple[Point, Point]
        Where they go.

    Returns
    -------
    LineString
        The line between the new places.
    """
    points = shapely.get_coordinates(line)
    if ends[0].distance(Point(points[0])) > ends[1].distance(Point(points[0])):
        points = points[::-1]
    return LineString([places[0], *points[1:-1], places[1]])


def _smoothed(*, line: LineString) -> LineString:
    """Take the small bends out of a line.

    Parameters
    ----------
    line : LineString
        The line in metres.

    Returns
    -------
    LineString
        A smoother line with the same ends.
    """
    marks = np.linspace(0, line.length, max(int(line.length / STEP), 3))
    points = shapely.get_coordinates(line.interpolate(marks))
    even = gaussian_filter1d(points, sigma=EVEN, axis=0, mode='nearest')
    even[[0, -1]] = points[[0, -1]]
    return LineString(LineString(even).simplify(0.5).coords)


def place_stations(
    *, sheet: Sheet, places: gpd.GeoDataFrame, lines: Sequence[LineString],
) -> list[Station]:
    """Put the stations on the railway.

    Parameters
    ----------
    sheet : Sheet
        The sheet.
    places : gpd.GeoDataFrame
        ``kind``, ``name`` and a point.
    lines : Sequence[LineString]
        The railway in metres.

    Returns
    -------
    list[Station]
        The stations on the sheet. One that is far from any line stays where
        it is, and its box is level.
    """
    frame = shapely.box(*sheet.frame)
    stations = places[places['kind'] == 'station']
    found = [
        _station(sheet=sheet, name=name, point=point, lines=lines)
        for name, point in zip(
            stations['name'], stations.geometry, strict=True,
        )
    ]
    return [station for station in found if frame.contains(station.spot)]


def _station(
    *, sheet: Sheet, name: str, point: Point, lines: Sequence[LineString],
) -> Station:
    """Put a station on the nearest line.

    Parameters
    ----------
    sheet : Sheet
        The sheet.
    name : str
        Its name.
    point : Point
        Its place in metres.
    lines : Sequence[LineString]
        The railway in metres.

    Returns
    -------
    Station
        The station.
    """
    line = min(lines, key=point.distance, default=None)
    if line is None or line.distance(point) > REACH:
        return Station(name, sheet.to_paper(geometry=point), 90)
    along = line.project(point)
    start, end = shapely.get_coordinates(sheet.to_paper(geometry=LineString([
        line.interpolate(max(along - REACH / 2, 0)),
        line.interpolate(along + REACH / 2),
    ])))
    return Station(
        name, sheet.to_paper(geometry=line.interpolate(along)),
        float(np.degrees(np.arctan2(end[1] - start[1], end[0] - start[0]))),
    )


def draw_railway(
    *, parent: Element, sheet: Sheet, lines: Sequence[LineString],
) -> None:
    """Draw the railway in black and white.

    Parameters
    ----------
    parent : Element
        The element to draw into.
    sheet : Sheet
        The sheet.
    lines : Sequence[LineString]
        The railway in metres.
    """
    group = add(parent, 'g', id=Layer.RAIL, fill='none')
    if not lines:
        return
    data = path_data(geometry=sheet.to_paper(geometry=MultiLineString(lines)))
    for colour, width, dashes in STROKES:
        add(
            group, 'path', d=data, stroke=colour, stroke_width=width,
            stroke_dasharray=dashes, stroke_linejoin='round',
            stroke_linecap=None if dashes else 'round',
        )


def draw_stations(*, parent: Element, stations: Sequence[Station]) -> None:
    """Draw a white box for each station.

    Parameters
    ----------
    parent : Element
        The element to draw into.
    stations : Sequence[Station]
        The stations.
    """
    fill, edge, width = BOX_STYLE
    group = add(
        parent, 'g', id='stations', fill=fill, stroke=edge,
        stroke_width=width, stroke_linejoin='round',
    )
    for station in stations:
        shape = add(
            group, 'path', d=path_data(geometry=station.outline),
            fill=fill,
        )
        add(shape, 'title', station.name)
