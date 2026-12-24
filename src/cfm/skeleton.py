"""One centre line for each street, however many carriageways it has."""
from typing import Final

import geopandas as gpd
import networkx as nx
import numpy as np
import shapely
from numpy.typing import NDArray
from PIL import Image, ImageDraw
from shapely import Polygon
from shapely.geometry.base import BaseGeometry
from skimage.morphology import skeletonize

from cfm.settings import Box, NetworkSettings

EDGE_CELLS: Final[int] = 2  # empty cells kept around the merged ground


def centre_lines(
    *, streets: gpd.GeoSeries, area: Box, settings: NetworkSettings,
) -> nx.MultiGraph:
    """Merge streets that run side by side into single centre lines.

    Parameters
    ----------
    streets : gpd.GeoSeries
        Lines of the streets, in metres.
    area : Box
        Ground that the streets are cut to, in metres.
    settings : NetworkSettings
        How streets are merged.

    Returns
    -------
    nx.MultiGraph
        Each node has its place in `xy`. Each edge has its line in `xy`,
        one row per point, which may run from either of its nodes to the
        other. Only the one node of a closed ring has exactly two edge
        ends. A very short street can be a node with no edges.
    """
    ground = _merged_ground(streets=streets, area=area, settings=settings)
    pad = settings.reach + EDGE_CELLS * settings.cell
    west, south, east, north = area
    grid = _raster(
        ground=ground,
        area=(west - pad, south - pad, east + pad, north + pad),
        cell=settings.cell,
    )
    pixels = np.argwhere(skeletonize(grid))
    corner = np.array([west - pad, south - pad], dtype=np.float64)
    return _walk_all(
        links=_pixel_links(pixels=pixels),
        xy=pixels[:, ::-1] * settings.cell + corner,
    )


def _merged_ground(
    *, streets: gpd.GeoSeries, area: Box, settings: NetworkSettings,
) -> BaseGeometry:
    """Return the ground near streets, without its narrow gaps.

    Parameters
    ----------
    streets : gpd.GeoSeries
        Lines of the streets, in metres.
    area : Box
        Ground that the streets are cut to, in metres.
    settings : NetworkSettings
        How streets are merged.

    Returns
    -------
    BaseGeometry
        One or more polygons. The order of the streets does not change it.
    """
    cut = shapely.intersection(streets.to_numpy(), shapely.box(*area))
    ordered = sorted(cut[~shapely.is_empty(cut)], key=shapely.to_wkb)
    near = shapely.union_all(shapely.buffer(ordered, settings.reach))
    filled = shapely.union_all([
        _fill_holes(part=part, hole=settings.hole)
        for part in shapely.get_parts(near)
    ])
    return filled.buffer(-settings.opening).buffer(settings.opening)


def _fill_holes(*, part: Polygon, hole: float) -> Polygon:
    """Fill the narrow holes of a polygon.

    Parameters
    ----------
    part : Polygon
        The polygon.
    hole : float
        Half the width of the widest hole that is filled, in metres.

    Returns
    -------
    Polygon
        The polygon with only its wide holes.
    """
    return Polygon(
        part.exterior,
        [
            ring
            for ring in part.interiors
            if not Polygon(ring).buffer(-hole).is_empty
        ],
    )


def _raster(
    *, ground: BaseGeometry, area: Box, cell: float,
) -> NDArray[np.bool_]:
    """Draw polygons onto a grid.

    Parameters
    ----------
    ground : BaseGeometry
        One or more polygons, in metres.
    area : Box
        Ground that the grid covers, in metres.
    cell : float
        Size of a grid cell in metres.

    Returns
    -------
    NDArray[np.bool_]
        Whether each cell is in a polygon. The first row is the south.
    """
    west, south, east, north = area
    image = Image.new(
        mode='L',
        size=(
            int(np.ceil((east - west) / cell)) + 1,
            int(np.ceil((north - south) / cell)) + 1,
        ),
    )
    draw = ImageDraw.Draw(image)
    # Largest outline first: a hole wipes whatever was drawn inside it.
    parts = sorted(
        (part for part in shapely.get_parts(ground) if not part.is_empty),
        key=lambda part: -Polygon(part.exterior).area,
    )
    for part in parts:
        for index, ring in enumerate([part.exterior, *part.interiors]):
            places = (np.asarray(ring.coords) - (west, south)) / cell
            draw.polygon(
                xy=places.ravel().tolist(),
                fill=int(index == 0),
            )
    return np.asarray(image) > 0


def _pixel_links(*, pixels: NDArray[np.int64]) -> nx.Graph:
    """Join the pixels that touch.

    Parameters
    ----------
    pixels : NDArray[np.int64]
        Row and column of each pixel.

    Returns
    -------
    nx.Graph
        Pixels by row number. Two that touch at a corner are joined only
        where neither pixel beside them both is set.
    """
    numbers = {
        (row, column): number
        for number, (row, column) in enumerate(pixels.tolist())
    }
    links: nx.Graph = nx.Graph()
    links.add_nodes_from(numbers.values())
    for (row, column), number in numbers.items():
        for down, across in ((0, 1), (1, 0), (1, 1), (1, -1)):
            other = numbers.get((row + down, column + across))
            shared = {(row + down, column), (row, column + across)}
            corner = down != 0 and across != 0
            if other is None or (corner and shared & numbers.keys()):
                continue
            links.add_edge(number, other)
    return links


def _walk_all(
    *, links: nx.Graph, xy: NDArray[np.float64],
) -> nx.MultiGraph:
    """Turn runs of pixels into edges.

    Parameters
    ----------
    links : nx.Graph
        Pixels and how they join.
    xy : NDArray[np.float64]
        Place of each pixel in metres.

    Returns
    -------
    nx.MultiGraph
        A node for each pixel that does not have two neighbours, and one
        for each closed ring. An edge for each run between them.
    """
    ends = _ends(links=links)
    graph: nx.MultiGraph = nx.MultiGraph()
    for end in ends:
        graph.add_node(end, xy=xy[end])
    walked: set[tuple[int, int]] = set()
    for start in ends:
        for first in links[start]:
            if (start, first) in walked:
                continue
            path = _walk(links=links, start=start, first=first, ends=graph)
            walked |= {(start, first), (path[-1], path[-2])}
            graph.add_edge(start, path[-1], xy=xy[path])
    return graph


def _ends(*, links: nx.Graph) -> list[int]:
    """List the pixels where edges start and end.

    Parameters
    ----------
    links : nx.Graph
        Pixels and how they join.

    Returns
    -------
    list[int]
        Pixels that do not have two neighbours, and the first pixel of
        each closed ring, in order.
    """
    rings = (
        min(piece)
        for piece in nx.connected_components(links)
        if all(len(links[pixel]) == 2 for pixel in piece)
    )
    return sorted([
        *(pixel for pixel in links if len(links[pixel]) != 2),
        *rings,
    ])


def _walk(
    *,
    links: nx.Graph,
    start: int,
    first: int,
    ends: nx.MultiGraph,
) -> list[int]:
    """Follow pixels from one end to the next.

    Parameters
    ----------
    links : nx.Graph
        Pixels and how they join.
    start : int
        The end to walk from.
    first : int
        The pixel to walk to first.
    ends : nx.MultiGraph
        Holds the pixels to stop at.

    Returns
    -------
    list[int]
        The pixels passed, with both ends.
    """
    path = [start, first]
    while path[-1] not in ends:
        [following] = (
            pixel for pixel in links[path[-1]] if pixel != path[-2]
        )
        path.append(following)
    return path
