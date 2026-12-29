"""Read features from an OpenStreetMap extract."""
import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

import geopandas as gpd
import numpy as np
import osmium
import shapely
from numpy.typing import NDArray

from cfm.settings import Box
from cfm.sheet import to_grid

GRID: Final[str] = 'EPSG:27700'
POINT_KEYS: Final[frozenset[str]] = frozenset({'place', 'railway'})
LINE_KEYS: Final[frozenset[str]] = frozenset(
    {'highway', 'railway', 'waterway'},
)
AREA_KEYS: Final[frozenset[str]] = frozenset(
    {'aeroway', 'amenity', 'landuse', 'leisure', 'natural'},
)
WKB: Final[osmium.geom.WKBFactory] = osmium.geom.WKBFactory()

logger = logging.getLogger(__name__)


@dataclass(frozen=True, kw_only=True)
class Extract:
    """Features of an OpenStreetMap extract.

    Every frame has ``osm_id``, ``osm_type`` (``node``, ``way`` or
    ``relation``), ``tags`` and a geometry on the National Grid. An id is
    only unique together with its type.

    Attributes
    ----------
    points : gpd.GeoDataFrame
        Places and railway features.
    lines : gpd.GeoDataFrame
        Streets, railways and waterways, whole. ``nodes`` holds the node id
        of each point of the line.
    areas : gpd.GeoDataFrame
        Land use, water and the like, without buildings.
    time : str
        When the extract was made, or ``''`` if the file does not say.
    """

    points: gpd.GeoDataFrame
    lines: gpd.GeoDataFrame
    areas: gpd.GeoDataFrame
    time: str


class Shape(StrEnum):
    """The frames of an extract."""

    POINTS = 'points'
    LINES = 'lines'
    AREAS = 'areas'


@dataclass(frozen=True, kw_only=True)
class Feature:
    """One feature as it is read.

    Attributes
    ----------
    shape : Shape
        The frame it goes in.
    osm_id : int
        Its id.
    osm_type : str
        ``node``, ``way`` or ``relation``.
    tags : dict[str, str]
        Its tags.
    nodes : tuple[int, ...]
        Node ids of a line, and empty for the rest.
    wkb : str
        Its geometry in degrees.
    """

    shape: Shape
    osm_id: int
    osm_type: str
    tags: dict[str, str]
    nodes: tuple[int, ...]
    wkb: str


def read_extract(*, path: Path, area: Box) -> Extract:
    """Read the features that touch an area.

    Parameters
    ----------
    path : Path
        An OpenStreetMap file.
    area : Box
        Ground to read, in metres on the National Grid.

    Returns
    -------
    Extract
        The features, uncut, sorted by type and id.
    """
    processor = (
        osmium.FileProcessor(str(path))
        .with_locations()
        .with_areas()
        .with_filter(
            osmium.filter.KeyFilter(*POINT_KEYS, *LINE_KEYS, *AREA_KEYS),
        )
    )
    features = list(_features(processor=processor))
    points, lines, areas = (
        _frame(
            features=[item for item in features if item.shape is shape],
            area=area,
        )
        for shape in Shape
    )
    return Extract(
        points=points.drop(columns='nodes'),
        lines=lines,
        areas=areas.drop(columns='nodes'),
        time=extract_time(path=path),
    )


def read_areas(*, path: Path, key: str, area: Box) -> gpd.GeoDataFrame:
    """Read the areas with a key that touch some ground, buildings too.

    Parameters
    ----------
    path : Path
        An OpenStreetMap file.
    key : str
        The key.
    area : Box
        Ground to read, in metres on the National Grid.

    Returns
    -------
    gpd.GeoDataFrame
        The areas, as in an ``Extract``.
    """
    processor = (
        osmium.FileProcessor(str(path))
        .with_areas()
        .with_filter(osmium.filter.KeyFilter(key))
    )
    features = [
        feature
        for item in processor
        if isinstance(item, osmium.osm.Area)
        for feature in _built(
            item=item, shape=Shape.AREAS, tags=dict(item.tags),
        )
    ]
    return _frame(features=features, area=area).drop(columns='nodes')


def read_points(*, path: Path, key: str, area: Box) -> gpd.GeoDataFrame:
    """Read the points with a key that are on some ground.

    Parameters
    ----------
    path : Path
        An OpenStreetMap file.
    key : str
        The key.
    area : Box
        Ground to read, in metres on the National Grid.

    Returns
    -------
    gpd.GeoDataFrame
        The points, as in an ``Extract``.
    """
    processor = osmium.FileProcessor(
        str(path), osmium.osm.NODE,
    ).with_filter(osmium.filter.KeyFilter(key))
    features = [
        feature
        for item in processor
        for feature in _built(
            item=item, shape=Shape.POINTS, tags=dict(item.tags),
        )
    ]
    return _frame(features=features, area=area).drop(columns='nodes')


def extract_time(*, path: Path) -> str:
    """Read when an extract was made.

    Parameters
    ----------
    path : Path
        An OpenStreetMap file.

    Returns
    -------
    str
        The time, or ``''`` if the file does not say.
    """
    return osmium.FileProcessor(str(path)).header.get('timestamp')


def _features(*, processor: osmium.FileProcessor) -> Iterator[Feature]:
    """Go through a file and build its features.

    Parameters
    ----------
    processor : osmium.FileProcessor
        The file, with locations and areas.

    Yields
    ------
    Feature
        Each feature that has a geometry.
    """
    for item in processor:
        tags = dict(item.tags)
        shape = _shape_of(item=item, tags=tags)
        if shape is not None:
            yield from _built(item=item, shape=shape, tags=tags)


def _built(
    *, item: Any, shape: Shape, tags: dict[str, str],
) -> Iterator[Feature]:
    """Build one feature, or log that it has no usable geometry.

    Parameters
    ----------
    item : Any
        A node, way or area of pyosmium.
    shape : Shape
        The frame it goes in.
    tags : dict[str, str]
        Its tags.

    Yields
    ------
    Feature
        The feature, if it has a geometry.
    """
    try:
        yield _feature(item=item, shape=shape, tags=tags)
    except RuntimeError as error:
        logger.warning('left out %s: %s', item, type(error).__name__)


def _shape_of(*, item: Any, tags: dict[str, str]) -> Shape | None:
    """Choose the frame that an OpenStreetMap object goes in.

    Parameters
    ----------
    item : Any
        A node, way, relation or area of pyosmium.
    tags : dict[str, str]
        Its tags.

    Returns
    -------
    Shape | None
        The frame, or None when the object is not read.
    """
    if item.is_node() and POINT_KEYS & tags.keys():
        return Shape.POINTS
    if item.is_way() and LINE_KEYS & tags.keys():
        return Shape.LINES
    if item.is_area() and AREA_KEYS & tags.keys() and 'building' not in tags:
        return Shape.AREAS
    return None


def _feature(*, item: Any, shape: Shape, tags: dict[str, str]) -> Feature:
    """Build one feature.

    Parameters
    ----------
    item : Any
        A node, way or area of pyosmium.
    shape : Shape
        The frame it goes in.
    tags : dict[str, str]
        Its tags.

    Returns
    -------
    Feature
        The feature.

    Raises
    ------
    RuntimeError
        If the object has no usable geometry.
    """
    nodes: tuple[int, ...] = ()
    match shape:
        case Shape.POINTS:
            osm_id, osm_type = item.id, 'node'
            wkb = WKB.create_point(item)
        case Shape.LINES:
            osm_id, osm_type = item.id, 'way'
            wkb = WKB.create_linestring(
                item, use_nodes=osmium.geom.use_nodes.ALL,
            )
            nodes = tuple(node.ref for node in item.nodes)
        case Shape.AREAS:
            osm_id = item.orig_id()
            osm_type = 'way' if item.from_way() else 'relation'
            wkb = WKB.create_multipolygon(item)
    return Feature(
        shape=shape,
        osm_id=osm_id,
        osm_type=osm_type,
        tags=tags,
        nodes=nodes,
        wkb=wkb,
    )


def _frame(*, features: Sequence[Feature], area: Box) -> gpd.GeoDataFrame:
    """Put features on the National Grid and keep those in an area.

    Parameters
    ----------
    features : Sequence[Feature]
        Features of one shape.
    area : Box
        Ground to keep, in metres.

    Returns
    -------
    gpd.GeoDataFrame
        The features that touch the area, sorted by type and id.
    """
    frame = gpd.GeoDataFrame(
        {
            'osm_id': [item.osm_id for item in features],
            'osm_type': [item.osm_type for item in features],
            'tags': [item.tags for item in features],
            'nodes': [item.nodes for item in features],
        },
        geometry=shapely.transform(
            shapely.from_wkb([item.wkb for item in features]), _on_grid,
        ),
        crs=GRID,
    )
    return frame[frame.intersects(shapely.box(*area))].sort_values(
        by=['osm_type', 'osm_id'], ignore_index=True,
    )


def _on_grid(points: NDArray[np.float64]) -> NDArray[np.float64]:
    """Move an array of points to the National Grid.

    Parameters
    ----------
    points : NDArray[np.float64]
        Longitudes and latitudes, one row per point.

    Returns
    -------
    NDArray[np.float64]
        Eastings and northings, one row per point.
    """
    return np.column_stack(
        to_grid(longitudes=points[:, 0], latitudes=points[:, 1]),
    )
