"""Layers of the base map, and the places named on it."""
from collections.abc import Callable, Mapping
from enum import StrEnum
from typing import Final

import geopandas as gpd
import pandas as pd
import shapely
from shapely.geometry.base import BaseGeometry

from cfm.osm import GRID, Extract
from cfm.settings import BaseSettings, Box
from cfm.sheet import MILLIMETRES


class Layer(StrEnum):
    """Layers of the base map."""

    BUILT = 'built'
    GREEN = 'green'
    WOOD = 'wood'
    WATER = 'water'
    AIRPORT = 'airport'
    LANDMARK = 'landmark'
    RIVER = 'river'
    RESIDENTIAL = 'residential'
    MINOR = 'minor'
    TERTIARY = 'tertiary'
    PRIMARY = 'primary'
    TRUNK = 'trunk'
    GUIDEWAY = 'guideway'
    RAIL = 'rail'


# An area with tags of two layers goes in the first.
AREA_LAYERS: Final[dict[Layer, dict[str, frozenset[str]]]] = {
    Layer.BUILT: {
        'landuse': frozenset({
            'residential', 'commercial', 'retail', 'industrial',
            'construction',
        }),
        'amenity': frozenset({
            'university', 'college', 'school', 'hospital',
        }),
    },
    Layer.GREEN: {
        'leisure': frozenset({
            'park', 'common', 'nature_reserve', 'recreation_ground',
            'golf_course', 'pitch', 'garden',
        }),
        'landuse': frozenset({
            'recreation_ground', 'village_green', 'cemetery', 'meadow',
            'allotments',
        }),
    },
    Layer.WOOD: {
        'natural': frozenset({'wood'}),
        'landuse': frozenset({'forest'}),
    },
    Layer.WATER: {
        'natural': frozenset({'water'}),
        'landuse': frozenset({'reservoir'}),
    },
    Layer.AIRPORT: {'aeroway': frozenset({'aerodrome'})},
}
STREET_LAYERS: Final[dict[str, Layer]] = {
    'motorway': Layer.TRUNK,
    'trunk': Layer.TRUNK,
    'motorway_link': Layer.PRIMARY,
    'trunk_link': Layer.PRIMARY,
    'primary': Layer.PRIMARY,
    'primary_link': Layer.PRIMARY,
    'secondary': Layer.TERTIARY,
    'secondary_link': Layer.TERTIARY,
    'tertiary': Layer.TERTIARY,
    'tertiary_link': Layer.TERTIARY,
    'unclassified': Layer.MINOR,
    'residential': Layer.RESIDENTIAL,
    'living_street': Layer.RESIDENTIAL,
    'pedestrian': Layer.RESIDENTIAL,
    'bus_guideway': Layer.GUIDEWAY,
    'busway': Layer.GUIDEWAY,
}
SETTLEMENTS: Final[frozenset[str]] = frozenset(
    {'city', 'town', 'village', 'hamlet', 'suburb'},
)
PLACE_COLUMNS: Final[list[str]] = [
    'kind', 'name', 'crs_code', 'osm_id', 'geometry',
]


def area_layer(*, tags: Mapping[str, str]) -> Layer | None:
    """Choose the layer of an area.

    Parameters
    ----------
    tags : Mapping[str, str]
        OpenStreetMap tags of the area.

    Returns
    -------
    Layer | None
        The layer, or None when the area is not drawn.
    """
    for layer, rules in AREA_LAYERS.items():
        if layer is Layer.WATER and tags.get('water') == 'wastewater':
            continue
        if any(tags.get(key) in values for key, values in rules.items()):
            return layer
    return None


def line_layer(*, tags: Mapping[str, str]) -> Layer | None:
    """Choose the layer of a way.

    Parameters
    ----------
    tags : Mapping[str, str]
        OpenStreetMap tags of the way.

    Returns
    -------
    Layer | None
        The layer, or None when the way is not drawn. Sidings, yards and the
        outlines of areas are not drawn.
    """
    if tags.get('area') == 'yes':
        return None
    if tags.get('railway') == 'rail':
        return None if 'service' in tags else Layer.RAIL
    if tags.get('waterway') == 'river':
        return Layer.RIVER
    return STREET_LAYERS.get(tags.get('highway', ''))


def build_base(
    *, extract: Extract, box: Box, scale: int, settings: BaseSettings,
) -> gpd.GeoDataFrame:
    """Merge the features of each layer and simplify them for a scale.

    Parameters
    ----------
    extract : Extract
        Features that cover the box.
    box : Box
        Ground to keep, in metres.
    scale : int
        Ground distance over paper distance.
    settings : BaseSettings
        Tolerances on paper.

    Returns
    -------
    gpd.GeoDataFrame
        ``layer`` and geometry, one row per layer that has anything in the
        box, in the order of `Layer`.
    """
    metre = scale / MILLIMETRES  # metres on the ground per mm on paper
    tolerance = settings.tolerance * metre
    shapes = {
        layer: _merge_areas(
            shapes=group,
            closing=settings.closing if layer is Layer.BUILT else 0,
            tolerance=tolerance,
            speck=settings.speck * metre ** 2,
        )
        for layer, group in _by_layer(frame=extract.areas, rule=area_layer)
    } | {
        layer: shapely.line_merge(group.union_all()).simplify(tolerance)
        for layer, group in _by_layer(frame=extract.lines, rule=line_layer)
    }
    layers = [layer for layer in Layer if layer in shapes]
    base = gpd.GeoDataFrame(
        {'layer': [layer.value for layer in layers]},
        geometry=[shapes[layer] for layer in layers],
        crs=GRID,
    )
    base.geometry = base.geometry.clip_by_rect(*box)
    return base[~base.geometry.is_empty].reset_index(drop=True)


def find_places(
    *, extract: Extract, box: Box, settings: BaseSettings,
) -> gpd.GeoDataFrame:
    """List the settlements, stations and Park & Ride sites in a box.

    Parameters
    ----------
    extract : Extract
        Features that cover the box.
    box : Box
        Ground to look in, in metres.
    settings : BaseSettings
        Holds the way id and label of each Park & Ride site.

    Returns
    -------
    gpd.GeoDataFrame
        ``kind``, ``name``, ``crs_code``, ``osm_id`` and a point, by kind of
        feature and then id. ``kind`` is the settlement's ``place`` tag,
        ``station`` or ``park_and_ride``. ``crs_code`` is ``''`` except at
        stations.
    """
    places = pd.concat(
        [
            _settlements(points=extract.points),
            _stations(points=extract.points),
            _park_and_ride(
                areas=extract.areas, labels=settings.park_and_ride,
            ),
        ],
        ignore_index=True,
    )
    inside = places.intersects(shapely.box(*box))
    return places.loc[inside, PLACE_COLUMNS].reset_index(drop=True)


def _by_layer(
    *, frame: gpd.GeoDataFrame, rule: Callable[..., Layer | None],
) -> list[tuple[Layer, gpd.GeoSeries]]:
    """Group features by the layer they go in.

    Parameters
    ----------
    frame : gpd.GeoDataFrame
        Features with their tags.
    rule : Callable[..., Layer | None]
        Takes ``tags`` and returns the layer.

    Returns
    -------
    list[tuple[Layer, gpd.GeoSeries]]
        Each layer that has features, and their geometries.
    """
    layers = pd.Series(
        [rule(tags=tags) for tags in frame['tags']],
        index=frame.index,
        dtype=object,
    )
    return [
        (layer, frame.geometry[layers == layer])
        for layer in Layer
        if (layers == layer).any()
    ]


def _merge_areas(
    *,
    shapes: gpd.GeoSeries,
    closing: float,
    tolerance: float,
    speck: float,
) -> BaseGeometry:
    """Merge areas, simplify them and drop the smallest.

    Parameters
    ----------
    shapes : gpd.GeoSeries
        The areas.
    closing : float
        Distance the merged shape is grown and then shrunk by, in metres.
    tolerance : float
        Simplifying tolerance in metres.
    speck : float
        Smallest area kept, in square metres.

    Returns
    -------
    BaseGeometry
        The merged areas.
    """
    merged = shapes.make_valid(
        method='structure', keep_collapsed=False,
    ).union_all()
    if closing:
        merged = merged.buffer(closing).buffer(-closing)
    parts = shapely.get_parts(merged.simplify(tolerance))
    return shapely.MultiPolygon(
        list(parts[shapely.area(parts) >= speck]),
    )


def _settlements(*, points: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """List the settlements that have a name.

    Parameters
    ----------
    points : gpd.GeoDataFrame
        Points of the extract.

    Returns
    -------
    gpd.GeoDataFrame
        The settlements, with the columns of `PLACE_COLUMNS`.
    """
    named = points.assign(
        kind=_tag(frame=points, key='place'),
        name=_tag(frame=points, key='name'),
        crs_code='',
    )
    kept = named['kind'].isin(SETTLEMENTS) & (named['name'] != '')
    return named.loc[kept, PLACE_COLUMNS]


def _stations(*, points: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """List the National Rail stations.

    Parameters
    ----------
    points : gpd.GeoDataFrame
        Points of the extract.

    Returns
    -------
    gpd.GeoDataFrame
        The stations, with the columns of `PLACE_COLUMNS`.
    """
    named = points.assign(
        kind='station',
        name=_tag(frame=points, key='name'),
        crs_code=_tag(frame=points, key='ref:crs'),
    )
    kept = (
        (_tag(frame=points, key='railway') == 'station')
        & (named['crs_code'] != '')
    )
    return named.loc[kept, PLACE_COLUMNS]


def _park_and_ride(
    *, areas: gpd.GeoDataFrame, labels: Mapping[str, str],
) -> gpd.GeoDataFrame:
    """List the Park & Ride sites.

    Parameters
    ----------
    areas : gpd.GeoDataFrame
        Areas of the extract.
    labels : Mapping[str, str]
        Label by OpenStreetMap way id, as text.

    Returns
    -------
    gpd.GeoDataFrame
        A point inside each site, with the columns of `PLACE_COLUMNS`.
    """
    names = areas['osm_id'].astype(str).map(dict(labels))
    kept = (areas['osm_type'] == 'way') & names.notna()
    sites = areas.assign(kind='park_and_ride', name=names, crs_code='')
    sites.geometry = areas.representative_point()
    return sites.loc[kept, PLACE_COLUMNS]


def _tag(*, frame: gpd.GeoDataFrame, key: str) -> pd.Series:
    """Read one tag of every feature.

    Parameters
    ----------
    frame : gpd.GeoDataFrame
        Features with their tags.
    key : str
        Key of the tag.

    Returns
    -------
    pd.Series
        The values, ``''`` where the tag is absent.
    """
    return pd.Series(
        [tags.get(key, '') for tags in frame['tags']],
        index=frame.index,
        dtype=object,
    )
