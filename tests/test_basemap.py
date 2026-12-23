"""Tests for the base map layers."""
from collections.abc import Sequence
from typing import Final

import geopandas as gpd
import pandas as pd
import pytest
from shapely import LineString, Point, box
from shapely.geometry.base import BaseGeometry

from cfm.basemap import Layer, area_layer, build_base, find_places, line_layer
from cfm.osm import Extract
from cfm.settings import BaseSettings, Box

FRAME: Final[Box] = (0, 0, 1000, 1000)
SCALE: Final[int] = 25000


def frame_of(
    *, shapes: Sequence[tuple[dict[str, str], BaseGeometry]],
) -> gpd.GeoDataFrame:
    """Make a frame of OpenStreetMap ways.

    Parameters
    ----------
    shapes : Sequence[tuple[dict[str, str], BaseGeometry]]
        Tags and geometry of each way. The ids count from 1.

    Returns
    -------
    gpd.GeoDataFrame
        The ways.
    """
    return gpd.GeoDataFrame(
        {
            'osm_id': range(1, len(shapes) + 1),
            'osm_type': 'way',
            'tags': pd.Series([tags for tags, _ in shapes], dtype=object),
        },
        geometry=[shape for _, shape in shapes],
        crs='EPSG:27700',
    )


def extract_of(
    *,
    points: Sequence[tuple[dict[str, str], BaseGeometry]] = (),
    lines: Sequence[tuple[dict[str, str], BaseGeometry]] = (),
    areas: Sequence[tuple[dict[str, str], BaseGeometry]] = (),
) -> Extract:
    """Make an extract of a few shapes.

    Parameters
    ----------
    points, lines, areas : Sequence[tuple[dict[str, str], BaseGeometry]]
        Tags and geometry of each feature.

    Returns
    -------
    Extract
        The extract.
    """
    return Extract(
        points=frame_of(shapes=points),
        lines=frame_of(shapes=lines),
        areas=frame_of(shapes=areas),
        time='',
    )


@pytest.mark.parametrize(
    ('tags', 'layer'),
    [
        ({'railway': 'rail'}, Layer.RAIL),
        ({'railway': 'proposed'}, None),
        ({'railway': 'rail', 'service': 'siding'}, None),
        ({'highway': 'motorway'}, Layer.TRUNK),
        ({'highway': 'motorway_link'}, Layer.PRIMARY),
        ({'highway': 'secondary'}, Layer.TERTIARY),
        ({'highway': 'unclassified'}, Layer.MINOR),
        ({'highway': 'living_street'}, Layer.RESIDENTIAL),
        ({'highway': 'service'}, None),
        ({'highway': 'pedestrian'}, Layer.RESIDENTIAL),
        ({'highway': 'pedestrian', 'area': 'yes'}, None),
        ({'highway': 'bus_guideway'}, Layer.GUIDEWAY),
        ({'waterway': 'river'}, Layer.RIVER),
        ({'waterway': 'drain'}, None),
    ],
)
def test_line_layer(tags: dict[str, str], layer: Layer | None) -> None:
    """A way goes in the layer its tags call for."""
    assert line_layer(tags=tags) == layer


@pytest.mark.parametrize(
    ('tags', 'layer'),
    [
        ({'landuse': 'residential'}, Layer.BUILT),
        ({'amenity': 'university'}, Layer.BUILT),
        ({'landuse': 'meadow'}, Layer.GREEN),
        ({'landuse': 'forest'}, Layer.WOOD),
        ({'aeroway': 'aerodrome'}, Layer.AIRPORT),
        ({'landuse': 'grass'}, None),
        ({'natural': 'water'}, Layer.WATER),
        ({'natural': 'water', 'water': 'wastewater'}, None),
        ({'building': 'yes'}, None),
    ],
)
def test_area_layer(tags: dict[str, str], layer: Layer | None) -> None:
    """An area goes in the layer its tags call for."""
    assert area_layer(tags=tags) == layer


def test_build_base_clipped_and_simplified(
    centre_extract: Extract, centre_box: Box, base_settings: BaseSettings,
) -> None:
    """Layers are cut to the box, and are plainer at a smaller scale."""
    base, detailed = (
        build_base(
            extract=centre_extract,
            box=centre_box,
            scale=scale,
            settings=base_settings,
        )
        for scale in (SCALE, 10000)
    )
    assert base.crs == 'EPSG:27700'
    assert base['layer'].tolist() == [
        'built', 'green', 'water', 'river', 'residential', 'minor',
        'tertiary', 'primary',
    ]
    assert base.geometry.is_valid.all()
    assert base.within(box(*centre_box).buffer(1e-6)).all()
    assert (
        base.geometry.count_coordinates().sum()
        < detailed.geometry.count_coordinates().sum()
    )


def test_build_base_closes_built_only(base_settings: BaseSettings) -> None:
    """A narrow gap is filled between built areas and not between greens."""
    pair = box(100, 100, 200, 200), box(210, 100, 310, 200)
    base = build_base(
        extract=extract_of(
            areas=[
                *(({'landuse': 'retail'}, shape) for shape in pair),
                *(({'leisure': 'park'}, shape) for shape in pair),
            ],
        ),
        box=FRAME,
        scale=SCALE,
        settings=base_settings,
    ).set_index('layer')
    assert base.geometry.area['built'] == pytest.approx(21000, rel=0.01)
    assert base.geometry.area['green'] == pytest.approx(20000)


def test_build_base_drops_specks(base_settings: BaseSettings) -> None:
    """An area too small to see at the scale is left out."""
    extract = extract_of(
        areas=[
            ({'natural': 'water'}, box(100, 100, 200, 200)),
            ({'natural': 'water'}, box(500, 500, 510, 510)),
            ({'natural': 'wood'}, box(500, 500, 510, 510)),
        ],
    )
    base = build_base(
        extract=extract, box=FRAME, scale=SCALE, settings=base_settings,
    )
    assert base['layer'].tolist() == ['water']
    assert base.geometry.area.tolist() == [pytest.approx(10000)]


def test_build_base_joins_lines(base_settings: BaseSettings) -> None:
    """Ways that meet end to end become one line, cut at the box."""
    street = {'highway': 'residential'}
    base = build_base(
        extract=extract_of(
            lines=[
                (street, LineString([(100, 100), (300, 100)])),
                (street, LineString([(300, 100), (2000, 100)])),
                ({'highway': 'footway'}, LineString([(0, 0), (9, 9)])),
            ],
        ),
        box=FRAME,
        scale=SCALE,
        settings=base_settings,
    )
    assert base['layer'].tolist() == ['residential']
    assert base.geometry[0].equals(LineString([(100, 100), (1000, 100)]))


def test_find_places_south(
    south_extract: Extract, south_box: Box, base_settings: BaseSettings,
) -> None:
    """The station and the Park & Ride site are found and labelled."""
    places = find_places(
        extract=south_extract, box=south_box, settings=base_settings,
    )
    assert list(places) == [
        'kind', 'name', 'crs_code', 'osm_id', 'geometry',
    ]
    assert places.crs == 'EPSG:27700'
    assert (places.geom_type == 'Point').all()
    stations = places[places['kind'] == 'station']
    assert stations['crs_code'].tolist() == ['CMS']
    sites = places[places['kind'] == 'park_and_ride']
    assert sites['name'].tolist() == ['Trumpington Park & Ride']
    assert sites['osm_id'].tolist() == [4079949]


def test_find_places_kinds(base_settings: BaseSettings) -> None:
    """Named settlements in the box are kept, and nothing else."""
    inside = Point(500, 500)
    places = find_places(
        extract=extract_of(
            points=[
                ({'place': 'suburb', 'name': 'Romsey'}, inside),
                ({'place': 'farm', 'name': 'Hill Farm'}, inside),
                ({'place': 'hamlet'}, inside),
                ({'place': 'village', 'name': 'Away'}, Point(2000, 500)),
                ({'railway': 'station', 'name': 'Toy Railway'}, inside),
            ],
        ),
        box=FRAME,
        settings=base_settings,
    )
    assert places['kind'].tolist() == ['suburb']
    assert places['name'].tolist() == ['Romsey']
    assert places['crs_code'].tolist() == ['']
