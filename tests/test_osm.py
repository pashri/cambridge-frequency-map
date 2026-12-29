"""Tests for reading OpenStreetMap features."""
from pathlib import Path
from typing import Final

import geopandas as gpd
import pytest
from geopandas.testing import assert_geodataframe_equal
from shapely import Point, box

from cfm.osm import Extract, read_areas, read_extract, read_points
from cfm.settings import Box
from cfm.sheet import grown, to_grid

SQUARE: Final[str] = (
    'n1 v1 x0.1000 y52.2000\n'
    'n2 v1 x0.1040 y52.2000\n'
    'n3 v1 x0.1040 y52.2020\n'
    'n4 v1 x0.1000 y52.2020\n'
    'n5 v1 x0.1010 y52.2005\n'
    'n6 v1 x0.1020 y52.2005\n'
    'n7 v1 x0.1020 y52.2010\n'
    'n8 v1 x0.1010 y52.2010\n'
    'n9 v1 Tplace=hamlet,name=Near x0.1010 y52.2010\n'
    'n10 v1 Tplace=hamlet,name=Far x0.1500 y52.2010\n'
    'n11 v1 Tnatural=tree x0.1010 y52.2010\n'
    'n12 v1 x0.1500 y52.2020\n'
)
WAYS: Final[str] = (
    'w1 v1 Nn1,n2,n3,n4,n1\n'
    'w2 v1 Nn5,n6,n7,n8,n5\n'
    'w3 v1 Tbuilding=school,amenity=school Nn5,n6,n7,n8,n5\n'
    'w4 v1 Tleisure=pitch Nn5,n6,n7,n8,n5\n'
    'w7 v1 Thighway=primary,name=Long Nn1,n10\n'
    'w8 v1 Thighway=primary,name=Away Nn10,n12\n'
    'w9 v1 Thighway=primary Nn1,n1,n2\n'
)
RELATIONS: Final[str] = (
    'r5 v1 Ttype=multipolygon,landuse=meadow Mw1@outer,w2@inner\n'
)


@pytest.fixture(scope='module')
def small_extract(tmp_path_factory: pytest.TempPathFactory) -> Extract:
    """Return the features of a small made-up file.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Where the file goes.

    Returns
    -------
    Extract
        Features that touch a few hundred metres of ground.
    """
    path = tmp_path_factory.mktemp('osm') / 'small.osm.opl'
    path.write_text(SQUARE + WAYS + RELATIONS, encoding='utf-8')
    east, north = to_grid(longitudes=[0.1020], latitudes=[52.2010])
    spot = float(east[0]), float(north[0])
    return read_extract(path=path, area=grown(box=spot + spot, margin=300))


def ids(*, frame: gpd.GeoDataFrame) -> list[tuple[str, int]]:
    """List the features of a frame.

    Parameters
    ----------
    frame : gpd.GeoDataFrame
        Features.

    Returns
    -------
    list[tuple[str, int]]
        Type and id of each, in order.
    """
    return list(zip(frame['osm_type'], frame['osm_id'], strict=True))


def test_read_extract_same_twice(
    centre_pbf: Path, centre_box: Box, centre_extract: Extract,
) -> None:
    """Reading a file again gives the same features."""
    again = read_extract(path=centre_pbf, area=centre_box)
    assert_geodataframe_equal(again.points, centre_extract.points)
    assert_geodataframe_equal(again.lines, centre_extract.lines)
    assert_geodataframe_equal(again.areas, centre_extract.areas)
    assert again.time == centre_extract.time


def test_read_extract_time(centre_extract: Extract) -> None:
    """The time is that of the download the piece was cut from."""
    assert centre_extract.time == '2026-12-22T21:21:12Z'


def test_read_extract_columns(centre_extract: Extract) -> None:
    """Every frame is on the National Grid with the agreed columns."""
    columns = ['osm_id', 'osm_type', 'tags', 'geometry']
    assert list(centre_extract.points) == columns
    assert list(centre_extract.areas) == columns
    assert sorted(centre_extract.lines) == sorted([*columns, 'nodes'])
    for frame in (
        centre_extract.points, centre_extract.lines, centre_extract.areas,
    ):
        assert len(frame)
        assert frame.crs == 'EPSG:27700'
        assert ids(frame=frame) == sorted(ids(frame=frame))


def test_read_extract_lines_are_whole(
    centre_extract: Extract, centre_box: Box,
) -> None:
    """A line that leaves the area is not cut, and has all its nodes."""
    lines = centre_extract.lines
    assert lines.intersects(box(*centre_box)).all()
    assert not lines.within(box(*centre_box)).all()
    assert lines['nodes'].map(len).tolist() == (
        lines.geometry.count_coordinates().tolist()
    )


def test_read_extract_keeps_what_touches(small_extract: Extract) -> None:
    """Features beyond the area, plain nodes and buildings are left out."""
    assert ids(frame=small_extract.points) == [('node', 9)]
    assert ids(frame=small_extract.lines) == [('way', 7), ('way', 9)]
    assert ids(frame=small_extract.areas) == [('relation', 5), ('way', 4)]


def test_read_extract_repeated_node(small_extract: Extract) -> None:
    """A node given twice in a row keeps its own point in the line."""
    line = small_extract.lines.set_index('osm_id').loc[9]
    assert line['nodes'] == (1, 1, 2)
    assert len(line['geometry'].coords) == 3


def test_read_extract_tags_and_position(small_extract: Extract) -> None:
    """A point keeps its tags and lands on its National Grid position."""
    place = small_extract.points.iloc[0]
    assert place['tags'] == {'place': 'hamlet', 'name': 'Near'}
    east, north = to_grid(longitudes=[0.1010], latitudes=[52.2010])
    assert place['geometry'] == Point(east[0], north[0])


def test_read_extract_relation_has_its_hole(small_extract: Extract) -> None:
    """An area made of several ways keeps the hole in it."""
    meadow = small_extract.areas.iloc[0]['geometry']
    assert [len(part.interiors) for part in meadow.geoms] == [1]


def test_read_areas_with_a_key(tmp_path: Path) -> None:
    """Areas with the key are read, buildings too, if in the area."""
    path = tmp_path / 'small.osm.opl'
    path.write_text(
        SQUARE + WAYS + RELATIONS
        + 'w10 v1 Tname=Yard,highway=pedestrian,area=yes Nn1,n2,n3,n4,n1\n',
        encoding='utf-8',
    )
    east, north = to_grid(longitudes=[0.1020], latitudes=[52.2010])
    spot = float(east[0]), float(north[0])
    area = grown(box=spot + spot, margin=300)
    buildings = read_areas(path=path, key='building', area=area)
    assert buildings['osm_id'].tolist() == [3]
    assert read_areas(
        path=path, key='name', area=area,
    )['osm_id'].tolist() == [10]
    assert read_areas(
        path=path, key='building', area=grown(box=(0, 0, 0, 0), margin=9),
    ).empty


def test_read_points_with_a_key(tmp_path: Path) -> None:
    """Points with the key are read, if in the area."""
    path = tmp_path / 'small.osm.opl'
    path.write_text(SQUARE + WAYS + RELATIONS, encoding='utf-8')
    east, north = to_grid(longitudes=[0.1020], latitudes=[52.2010])
    spot = float(east[0]), float(north[0])
    points = read_points(
        path=path, key='name', area=grown(box=spot + spot, margin=300),
    )
    assert points['osm_id'].tolist() == [9]
    assert points.geometry[0].distance(Point(spot)) < 100
