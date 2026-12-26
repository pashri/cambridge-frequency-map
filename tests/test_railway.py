"""Tests for the railway and its stations."""
from collections.abc import Sequence
from xml.etree.ElementTree import Element

import geopandas as gpd
import pytest
import shapely
from shapely import LineString, MultiLineString, Point

from cfm.osm import GRID
from cfm.railway import (
    Station,
    draw_railway,
    draw_stations,
    place_stations,
    track_lines,
)
from cfm.settings import Settings
from cfm.sheet import Sheet

SHEET = Sheet(
    width=100, height=100, extent=(540000, 260000, 542500, 262500),
    scale=25000, origin=(0, 0),
)  # 1 mm is 25 m


def base_of(*tracks: Sequence[tuple[float, float]]) -> gpd.GeoDataFrame:
    """Make a base map with some tracks.

    Parameters
    ----------
    *tracks : Sequence[tuple[float, float]]
        Metres east and north of the sheet's corner.

    Returns
    -------
    gpd.GeoDataFrame
        The base map.
    """
    lines = [
        LineString([(540000 + east, 260000 + north) for east, north in track])
        for track in tracks
    ]
    return gpd.GeoDataFrame(
        {'layer': ['rail'] if lines else []},
        geometry=[MultiLineString(lines)] if lines else [], crs=GRID,
    )


def test_track_lines_two_tracks(map_settings: Settings) -> None:
    """Tracks side by side are one line, as long as they are."""
    line, = track_lines(
        base=base_of([(0, 0), (2000, 0)], [(0, 4), (2000, 4)]),
        settings=map_settings.network,
    )
    assert line.length == pytest.approx(2000, abs=40)
    assert line.distance(Point(541000, 260002)) < 3


def test_track_lines_junction(map_settings: Settings) -> None:
    """Three lines meet at a junction, with no ring or stub."""
    lines = track_lines(
        base=base_of(
            [(0, 0), (2000, 0)], [(0, 4), (2000, 4)],
            [(1000, 4), (1200, 40), (2000, 900)], [(1500, 4), (1520, 12)],
        ),
        settings=map_settings.network,
    )
    assert len(lines) == 3
    assert all(line.length > 300 for line in lines)
    ends = [Point(line.coords[end]) for line in lines for end in (0, -1)]
    assert max(
        sum(one.distance(other) < 1 for other in ends) for one in ends
    ) == 3


def test_track_lines_none(map_settings: Settings) -> None:
    """A base map with no railway has no lines."""
    assert not track_lines(base=base_of(), settings=map_settings.network)


def test_place_stations() -> None:
    """A station is on its line and across it, and others are left out."""
    line = LineString([(540000, 260000), (542000, 262000)])
    places = gpd.GeoDataFrame(
        {
            'kind': ['station', 'station', 'station', 'park_and_ride'],
            'name': ['Near', 'Far', 'Off', 'Site'],
        },
        geometry=[
            Point(541010, 260990), Point(542000, 260500),
            Point(549000, 260500), Point(541000, 261000),
        ],
        crs=GRID,
    )
    near, far = place_stations(sheet=SHEET, places=places, lines=[line])
    assert near.name == 'Near'
    assert near.spot.distance(Point(40, 60)) < 0.01
    assert near.angle % 180 == pytest.approx(135)
    assert far == Station('Far', Point(80, 80), 90)
    west, _, east, _ = near.outline.bounds
    assert east - west == pytest.approx((3 + 1.6) / 2 ** 0.5)


def test_draw_railway() -> None:
    """The line is white, dark and then dashed white."""
    root = Element('svg')
    draw_railway(
        parent=root, sheet=SHEET,
        lines=[LineString([(540000, 260000), (542000, 262000)])],
    )
    group = root.find("g[@id='rail']")
    assert group is not None
    assert [
        (path.get('stroke-width'), path.get('stroke-dasharray'))
        for path in group
    ] == [('1.1', None), ('0.8', None), ('0.48', '2.2 2.2')]


def test_draw_stations() -> None:
    """Each station is a white box with a title."""
    root = Element('svg')
    draw_stations(parent=root, stations=[Station('Near', Point(5, 5), 0)])
    shape = next(root.iter('path'))
    assert shape.get('fill') == '#FFFFFF'
    assert [title.text for title in root.iter('title')] == ['Near']


def test_station_outline_across_the_line() -> None:
    """The long side of the box is square to the track."""
    outline = Station('Near', Point(0, 0), 90).outline
    west, top, east, bottom = shapely.bounds(outline)
    assert (east - west, bottom - top) == pytest.approx((3, 1.6))
