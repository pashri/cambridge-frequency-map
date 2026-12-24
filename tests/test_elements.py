"""Tests for the SVG building blocks."""
from xml.etree.ElementTree import Element, tostring

import pytest
from shapely import LineString, MultiLineString, MultiPolygon, Polygon

from cfm.elements import add, fmt, path_data


@pytest.mark.parametrize(
    ('value', 'text'),
    [
        (27.0, '27'),
        (0.355, '0.35'),
        (1.5, '1.5'),
        (-0.001, '0'),
        (594, '594'),
        ('none', 'none'),
    ],
)
def test_fmt_shortest_text(value: object, text: str) -> None:
    """Floats have two places at most and no trailing zeros."""
    assert fmt(value) == text


def test_add_names_and_text() -> None:
    """Keywords become attributes, and those that are None are left out."""
    parent = Element('g')
    add(parent, 'text', 'A & B', class_='name', font_size=2.4, id=None)
    assert tostring(parent, encoding='unicode') == (
        '<g><text class="name" font-size="2.4">A &amp; B</text></g>'
    )


def test_path_data_lines() -> None:
    """Each line starts with a move and is left open."""
    first = LineString([(0, 0), (1, 2.345)])
    second = LineString([(5, 5), (6, 5), (6, 6)])
    assert path_data(geometry=first) == 'M0 0L1 2.35'
    assert path_data(geometry=MultiLineString([first, second])) == (
        'M0 0L1 2.35M5 5L6 5 6 6'
    )


def test_path_data_polygon_with_hole() -> None:
    """The outline and each hole are closed rings of one path."""
    outline = [(0, 0), (4, 0), (4, 4), (0, 4)]
    hole = [(1, 1), (2, 1), (2, 2)]
    shape = Polygon(outline, [hole])
    data = 'M0 0L4 0 4 4 0 4ZM1 1L2 1 2 2Z'
    assert path_data(geometry=shape) == data
    assert path_data(geometry=MultiPolygon([shape])) == data


def test_path_data_empty() -> None:
    """An empty geometry has no path data."""
    assert path_data(geometry=LineString()) == ''
