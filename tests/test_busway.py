"""Tests for the street under the lines on the Guided Busway."""
from typing import Final
from xml.etree.ElementTree import Element

import pytest
import shapely
from shapely import LineString, Point

from cfm.busway import casing, draw_busway
from cfm.frequency import Frequency
from cfm.network import Network, Street
from cfm.ribbons import Cloth, Ribbon, Tip
from cfm.sheet import Sheet
from cfm.street_names import GUIDED

SHEET: Final[Sheet] = Sheet(
    width=100, height=100, extent=(0, 0, 1000, 1000), scale=10000,
    origin=(0, 0),
)  # 1 mm is 10 m
NETWORK: Final[Network] = Network(
    nodes={1: Point(100, 500), 2: Point(500, 500), 3: Point(900, 500)},
    streets={
        1: Street(
            start=1, end=2, line=LineString([(100, 500), (500, 500)]),
        ),
        2: Street(
            start=2, end=3, line=LineString([(500, 500), (900, 500)]),
        ),
    },
)


def ribbon(one: Tip, two: Tip, *, left: float, right: float) -> Ribbon:
    """Lay a line 1 mm wide from left to right.

    Parameters
    ----------
    one : Tip
        Where it starts.
    two : Tip
        Where it ends.
    left : float
        Its start in mm.
    right : float
        Its end in mm.

    Returns
    -------
    Ribbon
        The line, 50 mm down the sheet.
    """
    return Ribbon(
        tips=(one, two), kind=Frequency.REGULAR, routes=('A:1',),
        line=LineString([(left, 50), (right, 50)]), width=1,
    )


CLOTH: Final[Cloth] = Cloth(
    ribbons=(
        ribbon(((1, 'A'), 0), ((1, 'A'), 1), left=10, right=48),
        ribbon(((2, 'A'), 0), ((2, 'A'), 1), left=52, right=90),
        ribbon(((1, 'A'), 1), ((2, 'A'), 0), left=48, right=52),
    ),
    outlines={}, labels={}, tight=(),
)


def test_casing_of_a_street_and_its_bend() -> None:
    """The casing is wider than the lines and ends square with them."""
    edge, white = casing(sheet=SHEET, cloth=CLOTH, network=NETWORK, names={
        number: [(GUIDED, street.line)]
        for number, street in NETWORK.streets.items()
    })
    assert edge.bounds == pytest.approx((10, 48.88, 90, 51.12))
    assert white.bounds == pytest.approx((10, 49.18, 90, 50.82))
    assert edge.area == pytest.approx(80 * 2.24)


def test_casing_of_part_of_a_street() -> None:
    """The casing ends where the Busway does, and a street has none."""
    edge, _ = casing(sheet=SHEET, cloth=CLOTH, network=NETWORK, names={
        1: [(GUIDED, LineString([(100, 500), (300, 500)])),
            ('Mill Road', LineString([(300, 500), (500, 500)]))],
        2: [('Mill Road', NETWORK.streets[2].line)],
    })
    assert edge.bounds == pytest.approx((10, 48.88, 30, 51.12))


def test_casing_none() -> None:
    """A sheet without the Busway has no casing, and nothing is drawn."""
    shapes = casing(sheet=SHEET, cloth=CLOTH, network=NETWORK, names={})
    assert all(shape.is_empty for shape in shapes)
    root = Element('svg')
    draw_busway(parent=root, shapes=shapes)
    assert len(root) == 0


def test_draw_busway() -> None:
    """The white is over the edge."""
    root = Element('svg')
    draw_busway(parent=root, shapes=(shapely.box(0, 0, 3, 3), shapely.box(
        1, 1, 2, 2,
    )))
    assert [path.get('fill') for path in root.iter('path')] == [
        '#BCBBB5', '#FFFFFF',
    ]
