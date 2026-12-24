"""Tests for finding what one line hides of another."""
from typing import Final

import pytest
from shapely import LineString

from cfm.hiding import hidden_parts

WIDE: Final[float] = 1.5  # mm
THIN: Final[float] = 0.4  # mm


def hidden(*, over: LineString, under: LineString) -> list[LineString]:
    """Find what a wide line hides of a thin one.

    Parameters
    ----------
    over, under : LineString
        Their middles in mm.

    Returns
    -------
    list[LineString]
        The parts.
    """
    return hidden_parts(over=over, under=under, widths=(WIDE, THIN))


@pytest.mark.parametrize(
    ('length', 'aside', 'found'),
    [
        (4, 0.5, 1), (2.9, 0.5, 0), (4, 0.85, 1), (4, 0.95, 0),
        (4, 1.15, 0),
    ],
)
def test_hidden_parts_side_by_side(
    length: float, aside: float, found: int,
) -> None:
    """A line that lies on another for more than 3 mm hides it."""
    parts = hidden(
        over=LineString([(0, 0), (length, 0)]),
        under=LineString([(-10, aside), (20, aside)]),
    )
    assert [part.length for part in parts] == [pytest.approx(length)] * found


@pytest.mark.parametrize(
    ('rise', 'found'), [(10, 0), (5, 0), (1, 1)],
)
def test_hidden_parts_crossing(rise: float, found: int) -> None:
    """A crossing hides a line only when the two are nearly side by side."""
    parts = hidden(
        over=LineString([(-10, 0), (10, 0)]),
        under=LineString([(-10, -rise), (10, rise)]),
    )
    assert len(parts) == found


def test_hidden_parts_apart_are_not_added_up() -> None:
    """Two short parts are not one long one."""
    assert not hidden(
        over=LineString([(0, 0), (10, 0)]),
        under=LineString([
            (0, 0.5), (2, 0.5), (2, 3), (8, 3), (8, 0.5), (10, 0.5),
        ]),
    )
