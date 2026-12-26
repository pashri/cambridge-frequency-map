"""Tests for measuring the lines under a rectangle."""
from typing import Final

import numpy as np
import pytest
from shapely import LineString

from cfm.cover import Cover
from cfm.frequency import Frequency
from cfm.ribbons import Cloth, Ribbon
from cfm.sheet import Sheet
from cfm.stop_marks import Dot, StopMark

SHEET: Final[Sheet] = Sheet(
    width=100, height=100, extent=(0, 0, 1000, 1000), scale=10000,
    origin=(0, 0),
)


@pytest.fixture(name='cover', scope='module')
def _cover() -> Cover:
    """Return a line, a bend after it, and a stop.

    Returns
    -------
    Cover
        The line goes from 20 to 30 mm across, 50 mm down, and the bend 5
        mm further.
    """
    one, two = (1, 'A'), (2, 'A')
    return Cover(
        sheet=SHEET,
        cloth=Cloth(
            ribbons=(
                Ribbon(
                    tips=((one, 0), (one, 1)), kind=Frequency.FEW,
                    routes=('A:1',), line=LineString([(20, 50), (30, 50)]),
                    width=0.5,
                ),
                Ribbon(
                    tips=((one, 1), (two, 0)), kind=Frequency.FEW,
                    routes=('A:1',), line=LineString([(30, 50), (35, 50)]),
                    width=0.5,
                ),
            ),
            outlines={}, labels={}, tight=(),
        ),
        marks=[StopMark(name='Stop', dots=(
            Dot(x=25, y=50, kind=Frequency.FEW, width=0.5),
        ))],
        railway=[LineString([(600, 0), (600, 1000)])],
    )


def test_cover_rail(cover: Cover) -> None:
    """The railway is measured apart from the lines."""
    rects = np.array([[55., 48, 65, 52], [23, 48, 27, 52]])
    assert cover.rail(rects=rects) == pytest.approx([4.8, 0], abs=0.3)


def test_cover_lines(cover: Cover) -> None:
    """The length of line in each rectangle, by class."""
    rects = np.array([[22., 48, 25, 52], [22, 60, 25, 62], [19, 40, 40, 60]])
    assert cover.lines(
        kind=Frequency.FEW, rects=rects, grow=0,
    ) == pytest.approx([3, 0, 15], abs=0.25)
    assert not cover.lines(kind=Frequency.RARE, rects=rects).any()


def test_cover_counts_the_width_of_a_line(cover: Cover) -> None:
    """A rectangle that only touches the side of a line covers it."""
    beside = np.array([[22., 50.2, 25, 52]])
    assert cover.lines(kind=Frequency.FEW, rects=beside)[0] > 2


def test_cover_bends_and_dots(cover: Cover) -> None:
    """Bends and stops are measured apart from the lines."""
    rects = np.array([[31., 48, 34, 52], [23, 48, 27, 52]])
    assert cover.bends(rects=rects) == pytest.approx([3.4, 0], abs=0.5)
    assert cover.dots(rects=rects).tolist() == [0, 1]


def test_cover_past_the_edge(cover: Cover) -> None:
    """A rectangle that is partly off the sheet is no error."""
    rects = np.array([[-50., -50, 200, 200]])
    assert cover.lines(
        kind=Frequency.FEW, rects=rects,
    ) == pytest.approx([15], abs=0.1)
