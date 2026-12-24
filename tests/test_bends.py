"""Tests for joining lines with bends."""
from math import cos, radians, sin

import numpy as np
import pytest
from shapely import LineString

from cfm.bends import bend_at, make_bend
from cfm.draft import Line, distances_along


def leg(
    *, bearing: float, near: float, length: float = 40, aside: float = 0,
) -> Line:
    """Draw a straight line towards the origin.

    Parameters
    ----------
    bearing : float
        Degrees from the x axis to where it comes from.
    near : float
        How far from the origin it stops.
    length : float
        Its length.
    aside : float
        How far it is moved to its side.

    Returns
    -------
    Line
        Its points.
    """
    way = np.array([cos(radians(bearing)), sin(radians(bearing))])
    line: Line = np.linspace(near + length, near, 20)[:, None] * way
    return line + np.array([-way[1], way[0]]) * aside


def radii(*, line: Line) -> Line:
    """Measure the radius of a line at each of its points.

    Parameters
    ----------
    line : Line
        Points of the line.

    Returns
    -------
    Line
        Radii in mm, but for the ends.
    """
    moves = np.diff(line, axis=0)
    sizes = np.hypot(*moves.T)
    moves, sizes = moves[sizes > 1e-6], sizes[sizes > 1e-6]
    ways = np.unwrap(np.arctan2(moves[:, 1], moves[:, 0]))
    angles: Line = np.abs(np.diff(ways))
    return np.asarray(
        (sizes[1:] + sizes[:-1]) / 2 / np.maximum(angles, 1e-9),
    )


@pytest.mark.parametrize('bearing', [60, 90, 120])
def test_make_bend_shortens_both_lines_for_a_wide_bend(
    bearing: float,
) -> None:
    """A bend has a radius of about 1.6 mm, and takes as much off each."""
    bend = make_bend(
        one=leg(bearing=0, near=0.2), two=leg(bearing=bearing, near=0.2),
    )
    assert radii(line=bend.points).min() > 1.5
    assert abs(bend.trims[0] - bend.trims[1]) <= 0.5
    assert 0 < sum(bend.trims) < 8


def test_make_bend_leaves_lines_that_have_room() -> None:
    """Nothing goes off lines that a wide bend fits between."""
    one, two = leg(bearing=0, near=3), leg(bearing=90, near=3)
    bend = make_bend(one=one, two=two)
    assert bend.trims == (0, 0)
    assert bend.points[0] == pytest.approx(one[-1])
    assert bend.points[-1] == pytest.approx(two[-1])


@pytest.mark.parametrize('near', [4, 8, 14])
def test_make_bend_is_even_when_one_side_is_longer(near: float) -> None:
    """The longer side stays straight before it bends."""
    bend = make_bend(
        one=leg(bearing=0, near=2), two=leg(bearing=100, near=near),
    )
    assert radii(line=bend.points).min() > 0.9
    assert bend.trims == (0, 0)


@pytest.mark.parametrize('aside', [0, 0.5, 2])
def test_make_bend_moves_aside(aside: float) -> None:
    """A line that goes on beside itself moves over in a long S."""
    bend = make_bend(
        one=leg(bearing=180, near=0.3),
        two=leg(bearing=0, near=0.3, aside=aside),
    )
    along, across = np.abs(bend.points[-1] - bend.points[0])
    assert across == pytest.approx(aside, abs=1e-6)
    assert max(1.7 * aside, 0.4) < along < 1.7 * aside + 1.1
    assert (np.diff(bend.points[:, 0]) > -1e-9).all()


def test_make_bend_moves_aside_where_the_lines_are_not_parallel() -> None:
    """A turn of 30 degrees the other way than the move is a long S too."""
    bend = make_bend(
        one=leg(bearing=180, near=0.5),
        two=leg(bearing=30, near=0.5, aside=-2.5),
    )
    assert radii(line=bend.points).min() > 1


def test_make_bend_of_short_lines() -> None:
    """Less than half of a line goes, and the bend is still a bend."""
    one = leg(bearing=0, near=0.1, length=1)
    two = leg(bearing=80, near=-0.8, length=1)
    bend = make_bend(one=one, two=two)
    assert max(bend.trims) <= 0.45 * distances_along(line=one)[-1] + 1e-9
    assert np.isfinite(bend.points).all()


def test_make_bend_stays_near_the_junction() -> None:
    """Long lines that end far past the corner lose 5 mm at the most."""
    bend = make_bend(
        one=leg(bearing=0, near=-8), two=leg(bearing=90, near=-8),
    )
    assert max(bend.trims) <= 5


@pytest.mark.parametrize(('near', 'radius'), [(-0.8, 0.4), (-1.5, 0.1)])
def test_make_bend_without_room(near: float, radius: float) -> None:
    """Lines that end past the corner are shortened for a rounder bend."""
    bend = make_bend(
        one=leg(bearing=0, near=0.1, length=4),
        two=leg(bearing=80, near=near, length=4),
    )
    assert radii(line=bend.points).min() > radius


def test_make_bend_moves_far_aside_without_shortening() -> None:
    """Lines keep their length where a wide S has no room but is gentle."""
    bend = make_bend(
        one=leg(bearing=180, near=1.4, length=11),
        two=leg(bearing=0, near=1.4, length=11, aside=8),
    )
    assert radii(line=bend.points).min() > 0.7
    assert sum(bend.trims) <= 1


def test_make_bend_back() -> None:
    """A line that goes back beside itself turns round without a kink."""
    bend = make_bend(
        one=leg(bearing=0, near=2), two=leg(bearing=0, near=2, aside=2),
    )
    assert radii(line=bend.points).min() > 0.25
    assert sum(bend.trims) < 2


@pytest.mark.parametrize('bearing', [170, 180, 190])
@pytest.mark.parametrize('ahead', [1, 3])
def test_make_bend_back_from_uneven_ends(
    bearing: float, ahead: float,
) -> None:
    """The line that stops short goes on until it is level with the other."""
    one = leg(bearing=180, near=2, length=2)
    level = leg(bearing=bearing, near=2, length=2, aside=1.5)
    two = level - [ahead, 0]
    least = radii(line=make_bend(one=one, two=level).points).min()
    for pair in ((one, two), (two, one)):
        bend = make_bend(one=pair[0], two=pair[1])
        assert radii(line=bend.points).min() > 0.7 * least
        assert LineString(bend.points[1:-1]).is_simple


@pytest.mark.parametrize('near', [2, 2.5, 3])
@pytest.mark.parametrize('aside', [0.7, 1.2])
def test_make_bend_almost_back_past_the_corner(
    near: float, aside: float,
) -> None:
    """A short line that ends past the corner turns back without a notch."""
    bend = make_bend(
        one=leg(bearing=180, near=0, length=1.7),
        two=leg(bearing=143, near=near, length=8.4, aside=aside),
    )
    assert radii(line=bend.points).min() > 0.05


def test_bend_at_takes_what_it_is_told() -> None:
    """The bend starts and stops where the lines are cut, or at the limit."""
    one, two = leg(bearing=180, near=1), leg(bearing=0, near=1, length=4)
    bend = bend_at(one=one, two=two, trims=(2, 3))
    assert bend.trims == pytest.approx((2, 0.45 * 4))
    assert bend.points[0] == pytest.approx([-3, 0], abs=1e-9)
    assert bend.points[-1] == pytest.approx([1 + 0.45 * 4, 0], abs=1e-9)
    assert max(bend_at(one=one, two=one, trims=(9, 9)).trims) <= 5


def test_bend_radius() -> None:
    """The radius is that of the tightest place, as drawn."""
    one, two = leg(bearing=0, near=2), leg(bearing=90, near=2)
    bend = make_bend(one=one, two=two)
    assert bend.radius == pytest.approx(
        radii(line=bend.points).min(), rel=0.05,
    )
    assert bend_at(one=one, two=two, trims=bend.trims).radius == bend.radius
