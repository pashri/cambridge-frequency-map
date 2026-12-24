"""Smooth bends from the end of one line to the end of another."""
from typing import Final, NamedTuple

import numpy as np
import shapely
from numpy.typing import NDArray
from shapely import LineString

from cfm.draft import Line, distances_along

RADII: Final[tuple[float, ...]] = (1.6, 0.8)  # mm; the least radius of a
# bend, tried in turn
WORTH: Final[float] = 0.03  # mm of radius that a bend with less must gain for
# each mm off its lines
SHORTER: Final[float] = 0.5  # mm; a line is shortened by this at a time
MOST: Final[float] = 0.45  # share of a line that may go, at each end
LONGEST: Final[float] = 5  # mm that may go off a line, whatever its length
UNEVEN: Final[float] = 0.1  # cost of shortening one line more, over the sum
BACK: Final[float] = 2.5  # radians; a turn beyond this goes back
SLIGHT: Final[float] = 0.2  # radians; a turn below this only moves aside
SHARP: Final[float] = 0.6  # radians; a turn beyond this never moves aside
DRIFT: Final[float] = 1.7  # least length of a move aside over its size
LEAST: Final[float] = 0.4  # mm; least length of a move aside
FARTHEST: Final[float] = 4  # times the gap, from a line's end to the corner
CORNERED: Final[float] = 2.7  # radians; a turn beyond this has no corner
UNMET: Final[float] = 2.2  # radians; in a turn beyond this with no corner,
# the line that stops short goes on
GRIP: Final[float] = 0.42  # of the gap, where a bend has no corner
EVEN: Final[float] = 1.5  # most that one side of a corner is longer than the
# other; what is over stays straight
POINTS: Final[int] = 28  # in a bend
SAME: Final[float] = 1e-6  # mm; points this close are one

type Numbers = NDArray[np.float64]


class Bend(NamedTuple):
    """A bend between two lines.

    Attributes
    ----------
    points : Line
        Positions from the first line to the second. Some may repeat.
    trims : tuple[float, float]
        Length in mm that goes off each line to make room for it.
    radius : float
        Its radius in mm where it is tightest.
    """

    points: Line
    trims: tuple[float, float]
    radius: float


class Corner(NamedTuple):
    """How the ways out of two lines lie to each other.

    Every array has a row for each place on the first line and a column
    for each place on the second.

    Attributes
    ----------
    angle : Numbers
        Radians from one way to the other, 0 when it goes straight on.
    first, second : Numbers
        Length in mm from the end of each line to where their ways meet.
        It is negative when they meet behind the end.
    along, aside : Numbers
        Length in mm of the gap in the mean way, and across it.
    short : Numbers
        Length in mm that each line has to go on to be level with the end
        of the other, first the one and then the other.
    """

    angle: Numbers
    first: Numbers
    second: Numbers
    along: Numbers
    aside: Numbers
    short: Numbers


def make_bend(*, one: Line, two: Line) -> Bend:
    """Join two lines, and shorten both until the bend has no kink.

    Parameters
    ----------
    one, two : Line
        Points of each line in mm, towards the junction.

    Returns
    -------
    Bend
        The widest bend with the least taken off the lines. Where no wide
        one fits, it is the one with the largest radius, up to the least of
        `RADII`.
    """
    sizes = _sizes(line=one), _sizes(line=two)
    first = _places(line=one, sizes=sizes[0])
    second = _places(line=two, sizes=sizes[1])
    corner = _corner(one=first, two=second)
    sums = sizes[0][:, None] + sizes[1]
    costs = sums + UNEVEN * np.abs(sizes[0][:, None] - sizes[1])
    curves = _curves(one=first, two=second, corner=corner)
    radii = _radii(curves=curves)
    scores = WORTH * costs - radii.clip(max=RADII[-1])
    for radius in RADII:
        fits = _fits(corner=corner, radius=radius)
        if fits.any():
            scores = np.where(fits, costs, np.inf)
            break
    row, column = divmod(int(np.argmin(scores)), scores.shape[1])
    return Bend(
        points=curves[row, column],
        trims=(float(sizes[0][row]), float(sizes[1][column])),
        radius=float(radii[row, column]),
    )


def bend_at(
    *, one: Line, two: Line, trims: tuple[float, float],
) -> Bend:
    """Join two lines with a given length off each.

    Parameters
    ----------
    one, two : Line
        Points of each line in mm, towards the junction.
    trims : tuple[float, float]
        The lengths in mm. No more goes off a line than `make_bend` takes.

    Returns
    -------
    Bend
        The bend.
    """
    first, second = (
        min(size, _limit(line=line))
        for line, size in zip((one, two), trims, strict=True)
    )
    starts = _places(line=one, sizes=np.array([first]))
    stops = _places(line=two, sizes=np.array([second]))
    curves = _curves(
        one=starts, two=stops, corner=_corner(one=starts, two=stops),
    )
    return Bend(
        points=curves[0, 0],
        trims=(first, second),
        radius=float(_radii(curves=curves)[0, 0]),
    )


def _limit(*, line: Line) -> float:
    """Work out the most that may go off the end of a line.

    Parameters
    ----------
    line : Line
        The line.

    Returns
    -------
    float
        Length in mm.
    """
    return min(float(distances_along(line=line)[-1]) * MOST, LONGEST)


def _sizes(*, line: Line) -> Numbers:
    """List how much may go off the end of a line.

    Parameters
    ----------
    line : Line
        The line.

    Returns
    -------
    Numbers
        Lengths in mm, from 0.
    """
    return np.arange(0, max(_limit(line=line), SAME), SHORTER)


def _places(*, line: Line, sizes: Numbers) -> NDArray[np.float64]:
    """Find where a line ends when it is shortened, and which way it goes.

    Parameters
    ----------
    line : Line
        The line.
    sizes : Numbers
        Lengths in mm that go off its end.

    Returns
    -------
    NDArray[np.float64]
        The positions, and moves of length 1 to go on, one row for each
        size.
    """
    along = distances_along(line=line)
    stops = along[-1] - sizes
    after = np.searchsorted(along, stops, side='left').clip(1, len(line) - 1)
    moves = line[after] - line[after - 1]
    ways = moves / np.hypot(*moves.T)[:, None]
    spots = line[after - 1] + ways * (stops - along[after - 1])[:, None]
    return np.array([spots, ways])


def _corner(*, one: Numbers, two: Numbers) -> Corner:
    """Work out how each place on a line lies to each on another.

    Parameters
    ----------
    one, two : Numbers
        Places on the lines, from `_places`.

    Returns
    -------
    Corner
        The measures.
    """
    ahead, after = one[1][:, None], -two[1][None, :]
    gap = two[0][None, :] - one[0][:, None]
    cross = _cross(one=ahead, two=after)
    dot = (ahead * after).sum(axis=-1)
    mean = ahead + after
    size = np.maximum(np.hypot(mean[..., 0], mean[..., 1]), SAME)
    safe = np.where(np.abs(cross) < SAME, SAME, cross)
    return Corner(
        angle=np.abs(np.arctan2(cross, dot)),
        first=_cross(one=gap, two=after) / safe,
        second=_cross(one=ahead, two=gap) / safe,
        along=(gap * mean).sum(axis=-1) / size,
        aside=np.abs(_cross(one=gap, two=mean)) / size,
        short=np.array([
            (gap * way).sum(axis=-1).clip(min=0) for way in (ahead, after)
        ]),
    )


def _cross(*, one: Numbers, two: Numbers) -> Numbers:
    """Multiply vectors, for the sine of the angle between them.

    Parameters
    ----------
    one, two : Numbers
        The vectors, along the last axis.

    Returns
    -------
    Numbers
        The products.
    """
    product: Numbers = one[..., 0] * two[..., 1] - one[..., 1] * two[..., 0]
    return product


def _fits(*, corner: Corner, radius: float) -> NDArray[np.bool_]:
    """Say where a bend has no kink.

    Parameters
    ----------
    corner : Corner
        How the lines lie.
    radius : float
        Least radius of the bend in mm.

    Returns
    -------
    NDArray[np.bool_]
        Whether each bend runs forwards all the way and is gentle.
    """
    angle = corner.angle
    least = radius * np.tan(np.minimum(angle, BACK) / 2)
    turns = (corner.first >= least) & (corner.second >= least)
    moves = corner.along > np.maximum(DRIFT * corner.aside, LEAST)
    return (angle <= BACK) & (
        (angle > SLIGHT) & turns | (angle <= SHARP) & moves
    )


def _curves(*, one: Numbers, two: Numbers, corner: Corner) -> Numbers:
    """Draw the bend from each place on a line to each on another.

    Parameters
    ----------
    one, two : Numbers
        Places on the lines, from `_places`.
    corner : Corner
        How they lie.

    Returns
    -------
    Numbers
        Points in mm, by place on the first line and on the second.
    """
    start, ahead = one[:, :, None, None, :]
    stop, back = two[:, None, :, None, :]
    straight, grips = _handles(
        corner=corner,
        size=np.hypot(*np.moveaxis(stop - start, -1, 0))[..., 0],
    )
    near, far = straight[..., None, None]
    mark = np.linspace(0, 1, POINTS)[:, None]
    points = (
        (1 - mark) ** 3 * (start + ahead * near)
        + 3 * (1 - mark) ** 2 * mark
        * (start + ahead * (near + grips[0][..., None, None]))
        + 3 * (1 - mark) * mark ** 2
        * (stop + back * (far + grips[1][..., None, None]))
        + mark ** 3 * (stop + back * far)
    )
    ends = np.broadcast_arrays(start, stop, points[:, :, :1])[:2]
    return np.concatenate([ends[0], points, ends[1]], axis=2)


def _handles(*, corner: Corner, size: Numbers) -> tuple[Numbers, Numbers]:
    """Work out how far each bend goes on straight, and how it then curves.

    Parameters
    ----------
    corner : Corner
        How the lines lie.
    size : Numbers
        Length of each gap in mm.

    Returns
    -------
    tuple[Numbers, Numbers]
        Length in mm of the straight parts at both ends, and from there to
        the points that the curve is pulled towards.
    """
    reaches = np.array([corner.first, corner.second])
    cornered = (corner.angle > SLIGHT) & (corner.angle < CORNERED) & (
        (reaches > 0) & (reaches < FARTHEST * size)
    ).all(axis=0)
    straight = np.where(
        cornered,
        (reaches - EVEN * reaches[::-1]).clip(min=0),
        np.where(corner.angle > UNMET, corner.short, 0),
    )
    angle = np.where(cornered, corner.angle, 1)
    grips = np.where(
        cornered,
        (reaches - straight) * 4 / 3 * np.tan(angle / 4) / np.tan(angle / 2),
        np.sqrt((size**2 - (straight**2).sum(axis=0)).clip(min=0)) * GRIP,
    )
    return straight, grips


def _radii(*, curves: Numbers) -> Numbers:
    """Measure the radius of each bend where it is tightest.

    Parameters
    ----------
    curves : Numbers
        The bends, from `_curves`.

    Returns
    -------
    Numbers
        Radii in mm, by place on the first line and on the second.
    """
    moves = np.diff(curves[:, :, 1:-1], axis=2)
    before, after = moves[:, :, :-1], moves[:, :, 1:]
    turns = np.abs(np.arctan2(
        _cross(one=before, two=after), (before * after).sum(axis=-1),
    ))
    steps = np.hypot(*np.moveaxis(before + after, -1, 0)) / 2
    radii: Numbers = (steps / np.maximum(turns, SAME)).min(axis=-1)
    return radii


def shortened(*, line: Line, start: float, stop: float) -> Line:
    """Take a part of a line.

    Parameters
    ----------
    line : Line
        The line.
    start, stop : float
        Where the part starts and stops, in mm from the start.

    Returns
    -------
    Line
        Its points.
    """
    along = distances_along(line=line)
    ends = shapely.get_coordinates(shapely.line_interpolate_point(
        LineString(line), np.array([start, stop]),
    ))
    inner = line[(along > start + SAME) & (along < stop - SAME)]
    return np.vstack([ends[:1], inner, ends[1:]])
