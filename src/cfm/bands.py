"""The bundles of lines on paper, cut back where they meet."""
from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Final, cast

import numpy as np
import shapely
from numpy.typing import NDArray
from shapely import LineString, Polygon
from shapely.ops import substring

from cfm.draft import Line
from cfm.network import Network

CUT: Final[float] = 1.3  # mm kept free at every junction
STEP: Final[float] = 0.35  # mm; a bundle is cut back by this at a time
ROOM: Final[float] = 0.7  # mm between two bundles at a junction
KEPT: Final[float] = 0.42  # share of a street that is never cut off
REACH: Final[float] = 45  # mm of a bundle that others keep clear of
BOX_WIDTH: Final[float] = 1  # mm; a thinner bundle does not count at a box

type Side = tuple[int, int]  # street, and 0 for its start or 1 for its end


@dataclass(kw_only=True)
class Band:
    """The bundle of one street.

    Attributes
    ----------
    line : LineString
        Middle of the street in mm, from node to node.
    width : float
        Width of the bundle in mm.
    cuts : list[float]
        Length in mm that is left free at the start and at the end.
    """

    line: LineString
    width: float
    cuts: list[float]

    @property
    def middle(self) -> LineString:
        """Return the middle line without what is left free.

        Returns
        -------
        LineString
            The line in mm.
        """
        start, end = self.cuts
        return cast(
            LineString, substring(self.line, start, self.line.length - end),
        )

    def front(self, *, side: int) -> LineString:
        """Return the edge that a bundle turns to a junction.

        Parameters
        ----------
        side : int
            0 for the start of the street, 1 for its end.

        Returns
        -------
        LineString
            A line across the bundle.
        """
        points = shapely.get_coordinates(self.middle)[::-1 if side else 1]
        across = left_of(way=points[1] - points[0]) * self.width / 2
        return LineString([points[0] - across, points[0] + across])

    def strip(self, *, side: int) -> Polygon:
        """Return the shape of a bundle near a junction.

        Parameters
        ----------
        side : int
            0 for the start of the street, 1 for its end.

        Returns
        -------
        Polygon
            The shape.
        """
        middle = self.middle
        part = (
            substring(middle, middle.length - REACH, middle.length)
            if side and middle.length > REACH
            else substring(middle, 0, REACH)
        )
        return part.buffer(self.width / 2, cap_style='flat')

    def cut(self, *, side: int) -> bool:
        """Cut one end back by a step, or by what may still go.

        Parameters
        ----------
        side : int
            0 for the start of the street, 1 for its end.

        Returns
        -------
        bool
            Whether anything was left to cut.
        """
        most = self.line.length * (1 - KEPT) - self.cuts[1 - side]
        if self.cuts[side] >= most:
            return False
        self.cuts[side] = min(self.cuts[side] + STEP, most)
        return True


def left_of(*, way: Line) -> Line:
    """Turn a direction on paper, where y points down, to its left.

    Parameters
    ----------
    way : Line
        The direction.

    Returns
    -------
    Line
        A move of length 1.
    """
    return np.array([way[1], -way[0]]) / np.hypot(*way)


def make_bands(
    *,
    network: Network,
    lines: Mapping[int, LineString],
    widths: Mapping[int, float],
    boxes: Collection[int],
) -> tuple[dict[int, Band], tuple[int, ...]]:
    """Lay a bundle on each street and cut them back where they meet.

    Parameters
    ----------
    network : Network
        The network.
    lines : Mapping[int, LineString]
        Line in mm of each street that has a bundle.
    widths : Mapping[int, float]
        Width of each bundle in mm.
    boxes : Collection[int]
        Nodes that are boxes.

    Returns
    -------
    tuple[dict[int, Band], tuple[int, ...]]
        The bundles by street, and the nodes, boxes left out, where some
        still overlap.
    """
    sides = _sides(network=network, streets=lines)
    free = {
        side: CUT if len(ends) > 1 or node in boxes else 0
        for node, ends in sides.items()
        for side in ends
    }
    bands = {
        street: Band(
            line=line,
            width=widths[street],
            cuts=[
                min(free[street, side], line.length * (1 - KEPT) / 2)
                for side in (0, 1)
            ],
        )
        for street, line in sorted(lines.items())
    }
    tight = [
        node
        for node, ends in sides.items()
        if _overlap_left(bands=bands, ends=[
            (street, side)
            for street, side in ends
            if node not in boxes or bands[street].width >= BOX_WIDTH
        ])
        and node not in boxes
    ]
    return bands, tuple(tight)


def _sides(
    *, network: Network, streets: Collection[int],
) -> dict[int, list[Side]]:
    """List the ends of streets at each node.

    Parameters
    ----------
    network : Network
        The network.
    streets : Collection[int]
        The streets to list.

    Returns
    -------
    dict[int, list[Side]]
        The ends by node, all sorted.
    """
    found: defaultdict[int, list[Side]] = defaultdict(list)
    for number in sorted(streets):
        street = network.streets[number]
        found[street.start].append((number, 0))
        found[street.end].append((number, 1))
    return dict(sorted(found.items()))


def _overlap_left(
    *, bands: Mapping[int, Band], ends: Sequence[Side],
) -> bool:
    """Cut bundles back at a node until none are too close.

    Parameters
    ----------
    bands : Mapping[int, Band]
        The bundles, which are changed.
    ends : Sequence[Side]
        The ends that meet at the node.

    Returns
    -------
    bool
        Whether some are still too close, with nothing left to cut.
    """
    fronts = [bands[street].front(side=side) for street, side in ends]
    strips = [bands[street].strip(side=side) for street, side in ends]
    while (close := _close(fronts=fronts, strips=strips)).any():
        cut = [
            place
            for place, (street, side) in enumerate(ends)
            if close[place] and bands[street].cut(side=side)
        ]
        if not cut:
            return True
        for place in cut:
            street, side = ends[place]
            fronts[place] = bands[street].front(side=side)
            strips[place] = bands[street].strip(side=side)
    return False


def _close(
    *, fronts: Sequence[LineString], strips: Sequence[Polygon],
) -> NDArray[np.bool_]:
    """Find the bundles that are too close to another.

    Parameters
    ----------
    fronts : Sequence[LineString]
        Edge of each bundle at the node.
    strips : Sequence[Polygon]
        Shape of each bundle near the node.

    Returns
    -------
    NDArray[np.bool_]
        Whether each one is.
    """
    gaps = shapely.distance(
        np.array(fronts, dtype=object)[:, None],
        np.array(strips, dtype=object)[None, :],
    )
    np.fill_diagonal(gaps, np.inf)
    near = gaps < ROOM
    return near.any(axis=0) | near.any(axis=1)
