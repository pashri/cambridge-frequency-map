"""How much of the lines a rectangle on the drawing covers."""
from collections import defaultdict
from collections.abc import Sequence
from typing import Final

import numpy as np
import shapely
from numpy.typing import NDArray
from shapely import LineString

from cfm.frequency import Frequency
from cfm.ribbons import Cloth
from cfm.sheet import Sheet
from cfm.stop_marks import StopMark

CELL: Final[float] = 0.2  # mm, side of a square of the tables
STEP: Final[float] = 0.1  # mm between the points that a line is made of
SIDE: Final[float] = 0.4  # of its width that a line reaches to each side
BEND_SIDE: Final[float] = 0.24  # mm that a bend reaches to each side
RAIL_SIDE: Final[float] = 0.4  # mm that the rails reach to each side
DOT_SIDE: Final[float] = 0.2  # mm that a dot reaches to each side

type Rects = NDArray[np.float64]  # left, top, right and bottom in mm
type Table = NDArray[np.float64]


class Cover:
    """The lines, bends, stops and railway of a drawing, to measure in rectangles.

    Parameters
    ----------
    sheet : Sheet
        The sheet.
    cloth : Cloth
        The lines on it.
    marks : Sequence[StopMark]
        The stops on it.
    railway : Sequence[LineString]
        The railway in metres.
    """

    def __init__(
        self,
        *,
        sheet: Sheet,
        cloth: Cloth,
        marks: Sequence[StopMark],
        railway: Sequence[LineString] = (),
    ) -> None:
        """Add up the length of line from the top left to each square."""
        left, top, right, bottom = sheet.frame
        self.origin = (left, top)
        self.size = (
            int((right - left) / CELL) + 2, int((bottom - top) / CELL) + 2,
        )
        self.widths = {ribbon.kind: ribbon.width for ribbon in cloth.ribbons}
        points: defaultdict[Frequency, list[Table]] = defaultdict(list)
        bends = [np.empty((0, 3))]
        for ribbon in cloth.ribbons:
            found = _points(line=ribbon.line)
            points[ribbon.kind].append(found)
            (one, _), (two, _) = ribbon.tips
            if one != two and ribbon.kind is not Frequency.COACH:
                bends.append(found)
        self._lines = {
            kind: self._table(points=np.concatenate(found))
            for kind, found in points.items()
        }
        self._rail = self._table(points=np.concatenate([
            np.empty((0, 3)),
            *(
                _points(line=sheet.to_paper(geometry=line))
                for line in railway
            ),
        ]))
        self._bends = self._table(points=np.concatenate(bends))
        self._dots = self._table(points=np.array(
            [(dot.x, dot.y, 1.0) for mark in marks for dot in mark.dots],
        ).reshape(-1, 3))

    def lines(
        self, *, kind: Frequency, rects: Rects, grow: float | None = None,
    ) -> NDArray[np.float64]:
        """Measure the lines of a class in each rectangle.

        Parameters
        ----------
        kind : Frequency
            The class.
        rects : Rects
            The rectangles.
        grow : float | None
            How far in mm the middle of a line can be outside, or None for
            most of half its width.

        Returns
        -------
        NDArray[np.float64]
            The length in mm for each.
        """
        if kind not in self._lines:
            return np.zeros(len(rects))
        return self._sum(
            table=self._lines[kind],
            rects=rects,
            grow=self.widths[kind] * SIDE if grow is None else grow,
        )

    def bends(self, *, rects: Rects) -> NDArray[np.float64]:
        """Measure the bends at junctions in each rectangle.

        Parameters
        ----------
        rects : Rects
            The rectangles.

        Returns
        -------
        NDArray[np.float64]
            The length in mm for each.
        """
        return self._sum(table=self._bends, rects=rects, grow=BEND_SIDE)

    def rail(self, *, rects: Rects) -> NDArray[np.float64]:
        """Measure the railway in each rectangle.

        Parameters
        ----------
        rects : Rects
            The rectangles.

        Returns
        -------
        NDArray[np.float64]
            The length in mm for each.
        """
        return self._sum(table=self._rail, rects=rects, grow=RAIL_SIDE)

    def dots(self, *, rects: Rects) -> NDArray[np.float64]:
        """Count the dots of the stops in each rectangle.

        Parameters
        ----------
        rects : Rects
            The rectangles.

        Returns
        -------
        NDArray[np.float64]
            The number for each.
        """
        return self._sum(table=self._dots, rects=rects, grow=DOT_SIDE)

    def _table(self, *, points: Table) -> Table:
        """Add up what is above and to the left of each corner.

        Parameters
        ----------
        points : Table
            Across, down and the amount there. Those off the sheet are
            left out.

        Returns
        -------
        Table
            The sums, by corner of the squares.
        """
        cells = np.floor((points[:, :2] - self.origin) / CELL).astype(int)
        inside = ((cells >= 0) & (cells < self.size)).all(axis=1)
        table = np.zeros((self.size[0] + 1, self.size[1] + 1))
        np.add.at(
            table,
            (cells[inside, 0] + 1, cells[inside, 1] + 1),
            points[inside, 2],
        )
        return table.cumsum(axis=0).cumsum(axis=1)

    def _sum(
        self, *, table: Table, rects: Rects, grow: float,
    ) -> NDArray[np.float64]:
        """Add up what is in each rectangle.

        Parameters
        ----------
        table : Table
            The sums, from `_table`.
        rects : Rects
            The rectangles.
        grow : float
            How far to move each side out, in mm.

        Returns
        -------
        NDArray[np.float64]
            The amount in each.
        """
        corners = rects + np.array([-grow, -grow, grow, grow])
        cells = np.rint(
            (corners - np.tile(self.origin, 2)) / CELL,
        ).astype(int)
        left, right = np.clip(cells[:, [0, 2]], 0, self.size[0]).T
        top, bottom = np.clip(cells[:, [1, 3]], 0, self.size[1]).T
        return np.asarray(
            table[right, bottom] - table[left, bottom]
            - table[right, top] + table[left, top],
        )


def _points(*, line: LineString) -> Table:
    """Make points along a line.

    Parameters
    ----------
    line : LineString
        The line in mm.

    Returns
    -------
    Table
        Across, down and the length of line that each stands for.
    """
    count = max(int(line.length / STEP), 1)
    part = line.length / count
    points = shapely.get_coordinates(shapely.line_interpolate_point(
        line, (np.arange(count) + 0.5) * part,
    ))
    return np.column_stack([points, np.full(count, part)])
