"""What one line hides of another."""
import math
from typing import Final, cast

import shapely
from shapely import LineString
from shapely.geometry.base import BaseGeometry

LONG: Final[float] = 3  # mm that a line may hide of another
SHARE: Final[float] = 0.1  # of its width that a line may lose all along
STEEP: Final[float] = 20  # degrees; a crossing with a lesser angle hides


def hidden_parts(
    *, over: LineString, under: BaseGeometry, widths: tuple[float, float],
) -> list[LineString]:
    """Find where a line lies on another, though it does not just cross it.

    Parameters
    ----------
    over : LineString
        Middle of the line on top, in mm.
    under : BaseGeometry
        Middle of the line under it, or what counts of it.
    widths : tuple[float, float]
        Their widths in mm.

    Returns
    -------
    list[LineString]
        The parts of the line under it, each longer than ``LONG``. Where
        the two cross, it is also longer than what a crossing at ``STEEP``
        hides.
    """
    near = sum(widths) / 2 - SHARE * widths[1]
    crossing = max(LONG, 2 * near / math.sin(math.radians(STEEP)))
    covered = under.intersection(over.buffer(near, cap_style='flat'))
    return [
        cast(LineString, part)
        for part in shapely.get_parts(covered)
        if part.length > (crossing if part.intersects(over) else LONG)
    ]
