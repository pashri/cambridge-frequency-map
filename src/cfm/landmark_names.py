"""Where the names of the landmarks can go."""
from collections.abc import Iterator
from dataclasses import replace
from typing import Final, NamedTuple

import geopandas as gpd
import numpy as np
import shapely
from numpy.typing import NDArray
from shapely import Point
from shapely.geometry.base import BaseGeometry

from cfm.cover import Cover
from cfm.names import (
    GREEN,
    LANDMARK,
    Clear,
    PlaceName,
    Spot,
    clear_of,
    half_size,
    price_name,
)
from cfm.placing import Item
from cfm.ribbons import Cloth
from cfm.sheet import Sheet

SEEN: Final[float] = 0.35  # least share of its ground on the sheet for a name
STEP: Final[float] = 0.6  # mm between the positions of a name
FAR: Final[dict[bool, float]] = {True: 9, False: 1.2}  # mm from its ground to
# the name of a landmark that is first, or of another
OFF_COST: Final[float] = 1.2  # of each mm from its ground to a name
OUT_COST: Final[float] = 0.6  # of each mm from its ground to a name's middle
MIDDLE_COST: Final[float] = 0.12  # of each mm between the two middles
RAIL_COST: Final[float] = 1.5  # of each mm of railway covered
TEXT_COST: Final[float] = 0.3  # of each text that is better
RANKS: Final[dict[bool, tuple[float, float]]] = {  # rank, and highest cost
    True: (2.5, 30), False: (50, 9),
}


class _Mark(NamedTuple):
    """A landmark on the sheet.

    Attributes
    ----------
    name : PlaceName
        Its name, with every text it can have.
    first : bool
        Whether its name goes before those of the villages.
    ground : BaseGeometry
        Its ground on the sheet in mm.
    """

    name: PlaceName
    first: bool
    ground: BaseGeometry

    @property
    def middle(self) -> Point:
        """Return the middle of its ground.

        Returns
        -------
        Point
            Its centroid in mm, or another point if that is outside.
        """
        centre = self.ground.centroid
        if self.ground.contains(centre):
            return centre
        return self.ground.representative_point()


def landmark_items(
    *,
    sheet: Sheet,
    cloth: Cloth,
    landmarks: gpd.GeoDataFrame,
    cover: Cover,
    size: float,
) -> list[Item[PlaceName]]:
    """List the names of the landmarks with the positions they can have.

    Parameters
    ----------
    sheet : Sheet
        The sheet.
    cloth : Cloth
        The lines on it.
    landmarks : gpd.GeoDataFrame
        ``name``, ``short``, ``green``, ``first`` and the ground.
    cover : Cover
        What a name would hide.
    size : float
        Size of the type in mm.

    Returns
    -------
    list[Item[PlaceName]]
        The names of the landmarks that are on the sheet.
    """
    clear = clear_of(sheet=sheet, cloth=cloth)
    return [
        _item(mark=mark, size=size, cover=cover, clear=clear)
        for mark in _marks(sheet=sheet, landmarks=landmarks)
    ]


def _marks(
    *, sheet: Sheet, landmarks: gpd.GeoDataFrame,
) -> Iterator[_Mark]:
    """Find the landmarks on the sheet.

    Parameters
    ----------
    sheet : Sheet
        The sheet.
    landmarks : gpd.GeoDataFrame
        The landmarks.

    Yields
    ------
    _Mark
        Each that has enough of its ground on it.
    """
    frame = shapely.box(*sheet.frame)
    for row in landmarks.itertuples():
        whole = sheet.to_paper(geometry=row.geometry)
        ground = whole.intersection(frame)
        if ground.area < SEEN * whole.area:
            continue
        first, _, last = row.name.rpartition(' ')
        yield _Mark(
            PlaceName(
                name=row.name,
                kind=GREEN if row.green else LANDMARK,
                lines=(
                    (row.name,),
                    *([(row.short,)] if row.short else []),
                    *([(first, last)] if first else []),
                ),
                spot=None,
            ),
            row.first,
            ground,
        )


def _item(
    *, mark: _Mark, size: float, cover: Cover, clear: Clear,
) -> Item[PlaceName]:
    """Price the positions of the name of a landmark.

    Parameters
    ----------
    mark : _Mark
        The landmark.
    size : float
        Size of the type in mm.
    cover : Cover
        What the name would hide.
    clear : Clear
        Where it can be.

    Returns
    -------
    Item[PlaceName]
        The name with the positions that are allowed.
    """
    rank, limit = RANKS[mark.first]
    item = price_name(
        place=mark.name,
        spots=[
            spot
            for number, lines in enumerate(mark.name.lines)
            for spot in _spots(
                mark=mark, lines=lines, size=size, extra=TEXT_COST * number,
            )
        ],
        size=size,
        cover=cover,
        clear=clear,
    )
    rail = cover.rail(rects=item.rects[:, 0])
    return replace(
        item, rank=rank, limit=limit, costs=item.costs + RAIL_COST * rail,
    )


def _spots(
    *, mark: _Mark, lines: tuple[str, ...], size: float, extra: float,
) -> Iterator[Spot]:
    """List the positions of a text on the ground of a landmark or near it.

    Parameters
    ----------
    mark : _Mark
        The landmark.
    lines : tuple[str, ...]
        The lines of the text.
    size : float
        Size of the type in mm.
    extra : float
        What the text costs anywhere.

    Yields
    ------
    Spot
        Each position.
    """
    half, tall = half_size(lines=lines, size=size)
    far = FAR[mark.first]
    middles = _grid(
        bounds=mark.ground.bounds, across=far + half, down=far + tall,
    )
    x, y = middles.T
    off = shapely.distance(mark.ground, shapely.box(
        x - half, y - tall, x + half, y + tall,
    ))
    points = shapely.points(middles)
    costs = (
        extra
        + MIDDLE_COST * shapely.distance(mark.middle, points)
        + OUT_COST * shapely.distance(mark.ground, points)
        + OFF_COST * off
    )
    for middle, cost in zip(
        middles[off <= far].tolist(), costs[off <= far].tolist(), strict=True,
    ):
        yield Spot(lines, middle[0], middle[1], cost)


def _grid(
    *, bounds: tuple[float, float, float, float], across: float, down: float,
) -> NDArray[np.float64]:
    """Lay points over some ground and round it.

    Parameters
    ----------
    bounds : tuple[float, float, float, float]
        Left, top, right and bottom of the ground in mm.
    across, down : float
        How far past them to go, in mm.

    Returns
    -------
    NDArray[np.float64]
        The points, one per row.
    """
    left, top, right, bottom = bounds
    return np.stack(np.meshgrid(
        np.arange(left - across, right + across, STEP),
        np.arange(top - down, bottom + down, STEP),
    ), axis=-1).reshape((-1, 2))
