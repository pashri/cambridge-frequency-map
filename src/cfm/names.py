"""Where the names of stations, villages and districts can go."""
from collections.abc import Iterable, Iterator, Sequence
from itertools import product
from math import hypot
from typing import Final, NamedTuple

import geopandas as gpd
import numpy as np
import shapely
from numpy.typing import NDArray
from shapely import Point

from cfm.cover import Cover
from cfm.drawing import DOT, DOT_KINDS
from cfm.frequency import Frequency
from cfm.label_settings import LabelSettings
from cfm.placing import Item
from cfm.ribbons import Cloth
from cfm.sheet import Sheet
from cfm.typeface import text_width

CITY: Final[str] = 'city'
SUBURB: Final[str] = 'suburb'
LANDMARK: Final[str] = 'landmark'
GREEN: Final[str] = 'green'  # a landmark that is a green or a garden
PARK_AND_RIDE: Final[str] = ' Park & Ride'
LINE: Final[float] = 1.12  # height of a line of text over its size
TRIM: Final[float] = 0.3  # mm that the letters are lower than their lines
RINGS: Final[tuple[float, ...]] = (1.1, 2.2, 3.6, 5.5)  # mm from a dot
RING_COST: Final[float] = 0.5  # of each mm
SIDES: Final[tuple[tuple[float, float, float], ...]] = (  # of its dot that a
    # name is on: across, down, and the cost
    (1, 0, 0), (-1, 0, 0.4), (1, -1, 0.5), (1, 1, 0.5), (-1, -1, 0.8),
    (-1, 1, 0.8), (0, -1, 0.6), (0, 1, 0.6), (0.5, -1, 0.6), (0.5, 1, 0.6),
    (-0.5, -1, 0.7), (-0.5, 1, 0.7),
)
CORNER_DROP: Final[float] = 0.3  # mm up or down of a name at a corner
DRIFT: Final[dict[bool, int]] = {True: 9, False: 8}  # mm that the name of a
# district, or of a village, can be away each way
DRIFT_COST: Final[float] = 0.25  # of each mm
LINE_COST: Final[float] = 3  # of each mm of line covered
LINE_GAP: Final[float] = 0.35  # mm between a name and a line
FRAME_GAP: Final[float] = 0.6  # mm
BOX_GAP: Final[float] = 0.3  # mm
DOT_GAP: Final[float] = 0.2  # mm between a name and its dot
DOTTED: Final[tuple[float, float]] = (0, 30)  # rank, and highest cost
UNDOTTED: Final[tuple[float, float]] = (3, 12)

type Array = NDArray[np.float64]


class PlaceName(NamedTuple):
    """The name of a place.

    Attributes
    ----------
    name : str
        The name.
    kind : str
        Its kind of place.
    lines : tuple[tuple[str, ...], ...]
        Its lines of text, by position.
    spot : Point | None
        Its dot in mm, if it has one.
    """

    name: str
    kind: str
    lines: tuple[tuple[str, ...], ...]
    spot: Point | None


class Spot(NamedTuple):
    """A position of a name.

    Attributes
    ----------
    lines : tuple[str, ...]
        Its lines of text.
    x, y : float
        Its middle in mm.
    cost : float
        What it costs to be there.
    """

    lines: tuple[str, ...]
    x: float
    y: float
    cost: float


def park_and_ride_points(
    *, sheet: Sheet, places: gpd.GeoDataFrame,
) -> list[Point]:
    """Find the dots of the Park & Rides.

    Parameters
    ----------
    sheet : Sheet
        The sheet.
    places : gpd.GeoDataFrame
        ``kind``, ``name`` and a point.

    Returns
    -------
    list[Point]
        The dots on the sheet in mm.
    """
    return [
        point
        for kind, _, point in _shown(sheet=sheet, places=zip(
            places['kind'], places['name'], places.geometry, strict=True,
        ))
        if kind == 'park_and_ride'
    ]


def place_items(
    *,
    sheet: Sheet,
    cloth: Cloth,
    places: gpd.GeoDataFrame,
    cover: Cover,
    labels: LabelSettings,
) -> list[Item[PlaceName]]:
    """List the names of the places with the positions that they can have.

    Parameters
    ----------
    sheet : Sheet
        The sheet.
    cloth : Cloth
        The lines on it.
    places : gpd.GeoDataFrame
        ``kind``, ``name`` and a point. The city is not named.
    cover : Cover
        What a name would hide.
    labels : LabelSettings
        Size of the type, and the districts.

    Returns
    -------
    list[Item[PlaceName]]
        The names of the places on the sheet.
    """
    clear = clear_of(sheet=sheet, cloth=cloth)
    return [
        price_name(
            place=PlaceName(name, kind, (), point if dotted else None),
            spots=list(
                _beside(name=name, point=point, size=labels.names.place)
                if dotted
                else _round(point=point, name=name, far=DRIFT[kind == SUBURB]),
            ),
            size=labels.names.place,
            cover=cover,
            clear=clear,
        )
        for kind, name, point in _shown(sheet=sheet, places=[
            *zip(
                places['kind'], places['name'], places.geometry, strict=True,
            ),
            *(
                (SUBURB, district.name, district.point)
                for district in labels.districts
            ),
        ])
        if kind != CITY
        for dotted in (kind in DOT_KINDS,)
    ]


class Clear(NamedTuple):
    """The ground that names can be on.

    Attributes
    ----------
    frame : tuple[float, float, float, float]
        Left, top, right and bottom of the frame in mm.
    boxes : shapely.Geometry
        The boxes, with room round them.
    """

    frame: tuple[float, float, float, float]
    boxes: shapely.Geometry

    def holds(self, *, rects: Array) -> NDArray[np.bool_]:
        """Find the rectangles that are on it.

        Parameters
        ----------
        rects : Array
            The rectangles in mm.

        Returns
        -------
        NDArray[np.bool_]
            Whether each is.
        """
        left, top, right, bottom = self.frame
        inside = (
            (rects[:, 0] >= left + FRAME_GAP) & (rects[:, 1] >= top + FRAME_GAP)
            & (rects[:, 2] <= right - FRAME_GAP)
            & (rects[:, 3] <= bottom - FRAME_GAP)
        )
        return np.asarray(
            inside & ~shapely.intersects(self.boxes, shapely.box(*rects.T)),
        )


def clear_of(*, sheet: Sheet, cloth: Cloth) -> Clear:
    """Find the ground of a sheet that names can be on.

    Parameters
    ----------
    sheet : Sheet
        The sheet.
    cloth : Cloth
        The lines on it, and their boxes.

    Returns
    -------
    Clear
        The ground.
    """
    return Clear(frame=sheet.frame, boxes=shapely.union_all([
        outline.buffer(BOX_GAP) for outline in cloth.outlines.values()
    ]))


def _shown(
    *, sheet: Sheet, places: Iterable[tuple[str, str, Point]],
) -> Iterator[tuple[str, str, Point]]:
    """Find the places on the sheet.

    Parameters
    ----------
    sheet : Sheet
        The sheet.
    places : Iterable[tuple[str, str, Point]]
        Kind, name and point of each, on the National Grid.

    Yields
    ------
    tuple[str, str, Point]
        Kind, name and point in mm of each that is on it.
    """
    frame = shapely.box(*sheet.frame)
    for kind, name, point in places:
        spot = sheet.to_paper(geometry=point)
        if frame.contains(spot):
            yield kind, name, spot


def _beside(*, name: str, point: Point, size: float) -> Iterator[Spot]:
    """List the positions round a dot.

    Parameters
    ----------
    name : str
        The name.
    point : Point
        The dot in mm.
    size : float
        Size of the type in mm.

    Yields
    ------
    Spot
        Each position. A Park & Ride can have its name on two lines.
    """
    texts: list[tuple[str, ...]] = [(name,)]
    if name.endswith(PARK_AND_RIDE):
        texts.append((name.removesuffix(PARK_AND_RIDE), PARK_AND_RIDE.strip()))
    for lines, ring, (across, down, cost) in product(texts, RINGS, SIDES):
        half, tall = half_size(lines=lines, size=size)
        side = abs(across) == 1
        yield Spot(
            lines,
            point.x + across * (half + (ring if side else 0)),
            point.y + down * (tall + (CORNER_DROP if side else ring)),
            cost + RING_COST * ring,
        )


def _round(*, name: str, point: Point, far: int) -> Iterator[Spot]:
    """List the positions round the middle of a place.

    Parameters
    ----------
    name : str
        The name.
    point : Point
        The middle in mm.
    far : int
        How far the name can be each way, in mm.

    Yields
    ------
    Spot
        Each position.
    """
    for across, down in product(range(-far, far + 1), repeat=2):
        yield Spot(
            (name,), point.x + across, point.y + down,
            DRIFT_COST * hypot(across, down),
        )


def half_size(*, lines: Sequence[str], size: float) -> tuple[float, float]:
    """Measure half of a name.

    Parameters
    ----------
    lines : Sequence[str]
        Its lines of text.
    size : float
        Size of the type in mm.

    Returns
    -------
    tuple[float, float]
        Half its width and height in mm.
    """
    return (
        max(text_width(text=line, size=size) for line in lines) / 2,
        (LINE * size * len(lines) - TRIM) / 2,
    )


def price_name(
    *,
    place: PlaceName,
    spots: Sequence[Spot],
    size: float,
    cover: Cover,
    clear: Clear,
) -> Item[PlaceName]:
    """Price the positions of a name.

    Parameters
    ----------
    place : PlaceName
        The name.
    spots : Sequence[Spot]
        Its positions.
    size : float
        Size of the type in mm.
    cover : Cover
        What it would hide.
    clear : Clear
        Where it can be.

    Returns
    -------
    Item[PlaceName]
        The name with the positions that are allowed.
    """
    rects = np.array([
        (spot.x - half, spot.y - tall, spot.x + half, spot.y + tall)
        for spot in spots
        for half, tall in (half_size(lines=spot.lines, size=size),)
    ])
    fits = clear.holds(rects=rects)
    if place.spot is not None:
        room = place.spot.buffer(DOT / 2 + DOT_GAP).envelope
        fits &= ~shapely.intersects(room, shapely.box(*rects.T))
    costs = (
        np.array([spot.cost for spot in spots])
        + LINE_COST * sum(
            cover.lines(kind=kind, rects=rects, grow=LINE_GAP)
            for kind in Frequency
        )
        + cover.dots(rects=rects)
    )
    rank, limit = UNDOTTED if place.spot is None else DOTTED
    return Item(
        thing=place._replace(lines=tuple(
            spot.lines for spot, fit in zip(spots, fits, strict=True) if fit
        )),
        name=f'the name of {place.name}',
        twins=place.name,
        apart=(1, 0),
        rank=rank,
        must=place.spot is not None,
        limit=limit,
        rects=rects[fits][:, None],
        costs=costs[fits],
    )
