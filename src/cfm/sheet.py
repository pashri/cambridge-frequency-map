"""The paper, and where the ground falls on it."""
from dataclasses import dataclass
from typing import Final

import numpy as np
import shapely
from numpy.typing import ArrayLike, NDArray
from pyproj import Transformer
from shapely import Point
from shapely.geometry.base import BaseGeometry

from cfm.settings import Box, Settings

MILLIMETRES: Final[int] = 1000  # per metre
FOOT: Final[float] = 6  # mm of an inset's page under its frame
TO_GRID: Final[Transformer] = Transformer.from_crs(
    'EPSG:4326', 'EPSG:27700', always_xy=True,
)


@dataclass(frozen=True, kw_only=True)
class Sheet:
    """A sheet of paper showing a box of ground.

    Attributes
    ----------
    width, height : float
        Size of the paper in mm.
    extent : Box
        Ground shown, in metres on the National Grid.
    scale : int
        Ground distance over paper distance.
    origin : tuple[float, float]
        Top left of the map frame in mm.
    """

    width: float
    height: float
    extent: Box
    scale: int
    origin: tuple[float, float]

    @property
    def frame(self) -> Box:
        """Return the map frame on paper.

        Returns
        -------
        Box
            Left, top, right and bottom in mm. The y axis points down.
        """
        west, south, east, north = self.extent
        left, top = self.origin
        return (
            left,
            top,
            left + (east - west) * MILLIMETRES / self.scale,
            top + (north - south) * MILLIMETRES / self.scale,
        )

    def to_paper[G: BaseGeometry](self, *, geometry: G) -> G:
        """Move a geometry from the ground to the paper.

        Parameters
        ----------
        geometry : G
            Geometry in metres on the National Grid.

        Returns
        -------
        G
            The geometry in mm, with y pointing down.
        """
        west, _, _, north = self.extent
        left, top = self.origin

        def place(points: NDArray[np.float64]) -> NDArray[np.float64]:
            """Move an array of points to the paper.

            Parameters
            ----------
            points : NDArray[np.float64]
                Eastings and northings, one row per point.

            Returns
            -------
            NDArray[np.float64]
                Positions in mm, one row per point.
            """
            offsets = (points - [west, north]) * [1, -1]
            return offsets * MILLIMETRES / self.scale + [left, top]

        return shapely.transform(geometry, place)

    def to_ground(self, *, geometry: Point) -> Point:
        """Move a place from the paper to the ground.

        Parameters
        ----------
        geometry : Point
            The place in mm, with y pointing down.

        Returns
        -------
        Point
            The place in metres on the National Grid.
        """
        west, _, _, north = self.extent
        left, top = self.origin
        return Point(
            west + self.metres(millimetres=geometry.x - left),
            north - self.metres(millimetres=geometry.y - top),
        )

    def metres(self, *, millimetres: float) -> float:
        """Return the ground length of a length on paper.

        Parameters
        ----------
        millimetres : float
            Length on paper.

        Returns
        -------
        float
            Length on the ground in metres.
        """
        return millimetres * self.scale / MILLIMETRES


def sheet_from(*, settings: Settings) -> Sheet:
    """Make the sheet that the settings describe.

    Parameters
    ----------
    settings : Settings
        The map's settings.

    Returns
    -------
    Sheet
        The sheet.
    """
    return Sheet(
        width=settings.sheet.width,
        height=settings.sheet.height,
        extent=settings.sheet.extent,
        scale=settings.sheet.scale,
        origin=settings.sheet.origin,
    )


def inset_sheet(*, extent: Box, scale: int) -> Sheet:
    """Make the page of an inset, with its frame at the top.

    Parameters
    ----------
    extent : Box
        Ground shown, in metres on the National Grid.
    scale : int
        Ground distance over paper distance.

    Returns
    -------
    Sheet
        The page, as wide as its frame.
    """
    west, south, east, north = extent
    return Sheet(
        width=(east - west) * MILLIMETRES / scale,
        height=(north - south) * MILLIMETRES / scale + FOOT,
        extent=extent,
        scale=scale,
        origin=(0, 0),
    )


def to_grid(
    *, longitudes: ArrayLike, latitudes: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Convert WGS84 positions to the National Grid.

    Parameters
    ----------
    longitudes : ArrayLike
        Degrees east.
    latitudes : ArrayLike
        Degrees north, in the same order.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64]]
        Eastings and northings in metres.
    """
    east, north = TO_GRID.transform(
        np.asarray(longitudes, dtype=np.float64),
        np.asarray(latitudes, dtype=np.float64),
    )
    return east, north


def grown(*, box: Box, margin: float) -> Box:
    """Return a box with a margin added on every side.

    Parameters
    ----------
    box : Box
        West, south, east and north.
    margin : float
        Distance to add, in the box's unit.

    Returns
    -------
    Box
        The larger box.
    """
    west, south, east, north = box
    return west - margin, south - margin, east + margin, north + margin
