"""The street under the bus lines on the Guided Busway."""
from collections.abc import Iterator, Mapping, Sequence
from typing import Final
from xml.etree.ElementTree import Element

import shapely
from shapely import LineString
from shapely.geometry.base import BaseGeometry

from cfm.basemap import Layer
from cfm.drawing import STREETS, WHITE
from cfm.elements import add, path_data
from cfm.network import Network
from cfm.ribbons import Cloth, Ribbon
from cfm.sheet import Sheet
from cfm.street_names import GUIDED

EDGE: Final[str] = STREETS[Layer.PRIMARY][0]
PADS: Final[tuple[float, float]] = (0.62, 0.32)  # mm past the lines, of the
# edge and of the white
CLOSE: Final[float] = 0.35  # mm, half the widest gap between lines
REACH: Final[float] = 15  # mm from the middle of a street to its lines
NEAR: Final[float] = 1  # metres

type Named = Mapping[int, Sequence[tuple[str, LineString]]]


def casing(
    *, sheet: Sheet, cloth: Cloth, network: Network, names: Named,
) -> tuple[BaseGeometry, BaseGeometry]:
    """Outline the lines on the Guided Busway.

    Parameters
    ----------
    sheet : Sheet
        The sheet.
    cloth : Cloth
        The lines on it.
    network : Network
        The streets that the lines run on.
    names : Named
        The names along each street, and the stretch in metres that has each.

    Returns
    -------
    tuple[BaseGeometry, BaseGeometry]
        The edge, and the white inside it, in mm. Both end square.
    """
    stretches = {
        street: lines
        for street, named in names.items()
        if (lines := [line for name, line in named if name == GUIDED])
    }
    pieces = list(_pieces(
        sheet=sheet, cloth=cloth, network=network, stretches=stretches,
    ))
    edge, white = (
        shapely.union_all([
            line.buffer(width / 2 + pad, cap_style='flat')
            for line, width in pieces
        ]).buffer(CLOSE, join_style='mitre').buffer(
            -CLOSE, join_style='mitre',
        )
        for pad in PADS
    )
    return edge, white


def _pieces(
    *,
    sheet: Sheet,
    cloth: Cloth,
    network: Network,
    stretches: Mapping[int, Sequence[LineString]],
) -> Iterator[tuple[BaseGeometry, float]]:
    """List the parts of the lines that are on the Busway.

    Parameters
    ----------
    sheet : Sheet
        The sheet.
    cloth : Cloth
        The lines on it.
    network : Network
        The streets that the lines run on.
    stretches : Mapping[int, Sequence[LineString]]
        The parts of each street that are the Busway, in metres.

    Yields
    ------
    tuple[BaseGeometry, float]
        Middle and width of each part, in mm.
    """
    tips = {
        (street, end)
        for street, lines in stretches.items()
        for end, spot in enumerate(network.streets[street].line.boundary.geoms)
        if any(line.distance(spot) < NEAR for line in lines)
    }
    for ribbon in cloth.ribbons:
        ends = [(strand[0], end) for strand, end in ribbon.tips]
        if tips.issuperset(ends):
            if _whole(ribbon=ribbon, network=network, stretches=stretches):
                yield ribbon.line, ribbon.width
                continue
        if ends[0][0] == ends[1][0]:
            for line in stretches.get(ends[0][0], ()):
                yield ribbon.line.intersection(sheet.to_paper(
                    geometry=line,
                ).buffer(REACH, cap_style='flat')), ribbon.width


def _whole(
    *,
    ribbon: Ribbon,
    network: Network,
    stretches: Mapping[int, Sequence[LineString]],
) -> bool:
    """Decide if a line whose ends are on the Busway is all on it.

    Parameters
    ----------
    ribbon : Ribbon
        The line.
    network : Network
        The streets that the lines run on.
    stretches : Mapping[int, Sequence[LineString]]
        The parts of each street that are the Busway, in metres.

    Returns
    -------
    bool
        True for a bend, and for a street with no other part.
    """
    (one, _), (two, _) = ribbon.tips
    if one != two:
        return True
    length = sum(line.length for line in stretches[one[0]])
    return length > network.streets[one[0]].line.length - NEAR


def draw_busway(
    *, parent: Element, shapes: tuple[BaseGeometry, BaseGeometry],
) -> None:
    """Draw the street under the lines on the Guided Busway.

    Parameters
    ----------
    parent : Element
        The element to draw into.
    shapes : tuple[BaseGeometry, BaseGeometry]
        The edge and the white, from `casing`.
    """
    if shapes[0].is_empty:
        return
    group = add(parent, 'g', id='busway')
    for shape, colour in zip(shapes, (EDGE, WHITE), strict=True):
        add(
            group, 'path', d=path_data(geometry=shape), fill=colour,
            fill_rule='evenodd',
        )
