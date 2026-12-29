"""Finding a place for the icons, and drawing them."""
from collections.abc import Mapping, Sequence
from typing import Final, NamedTuple
from xml.etree.ElementTree import Element

import geopandas as gpd
import numpy as np
import shapely
from shapely import Point

from cfm.cover import Cover
from cfm.elements import add, fmt
from cfm.frequency import Frequency
from cfm.icons import IconKind
from cfm.names import LINE_GAP, Clear, clear_of
from cfm.placing import Item, Placed, Rects
from cfm.ribbons import Cloth
from cfm.sheet import Sheet

REACH: Final[dict[bool, float]] = {False: 3.2, True: 5}  # mm from where it
# should be to the middle of an icon, on the main map and in an inset
STEP: Final[float] = 0.4  # mm between the positions of an icon
AWAY_COST: Final[float] = 0.8  # of each mm from where it should be
LINE_COST: Final[float] = 3  # of each mm of line covered
RAIL_COST: Final[float] = 3  # of each mm of railway covered
DOT_COST: Final[float] = 2  # of each stop covered
LIMIT: Final[float] = 4.5  # highest cost
FIRST: Final[tuple[float, float]] = (0.5, 9)  # rank and highest cost of an
# icon that goes before the tags, which make room for it
RANKS: Final[Mapping[IconKind, float]] = {  # of the others
    IconKind.HOSPITAL: 40,
    IconKind.MUSEUM: 41,
    IconKind.STAGE: 41,
    IconKind.POOL: 41,
    IconKind.CHURCH: 40,
    IconKind.MOSQUE: 40,
    IconKind.SHOP: 60,
    IconKind.LIBRARY: 60,
    IconKind.SCHOOL: 60,
}
WORDS: Final[Mapping[IconKind, str]] = {
    IconKind.HOSPITAL: 'hospital',
    IconKind.MUSEUM: 'museum',
    IconKind.STAGE: 'theatre or cinema',
    IconKind.POOL: 'swimming pool',
    IconKind.CHURCH: 'church',
    IconKind.MOSQUE: 'mosque',
    IconKind.SHOP: 'supermarket',
    IconKind.LIBRARY: 'library',
    IconKind.SCHOOL: 'primary school',
}
INK: Final[str] = '#7A5C3E'
BOX: Final[float] = 10  # side of the square that the glyphs are drawn in
HALO: Final[Mapping[str, object]] = {  # white round a glyph
    'stroke': '#FFFFFF',
    'stroke_width': 1.6,  # of the square, both sides together
    'stroke_linejoin': 'round',
    'paint_order': 'stroke',
}
GLYPHS: Final[Mapping[IconKind, str]] = {
    IconKind.HOSPITAL: (
        'M2.4 1.8H4.2V4.1H5.8V1.8H7.6V8.2H5.8V5.9H4.2V8.2H2.4Z'
    ),
    IconKind.MUSEUM: (
        'M5 1.3 9 3.6V4.4H1V3.6ZM1.9 5H3.1V7.4H1.9ZM4.4 5H5.6V7.4'
        'H4.4ZM6.9 5H8.1V7.4H6.9ZM1 8H9V9H1Z'
    ),
    IconKind.STAGE: (
        'M1.7 1.7Q5 2.7 8.3 1.7V5.2Q8.1 8.2 5 9.1 1.9 8.2 1.7 5.2ZM3'
        ' 3.7V4.7H4.4V3.7ZM5.6 3.7V4.7H7V3.7ZM3 5.7Q5 9 7 5.7Q5 6.9'
        ' 3 5.7Z'
    ),
    IconKind.POOL: (
        'M6.9 3.4A1.1 1.1 0 1 0 9.1 3.4 1.1 1.1 0 1 0 6.9 3.4ZM1.4 5'
        ' 4.6 2.2 7 4.9 5.8 5.6 4.6 4.1 3 5.6ZM1 6.2Q2.3 5.4 3.7 6.2'
        'T6.3 6.2 9 6.2V7.3Q7.7 8.1 6.3 7.3T3.7 7.3 1 7.3ZM1 8.2Q2.3'
        ' 7.6 3.7 8.2T6.3 8.2 9 8.2V9.1Q7.7 9.8 6.3 9.1T3.7 9.1 1'
        ' 9.1Z'
    ),
    IconKind.CHURCH: (
        'M4.4 .8H5.6V1.9H6.7V3H5.6V4L8.6 6V9.2H6V7.2H4V9.2H1.4V6L4.4'
        ' 4V3H3.3V1.9H4.4Z'
    ),
    IconKind.MOSQUE: (
        'M6.9 1.7A3.7 3.7 0 1 0 6.9 8.3 3.1 3.1 0 1 1 6.9 1.7ZM7.3'
        ' 3.5 7.8 4.5 8.9 4.6 8.1 5.4 8.3 6.5 7.3 6 6.3 6.5 6.5 5.4'
        ' 5.7 4.6 6.8 4.5Z'
    ),
    IconKind.SHOP: (
        'M.9 1.6H2.5L2.9 3H9.1L8.2 6.6H3.4L2.1 2.6H.9ZM3.1 8.1A.9.9'
        ' 0 1 0 4.9 8.1.9.9 0 1 0 3.1 8.1ZM6.6 8.1A.9.9 0 1 0 8.4'
        ' 8.1.9.9 0 1 0 6.6 8.1Z'
    ),
    IconKind.LIBRARY: (
        'M1 2.2Q3 1.6 4.7 2.7V8.3Q3 7.2 1 7.8ZM5.3 2.7Q7 1.6 9 2.2'
        'V7.8Q7 7.2 5.3 8.3Z'
    ),
    IconKind.SCHOOL: (
        'M5 1.8 9.6 4 5 6.2.4 4ZM2.3 5.6 5 6.9 7.7 5.6V7.5Q5 9.2 2.3'
        ' 7.5Z'
    ),
}


class Icon(NamedTuple):
    """An icon of the map.

    Attributes
    ----------
    name : str
        Name of the place that it marks.
    kind : IconKind
        What it stands for.
    """

    name: str
    kind: IconKind


def icon_items(
    *,
    sheet: Sheet,
    cloth: Cloth,
    icons: gpd.GeoDataFrame,
    cover: Cover,
    size: float,
    reach: float,
) -> list[Item[Icon]]:
    """List the icons with the positions they can have.

    Parameters
    ----------
    sheet : Sheet
        The sheet.
    cloth : Cloth
        The lines on it.
    icons : gpd.GeoDataFrame
        ``kind``, ``name``, ``first`` and a point in metres.
    cover : Cover
        What an icon would hide.
    size : float
        Side of an icon in mm.
    reach : float
        How far from its point it can be, in mm.

    Returns
    -------
    list[Item[Icon]]
        The icons whose points are on the sheet.
    """
    clear = clear_of(sheet=sheet, cloth=cloth)
    frame = shapely.box(*sheet.frame)
    return [
        _item(
            icon=Icon(row.name, IconKind(row.kind)),
            turn=FIRST if row.first else (RANKS[IconKind(row.kind)], LIMIT),
            rects=_squares(middle=point, size=size, reach=reach),
            cover=cover,
            clear=clear,
        )
        for row in icons.itertuples(index=False)
        if frame.contains(point := sheet.to_paper(geometry=row.geometry))
    ]


def _squares(*, middle: Point, size: float, reach: float) -> Rects:
    """List the squares round a point, that on the point first.

    Parameters
    ----------
    middle : Point
        The point in mm.
    size : float
        Side of the squares in mm.
    reach : float
        How far from it their middles can be, in mm.

    Returns
    -------
    Rects
        The squares, the nearest first.
    """
    count = int(reach / STEP)
    line = np.arange(-count, count + 1) * STEP
    moves = np.stack(np.meshgrid(line, line), axis=-1).reshape((-1, 2))
    away = np.hypot(*moves.T)
    order = np.argsort(away, kind='stable')[:int((away <= reach).sum())]
    middles = moves[order] + [middle.x, middle.y]
    return np.hstack([middles - size / 2, middles + size / 2])


def _item(
    *,
    icon: Icon,
    turn: tuple[float, float],
    rects: Rects,
    cover: Cover,
    clear: Clear,
) -> Item[Icon]:
    """Price the positions of an icon.

    Parameters
    ----------
    icon : Icon
        The icon.
    turn : tuple[float, float]
        Its rank and its highest cost.
    rects : Rects
        The positions, the best first.
    cover : Cover
        What it would hide.
    clear : Clear
        Where it can be.

    Returns
    -------
    Item[Icon]
        The icon with the positions that are allowed.
    """
    away = np.hypot(*(rects[:, :2] - rects[0, :2]).T)
    lines = sum(
        (
            cover.lines(kind=kind, rects=rects, grow=LINE_GAP)
            for kind in Frequency
        ),
        np.zeros(len(rects)),
    )
    costs = (
        AWAY_COST * away
        + LINE_COST * lines
        + RAIL_COST * cover.rail(rects=rects)
        + DOT_COST * cover.dots(rects=rects)
    )
    allowed = clear.holds(rects=rects)
    return Item(
        thing=icon,
        name=icon.name,
        twins=(icon, *rects[0].tolist()),
        apart=(1, 0),
        rank=turn[0],
        must=turn == FIRST,
        limit=turn[1],
        rects=rects[allowed][:, None],
        costs=costs[allowed],
    )


def draw_icons(*, parent: Element, placed: Sequence[Placed[Icon]]) -> None:
    """Draw the icons, each with a title.

    Parameters
    ----------
    parent : Element
        The element to draw into.
    placed : Sequence[Placed[Icon]]
        The icons.
    """
    group = add(parent, 'g', id='icons')
    for put in placed:
        left, top, right, _ = put.rects()[0].tolist()
        icon = put.item.thing
        glyph = draw_glyph(
            parent=group, kind=icon.kind, at=(left, top), size=right - left,
        )
        add(glyph, 'title', f'{icon.name}, {WORDS[icon.kind]}')


def draw_glyph(
    *, parent: Element, kind: IconKind, at: tuple[float, float], size: float,
) -> Element:
    """Draw one glyph.

    Parameters
    ----------
    parent : Element
        The element to draw into.
    kind : IconKind
        What it stands for.
    at : tuple[float, float]
        Its left and its top in mm.
    size : float
        Its side in mm.

    Returns
    -------
    Element
        The path.
    """
    left, top = at
    return add(
        parent,
        'path',
        d=GLYPHS[kind],
        fill=INK,
        fill_rule='evenodd',
        transform=(
            f'translate({fmt(left)} {fmt(top)}) scale({size / BOX:.3g})'
        ),
        **HALO,
    )
