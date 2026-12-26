"""The arrows and labels in the margin of the map."""
from collections.abc import Mapping, Sequence
from itertools import pairwise
from typing import Final, NamedTuple
from xml.etree.ElementTree import Element

import numpy as np
from scipy.optimize import isotonic_regression

from cfm.counts import COACH_ROUTE
from cfm.drawing import BASELINE, INK
from cfm.elements import add
from cfm.exits import EdgePlaces, Exit, Side, coach_at, find_exits, place_of
from cfm.frequency import Frequency
from cfm.label_settings import TagSettings
from cfm.ribbons import Cloth
from cfm.settings import LineSettings
from cfm.sheet import Sheet
from cfm.signs import Sign, coach_sign
from cfm.tag_drawing import draw_tag
from cfm.typeface import text_width

FRAME: Final[tuple[str, float]] = ('#6F6F6F', 0.2)  # width in mm
TEXT: Final[float] = 2.6  # mm, size of the type
ROWS: Final[tuple[float, float]] = (3.5, 7.8)  # mm from one row to the next,
# over and under the map, and beside it, where a row has two lines
UNDER: Final[float] = 3.1  # mm from the first of those to the second
WORD: Final[float] = 0.6  # mm from the tags to the place
GAP: Final[float] = 3.6  # mm from the map to the labels
APART: Final[tuple[float, float]] = (3, 1.2)  # mm between labels side by
# side, and one over the other
PAPER: Final[float] = 2  # mm from a label to the end of the paper, at least
NEXT: Final[float] = 3.25  # mm between the lines that share a label, at most
AGAIN: Final[float] = 13  # mm before a line gets the same label again
ARROW: Final[tuple[float, float, float]] = (0.4, 0.65, 0.95)  # mm from the
# map, least half width in mm, and half width over that of the line
LONG: Final[float] = 1.5  # length of an arrow's point over its half width
STEM: Final[float] = 0.6  # mm more of its length


class Row(NamedTuple):
    """The lines of a label that go to one place.

    Attributes
    ----------
    routes : tuple[tuple[str, Frequency], ...]
        The routes, each with its class.
    text : str
        Where they go. Empty when that is not known.
    """

    routes: tuple[tuple[str, Frequency], ...]
    text: str


class Label(NamedTuple):
    """A label at the edge.

    Attributes
    ----------
    side : Side
        The side that it is on.
    rows : tuple[Row, ...]
        What it says.
    box : tuple[float, float, float, float]
        Left, top, right and bottom in mm.
    """

    side: Side
    rows: tuple[Row, ...]
    box: tuple[float, float, float, float]


class Edge(NamedTuple):
    """What goes in the margin.

    Attributes
    ----------
    exits : tuple[Exit, ...]
        Where the lines leave.
    labels : tuple[Label, ...]
        Where they go.
    """

    exits: tuple[Exit, ...]
    labels: tuple[Label, ...]


def edge_of(
    *,
    sheet: Sheet,
    cloth: Cloth,
    places: EdgePlaces,
    signs: Mapping[str, Sign],
    settings: TagSettings,
) -> Edge:
    """Lay out the margin.

    Parameters
    ----------
    sheet : Sheet
        The sheet.
    cloth : Cloth
        The lines on it.
    places : EdgePlaces
        Where the lines go.
    signs : Mapping[str, Sign]
        What the tag of each route says.
    settings : TagSettings
        Sizes of the tags.

    Returns
    -------
    Edge
        The arrows, and labels that are clear of each other.
    """
    exits = [
        leaving._replace(arrives=_arrives(
            leaving=leaving, sheet=sheet, places=places,
        ))
        for leaving in find_exits(sheet=sheet, cloth=cloth)
    ]
    signs = {**signs, COACH_ROUTE: coach_sign(settings=settings)}
    labels = []
    for side in Side:
        groups = _groups(
            sheet=sheet,
            exits=[leaving for leaving in exits if leaving.side is side],
            places=places,
        )
        labels += _laid(
            sheet=sheet, side=side, groups=groups, signs=signs,
            apart=settings.apart,
        )
    return Edge(tuple(exits), tuple(labels))


def _arrives(*, leaving: Exit, sheet: Sheet, places: EdgePlaces) -> bool:
    """Check whether a line only comes into the map.

    Parameters
    ----------
    leaving : Exit
        Where the line crosses the edge.
    sheet : Sheet
        The sheet.
    places : EdgePlaces
        Where the lines go.

    Returns
    -------
    bool
        Whether it is a line of coaches that only arrive.
    """
    if leaving.routes != (COACH_ROUTE,):
        return False
    coach = coach_at(spot=leaving.spot, sheet=sheet, places=places)
    return coach is not None and coach.arrives


def _groups(
    *, sheet: Sheet, exits: Sequence[Exit], places: EdgePlaces,
) -> list[tuple[float, tuple[Row, ...]]]:
    """Put the exits side by side together, with a row for each place.

    Parameters
    ----------
    sheet : Sheet
        The sheet.
    exits : Sequence[Exit]
        The exits of one side, in order.
    places : EdgePlaces
        Where the lines go.

    Returns
    -------
    list[tuple[float, tuple[Row, ...]]]
        The middle of each group along the side in mm, and its rows.
    """
    starts = [0, *(
        place
        for place, (one, two) in enumerate(pairwise(exits), start=1)
        if two.along - one.along > NEXT
    ), len(exits)]
    written: dict[tuple[str, str], float] = {}
    groups = []
    for first, last in pairwise(starts):
        rows = _rows(
            sheet=sheet, exits=exits[first:last], places=places,
            written=written,
        )
        if rows:
            groups.append((
                (exits[first].along + exits[last - 1].along) / 2, rows,
            ))
    return groups


def _rows(
    *,
    sheet: Sheet,
    exits: Sequence[Exit],
    places: EdgePlaces,
    written: dict[tuple[str, str], float],
) -> tuple[Row, ...]:
    """Write a row for each place that some lines go to.

    Parameters
    ----------
    sheet : Sheet
        The sheet.
    exits : Sequence[Exit]
        Where the lines leave.
    places : EdgePlaces
        Where the lines go.
    written : dict[tuple[str, str], float]
        How far along the side each route last had each place. Updated in
        place.

    Returns
    -------
    tuple[Row, ...]
        The rows, without a route that had the same label just before.
    """
    rows: dict[str, dict[str, Frequency]] = {}
    for leaving in exits:
        for route in leaving.routes:
            place = place_of(
                route=route, spot=leaving.spot, sheet=sheet, places=places,
            ) or ''
            before = written.get((route, place), -np.inf)
            if leaving.along - before > AGAIN:
                rows.setdefault(place, {})[route] = leaving.kind
                written[route, place] = leaving.along
    return tuple(
        Row(tuple(routes.items()), place) for place, routes in rows.items()
    )


def _laid(
    *,
    sheet: Sheet,
    side: Side,
    groups: Sequence[tuple[float, tuple[Row, ...]]],
    signs: Mapping[str, Sign],
    apart: float,
) -> list[Label]:
    """Put the labels of one side in a line, clear of each other.

    Parameters
    ----------
    sheet : Sheet
        The sheet.
    side : Side
        The side.
    groups : Sequence[tuple[float, tuple[Row, ...]]]
        Where each label would best be along the side, and its rows.
    signs : Mapping[str, Sign]
        What the tag of each route says.
    apart : float
        Space between two tags in mm.

    Returns
    -------
    list[Label]
        The labels, each as near to its lines as the others let it.
    """
    if not groups:
        return []
    sizes = np.array([
        _size(rows=rows, side=side, signs=signs, apart=apart)
        for _, rows in groups
    ])
    starts = _spread(
        middles=np.array([middle for middle, _ in groups]),
        lengths=sizes[:, side.axis],
        gap=APART[side.axis],
        end=(sheet.width, sheet.height)[side.axis],
    )
    return [
        Label(side, rows, _box(
            sheet=sheet, side=side, start=start, size=size,
        ))
        for (_, rows), size, start in zip(
            groups, sizes.tolist(), starts.tolist(), strict=True,
        )
    ]


def _box(
    *, sheet: Sheet, side: Side, start: float, size: Sequence[float],
) -> tuple[float, float, float, float]:
    """Put a label off the edge of the map.

    Parameters
    ----------
    sheet : Sheet
        The sheet.
    side : Side
        The side.
    start : float
        Where the label starts along the side, in mm.
    size : Sequence[float]
        Its width and height in mm.

    Returns
    -------
    tuple[float, float, float, float]
        Left, top, right and bottom in mm.
    """
    width, height = size
    left, top, right, bottom = sheet.frame
    across, down = {
        Side.TOP: (start, top - GAP - height),
        Side.BOTTOM: (start, bottom + GAP),
        Side.LEFT: (left - GAP - width, start),
        Side.RIGHT: (right + GAP, start),
    }[side]
    return across, down, across + width, down + height


def _spread(
    *,
    middles: np.ndarray[tuple[int], np.dtype[np.float64]],
    lengths: np.ndarray[tuple[int], np.dtype[np.float64]],
    gap: float,
    end: float,
) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
    """Move labels apart along a side, as little as possible.

    Parameters
    ----------
    middles : np.ndarray
        Where the middle of each would best be, in order, in mm.
    lengths : np.ndarray
        Their lengths along the side in mm.
    gap : float
        Space between two in mm.
    end : float
        Length of the paper in mm.

    Returns
    -------
    np.ndarray
        Where each starts in mm.
    """
    before = np.concatenate([[0], np.cumsum(lengths + gap)[:-1]])
    wanted = middles - lengths / 2 - before
    total = before[-1] + lengths[-1]
    free = np.asarray(isotonic_regression(wanted).x)
    return np.clip(free, PAPER, max(end - PAPER - total, PAPER)) + before


def _size(
    *,
    rows: Sequence[Row],
    side: Side,
    signs: Mapping[str, Sign],
    apart: float,
) -> tuple[float, float]:
    """Measure a label.

    Parameters
    ----------
    rows : Sequence[Row]
        Its rows.
    side : Side
        The side that it is on.
    signs : Mapping[str, Sign]
        What the tag of each route says.
    apart : float
        Space between two tags in mm.

    Returns
    -------
    tuple[float, float]
        Its width and height in mm.
    """
    widths = []
    for row in rows:
        tags = _tags_width(row=row, signs=signs, apart=apart)
        words = text_width(text=row.text, size=TEXT)
        widths.append(
            max(tags, words) if side.axis else tags + WORD + words,
        )
    return max(widths), len(rows) * ROWS[side.axis]


def _tags_width(
    *, row: Row, signs: Mapping[str, Sign], apart: float,
) -> float:
    """Measure the tags of a row.

    Parameters
    ----------
    row : Row
        The row.
    signs : Mapping[str, Sign]
        What the tag of each route says.
    apart : float
        Space between two tags in mm.

    Returns
    -------
    float
        Their width in mm.
    """
    return sum(
        signs[route].width + apart for route, _ in row.routes
    ) - apart


def depth(*, sheet: Sheet, edge: Edge) -> float:
    """Measure how far the labels go below the map.

    Parameters
    ----------
    sheet : Sheet
        The sheet.
    edge : Edge
        The labels.

    Returns
    -------
    float
        The distance in mm, 0 without labels there.
    """
    return max((
        label.box[3] - sheet.frame[3]
        for label in edge.labels
        if label.side is Side.BOTTOM
    ), default=0)


def draw_edge(
    *,
    parent: Element,
    sheet: Sheet,
    edge: Edge,
    signs: Mapping[str, Sign],
    settings: TagSettings,
    lines: LineSettings,
) -> None:
    """Draw the edge of the map, the arrows and the labels.

    Parameters
    ----------
    parent : Element
        The element to draw into, which is not cut at the frame.
    sheet : Sheet
        The sheet.
    edge : Edge
        The arrows and the labels.
    signs : Mapping[str, Sign]
        What the tag of each route says.
    settings : TagSettings
        Sizes of the tags.
    lines : LineSettings
        Colour of each class.
    """
    signs = {**signs, COACH_ROUTE: coach_sign(settings=settings)}
    left, top, right, bottom = sheet.frame
    group = add(parent, 'g', id='edge', fill=INK)
    add(
        group, 'rect', x=left, y=top, width=right - left,
        height=bottom - top, fill='none', stroke=FRAME[0],
        stroke_width=FRAME[1],
    )
    for leaving in edge.exits:
        add(
            group, 'path', d=_arrow(leaving=leaving),
            fill=lines.colours[leaving.kind],
        )
    for label in edge.labels:
        for number, row in enumerate(label.rows):
            _draw_row(
                parent=group, label=label, number=number, row=row,
                sizes=(signs, settings, lines),
            )


def _arrow(*, leaving: Exit) -> str:
    """Outline the arrow of a line.

    Parameters
    ----------
    leaving : Exit
        Where the line leaves.

    Returns
    -------
    str
        The path data. It points out of the map, or into it when the line
        only arrives.
    """
    side = leaving.side
    half = max(ARROW[2] * leaving.width, ARROW[1])
    base, point = ARROW[0], ARROW[0] + STEM + LONG * half
    if leaving.arrives:
        base, point = point, base
    corners = []
    for along, out in ((-half, base), (half, base), (0, point)):
        move = (along, out * side.out)[::-1 if side.axis else 1]
        corners.append(
            f'{leaving.spot.x + move[0]:.2f} {leaving.spot.y + move[1]:.2f}',
        )
    return f'M{"L".join(corners)}Z'


def _draw_row(
    *,
    parent: Element,
    label: Label,
    number: int,
    row: Row,
    sizes: tuple[Mapping[str, Sign], TagSettings, LineSettings],
) -> None:
    """Draw the tags of a row, and where they go.

    Parameters
    ----------
    parent : Element
        The element to draw into.
    label : Label
        The label.
    number : int
        Which row of the label it is.
    row : Row
        The row.
    sizes : tuple[Mapping[str, Sign], TagSettings, LineSettings]
        What the tags say, their sizes, and the colours.
    """
    beside, flush = label.side.axis, label.side is Side.LEFT
    middle = label.box[1] + (number + 0.5) * ROWS[beside] - beside * UNDER / 2
    wide = _tags_width(row=row, signs=sizes[0], apart=sizes[1].apart)
    across = label.box[2] - wide if flush else label.box[0]
    if row.text:
        add(
            parent,
            'text',
            row.text,
            x=(across + wide * flush) if beside else across + wide + WORD,
            y=middle + beside * UNDER + BASELINE * TEXT,
            font_size=TEXT,
            text_anchor='end' if flush else None,
        )
    _draw_tags(
        parent=add(parent, 'g', font_weight='bold'), row=row,
        start=(across, middle), sizes=sizes,
    )


def _draw_tags(
    *,
    parent: Element,
    row: Row,
    start: tuple[float, float],
    sizes: tuple[Mapping[str, Sign], TagSettings, LineSettings],
) -> None:
    """Draw the tags of a row side by side.

    Parameters
    ----------
    parent : Element
        The element to draw into.
    row : Row
        The row.
    start : tuple[float, float]
        The left end of the first, and the middle of all, in mm.
    sizes : tuple[Mapping[str, Sign], TagSettings, LineSettings]
        What the tags say, their sizes, and the colours.
    """
    signs, settings, lines = sizes
    across, middle = start
    half = settings.height / 2
    for route, kind in row.routes:
        end = across + signs[route].width
        draw_tag(
            parent=parent,
            route=route,
            rect=(across, middle - half, end, middle + half),
            sign=signs[route],
            kind=kind,
            sizes=(settings, lines),
        )
        across = end + settings.apart
