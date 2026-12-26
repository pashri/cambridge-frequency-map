"""The poster: the map, its insets, the list and the words round them."""
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final
from xml.etree.ElementTree import Element

from cfm.drawing import CREDIT, INK, Week
from cfm.elements import add, fmt
from cfm.furniture import draw_credits, draw_heading, draw_key, draw_scales
from cfm.label_settings import LabelSettings
from cfm.poster_settings import PosterSettings
from cfm.route_list import Entry, TagStyle, draw_list
from cfm.sheet import Sheet

LEFT: Final[float] = 27  # mm
RIGHT: Final[float] = 567  # mm
TITLE_LINE: Final[float] = 631  # mm, baseline
KEY: Final[tuple[float, float]] = (220, 623)  # mm
SCALES: Final[tuple[float, float]] = (508, 622.5)  # mm
CAPTION: Final[float] = 3.2  # mm, size of the type
INSETS: Final[Mapping[str, tuple[float, float]]] = {  # mm, left and top
    'centre': (27, 655), 'station': (174, 655), 'hospital': (271, 655),
}
LIST: Final[tuple[float, float, float, float]] = (458, 655, 567, 815)  # mm
CREDITS: Final[float] = 820.5  # mm, baseline
FRAME: Final[tuple[str, float]] = ('#6F6F6F', 0.2)  # width in mm
BARS: Final[tuple[int, int]] = (1000, 500)  # metres, of the map and the insets
LINK: Final[re.Pattern[str]] = re.compile(r'url\(#([^)]+)\)')


@dataclass(frozen=True, kw_only=True)
class PosterParts:
    """What goes on the poster beside the map.

    Attributes
    ----------
    words : PosterSettings
        The title, the captions and the ends of the routes.
    entries : Sequence[Entry]
        The list of the routes.
    style : TagStyle
        How the tags and lines look.
    labels : LabelSettings
        Sizes of the stops.
    week : Week
        The week, and the versions of the data.
    """

    words: PosterSettings
    entries: Sequence[Entry]
    style: TagStyle
    labels: LabelSettings
    week: Week


def draw_poster(
    *,
    drawings: Mapping[str, tuple[Sheet, Element]],
    parts: PosterParts,
) -> tuple[Element, list[str]]:
    """Put the drawings on one page with the words round them.

    Parameters
    ----------
    drawings : Mapping[str, tuple[Sheet, Element]]
        The sheet and the root of each drawing, by name. They are changed,
        so write them first.
    parts : PosterParts
        What goes round them.

    Returns
    -------
    tuple[Element, list[str]]
        The root of the poster, and the problems of the list.
    """
    sheet, root = drawings['main']
    _drop_credit(root=root)
    for name, (left, top) in INSETS.items():
        inset, drawing = drawings[name]
        _nest(parent=root, root=drawing, prefix=name, sheet=inset,
              at=(left, top))
        add(
            root, 'text', parts.words.captions.get(name, ''), x=left,
            y=top - 2, font_size=CAPTION, font_weight='bold', fill=INK,
        )
    draw_heading(
        parent=root, title=parts.words.title, subtitle=parts.words.subtitle,
        week=parts.week, at=(LEFT, TITLE_LINE),
    )
    draw_key(
        parent=root, entries=parts.entries, style=parts.style,
        labels=parts.labels, at=KEY,
    )
    draw_scales(
        parent=root,
        scales=(
            ('Map', sheet.scale, BARS[0]),
            ('Insets', drawings['centre'][0].scale, BARS[1]),
        ),
        at=SCALES,
    )
    draw_credits(parent=root, week=parts.week, at=(LEFT, CREDITS))
    add(
        root, 'text', 'Routes', x=LIST[0], y=LIST[1] - 2, font_size=CAPTION,
        font_weight='bold', fill=INK,
    )
    return root, draw_list(
        parent=root, entries=parts.entries, box=LIST, style=parts.style,
    )


def _drop_credit(*, root: Element) -> None:
    """Take the credit off a drawing.

    Parameters
    ----------
    root : Element
        Its root.
    """
    for text in root.findall('text'):
        if text.text == CREDIT:
            root.remove(text)


def _nest(
    *,
    parent: Element,
    root: Element,
    prefix: str,
    sheet: Sheet,
    at: tuple[float, float],
) -> None:
    """Put a drawing on the page of another, cut at its frame.

    Parameters
    ----------
    parent : Element
        The root of the other.
    root : Element
        The root of the drawing. Its names get the prefix, so that they
        differ from those of the page.
    prefix : str
        The name of the drawing.
    sheet : Sheet
        Its sheet.
    at : tuple[float, float]
        Where its left and top go, in mm.
    """
    _drop_credit(root=root)
    for element in root.iter():
        for key, value in element.items():
            if key == 'id':
                element.set(key, f'{prefix}-{value}')
            elif key == 'href' and value.startswith('#'):
                element.set(key, f'#{prefix}-{value[1:]}')
            elif 'url(#' in value:
                element.set(key, LINK.sub(rf'url(#{prefix}-\1)', value))
    left, top, right, bottom = sheet.frame
    wide, high = fmt(right - left), fmt(bottom - top)
    root.attrib = {
        'x': fmt(at[0]), 'y': fmt(at[1]), 'width': wide, 'height': high,
        'viewBox': f'{fmt(left)} {fmt(top)} {wide} {high}',
    }
    parent.append(root)
    add(
        parent, 'rect', x=at[0], y=at[1], width=right - left,
        height=bottom - top, fill='none', stroke=FRAME[0],
        stroke_width=FRAME[1],
    )
