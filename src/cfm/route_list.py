"""The list of the routes on the poster."""
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, NamedTuple
from xml.etree.ElementTree import Element

from cfm.drawing import BASELINE, INK
from cfm.elements import add
from cfm.frequency import Frequency
from cfm.label_settings import TagSettings
from cfm.settings import LineSettings
from cfm.signs import Sign
from cfm.tag_drawing import draw_tag
from cfm.typeface import text_width

TEXT: Final[float] = 2.3  # mm, size of the type
PALE: Final[str] = '#5C5C56'
STEP: Final[tuple[float, float]] = (3.1, 3.6)  # mm from one row to the next,
# at least and at most
TAGS: Final[float] = 11  # mm for the tags
APART: Final[float] = 2  # mm between the ends of a route and how often it is
NUMBER: Final[re.Pattern[str]] = re.compile(r'(\D*)(\d*)(.*)')


class Entry(NamedTuple):
    """A route in the list.

    Attributes
    ----------
    route : str
        The route.
    kind : Frequency
        Its class.
    ends : str
        Where it starts and ends. Empty when that is not known.
    often : str
        How often it runs.
    """

    route: str
    kind: Frequency
    ends: str
    often: str


@dataclass(frozen=True, kw_only=True)
class TagStyle:
    """How the tags look.

    Attributes
    ----------
    signs : Mapping[str, Sign]
        What the tag of each route says.
    tags : TagSettings
        Sizes of the tags.
    lines : LineSettings
        Colour of each class.
    """

    signs: Mapping[str, Sign]
    tags: TagSettings
    lines: LineSettings


def list_routes(
    *,
    words: Mapping[str, str],
    kinds: Mapping[str, Frequency],
    ends: Mapping[str, str],
) -> tuple[list[Entry], list[str]]:
    """Put the routes in order.

    Parameters
    ----------
    words : Mapping[str, str]
        How often each route runs.
    kinds : Mapping[str, Frequency]
        Class of each route.
    ends : Mapping[str, str]
        Where each route starts and ends.

    Returns
    -------
    tuple[list[Entry], list[str]]
        The entries, those with only a number first, and one problem for
        each route without ends and one for all ends without a route.
    """
    entries = [
        Entry(route, kinds[route], ends.get(route, ''), words[route])
        for route in sorted(words, key=_place)
    ]
    unused = [route for route in ends if route not in words]
    return entries, [
        *(
            f'poster.toml has no ends for {entry.route}'
            for entry in entries
            if not entry.ends
        ),
        *([
            'poster.toml has ends for routes that are not on the map: '
            + ', '.join(unused),
        ] if unused else []),
    ]


def _place(route: str) -> tuple[bool, str, int, str, str]:
    """Find the place of a route in the list.

    Parameters
    ----------
    route : str
        The route.

    Returns
    -------
    tuple[bool, str, int, str, str]
        What it is sorted on: whether it starts with letters, these, its
        number, what is after it, and the operator.
    """
    operator, _, name = route.partition(':')
    match = NUMBER.fullmatch(name)
    assert match is not None
    before, number, after = match.groups()
    return bool(before), before, int(number or 0), after, operator


def draw_list(
    *,
    parent: Element,
    entries: Sequence[Entry],
    box: tuple[float, float, float, float],
    style: TagStyle,
) -> list[str]:
    """Draw the list in one column.

    Parameters
    ----------
    parent : Element
        The element to draw into.
    entries : Sequence[Entry]
        The routes.
    box : tuple[float, float, float, float]
        Left, top, right and bottom of its place in mm.
    style : TagStyle
        How the tags look.

    Returns
    -------
    list[str]
        One problem for each row that is too wide, and one when the list is
        longer than its place. Empty when fine.
    """
    left, top, right, bottom = box
    height = style.tags.height
    step = min(
        (bottom - top - height) / max(len(entries) - 1, 1), STEP[1],
    )
    group = add(parent, 'g', id='routes', fill=INK, font_size=TEXT)
    for number, entry in enumerate(entries):
        _draw_entry(
            parent=group, entry=entry, style=style,
            span=(left, right), middle=top + height / 2 + number * step,
        )
    return [
        *(
            f'poster: the ends of {entry.route} are too long for the list'
            for entry in entries
            if _width(entry=entry) > right - left
        ),
        *(['poster: the list of the routes is too long']
          if step < STEP[0] else []),
    ]


def _width(*, entry: Entry) -> float:
    """Measure a row.

    Parameters
    ----------
    entry : Entry
        The row.

    Returns
    -------
    float
        The least width that it needs in mm.
    """
    return TAGS + APART + sum(
        text_width(text=text, size=TEXT) for text in (entry.ends, entry.often)
    )


def _draw_entry(
    *,
    parent: Element,
    entry: Entry,
    style: TagStyle,
    span: tuple[float, float],
    middle: float,
) -> None:
    """Draw a row.

    Parameters
    ----------
    parent : Element
        The element to draw into.
    entry : Entry
        The row.
    style : TagStyle
        How the tag looks.
    span : tuple[float, float]
        Its left and right in mm.
    middle : float
        Its middle in mm.
    """
    left, right = span
    sign, half = style.signs[entry.route], style.tags.height / 2
    draw_tag(
        parent=add(parent, 'g', font_weight='bold'),
        route=entry.route,
        rect=(left, middle - half, left + sign.width, middle + half),
        sign=sign,
        kind=entry.kind,
        sizes=(style.tags, style.lines),
    )
    line = middle + BASELINE * TEXT
    add(parent, 'text', entry.ends, x=left + TAGS, y=line)
    add(
        parent, 'text', entry.often, x=right, y=line, fill=PALE,
        text_anchor='end',
    )
