"""Drawing a route tag."""
from collections.abc import Mapping, Sequence
from typing import Final
from xml.etree.ElementTree import Element

from cfm.drawing import BASELINE, INK, WHITE
from cfm.elements import add
from cfm.frequency import Frequency
from cfm.label_settings import TagSettings
from cfm.settings import LineSettings
from cfm.signs import LETTER_GAP, ROUND_ENDS, Sign
from cfm.typeface import text_width

SOLID: Final[Mapping[Frequency, str]] = {  # colour of the text on a tag that
    # is filled with the colour of its class
    Frequency.FREQUENT: WHITE,
    Frequency.REGULAR: WHITE,
    Frequency.HOURLY: INK,
}
SOLID_EDGE: Final[float] = 0.19  # mm of white round a filled tag
LINE_EDGE: Final[float] = 0.27  # mm of colour round a white tag
HALO: Final[float] = 0.15  # mm of white round the colour


def draw_tag(
    *,
    parent: Element,
    route: str,
    rect: Sequence[float],
    sign: Sign,
    kind: Frequency,
    sizes: tuple[TagSettings, LineSettings],
) -> None:
    """Draw the tag of a route.

    Parameters
    ----------
    parent : Element
        The element to draw into.
    route : str
        The route.
    rect : Sequence[float]
        Left, top, right and bottom in mm.
    sign : Sign
        What the tag says.
    kind : Frequency
        Its class.
    sizes : tuple[TagSettings, LineSettings]
        Sizes of the tags, and the colour of each class.
    """
    settings, lines = sizes
    tag = add(parent, 'g', class_='tag', data_route=route)
    _draw_plate(
        parent=tag,
        rect=rect,
        corner=settings.height / 2 if sign.rounded else settings.corner,
        colour=lines.colours[kind],
        solid=kind in SOLID,
    )
    _draw_sign(
        parent=tag,
        rect=rect,
        sign=sign,
        settings=settings,
        ink=SOLID.get(kind, INK),
    )


def _draw_plate(
    *,
    parent: Element,
    rect: Sequence[float],
    corner: float,
    colour: str,
    solid: bool,
) -> None:
    """Draw a tag without its text.

    Parameters
    ----------
    parent : Element
        The element to draw into.
    rect : Sequence[float]
        Left, top, right and bottom in mm.
    corner : float
        Radius of the corners in mm.
    colour : str
        Colour of the class.
    solid : bool
        Whether it is filled with the colour, or white with an edge of it.
    """
    left, top, right, bottom = rect
    grows = (SOLID_EDGE / 2,) if solid else (HALO, -LINE_EDGE / 2)
    for grow in grows:
        edged = solid or grow < 0
        add(
            parent,
            'rect',
            x=left - grow,
            y=top - grow,
            width=right - left + 2 * grow,
            height=bottom - top + 2 * grow,
            rx=corner + grow,
            fill=colour if solid else WHITE,
            stroke=(WHITE if solid else colour) if edged else None,
            stroke_width=(
                (SOLID_EDGE if solid else LINE_EDGE) if edged else None
            ),
        )


def _draw_sign(
    *,
    parent: Element,
    rect: Sequence[float],
    sign: Sign,
    settings: TagSettings,
    ink: str,
) -> None:
    """Write the number and the letters of a tag.

    Parameters
    ----------
    parent : Element
        The element to draw into.
    rect : Sequence[float]
        Left, top, right and bottom of the tag in mm.
    sign : Sign
        What it says.
    settings : TagSettings
        Sizes of the type.
    ink : str
        Colour of the text.
    """
    left, top, _, bottom = rect
    across = left + settings.pad + (ROUND_ENDS / 2 if sign.rounded else 0)
    down = (top + bottom) / 2 + BASELINE * settings.number
    add(
        parent, 'text', sign.number, x=across, y=down,
        font_size=settings.number, fill=ink,
    )
    if sign.letters:
        add(
            parent,
            'text',
            sign.letters,
            x=across + LETTER_GAP + text_width(
                text=sign.number, size=settings.number, bold=True,
            ),
            y=down - settings.lift,
            font_size=settings.letters,
            fill=ink,
        )
