"""The heading, the key, the scales and the credits of the poster."""
import re
from collections.abc import Callable, Sequence
from datetime import date
from typing import Final
from xml.etree.ElementTree import Element

from cfm.busway import EDGE
from cfm.drawing import BASELINE, INK, WHITE, Week
from cfm.elements import add
from cfm.frequency import Frequency
from cfm.icon_marks import WORDS as ICON_WORDS
from cfm.icon_marks import draw_glyph
from cfm.icons import IconKind
from cfm.label_settings import LabelSettings
from cfm.linework import DASH
from cfm.railway import BOX, BOX_STYLE, STROKES
from cfm.route_list import PALE, Entry, TagStyle
from cfm.settings import LineSettings
from cfm.signs import Sign
from cfm.tag_drawing import draw_tag

TITLE: Final[float] = 13  # mm, size of the type
SUBTITLE: Final[float] = 4  # mm, size of the type
WEEK: Final[float] = 3  # mm, size of the type
TEXT: Final[float] = 2.6  # mm, size of the type of the key
STEP: Final[float] = 4.9  # mm from one row of the key to the next
SAMPLE: Final[float] = 13  # mm; length of a line in the key
WORDS: Final[float] = 15.5  # mm from the left of a sample to its words
COLUMNS: Final[tuple[float, ...]] = (0, 74, 144)  # mm from the left of the key
ICONS: Final[tuple[float, ...]] = (222, 255)  # mm from the left of the key
ICON_WORD: Final[float] = 4.5  # mm from the left of an icon to its words
ICON_ROWS: Final[int] = 5  # in a column of the key
TICK: Final[float] = 1.2  # mm
NORTH: Final[str] = 'M0 -5L1.9 0.6L0 -0.6L-1.9 0.6Z'  # mm
CREDIT_TEXT: Final[float] = 2.3  # mm, size of the type
CREDIT_STEP: Final[float] = 3.3  # mm from one line to the next
CREDITS: Final[tuple[str, ...]] = (
    'Map data © OpenStreetMap contributors, available under the Open '
    'Database License: openstreetmap.org/copyright. {extract}'
    "Inspired by Jarrett Walker's map of public transport in Cambridgeshire "
    'and Peterborough.',
    'Bus times from the Bus Open Data Service{feed}; the '
    'Secretary of State cannot warrant their accuracy or quality. Contains '
    'public sector information licensed under the Open Government Licence '
    'v3.0.',
)

DAY: Final[re.Pattern[str]] = re.compile(r'(\d{4})-?(\d{2})-?(\d{2})')

type Drawer = Callable[[Element, float, float], None]  # draws a sample from
# its left, at its middle


def written(*, day: date) -> str:
    """Write a date.

    Parameters
    ----------
    day : date
        The date.

    Returns
    -------
    str
        The day, the month and the year.
    """
    return f'{day.day} {day:%B %Y}'


def draw_heading(
    *,
    parent: Element,
    title: str,
    subtitle: str,
    week: Week,
    at: tuple[float, float],
) -> None:
    """Write the title, what the map shows and its week.

    Parameters
    ----------
    parent : Element
        The element to draw into.
    title, subtitle : str
        The words.
    week : Week
        The week of the timetable.
    at : tuple[float, float]
        The left, and the baseline of the title, in mm.
    """
    left, line = at
    monday = date.fromisoformat(week['monday'])
    group = add(parent, 'g', id='heading', fill=INK)
    add(
        group, 'text', title, x=left, y=line, font_size=TITLE,
        font_weight='bold',
    )
    add(
        group, 'text', subtitle, x=left, y=line + 7.4, font_size=SUBTITLE,
    )
    add(
        group, 'text',
        f'Tuesday to Thursday, 10:00 to 15:00, in the week of '
        f'{written(day=monday)}',
        x=left, y=line + 12.4, font_size=WEEK, fill=PALE,
    )


def draw_key(
    *,
    parent: Element,
    entries: Sequence[Entry],
    style: TagStyle,
    labels: LabelSettings,
    at: tuple[float, float],
) -> None:
    """Draw what the lines, the marks and the tags mean.

    Parameters
    ----------
    parent : Element
        The element to draw into.
    entries : Sequence[Entry]
        The routes, to take the tags from.
    style : TagStyle
        How the tags and the lines look.
    labels : LabelSettings
        Sizes of the stops and the icons.
    at : tuple[float, float]
        The left, and the middle of the first row, in mm.
    """
    left, top = at
    group = add(parent, 'g', id='key', fill=INK, font_size=TEXT)
    for across, rows in zip(COLUMNS, (
        _class_rows(lines=style.lines),
        _mark_rows(lines=style.lines, labels=labels),
        _tag_rows(entries=entries, style=style),
    ), strict=True):
        for number, (draw, words) in enumerate(rows):
            middle = top + number * STEP
            draw(group, left + across, middle)
            add(
                group, 'text', words, x=left + across + WORDS,
                y=middle + BASELINE * TEXT,
            )
    _icon_rows(parent=group, size=labels.names.icon, at=at)


def _icon_rows(
    *, parent: Element, size: float, at: tuple[float, float],
) -> None:
    """Draw what each icon means.

    Parameters
    ----------
    parent : Element
        The element to draw into.
    size : float
        Side of an icon in mm.
    at : tuple[float, float]
        The left of the key, and the middle of its first row, in mm.
    """
    for number, kind in enumerate(IconKind):
        column, row = divmod(number, ICON_ROWS)
        left, middle = at[0] + ICONS[column], at[1] + row * STEP
        draw_glyph(
            parent=parent, kind=kind, at=(left, middle - size / 2), size=size,
        )
        add(
            parent, 'text', ICON_WORDS[kind], x=left + ICON_WORD,
            y=middle + BASELINE * TEXT,
        )


def _class_rows(*, lines: LineSettings) -> list[tuple[Drawer, str]]:
    """List the classes.

    Parameters
    ----------
    lines : LineSettings
        Colour, width and least buses an hour of each class.

    Returns
    -------
    list[tuple[Drawer, str]]
        A sample and the words for each.
    """
    four, two, one = (f'{least:g}' for least in lines.thresholds)
    return [
        (_line(lines=lines, kind=kind), words)
        for kind, words in (
            (Frequency.FREQUENT, f'{four} or more buses an hour'),
            (Frequency.REGULAR, f'{two} to {four} an hour'),
            (Frequency.HOURLY, f'{one} to {two} an hour'),
            (Frequency.FEW, f'under {one} an hour'),
            (Frequency.RARE, 'none at midday, or not every weekday'),
        )
    ]


def _mark_rows(
    *, lines: LineSettings, labels: LabelSettings,
) -> list[tuple[Drawer, str]]:
    """List the other lines, and the stops.

    Parameters
    ----------
    lines : LineSettings
        Colour and width of each class.
    labels : LabelSettings
        Sizes of the stops.

    Returns
    -------
    list[tuple[Drawer, str]]
        A sample and the words for each.
    """
    def stop(parent: Element, left: float, middle: float) -> None:
        """Draw a line with a stop."""
        _line(lines=lines, kind=Frequency.FREQUENT)(parent, left, middle)
        add(
            parent, 'circle', cx=left + SAMPLE / 2, cy=middle,
            r=labels.stops.dot, fill=WHITE,
        )

    return [
        (stop, 'bus stop'),
        (_line(lines=lines, kind=Frequency.COACH), 'coaches'),
        (_draw_railway, 'railway and station'),
        (_draw_guideway, 'Guided Busway, under its buses'),
    ]


def _tag_rows(
    *, entries: Sequence[Entry], style: TagStyle,
) -> list[tuple[Drawer, str]]:
    """List what the tags say.

    Parameters
    ----------
    entries : Sequence[Entry]
        The routes.
    style : TagStyle
        How they look.

    Returns
    -------
    list[tuple[Drawer, str]]
        A sample and the words for each.
    """
    rows: list[tuple[Drawer, str]] = []
    for letters, words in (
        ('e', 'e: the last weekday bus starts before 21:00'),
        ('s', 's: no buses on Sunday'),
    ):
        rows += [
            (_tag(style=style, entry=entry), words)
            for entry in entries
            if style.signs[entry.route].letters == letters
        ][:1]
    return rows + [
        (
            _tag(style=style, entry=entry),
            'round ends: another route with the same number',
        )
        for entry in entries
        if style.signs[entry.route].rounded
    ][:1]


def _line(*, lines: LineSettings, kind: Frequency) -> Drawer:
    """Make a sample of a class.

    Parameters
    ----------
    lines : LineSettings
        Colour and width of each class.
    kind : Frequency
        The class.

    Returns
    -------
    Drawer
        Draws it.
    """
    def draw(parent: Element, left: float, middle: float) -> None:
        """Draw a line."""
        add(
            parent, 'path', d=f'M{left:g} {middle:.2f}h{SAMPLE}',
            stroke=lines.colours[kind], stroke_width=lines.widths[kind],
            stroke_dasharray=DASH if kind is Frequency.RARE else None,
        )

    return draw


def _tag(*, style: TagStyle, entry: Entry) -> Drawer:
    """Make a sample of a tag.

    Parameters
    ----------
    style : TagStyle
        How it looks.
    entry : Entry
        Whose tag it is.

    Returns
    -------
    Drawer
        Draws it.
    """
    def draw(parent: Element, left: float, middle: float) -> None:
        """Draw the tag."""
        sign: Sign = style.signs[entry.route]
        half = style.tags.height / 2
        across = left + (SAMPLE - sign.width) / 2
        draw_tag(
            parent=add(parent, 'g', font_weight='bold'),
            route=entry.route,
            rect=(across, middle - half, across + sign.width, middle + half),
            sign=sign,
            kind=entry.kind,
            sizes=(style.tags, style.lines),
        )

    return draw


def _draw_railway(parent: Element, left: float, middle: float) -> None:
    """Draw a sample of the railway with a station.

    Parameters
    ----------
    parent : Element
        The element to draw into.
    left, middle : float
        Where, in mm.
    """
    for colour, width, dashes in STROKES:
        add(
            parent, 'path', d=f'M{left:g} {middle:.2f}h{SAMPLE}',
            stroke=colour, stroke_width=width, stroke_dasharray=dashes,
        )
    across, along = BOX
    fill, edge, width = BOX_STYLE
    add(
        parent, 'rect', x=left + (SAMPLE - along) / 2, y=middle - across / 2,
        width=along, height=across, fill=fill, stroke=edge,
        stroke_width=width,
    )


def _draw_guideway(parent: Element, left: float, middle: float) -> None:
    """Draw a sample of the street under the buses of the Guided Busway.

    Parameters
    ----------
    parent : Element
        The element to draw into.
    left, middle : float
        Where, in mm.
    """
    for colour, height in ((EDGE, 2.6), (WHITE, 2)):
        add(
            parent, 'rect', x=left, y=middle - height / 2, width=SAMPLE,
            height=height, fill=colour,
        )


def draw_scales(
    *,
    parent: Element,
    scales: Sequence[tuple[str, int, int]],
    at: tuple[float, float],
) -> None:
    """Draw an arrow to the north, and a bar for each scale.

    Parameters
    ----------
    parent : Element
        The element to draw into.
    scales : Sequence[tuple[str, int, int]]
        What each is of, the scale, and the length of the bar in metres.
    at : tuple[float, float]
        The left, and the first bar, in mm.
    """
    left, top = at
    group = add(parent, 'g', id='scales', fill=INK, font_size=TEXT)
    add(
        group, 'path', d=NORTH,
        transform=f'translate({left + 2:g} {top + 5:g})',
    )
    add(
        group, 'text', 'N', x=left + 2, y=top + 9, text_anchor='middle',
        font_weight='bold',
    )
    start = left + 9
    for number, (name, scale, metres) in enumerate(scales):
        line = top + number * 11.5
        length = metres * 1000 / scale
        add(
            group, 'text', f'{name}, 1:{scale:,}', x=start, y=line,
        )
        add(
            group, 'path', fill='none', stroke=INK, stroke_width=0.3,
            d=f'M{start:g} {line + 1.6:.2f}v{TICK}h{length:g}v-{TICK}'
            f'M{start + length / 2:g} {line + 1.6 + TICK:.2f}v-{TICK}',
        )
        for share, words in ((0, '0'), (1, _distance(metres))):
            add(
                group, 'text', words, x=start + share * length,
                y=line + 5.7, text_anchor='end' if share else None,
            )


def _distance(metres: int) -> str:
    """Write a distance.

    Parameters
    ----------
    metres : int
        The distance.

    Returns
    -------
    str
        In kilometres when it is a whole number of them.
    """
    return f'{metres} m' if metres % 1000 else f'{metres // 1000} km'


def day_in(*, text: str) -> date | None:
    """Read the date that a version starts with.

    Parameters
    ----------
    text : str
        The version.

    Returns
    -------
    date | None
        The date, or None when it starts with something else.
    """
    match = DAY.match(text)
    if match is None:
        return None
    try:
        return date(*map(int, match.groups()))
    except ValueError:
        return None


def draw_credits(
    *, parent: Element, week: Week, at: tuple[float, float],
) -> None:
    """Write where the data is from.

    Parameters
    ----------
    parent : Element
        The element to draw into.
    week : Week
        The versions of the data.
    at : tuple[float, float]
        The left, and the baseline of the first line, in mm.
    """
    left, top = at
    group = add(parent, 'g', id='credits', fill=PALE, font_size=CREDIT_TEXT)
    extract = day_in(text=week['extract_time'])
    feed = day_in(text=week['feed_version'])
    for number, words in enumerate(CREDITS):
        add(
            group, 'text',
            words.format(
                extract=(
                    f'Extract of {written(day=extract)}. ' if extract else ''
                ),
                feed=f', file created {written(day=feed)}' if feed else '',
            ),
            x=left, y=top + number * CREDIT_STEP,
        )
