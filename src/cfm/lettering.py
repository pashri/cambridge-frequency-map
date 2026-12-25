"""Drawing the stops, the names and the tags over the lines."""
from collections.abc import Sequence
from dataclasses import dataclass
from xml.etree.ElementTree import Element

from cfm.drawing import WHITE, Tables
from cfm.elements import add
from cfm.label_settings import LabelSettings, StopMarkSettings
from cfm.plan import LayoutTables, View
from cfm.ribbons import Cloth
from cfm.settings import LineSettings
from cfm.stop_marks import StopMark, place_stops


@dataclass(frozen=True, kw_only=True)
class Lettering:
    """What goes over the lines of a drawing.

    Attributes
    ----------
    marks : tuple[StopMark, ...]
        The stops.
    labels : LabelSettings
        Sizes of everything.
    """

    marks: tuple[StopMark, ...]
    labels: LabelSettings


def letter_view(
    *,
    view: View,
    cloth: Cloth,
    layout: LayoutTables,
    tables: Tables,
    labels: LabelSettings,
) -> tuple[Lettering, list[str]]:
    """Find a place for everything that goes over the lines.

    Parameters
    ----------
    view : View
        The drawing.
    cloth : Cloth
        Its lines.
    layout : LayoutTables
        What the lines were made from.
    tables : Tables
        The stops and the timetable.
    labels : LabelSettings
        Sizes of everything.

    Returns
    -------
    tuple[Lettering, list[str]]
        What to draw, and one problem for each thing with no place.
    """
    marks, problems = place_stops(
        sheet=view.sheet,
        cloth=cloth,
        stops=tables.stops,
        calls=tables.calls,
        routes=layout.routes,
        settings=labels.stops,
    )
    return Lettering(marks=tuple(marks), labels=labels), [
        f'{view.name}: {problem}' for problem in problems
    ]


def draw_stops(
    *,
    parent: Element,
    marks: Sequence[StopMark],
    settings: StopMarkSettings,
    lines: LineSettings,
) -> None:
    """Draw the dots of each stop.

    Parameters
    ----------
    parent : Element
        The element to draw into.
    marks : Sequence[StopMark]
        The stops.
    settings : StopMarkSettings
        Sizes of the dots.
    lines : LineSettings
        Colour of each class.
    """
    group = add(parent, 'g', id='stops')
    for mark in marks:
        stop = add(group, 'g', data_stop=mark.name)
        for dot in mark.dots:
            thin = dot.width < settings.thin
            add(
                stop,
                'circle',
                cx=dot.x,
                cy=dot.y,
                r=settings.ringed if thin else settings.dot,
                fill=WHITE,
                stroke=lines.colours[dot.kind] if thin else None,
                stroke_width=settings.ring if thin else None,
            )
