"""A finished drawing again, with the buses of another part of the week."""
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from xml.etree.ElementTree import Element

import shapely

from cfm.counts import COACH_ROUTE, Passes, classify, hourly_counts
from cfm.drawing import FONT
from cfm.elements import add
from cfm.frequency import RANK, Frequency
from cfm.lettering import Lettering, draw_stops
from cfm.linework import draw_ribbons
from cfm.margin import Edge, draw_edge
from cfm.ribbons import Cloth, Ribbon
from cfm.settings import LineSettings
from cfm.sheet import Sheet
from cfm.stop_marks import Lines, StopMark
from cfm.tag_drawing import draw_tag
from cfm.web_settings import TimeBand

type Kinds = Mapping[tuple[int, str], Frequency]  # by street and route


def band_kinds(
    *, passes: Passes, band: TimeBand, settings: LineSettings,
) -> dict[tuple[int, str], Frequency]:
    """Class each route on each street in one part of the week.

    Parameters
    ----------
    passes : Passes
        The buses and the streets.
    band : TimeBand
        The part of the week.
    settings : LineSettings
        The thresholds.

    Returns
    -------
    dict[tuple[int, str], Frequency]
        The class by street and route. A route with no buses then has the
        class of those that are rare.
    """
    counts = classify(
        counts=hourly_counts(
            passes=passes, band=band.hours, days=band.days,
        ).assign(weekdays=True),
        settings=settings,
    )
    return {
        (street, route): Frequency(kind)
        for street, route, kind in zip(
            counts['street'].tolist(), counts['route'], counts['kind'],
            strict=True,
        )
    }


@dataclass(frozen=True, kw_only=True)
class Restyler:
    """Gives the parts of a drawing their class in one part of the week.

    Attributes
    ----------
    cloth : Cloth
        The lines as they were laid.
    kinds : Kinds
        Class of each route on each street.
    drawn : Mapping[str, str]
        The route that each route is drawn as.
    lines : LineSettings
        Width of each class.
    """

    cloth: Cloth
    kinds: Kinds
    drawn: Mapping[str, str]
    lines: LineSettings

    def kind(self, *, ribbon: Ribbon, route: str) -> Frequency:
        """Class a route on a ribbon.

        Parameters
        ----------
        ribbon : Ribbon
            The ribbon.
        route : str
            The route, as it is drawn.

        Returns
        -------
        Frequency
            Its class, and on a bend the worse of those on its two streets.
        """
        if ribbon.kind is Frequency.COACH:
            return Frequency.COACH
        return max(
            (
                self.kinds.get((street, route), Frequency.RARE)
                for (street, _), _ in ribbon.tips
            ),
            key=RANK.__getitem__,
        )

    def ribbon(self, *, ribbon: Ribbon) -> Ribbon:
        """Class a ribbon by the best of its routes.

        Parameters
        ----------
        ribbon : Ribbon
            The ribbon.

        Returns
        -------
        Ribbon
            The same line, with the width of its class.
        """
        kind = min(
            (self.kind(ribbon=ribbon, route=name) for name in ribbon.routes),
            key=RANK.__getitem__,
        )
        return replace(ribbon, kind=kind, width=self.lines.widths[kind])

    def nearest(self, *, route: str, x: float, y: float) -> Frequency:
        """Class a route where it is nearest to a point.

        Parameters
        ----------
        route : str
            The route, as its tag shows it.
        x, y : float
            The point in mm.

        Returns
        -------
        Frequency
            Its class there. Rare when it has no line.
        """
        if route == COACH_ROUTE:
            return Frequency.COACH
        name = self.drawn[route]
        ribbon = Lines(ribbons=[
            ribbon for ribbon in self.cloth.ribbons if name in ribbon.routes
        ]).nearest(route=name, point=shapely.Point(x, y))
        if ribbon is None:
            return Frequency.RARE
        return self.kind(ribbon=ribbon, route=name)


def draw_band(
    *, sheet: Sheet, lettering: Lettering, styler: Restyler,
) -> Element:
    """Draw what changes with the time of day.

    Parameters
    ----------
    sheet : Sheet
        The sheet of the drawing.
    lettering : Lettering
        What is over its lines.
    styler : Restyler
        The lines, and their class in this part of the week.

    Returns
    -------
    Element
        The root of an SVG with the groups ``lines``, ``stops`` and
        ``tags``, and ``edge`` when the drawing has a margin.
    """
    root = Element('svg', {
        'xmlns': 'http://www.w3.org/2000/svg',
        'viewBox': f'0 0 {sheet.width:g} {sheet.height:g}',
        'font-family': FONT,
    })
    cloth = replace(styler.cloth, ribbons=tuple(
        styler.ribbon(ribbon=ribbon) for ribbon in styler.cloth.ribbons
    ))
    draw_ribbons(parent=root, cloth=cloth, settings=styler.lines)
    draw_stops(
        parent=root,
        marks=_marks(marks=lettering.marks, before=styler.cloth, after=cloth),
        settings=lettering.labels.stops,
        lines=styler.lines,
    )
    _draw_tags(parent=root, lettering=lettering, styler=styler)
    if lettering.edge:
        draw_edge(
            parent=root,
            sheet=sheet,
            edge=_edge(edge=lettering.edge, styler=styler),
            signs=lettering.signs,
            settings=lettering.labels.tags,
            lines=styler.lines,
        )
    return root


def _marks(
    *, marks: Sequence[StopMark], before: Cloth, after: Cloth,
) -> list[StopMark]:
    """Give each dot the class of the line that it is on.

    Parameters
    ----------
    marks : Sequence[StopMark]
        The stops.
    before : Cloth
        The lines that the dots were put on.
    after : Cloth
        The same lines with their new classes.

    Returns
    -------
    list[StopMark]
        The stops.
    """
    tree = shapely.STRtree([ribbon.line for ribbon in before.ribbons])
    found = []
    for mark in marks:
        dots = []
        for dot in mark.dots:
            near = tree.query_nearest(
                shapely.Point(dot.x, dot.y), all_matches=True,
            ).tolist()
            place = next(
                (
                    place for place in near
                    if before.ribbons[place].kind == dot.kind
                ),
                near[0],
            )
            ribbon = after.ribbons[place]
            dots.append(dot._replace(kind=ribbon.kind, width=ribbon.width))
        found.append(mark._replace(dots=tuple(dots)))
    return found


def _draw_tags(
    *, parent: Element, lettering: Lettering, styler: Restyler,
) -> None:
    """Draw each tag with the class of its own route.

    Parameters
    ----------
    parent : Element
        The element to draw into.
    lettering : Lettering
        The tags.
    styler : Restyler
        The classes.
    """
    group = add(parent, 'g', id='tags', font_weight='bold')
    for placed in lettering.tags:
        for route, rect in zip(
            placed.item.thing.routes, placed.rects().tolist(), strict=True,
        ):
            left, top, right, bottom = rect
            draw_tag(
                parent=group,
                route=route,
                rect=rect,
                sign=lettering.signs[route],
                kind=styler.nearest(
                    route=route, x=(left + right) / 2, y=(top + bottom) / 2,
                ),
                sizes=(lettering.labels.tags, styler.lines),
            )


def _edge(*, edge: Edge, styler: Restyler) -> Edge:
    """Give the arrows and the labels at the edge their classes.

    Parameters
    ----------
    edge : Edge
        The margin.
    styler : Restyler
        The classes.

    Returns
    -------
    Edge
        The margin with the same arrows and labels in the same places.
    """
    exits = []
    for leaving in edge.exits:
        kind = min(
            (
                styler.nearest(
                    route=route, x=leaving.spot.x, y=leaving.spot.y,
                )
                for route in leaving.routes
            ),
            key=RANK.__getitem__,
        )
        exits.append(leaving._replace(
            kind=kind, width=styler.lines.widths[kind],
        ))
    return Edge(exits=tuple(exits), labels=tuple(
        label._replace(rows=tuple(
            row._replace(routes=tuple(
                (route, styler.nearest(
                    route=route,
                    x=(label.box[0] + label.box[2]) / 2,
                    y=(label.box[1] + label.box[3]) / 2,
                ))
                for route, _ in row.routes
            ))
            for row in label.rows
        ))
        for label in edge.labels
    ))
