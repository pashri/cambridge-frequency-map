"""Where along the lines a tag is wanted."""
from collections import defaultdict
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from itertools import pairwise
from typing import Final, NamedTuple, cast

import shapely
from shapely import LineString, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import substring

from cfm.counts import COACH_ROUTE
from cfm.frequency import Frequency
from cfm.label_settings import TagSettings
from cfm.plan import View
from cfm.ribbons import Cloth
from cfm.runs import Part, make_runs

SPECK: Final[float] = 0.5  # mm; a shorter piece is left out
SMALL: Final[float] = 4  # mm; a shorter piece has a tag only at a real end
SHORT_LINE: Final[float] = 15  # mm; one this short has a tag if it is cheap
ONE_TAG: Final[float] = 24  # mm; a shorter piece has one tag, in its middle
BOX_GAP: Final[float] = 0.2  # mm between a box and the pieces beside it
AT_FRAME: Final[float] = 0.05  # mm from the frame
AT_BOX: Final[float] = 0.4  # mm from a box
BETTER: Final[Mapping[str, float]] = {
    'main': 6, 'station': 8, 'hospital': 8,
}  # mm within which a route's better line speaks for its odd trips; anywhere
# in the other drawings
ALONG: Final[tuple[float, ...]] = (0.25, 0.5, 0.75)  # of a piece
TOWN_LINE: Final[float] = 30  # mm; a longer line of one route has tags in
# the middle of town
TOWN_SHORT: Final[float] = 18  # mm; a shorter line has none there
MAIN: Final[str] = 'main'


class Reason(StrEnum):
    """Why a tag is wanted."""

    END = 'end'  # its routes end
    BOX = 'box'  # it meets a box
    FRAME = 'frame'  # it leaves the sheet
    PART = 'part'  # the routes on the street change
    MIDDLE = 'middle'  # there is no other
    REPEAT = 'repeat'  # the last is far away
    SHORT = 'short'  # there is no other, and the piece is short


HARD: Final[frozenset[Reason]] = frozenset({
    Reason.END, Reason.BOX, Reason.FRAME,
})
APART: Final[Mapping[Reason, tuple[float, float]]] = {  # mm from a tag of the
    # same routes, on the main map and in an inset
    Reason.END: (9, 9),
    Reason.FRAME: (9, 9),
    Reason.BOX: (0, 0),
    Reason.PART: (16, 24),
    Reason.MIDDLE: (16, 24),
    Reason.REPEAT: (16, 24),
    Reason.SHORT: (16, 24),
}


class Want(NamedTuple):
    """A place where a tag is wanted.

    Attributes
    ----------
    along : float
        How far along the piece, in mm.
    reason : Reason
        Why.
    weight : int
        How many routes differ there, for a parting. Otherwise 0.
    must : bool
        Whether others have to make room for it.
    """

    along: float
    reason: Reason
    weight: int
    must: bool


@dataclass(frozen=True, kw_only=True)
class Piece:
    """A stretch of line that carries the same routes all along.

    Attributes
    ----------
    kind : Frequency
        Its class.
    width : float
        Its width in mm.
    routes : tuple[str, ...]
        The routes that its tags show, by number.
    lines : int
        How many routes it is drawn for. Shared routes are one.
    line : LineString
        Its middle in mm.
    wants : tuple[Want, ...]
        Where its tags go.
    """

    kind: Frequency
    width: float
    routes: tuple[str, ...]
    lines: int
    line: LineString
    wants: tuple[Want, ...] = ()


class Stretch(NamedTuple):
    """A piece before its tags are chosen.

    Attributes
    ----------
    kind : Frequency
        Its class.
    width : float
        Its width in mm.
    groups : tuple[tuple[str, ...], ...]
        The routes that its tags show, for each route that it is drawn for.
    line : LineString
        Its middle in mm.
    ends : tuple[Reason, Reason]
        What is at its start and at its end.
    partings : tuple[tuple[float, int], ...]
        Where the routes on its street change, and how many do.
    """

    kind: Frequency
    width: float
    groups: tuple[tuple[str, ...], ...]
    line: LineString
    ends: tuple[Reason, Reason]
    partings: tuple[tuple[float, int], ...]


def find_pieces(
    *,
    view: View,
    cloth: Cloth,
    centre: Polygon | None,
    settings: TagSettings,
) -> list[Piece]:
    """Find where tags are wanted.

    Parameters
    ----------
    view : View
        The drawing.
    cloth : Cloth
        Its lines.
    centre : Polygon | None
        The part of the drawing, in mm, that has an inset of its own.
    settings : TagSettings
        How far apart the tags of a line are.

    Returns
    -------
    list[Piece]
        The pieces with a tag. Coaches have none.
    """
    main = view.name == MAIN
    whole = _without_odd_trips(
        stretches=list(_stretches(view=view, cloth=cloth)), view=view,
    )
    pieces = [
        Piece(
            kind=stretch.kind,
            width=stretch.width,
            routes=in_order(routes={
                route for group in stretch.groups for route in group
            }),
            lines=len(stretch.groups),
            line=stretch.line,
            wants=_wants(
                stretch=stretch,
                part=settings.part['main' if main else 'inset'],
                repeat=settings.repeat,
            ),
        )
        for stretch in whole
    ]
    if centre is not None:
        pieces = [_in_town(piece=piece, centre=centre) for piece in pieces]
    pieces = _thinned(pieces=pieces, main=main)
    return [piece for piece in _with_all(pieces=pieces) if piece.wants]


def in_order(*, routes: Collection[str]) -> tuple[str, ...]:
    """Sort routes by their number.

    Parameters
    ----------
    routes : Collection[str]
        The routes.

    Returns
    -------
    tuple[str, ...]
        Those with the shortest numbers first.
    """
    def key(route: str) -> tuple[int, str, str]:
        operator, _, number = route.partition(':')
        return len(number), number, operator

    return tuple(sorted(routes, key=key))


def shown_routes(
    *, cloth: Cloth, street: int, routes: Sequence[str],
) -> tuple[tuple[str, ...], ...]:
    """Look up the routes that a line stands for on a street.

    Parameters
    ----------
    cloth : Cloth
        The lines.
    street : int
        The street.
    routes : Sequence[str]
        The routes of the line, as they are drawn.

    Returns
    -------
    tuple[tuple[str, ...], ...]
        The routes for each, without coaches.
    """
    members = cloth.members.get(street, {})
    return tuple(
        members.get(route, (route,))
        for route in routes
        if route != COACH_ROUTE
    )


def _stretches(*, view: View, cloth: Cloth) -> Iterator[Stretch]:
    """Cut the lines at the frame, at boxes and where their routes change.

    Parameters
    ----------
    view : View
        The drawing.
    cloth : Cloth
        Its lines.

    Yields
    ------
    Stretch
        Each piece.
    """
    frame = shapely.box(*view.sheet.frame)
    boxes = shapely.union_all(list(cloth.outlines.values()))
    clear = frame.difference(boxes.buffer(BOX_GAP))
    streets = _street_routes(cloth=cloth)
    for run in make_runs(ribbons=cloth.ribbons):
        if run.kind is Frequency.COACH:
            continue
        for part in run.parts:
            for start, stop, groups in _shared_stretches(
                part=part, cloth=cloth,
            ):
                for one, two in _inside(
                    line=part.line, start=start, stop=stop, clear=clear,
                ):
                    line = cast(LineString, substring(part.line, one, two))
                    yield Stretch(
                        kind=run.kind,
                        width=run.width,
                        groups=groups,
                        line=line,
                        ends=(
                            _at(
                                point=Point(line.coords[0]),
                                frame=frame,
                                boxes=boxes,
                                end=part.ends[0] and one == 0,
                            ),
                            _at(
                                point=Point(line.coords[-1]),
                                frame=frame,
                                boxes=boxes,
                                end=part.ends[1] and two == part.line.length,
                            ),
                        ),
                        partings=tuple(
                            (along - one, weight)
                            for along, weight in _partings(
                                part=part, streets=streets,
                            )
                            if one < along < two
                        ),
                    )


def _street_routes(*, cloth: Cloth) -> dict[int, set[str]]:
    """List the routes on each street.

    Parameters
    ----------
    cloth : Cloth
        The lines.

    Returns
    -------
    dict[int, set[str]]
        The routes by street, without coaches.
    """
    streets: defaultdict[int, set[str]] = defaultdict(set)
    for ribbon in cloth.ribbons:
        (one, _), (two, _) = ribbon.tips
        if one == two:
            streets[one[0]].update(*shown_routes(
                cloth=cloth, street=one[0], routes=ribbon.routes,
            ))
    return streets


def _shared_stretches(
    *, part: Part, cloth: Cloth,
) -> Iterator[tuple[float, float, tuple[tuple[str, ...], ...]]]:
    """Cut a part where the routes that it stands for change.

    Parameters
    ----------
    part : Part
        The part.
    cloth : Cloth
        The lines.

    Yields
    ------
    tuple[float, float, tuple[tuple[str, ...], ...]]
        Start and stop along the part, and the routes there.
    """
    start, groups = 0.0, None
    for street, along in part.streets:
        found = shown_routes(cloth=cloth, street=street, routes=part.routes)
        if groups is not None and found != groups:
            yield start, along, groups
            start = along
        groups = found
    if groups:
        yield start, part.line.length, groups


def _inside(
    *, line: LineString, start: float, stop: float, clear: BaseGeometry,
) -> Iterator[tuple[float, float]]:
    """Cut a stretch of a line at the edges of the ground it can be on.

    Parameters
    ----------
    line : LineString
        The line.
    start, stop : float
        The stretch, in mm along the line.
    clear : BaseGeometry
        The ground.

    Yields
    ------
    tuple[float, float]
        Start and stop of each stretch that is on it and not tiny.
    """
    edges = sorted({start, stop, *(
        along
        for point in shapely.get_coordinates(
            line.intersection(clear.boundary),
        )
        if start < (along := line.project(Point(point))) < stop
    )})
    inside: list[tuple[float, float]] = []
    for one, two in pairwise(edges):
        if not clear.contains(line.interpolate((one + two) / 2)):
            continue
        if inside and inside[-1][1] == one:
            inside[-1] = (inside[-1][0], two)
        else:
            inside.append((one, two))
    yield from ((one, two) for one, two in inside if two - one > SPECK)


def _at(
    *, point: Point, frame: Polygon, boxes: BaseGeometry, end: bool,
) -> Reason:
    """Say what is at an end of a piece.

    Parameters
    ----------
    point : Point
        The end, in mm.
    frame : Polygon
        The frame.
    boxes : BaseGeometry
        The boxes.
    end : bool
        Whether the routes end there if it is not at the frame or a box.

    Returns
    -------
    Reason
        What is there.
    """
    if frame.exterior.distance(point) < AT_FRAME:
        return Reason.FRAME
    if not boxes.is_empty and boxes.distance(point) < AT_BOX:
        return Reason.BOX
    return Reason.END if end else Reason.PART


def _partings(
    *, part: Part, streets: Mapping[int, set[str]],
) -> list[tuple[float, int]]:
    """Find where the routes beside a line change.

    Parameters
    ----------
    part : Part
        The part.
    streets : Mapping[int, set[str]]
        The routes on each street.

    Returns
    -------
    list[tuple[float, int]]
        How far along the part, and how many routes differ.
    """
    return [
        (along, weight)
        for (before, _), (after, along) in pairwise(part.streets)
        if (weight := len(
            streets.get(before, set()) ^ streets.get(after, set()),
        ))
    ]


def _without_odd_trips(
    *, stretches: Sequence[Stretch], view: View,
) -> list[Stretch]:
    """Leave out routes that a better line of theirs speaks for.

    Parameters
    ----------
    stretches : Sequence[Stretch]
        The pieces.
    view : View
        The drawing. In the centre the better line can be anywhere.

    Returns
    -------
    list[Stretch]
        The pieces that have a route left.
    """
    better: defaultdict[str, list[LineString]] = defaultdict(list)
    for stretch in stretches:
        if stretch.kind is not Frequency.RARE:
            for group in stretch.groups:
                for route in group:
                    better[route].append(stretch.line)
    kept = []
    for stretch in stretches:
        if stretch.kind is Frequency.RARE:
            near = {
                route
                for group in stretch.groups
                for route in group
                if _is_near(
                    line=stretch.line,
                    others=better.get(route, []),
                    near=BETTER.get(view.name),
                )
            }
            groups = (
                tuple(route for route in group if route not in near)
                for group in stretch.groups
            )
            stretch = stretch._replace(groups=tuple(filter(None, groups)))
        if stretch.groups:
            kept.append(stretch)
    return kept


def _is_near(
    *, line: LineString, others: Sequence[LineString], near: float | None,
) -> bool:
    """Decide if another line is beside a line all along.

    Parameters
    ----------
    line : LineString
        The line.
    others : Sequence[LineString]
        The other lines.
    near : float | None
        How near one of them has to be in mm, or None for anywhere.

    Returns
    -------
    bool
        True when one is.
    """
    if near is None:
        return bool(others)
    points = [line.interpolate(share, normalized=True) for share in ALONG]
    return any(
        all(other.dwithin(point, near) for point in points)
        for other in others
    )


def _wants(
    *, stretch: Stretch, part: float, repeat: float,
) -> tuple[Want, ...]:
    """Choose where the tags of a piece go.

    Parameters
    ----------
    stretch : Stretch
        The piece.
    part : float
        Least distance between two, in mm.
    repeat : float
        Longest stretch without one, in mm.

    Returns
    -------
    tuple[Want, ...]
        The places, the most needed first.
    """
    length = stretch.line.length
    if length < SMALL and Reason.END not in stretch.ends:
        return ()
    ends = list(zip((0.0, length), stretch.ends, strict=True))
    wants = [
        Want(along, reason, 0, True) for along, reason in ends
        if reason in HARD
    ]
    if len(wants) == 2 and length < part:
        wants = wants[:1] if length >= ONE_TAG else [
            Want(length / 2, Reason.MIDDLE, 0, True),
        ]
    partings = sorted(
        [
            *stretch.partings,
            *((along, 1) for along, reason in ends if reason is Reason.PART),
        ],
        key=lambda parting: (-parting[1], parting[0]),
    )
    if not wants and length <= ONE_TAG:
        short = length <= SHORT_LINE
        wants = [Want(
            length / 2, Reason.SHORT if short else Reason.MIDDLE, 0,
            not short,
        )]
    for along, weight in partings:
        if all(abs(along - want.along) >= part for want in wants):
            wants.append(Want(along, Reason.PART, weight, not wants))
    return (*wants, *_repeats(wants=wants, length=length, repeat=repeat))


def _repeats(
    *, wants: Sequence[Want], length: float, repeat: float,
) -> Iterator[Want]:
    """Fill the long stretches without a tag.

    Parameters
    ----------
    wants : Sequence[Want]
        The tags of the piece, at least one.
    length : float
        Its length in mm.
    repeat : float
        Longest stretch without one, in mm.

    Yields
    ------
    Want
        Each further tag. A stretch from an end of the piece to the nearest
        tag counts double.
    """
    places = sorted(want.along for want in wants)
    while True:
        first, last = places[0], places[-1]
        gap, along = max(
            (2 * first, first / 2),
            (2 * (length - last), (length + last) / 2),
            *((two - one, (one + two) / 2) for one, two in pairwise(places)),
        )
        if gap <= repeat:
            return
        places = sorted([*places, along])
        yield Want(along, Reason.REPEAT, 0, False)


def _in_town(*, piece: Piece, centre: Polygon) -> Piece:
    """Leave out the tags of short lines where there is an inset.

    Parameters
    ----------
    piece : Piece
        The piece.
    centre : Polygon
        The part of the drawing with an inset, in mm.

    Returns
    -------
    Piece
        The piece with the tags that are left.
    """
    length = piece.line.length
    if piece.lines == 1 and length >= TOWN_LINE:
        return piece
    minor = length < TOWN_SHORT or piece.kind in (
        Frequency.FEW, Frequency.RARE,
    )
    return replace(piece, wants=tuple(
        want
        for want in piece.wants
        if not (minor or want.reason in (Reason.PART, Reason.REPEAT))
        or not centre.contains(piece.line.interpolate(want.along))
    ))


def _thinned(*, pieces: Sequence[Piece], main: bool) -> list[Piece]:
    """Leave out tags that are near another with the same routes.

    Parameters
    ----------
    pieces : Sequence[Piece]
        The pieces.
    main : bool
        Whether this is the main map.

    Returns
    -------
    list[Piece]
        The pieces with the tags that are left.
    """
    def order(item: tuple[int, Want]) -> tuple[int, int, float]:
        place, want = item
        rank = (
            0 if want.reason in HARD
            else 1 if want.must
            else 3 if want.reason is Reason.SHORT
            else 2
        )
        return rank, place, want.along

    kept: defaultdict[int, list[Want]] = defaultdict(list)
    seen: defaultdict[tuple[Frequency, tuple[str, ...]], list[Point]]
    seen = defaultdict(list)
    for place, want in sorted((
        (place, want)
        for place, piece in enumerate(pieces)
        for want in piece.wants
    ), key=order):
        piece = pieces[place]
        point = piece.line.interpolate(want.along)
        near = APART[want.reason][0 if main else 1]
        others = seen[piece.kind, piece.routes]
        if all(point.distance(other) >= near for other in others):
            others.append(point)
            kept[place].append(want)
    return [
        replace(piece, wants=tuple(kept[place]))
        for place, piece in enumerate(pieces)
    ]


def _with_all(*, pieces: Sequence[Piece]) -> list[Piece]:
    """Give each route without a tag one on its longest piece.

    Parameters
    ----------
    pieces : Sequence[Piece]
        The pieces.

    Returns
    -------
    list[Piece]
        The pieces, with a tag for every route.
    """
    done = list(pieces)
    routes = {route for piece in pieces for route in piece.routes}
    for route in in_order(routes=routes):
        places = [
            place for place, piece in enumerate(done) if route in piece.routes
        ]
        if any(done[place].wants for place in places):
            continue
        longest = max(places, key=lambda place: done[place].line.length)
        middle = done[longest].line.length / 2
        done[longest] = replace(done[longest], wants=(
            Want(middle, Reason.MIDDLE, 0, True),
        ))
    return done
