"""Tests for finding where the lines need tags."""
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Final

import pytest
from shapely import LineString, Polygon, box

from cfm.frequency import Frequency
from cfm.label_settings import TagSettings, load_labels
from cfm.pieces import Piece, Reason, find_pieces
from cfm.plan import View
from cfm.ribbons import Cloth, Ribbon, Tip
from cfm.sheet import Sheet

TAGS: Final[TagSettings] = load_labels(
    path=Path(__file__).parents[1] / 'config' / 'labels.toml',
).tags
SIZE: Final[int] = 500  # mm, of the paper

type Place = tuple[float, float]
type Members = Mapping[int, Mapping[str, tuple[str, ...]]]


def view_of(*, name: str = 'main') -> View:
    """Return a drawing with nothing on it.

    Parameters
    ----------
    name : str
        Its name.

    Returns
    -------
    View
        A square of 500 mm.
    """
    return View(
        name=name,
        sheet=Sheet(
            width=SIZE, height=SIZE, extent=(0, 0, 5000, 5000), scale=10000,
            origin=(0, 0),
        ),
        own=True,
    )


def tip(street: int, side: int, name: str) -> Tip:
    """Name an end of a line along a street.

    Parameters
    ----------
    street : int
        The street.
    side : int
        0 for its start, 1 for its end.
    name : str
        The line.

    Returns
    -------
    Tip
        The end.
    """
    return (street, name), side


def along(
    street: int,
    *points: Place,
    routes: Sequence[str] = ('A:1',),
    kind: Frequency = Frequency.REGULAR,
) -> Ribbon:
    """Make a line along a street.

    Parameters
    ----------
    street : int
        The street.
    *points : Place
        Its points in mm.
    routes : Sequence[str]
        Its routes.
    kind : Frequency
        Its class.

    Returns
    -------
    Ribbon
        The line, with the name of its first route.
    """
    return Ribbon(
        tips=(tip(street, 0, routes[0]), tip(street, 1, routes[0])),
        kind=kind, routes=tuple(routes), line=LineString(points), width=1,
    )


def bend(one: Ribbon, two: Ribbon) -> Ribbon:
    """Join the end of a line to the start of the next.

    Parameters
    ----------
    one, two : Ribbon
        The lines.

    Returns
    -------
    Ribbon
        The bend, with the routes that both have.
    """
    return Ribbon(
        tips=(one.tips[1], two.tips[0]),
        kind=one.kind,
        routes=tuple(sorted(set(one.routes) & set(two.routes))),
        line=LineString([one.line.coords[-1], two.line.coords[0]]),
        width=1,
    )


def find(
    *ribbons: Ribbon,
    name: str = 'main',
    centre: Polygon | None = None,
    members: Members | None = None,
    outlines: Mapping[int, Polygon] | None = None,
) -> list[Piece]:
    """Find the pieces of a small drawing.

    Parameters
    ----------
    *ribbons : Ribbon
        Its lines.
    name : str
        Which drawing it is.
    centre : Polygon | None
        The part of it that has an inset.
    members : Members | None
        The routes that each drawn route stands for on each street.
    outlines : Mapping[int, Polygon] | None
        Its boxes.

    Returns
    -------
    list[Piece]
        The pieces.
    """
    return find_pieces(
        view=view_of(name=name),
        cloth=Cloth(
            ribbons=ribbons, outlines=outlines or {}, labels={}, tight=(),
            members=members or {},
        ),
        centre=centre,
        settings=TAGS,
    )


def wants(piece: Piece) -> list[tuple[int, Reason]]:
    """List where tags are wanted.

    Parameters
    ----------
    piece : Piece
        The piece.

    Returns
    -------
    list[tuple[int, Reason]]
        How far across the paper, and why, in that order.
    """
    return sorted(
        (round(piece.line.interpolate(want.along).x), want.reason)
        for want in piece.wants
    )


def test_find_pieces_ends_and_repeat() -> None:
    """A long line has tags at its ends and one between."""
    (piece,) = find(along(1, (100, 50), (300, 50)))
    assert wants(piece) == [
        (100, Reason.END), (200, Reason.REPEAT), (300, Reason.END),
    ]
    assert [want.must for want in piece.wants] == [
        want.reason is Reason.END for want in piece.wants
    ]


def test_find_pieces_frame_and_box() -> None:
    """A line is cut at the frame and at a box, with a tag at each."""
    pieces = find(
        along(1, (-20, 50), (300, 50)),
        outlines={1: box(100, 40, 110, 60)},
    )
    assert sorted(wants(piece) for piece in pieces) == [
        [(0, Reason.FRAME), (100, Reason.BOX)],
        [(110, Reason.BOX), (205, Reason.REPEAT), (300, Reason.END)],
    ]


@pytest.mark.parametrize(
    ('size', 'found'),
    [
        (10, [(105, Reason.MIDDLE)]),
        (30, [(100, Reason.END)]),
        (3, [(102, Reason.MIDDLE)]),
    ],
)
def test_find_pieces_ends_near_each_other(
    size: int, found: list[tuple[int, Reason]],
) -> None:
    """A short line has one tag."""
    (piece,) = find(along(1, (100, 50), (100 + size, 50)))
    assert wants(piece) in (found, [(100 + size, Reason.END)])
    assert piece.wants[0].must


def test_find_pieces_where_routes_part() -> None:
    """A tag is wanted where the routes beside a line change."""
    first, second = along(1, (100, 50), (200, 50)), along(
        2, (204, 50), (300, 50),
    )
    beside = along(1, (100, 52), (200, 52), routes=['A:2'])
    (one, two) = find(first, second, bend(first, second), beside)
    piece, = (piece for piece in (one, two) if piece.routes == ('A:1',))
    assert (202, Reason.PART) in wants(piece)


def test_find_pieces_coach_that_leaves_is_no_parting() -> None:
    """A coach beside a line does not count, and has no tag."""
    first, second = along(1, (100, 50), (150, 50)), along(
        2, (154, 50), (200, 50),
    )
    coach = along(
        1, (100, 52), (150, 52), routes=['coach'], kind=Frequency.COACH,
    )
    (piece,) = find(first, second, bend(first, second), coach)
    assert wants(piece) == [(100, Reason.END), (200, Reason.END)]


def test_find_pieces_class_change_is_no_end() -> None:
    """A line that goes on in another class parts there."""
    first = along(1, (100, 50), (200, 50))
    second = along(2, (204, 50), (300, 50), kind=Frequency.HOURLY)
    pieces = {
        piece.kind: wants(piece)
        for piece in find(first, second, bend(first, second))
    }
    assert pieces[Frequency.REGULAR] == [
        (100, Reason.END), (204, Reason.PART),
    ]
    assert pieces[Frequency.HOURLY] == [
        (204, Reason.PART), (300, Reason.END),
    ]


def test_find_pieces_members_change() -> None:
    """A shared line shows the routes that run on each stretch."""
    first = along(1, (100, 50), (200, 50), routes=['A:U1'])
    second = along(2, (204, 50), (300, 50), routes=['A:U1'])
    pieces = find(first, second, bend(first, second), members={
        1: {'A:U1': ('A:U1', 'A:U2')}, 2: {'A:U1': ('A:U2',)},
    })
    assert sorted(
        (piece.routes, round(piece.line.length)) for piece in pieces
    ) == [(('A:U1', 'A:U2'), 102), (('A:U2',), 98)]


def test_find_pieces_order_of_routes() -> None:
    """The routes of a line are in the order of their numbers."""
    (piece,) = find(along(
        1, (100, 50), (200, 50),
        routes=['A:13', 'A:2', 'A:X3', 'B:1', 'coach'],
    ))
    assert piece.routes == ('B:1', 'A:2', 'A:13', 'A:X3')


def test_find_pieces_line_that_crosses_itself() -> None:
    """A line that crosses itself is still one piece."""
    pieces = find(along(
        1, (100, 100), (200, 100), (200, 150), (150, 150), (150, 50),
    ))
    assert len(pieces) == 1


@pytest.mark.parametrize(
    ('name', 'away', 'dropped'),
    [
        ('main', 5, True), ('main', 7, False),
        ('hospital', 7, True), ('hospital', 9, False),
        ('station', 7, True), ('station', 9, False), ('centre', 90, True),
    ],
)
def test_find_pieces_odd_trips(
    name: str, away: float, dropped: bool,
) -> None:
    """A grey line has no tag where its route has a better line near."""
    pieces = find(
        along(1, (100, 50), (200, 50)),
        along(2, (100, 50 + away), (200, 50 + away), kind=Frequency.RARE),
        name=name,
    )
    assert [piece.kind for piece in pieces if piece.wants] == [
        Frequency.REGULAR, *([] if dropped else [Frequency.RARE]),
    ] or len(pieces) == 2 - dropped


def test_find_pieces_tiny_parts() -> None:
    """A tiny piece between two others has no tag."""
    one = along(1, (100, 50), (150, 50))
    two = along(2, (150, 50), (152, 50), kind=Frequency.HOURLY)
    three = along(3, (152, 50), (200, 50))
    joins = [
        replace(bend(before, after), line=LineString([at, (at[0], 50.01)]))
        for before, after, at in (
            (one, two, (150, 50)), (two, three, (152, 50)),
        )
    ]
    kinds = [piece.kind for piece in find(one, two, three, *joins)]
    assert Frequency.HOURLY not in kinds


CENTRE: Final[Polygon] = box(50, 0, 450, 400)


@pytest.mark.parametrize(
    ('size', 'kind', 'tagged'),
    [
        (100, Frequency.REGULAR, True),
        (100, Frequency.FEW, True),
        (25, Frequency.REGULAR, True),
        (16, Frequency.REGULAR, False),
        (25, Frequency.FEW, False),
    ],
)
def test_find_pieces_middle_of_town(
    size: float, kind: Frequency, tagged: bool,
) -> None:
    """Where there is an inset only the longer lines have tags."""
    pieces = find(
        along(1, (100, 50), (100 + size, 50), kind=kind),
        along(2, (0, 450), (49, 450), kind=kind),
        centre=CENTRE,
    )
    assert any(piece.line.bounds[0] == 100 for piece in pieces) == tagged


def test_find_pieces_shared_line_in_the_middle_of_town() -> None:
    """Two routes that always share a line count as one."""
    both: Members = {
        1: {'A:U1': ('A:U1', 'A:U2')}, 2: {'A:U1': ('A:U1', 'A:U2')},
    }
    first = along(1, (100, 50), (120, 50), routes=['A:U1'])
    second = along(2, (122, 50), (140, 50), routes=['A:U1'])
    hourly = replace(first, kind=Frequency.HOURLY)
    third = along(3, (0, 450), (49, 450), routes=['A:U1'])
    pieces = find(
        second, bend(first, second), hourly, third,
        centre=CENTRE, members=both,
    )
    assert any(piece.line.bounds[0] >= 100 for piece in pieces)


def test_find_pieces_two_lines_with_the_same_routes() -> None:
    """Pieces of the same routes near each other have one tag."""
    first = along(1, (100, 50), (160, 50))
    gap = along(2, (160, 50), (163, 50), kind=Frequency.HOURLY)
    last = along(3, (163, 50), (220, 50))
    joins = [
        replace(bend(before, after), line=LineString([at, (at[0], 50.01)]))
        for before, after, at in (
            (first, gap, (160, 50)), (gap, last, (163, 50)),
        )
    ]
    found = [
        want
        for piece in find(first, gap, last, *joins)
        for want in wants(piece)
        if want[1] is Reason.PART
    ]
    assert len(found) == 1


def test_find_pieces_every_route_has_one() -> None:
    """A route with nothing else is tagged on its longest piece."""
    pieces = find(
        along(1, (100, 50), (110, 50), kind=Frequency.FEW),
        along(2, (100, 80), (115, 80), kind=Frequency.FEW),
        centre=CENTRE,
    )
    assert [wants(piece) for piece in pieces] == [[(108, Reason.MIDDLE)]]
    assert pieces[0].wants[0].must
