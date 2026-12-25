"""Tests for where a group of tags can go."""
from collections.abc import Sequence
from itertools import combinations
from pathlib import Path
from typing import Final

import numpy as np
import pytest
import shapely
from shapely import LineString, Polygon, box

from cfm.cover import Cover
from cfm.frequency import Frequency
from cfm.label_settings import TagSettings, load_labels
from cfm.pieces import Piece, Reason, Want
from cfm.placing import Item
from cfm.plan import View
from cfm.ribbons import Cloth, Ribbon
from cfm.sheet import Sheet
from cfm.signs import Sign
from cfm.stop_marks import Dot, StopMark
from cfm.tags import Tag, layouts, tag_items

SETTINGS: Final[TagSettings] = load_labels(
    path=Path(__file__).parents[1] / 'config' / 'labels.toml',
).tags
VIEW: Final[View] = View(
    name='centre',
    sheet=Sheet(
        width=100, height=100, extent=(0, 0, 1000, 1000), scale=10000,
        origin=(0, 0),
    ),
    own=True,
)
LINE: Final[LineString] = LineString([(0, 50), (100, 50)])


def items_of(
    *,
    routes: Sequence[str] = ('A:1',),
    want: Want = Want(50, Reason.PART, 1, False),
    others: Sequence[tuple[float, Frequency]] = (),
    dots: Sequence[float] = (),
    outlines: dict[int, Polygon] | None = None,
) -> list[Item[Tag]]:
    """List where the tags of a line across the sheet can go.

    Parameters
    ----------
    routes : Sequence[str]
        The routes of the line, whose tags are 4 mm wide.
    want : Want
        Where they are wanted.
    others : Sequence[tuple[float, Frequency]]
        How far down in mm other lines are, and their classes.
    dots : Sequence[float]
        How far across the stops on the line are, in mm.
    outlines : dict[int, Polygon] | None
        The boxes.

    Returns
    -------
    list[Item[Tag]]
        The one group.
    """
    cloth = Cloth(
        ribbons=tuple(
            Ribbon(
                tips=(((street, 'A'), 0), ((street, 'A'), 1)),
                kind=kind, routes=('A:9',), width=1,
                line=LineString([(0, down), (100, down)]),
            )
            for street, (down, kind) in enumerate(
                [(50, Frequency.REGULAR), *others],
            )
        ),
        outlines=outlines or {}, labels={}, tight=(),
    )
    return tag_items(
        view=VIEW,
        cloth=cloth,
        pieces=[Piece(
            kind=Frequency.REGULAR, width=1, routes=tuple(routes),
            lines=len(routes), line=LINE, wants=(want,),
        )],
        signs={
            route: Sign(number='1', letters='', rounded=False, width=4)
            for route in routes
        },
        cover=Cover(sheet=VIEW.sheet, cloth=cloth, marks=[
            StopMark(name='', dots=(
                Dot(x=across, y=50, kind=Frequency.REGULAR, width=1),
            ))
            for across in dots
        ]),
        settings=SETTINGS,
    )


def best(item: Item[Tag]) -> tuple[float, float, float, float]:
    """Return the ground that a group covers where it costs least.

    Parameters
    ----------
    item : Item[Tag]
        The group.

    Returns
    -------
    tuple[float, float, float, float]
        Left, top, right and bottom in mm.
    """
    rects = item.rects[int(np.argmin(item.costs))]
    left, top = rects[:, :2].min(axis=0).tolist()
    right, bottom = rects[:, 2:].max(axis=0).tolist()
    return left, top, right, bottom


def test_tag_items_on_its_line() -> None:
    """A tag on a line with nothing near is on it, where it is wanted."""
    (item,) = items_of()
    assert best(item) == pytest.approx((48, 48.57, 52, 51.43), abs=0.6)
    assert item.thing == Tag(('A:1',), Frequency.REGULAR, Reason.PART)
    assert (item.rank, item.must, item.limit) == (2, False, 14)


@pytest.mark.parametrize(
    ('want', 'expected'),
    [
        (Want(50, Reason.END, 0, True), (1, True, 60 * 2 ** 0.7)),
        (Want(50, Reason.PART, 2, True), (1, True, 60 * 2 ** 0.7)),
        (Want(50, Reason.SHORT, 0, False), (5, False, 9 * 2 ** 0.7)),
        (Want(50, Reason.REPEAT, 0, False), (2, False, 14 * 2 ** 0.7)),
    ],
)
def test_tag_items_turn(
    want: Want, expected: tuple[float, bool, float],
) -> None:
    """A group that has to be there goes first and can cost more."""
    (item,) = items_of(routes=['A:1', 'A:2'], want=want)
    assert (item.rank, item.must, item.limit) == pytest.approx(expected)
    assert bool(item.halves) == want.must


def test_tag_items_stay_on_line_sheet_and_off_boxes() -> None:
    """Every position is on the line, in the frame and clear of boxes."""
    (item,) = items_of(
        routes=['A:1', 'A:2', 'A:3'],
        want=Want(0, Reason.FRAME, 0, True),
        outlines={1: box(10, 45, 16, 55)},
    )
    assert len(item.rects)
    assert item.rects.min() >= 0.4
    for rects in item.rects:
        shapes = shapely.box(*rects.T)
        assert shapely.union_all(shapes).intersection(LINE).length > 0.5
        assert not shapely.intersects(shapes, box(9.5, 44.5, 16.5, 55.5)).any()


def test_tag_items_group_does_not_overlap_itself() -> None:
    """The tags of a group are the space of a group apart."""
    (item,) = items_of(routes=['A:1', 'A:2', 'A:3', 'A:4', 'A:5'])
    for rects in item.rects[::50]:
        shapes = shapely.box(*rects.T)
        assert min(
            one.distance(two) for one, two in combinations(shapes, 2)
        ) == pytest.approx(0.3)


def test_tag_items_clear_of_a_stop() -> None:
    """A tag moves along the line to leave a stop free."""
    (item,) = items_of(dots=[50])
    left, _, right, _ = best(item)
    assert right < 50 or left > 50


def test_tag_items_away_from_another_class() -> None:
    """A tag beside another line leans to the other side."""
    (item,) = items_of(others=[(51.2, Frequency.FEW)])
    _, top, _, bottom = best(item)
    assert (top + bottom) / 2 < 49.5


def test_tag_items_nearer_its_own_line() -> None:
    """A tag is not in the middle of another line of its class."""
    (item,) = items_of(others=[(51.2, Frequency.REGULAR)])
    _, top, _, bottom = best(item)
    assert abs((top + bottom) / 2 - 50) < abs((top + bottom) / 2 - 51.2)


def test_tag_items_halves() -> None:
    """The halves of a group have half of its routes each."""
    (item,) = items_of(
        routes=['A:1', 'A:2', 'A:3'], want=Want(50, Reason.BOX, 0, True),
    )
    assert [half.thing.routes for half in item.halves] == [
        ('A:1', 'A:2'), ('A:3',),
    ]
    assert all(half.must and not half.halves for half in item.halves)


def test_layouts_rows() -> None:
    """A small group can be one to four across, and a large one two to four."""
    def rows(count: int) -> list[int]:
        return [
            len(np.unique(np.round(middles[:, 1], 6)))
            for middles in layouts(widths=[4.0] * count, settings=SETTINGS)
        ]

    assert rows(1) == [1]
    assert rows(3) == [3, 2, 1]
    assert rows(6) == [3, 2, 2]
