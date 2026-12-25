"""Tests for finding a place for everything."""
from collections.abc import Sequence
from typing import Final

import numpy as np

from cfm.placing import SPACE, Item, place

NONE: Final = np.zeros((0, 4))

type Spot = tuple[float, float, float]  # left, top and cost


def item(
    name: str,
    *spots: Spot,
    rank: float = 1,
    must: bool = False,
    halves: Sequence[Item[str]] = (),
    apart: tuple[float, float] = (0, 0),
    size: float = 5,
) -> Item[str]:
    """Make something to place.

    Parameters
    ----------
    name : str
        Its name.
    *spots : Spot
        Its positions.
    rank : float
        Its turn.
    must : bool
        Whether others make room for it.
    halves : Sequence[Item[str]]
        What it can be split into.
    apart : tuple[float, float]
        How it keeps away from others that are the same.
    size : float
        Its width and height in mm.

    Returns
    -------
    Item[str]
        The item, a square.
    """
    return Item(
        thing=name,
        name=name,
        twins='same' if apart[0] else name,
        apart=apart,
        rank=rank,
        must=must,
        limit=50,
        rects=np.array(
            [[[x, y, x + size, y + size]] for x, y, _ in spots],
        ).reshape((-1, 1, 4)),
        costs=np.array([cost for *_, cost in spots], dtype=float),
        halves=tuple(halves),
    )


def choices(
    *items: Item[str], reserved: np.ndarray = NONE,
) -> tuple[dict[str, int], list[str]]:
    """Place some items.

    Parameters
    ----------
    *items : Item[str]
        The items.
    reserved : np.ndarray
        Rectangles to keep clear.

    Returns
    -------
    tuple[dict[str, int], list[str]]
        The position of each by name, and the names of those left out.
    """
    placed, left = place(items=items, reserved=reserved)
    return (
        {put.item.name: put.choice for put in placed},
        [missing.name for missing in left],
    )


def test_place_takes_the_cheapest() -> None:
    """Each item goes where it costs least, the first of equals."""
    assert choices(item('a', (0, 0, 3), (20, 0, 1), (40, 0, 1))) == (
        {'a': 1}, [],
    )


def test_place_keeps_items_apart() -> None:
    """Two items do not touch, and the first turn goes first."""
    later = item('later', (0, 0, 0), (5.1, 0, 1), (6, 0, 2), rank=2)
    assert choices(later, item('first', (0, 0, 0))) == (
        {'later': 2, 'first': 0}, [],
    )


def test_place_must_pushes_out() -> None:
    """An item that has to have a place moves another."""
    middle = item('middle', (0, 0, 0), (20, 0, 9), rank=0)
    end = item('end', (0, 0, 0), must=True)
    assert choices(middle, end) == ({'middle': 1, 'end': 0}, [])


def test_place_must_does_not_push_out_another() -> None:
    """One that has to have a place does not lose it to another."""
    assert choices(
        item('one', (0, 0, 0), must=True), item('two', (0, 0, 0), must=True),
    ) == ({'one': 0}, ['two'])


def test_place_pushed_out_for_good() -> None:
    """An item with nowhere else to go gives way."""
    assert choices(
        item('middle', (0, 0, 0), rank=0), item('end', (0, 0, 0), must=True),
    ) == ({'end': 0}, ['middle'])


def test_place_pushes_in_turn() -> None:
    """One that is moved can move another."""
    assert choices(
        item('one', (0, 0, 0), (20, 0, 1), must=True),
        item('two', (20, 0, 0), (40, 0, 1), must=True),
        item('three', (0, 0, 0), rank=2, must=True),
    ) == ({'one': 1, 'two': 1, 'three': 0}, [])


def test_place_splits_a_group() -> None:
    """A group with no place is placed as two halves."""
    halves = [
        item('left', (0, 0, 0), must=True),
        item('right', (20, 0, 0), must=True),
    ]
    group = item('group', must=True, halves=halves)
    placed, left = place(items=[group], reserved=NONE)
    assert [put.item for put in placed] == halves
    assert not left


def test_place_does_not_leave_half_a_group() -> None:
    """If one half has no place, neither is placed."""
    halves = [item('left', (0, 0, 0), must=True), item('right', must=True)]
    other = item('other', (0, 0, 2), rank=5)
    assert choices(
        item('group', must=True, halves=halves), other,
    ) == ({'other': 0}, ['group'])


def test_place_nothing_fits() -> None:
    """An item with no positions, or only dear ones, is left out."""
    assert choices(item('none'), item('dear', (0, 0, 51))) == (
        {}, ['none', 'dear'],
    )
    assert not any(choices())


def test_place_reserved_ground() -> None:
    """Nothing goes on ground that is kept clear, not even by pushing."""
    kept = np.array([[2., 2, 3, 3]])
    assert choices(
        item('a', (0, 0, 0), must=True), item('b', (0, 0, 0), (30, 0, 1)),
        reserved=kept,
    ) == ({'b': 1}, ['a'])


def test_place_same_things_keep_away() -> None:
    """Two of a kind do not go side by side if there is somewhere else."""
    first = item('first', (0, 0, 0), apart=(30, 12))
    second = item('second', (6, 0, 0), (60, 0, 3), rank=2, apart=(30, 12))
    assert choices(first, second) == ({'first': 0, 'second': 1}, [])


def test_place_many() -> None:
    """Many items never touch, and come out the same each time."""
    chance = np.random.default_rng(5)
    items = [
        item(
            f'{number}',
            *(
                (float(x), float(y), float(cost))
                for x, y, cost in chance.uniform(0, 60, (12, 3))
            ),
            rank=float(chance.integers(1, 4)),
            must=bool(chance.integers(0, 2)),
        )
        for number in range(200)
    ]
    placed, left = place(items=items, reserved=NONE)
    assert len(placed) + len(left) == 200 and len(placed) > 40
    rects = np.array([put.item.rects[put.choice][0] for put in placed])
    gaps = np.maximum(
        rects[:, None, :2] - rects[None, :, 2:],
        rects[None, :, :2] - rects[:, None, 2:],
    ).max(axis=2)
    np.fill_diagonal(gaps, np.inf)
    assert gaps.min() >= SPACE - 1e-9
    again, _ = place(items=items, reserved=NONE)
    assert [put.choice for put in again] == [put.choice for put in placed]
