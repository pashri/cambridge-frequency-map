"""Finding a place for everything that is written on a drawing."""
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from typing import Final, NamedTuple

import numpy as np
from numpy.typing import NDArray

SPACE: Final[float] = 0.35  # mm between any two things
SWEEPS: Final[int] = 3  # at most, after the first round
TRIES: Final[int] = 200  # positions for which others may be moved
NEXT_TRIES: Final[int] = 40  # the same, for one that was moved itself
MOVED: Final[int] = 3  # things that one may move, at most
CHEAP: Final[float] = 3  # over the lowest cost, for a good position

type Rects = NDArray[np.float64]  # left, top, right and bottom in mm


@dataclass(frozen=True, kw_only=True)
class Item[T]:
    """Something to place, with the positions that it can have.

    Attributes
    ----------
    thing : T
        What it is.
    name : str
        What to call it when there is no place for it.
    twins : Hashable
        Items with the same value keep away from each other.
    apart : tuple[float, float]
        How far they do in mm, and what it costs to be at the same place.
        It costs less the farther they are.
    rank : float
        Its turn: the lowest is placed first.
    must : bool
        Whether others make room for it.
    limit : float
        The dearest position that it takes.
    rects : NDArray[np.float64]
        Its rectangles in mm: by position, by rectangle, and left, top,
        right and bottom.
    costs : NDArray[np.float64]
        The cost of each position.
    halves : tuple[Item[T], ...]
        What it can be split into.
    """

    thing: T
    name: str
    twins: Hashable
    apart: tuple[float, float]
    rank: float
    must: bool
    limit: float
    rects: NDArray[np.float64]
    costs: NDArray[np.float64]
    halves: tuple[Item[T], ...] = ()


class Placed[T](NamedTuple):
    """An item and the position it has.

    Attributes
    ----------
    item : Item[T]
        The item.
    choice : int
        Its position.
    """

    item: Item[T]
    choice: int

    def rects(self) -> Rects:
        """Return its rectangles.

        Returns
        -------
        Rects
            The rectangles in mm.
        """
        return self.item.rects[self.choice]


def place[T](
    *, items: Sequence[Item[T]], reserved: Rects,
) -> tuple[list[Placed[T]], list[Item[T]]]:
    """Put each item where it costs least and touches nothing.

    Parameters
    ----------
    items : Sequence[Item[T]]
        The items.
    reserved : Rects
        Ground to keep clear.

    Returns
    -------
    tuple[list[Placed[T]], list[Item[T]]]
        The items with a place, and those without, in order. One that was
        split is there as its halves.
    """
    board = Board(items=items, reserved=reserved)
    board.settle()
    split = {
        number: halves
        for number, item in enumerate(items)
        if board.choices[number] is None and item.halves
        and (halves := board.add_halves(halves=item.halves))
    }
    if split:
        board.settle()
    placed, left = [], []
    for number, item in enumerate(items):
        numbers = split.get(number, [number])
        found = [
            Placed(board.items[one], choice)
            for one in numbers
            if (choice := board.choices[one]) is not None
        ]
        placed += found
        if not found:
            left.append(item)
    return placed, left


class Board[T]:
    """The drawing while things are being placed.

    Parameters
    ----------
    items : Sequence[Item[T]]
        The items.
    reserved : Rects
        Ground to keep clear.
    """

    def __init__(self, *, items: Sequence[Item[T]], reserved: Rects) -> None:
        """Start with nothing placed."""
        self.items = list(items)
        self.choices: list[int | None] = [None] * len(items)
        self.reserved = reserved
        self.rects: Rects = np.zeros((0, 4))
        self.owners: NDArray[np.int_] = np.zeros(0, dtype=int)

    def settle(self) -> None:
        """Place each item, then move each to its best place in turn."""
        order = sorted(range(len(self.items)), key=self._turn)
        for sweep in range(1 + SWEEPS):
            before = list(self.choices)
            for number in order:
                self._move(number=number, push=sweep < SWEEPS)
            if self.choices == before:
                break

    def add_halves(self, *, halves: Sequence[Item[T]]) -> list[int]:
        """Place the halves of an item, or none of them.

        Parameters
        ----------
        halves : Sequence[Item[T]]
            The halves.

        Returns
        -------
        list[int]
            Their numbers, or none if one has no place.
        """
        before = (list(self.choices), self.rects, self.owners)
        first = len(self.items)
        numbers = list(range(first, first + len(halves)))
        self.items += halves
        self.choices += [None] * len(halves)
        for number in numbers:
            self._move(number=number, push=True)
        if all(self.choices[number] is not None for number in numbers):
            return numbers
        self.choices, self.rects, self.owners = before
        del self.items[first:]
        return []

    def _turn(self, number: int) -> tuple[float, int, int]:
        """Say when an item has its turn.

        Parameters
        ----------
        number : int
            The item.

        Returns
        -------
        tuple[float, int, int]
            Its rank, then how many good positions it has.
        """
        costs = self.items[number].costs
        good = int((costs < costs.min() + CHEAP).sum()) if costs.size else 0
        return self.items[number].rank, good, number

    def _move(self, *, number: int, push: bool) -> None:
        """Lift an item and put it where it is best.

        Parameters
        ----------
        number : int
            The item.
        push : bool
            Whether one that has to have a place may move others.
        """
        self._lift(number=number)
        choice = self._best(number=number)
        if choice is not None:
            self._put(number=number, choice=choice)
        elif push and self.items[number].must:
            self._push(number=number, fixed=frozenset())

    def _put(self, *, number: int, choice: int) -> None:
        """Put an item at one of its positions.

        Parameters
        ----------
        number : int
            The item, which has no place yet.
        choice : int
            The position.
        """
        rects = self.items[number].rects[choice]
        self.choices[number] = choice
        self.rects = np.vstack([self.rects, rects])
        self.owners = np.append(self.owners, np.full(len(rects), number))

    def _lift(self, *, number: int) -> None:
        """Take an item off the drawing.

        Parameters
        ----------
        number : int
            The item.
        """
        if self.choices[number] is None:
            return
        self.choices[number] = None
        others = self.owners != number
        self.rects, self.owners = self.rects[others], self.owners[others]

    def _best(self, *, number: int) -> int | None:
        """Find the cheapest free position of an item.

        Parameters
        ----------
        number : int
            The item, which has no place yet.

        Returns
        -------
        int | None
            The position, or None when none is free and cheap enough.
        """
        item = self.items[number]
        if item.costs.size == 0:
            return None
        costs = np.where(
            self._taken(rects=item.rects),
            np.inf,
            item.costs + self._crowding(number=number),
        )
        choice = int(np.argmin(costs))
        return choice if costs[choice] < item.limit else None

    def _taken(self, *, rects: NDArray[np.float64]) -> NDArray[np.bool_]:
        """Find the positions that touch something.

        Parameters
        ----------
        rects : NDArray[np.float64]
            Rectangles by position.

        Returns
        -------
        NDArray[np.bool_]
            Whether each does.
        """
        taken = np.zeros(len(rects), dtype=bool)
        whole = np.concatenate([
            rects[..., :2].min(axis=(0, 1)), rects[..., 2:].max(axis=(0, 1)),
        ])
        others = np.vstack([self.rects, self.reserved])
        for other in others[_touching(rects=others, rect=whole)]:
            taken |= _touching(rects=rects, rect=other).any(axis=1)
        return taken

    def _crowding(self, *, number: int) -> NDArray[np.float64]:
        """Price how near each position is to another of the same kind.

        Parameters
        ----------
        number : int
            The item.

        Returns
        -------
        NDArray[np.float64]
            The cost to add to each position.
        """
        item = self.items[number]
        middles = _middles(rects=item.rects)
        reach, price = item.apart
        costs = np.zeros(len(item.costs))
        for other, choice in zip(self.items, self.choices, strict=True):
            if choice is None or other is item or other.twins != item.twins:
                continue
            middle = _middles(rects=other.rects[choice][None])
            away = np.hypot(*(middles - middle).T)
            costs += price * np.maximum(1 - away / reach, 0)
        return costs

    def _push(self, *, number: int, fixed: frozenset[int]) -> bool:
        """Put an item where others can be moved out of its way.

        Parameters
        ----------
        number : int
            The item, which has no place. It is left without one if every
            position would leave another that has to have a place without.
        fixed : frozenset[int]
            Items that stay. When there are some, no other is moved in turn.

        Returns
        -------
        bool
            Whether it has a place now.
        """
        item = self.items[number]
        tries = NEXT_TRIES if fixed else TRIES
        for choice in np.argsort(item.costs, kind='stable')[:tries].tolist():
            if item.costs[choice] >= item.limit:
                break
            rects = item.rects[choice]
            if any(
                _touching(rects=self.reserved, rect=rect).any()
                for rect in rects
            ):
                continue
            hit = sorted({
                int(owner)
                for rect in rects
                for owner in self.owners[_touching(
                    rects=self.rects, rect=rect,
                )]
            })
            if (
                len(hit) <= MOVED
                and fixed.isdisjoint(hit)
                and self._swap(
                    number=number, choice=choice, hit=hit, fixed=fixed,
                )
            ):
                return True
        return False

    def _swap(
        self,
        *,
        number: int,
        choice: int,
        hit: Sequence[int],
        fixed: frozenset[int],
    ) -> bool:
        """Put an item in the place of others, and those somewhere else.

        Parameters
        ----------
        number : int
            The item.
        choice : int
            Its position.
        hit : Sequence[int]
            The others.
        fixed : frozenset[int]
            Items that stay.

        Returns
        -------
        bool
            Whether it was done. If one that has to have a place would have
            none, everything is as it was.
        """
        before = (list(self.choices), self.rects, self.owners)
        for other in hit:
            self._lift(number=other)
        self._put(number=number, choice=choice)
        for other in hit:
            found = self._best(number=other)
            if found is not None:
                self._put(number=other, choice=found)
            elif self.items[other].must and (
                fixed or not self._push(
                    number=other, fixed=frozenset({number, *hit}),
                )
            ):
                self.choices, self.rects, self.owners = before
                return False
        return True


def _touching(
    *, rects: NDArray[np.float64], rect: NDArray[np.float64],
) -> NDArray[np.bool_]:
    """Find the rectangles that are too near another.

    Parameters
    ----------
    rects : NDArray[np.float64]
        The rectangles, with the sides in the last axis.
    rect : NDArray[np.float64]
        The other.

    Returns
    -------
    NDArray[np.bool_]
        Whether each is.
    """
    left, top, right, bottom = rect
    return np.asarray(
        (rects[..., 0] < right + SPACE) & (rects[..., 2] > left - SPACE)
        & (rects[..., 1] < bottom + SPACE) & (rects[..., 3] > top - SPACE),
    )


def _middles(*, rects: NDArray[np.float64]) -> NDArray[np.float64]:
    """Find the middle of the rectangles of each position.

    Parameters
    ----------
    rects : NDArray[np.float64]
        Rectangles by position.

    Returns
    -------
    NDArray[np.float64]
        Across and down in mm, by position.
    """
    mean = rects.mean(axis=1)
    return np.asarray((mean[:, :2] + mean[:, 2:]) / 2)
