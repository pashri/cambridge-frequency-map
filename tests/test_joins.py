"""Tests for joining the strands at a junction."""
from typing import Final

import numpy as np
import pytest

from cfm.draft import Line
from cfm.hiding import hidden_parts
from cfm.joins import Junction, join

WEST: Final[tuple[float, float]] = (-1, 0)
EAST: Final[tuple[float, float]] = (1, 0)
SOUTH: Final[tuple[float, float]] = (0, 1)


def strand(
    *, side: tuple[float, float], shift: float, length: float = 30,
) -> Line:
    """Draw a strand that comes to a junction at the origin.

    Parameters
    ----------
    side : tuple[float, float]
        Where it comes from, as a move of length 1.
    shift : float
        How far it is to the left as it comes, in mm.
    length : float
        Its length in mm.

    Returns
    -------
    Line
        Its points.
    """
    way = np.array(side)
    line: Line = np.linspace(length + 1, 1, 9)[:, None] * way
    return line + np.array([-way[1], way[0]]) * shift


def test_join_takes_the_same_off_each_strand_of_a_street() -> None:
    """Links between two streets are bent between the same places."""
    names = 'ABCD'
    lines, trims = join(junction=Junction(
        toward={
            (1, name): strand(side=WEST, shift=-spot)
            for spot, name in enumerate(names)
        } | {
            (2, name): strand(side=EAST, shift=2 * spot)
            for spot, name in enumerate(names)
        },
        links=[((1, name), (2, name)) for name in names],
        spots={(1, name): spot for spot, name in enumerate(names)} | {
            (2, name): 7 - spot for spot, name in enumerate(names)
        },
        widths={
            (street, name): 0.5 for street in (1, 2) for name in names
        },
    ))
    assert len({trims[1, name] for name in names}) == 1
    assert len({trims[2, name] for name in names}) == 1
    assert 0 < max(trims.values()) <= 5
    assert not [
        (one, two)
        for one in lines for two in lines
        if one is not two and one.intersects(two)
    ]


def test_join_bends_of_a_strand_start_together() -> None:
    """Two bends from one strand start where the strand is cut."""
    links = [((1, 'A'), (2, 'A')), ((1, 'A'), (3, 'A'))]
    toward = {
        (1, 'A'): strand(side=WEST, shift=0),
        (2, 'A'): strand(side=EAST, shift=3),
        (3, 'A'): strand(side=SOUTH, shift=0),
    }
    lines, trims = join(junction=Junction(
        toward=toward,
        links=links,
        spots={end: end[0] for end in toward},
        widths=dict.fromkeys(toward, 0.5),
    ))
    for line in lines:
        assert line.coords[0] == pytest.approx((-1 - trims[1, 'A'], 0))


def test_join_leaves_a_crossing_that_the_order_needs() -> None:
    """Strands that swap sides cross once."""
    toward = {
        (1, 'A'): strand(side=WEST, shift=1),
        (1, 'B'): strand(side=WEST, shift=-1),
        (2, 'A'): strand(side=EAST, shift=1),
        (2, 'B'): strand(side=EAST, shift=-1),
    }
    lines, _ = join(junction=Junction(
        toward=toward,
        links=[((1, 'A'), (2, 'A')), ((1, 'B'), (2, 'B'))],
        spots={end: spot for spot, end in enumerate(toward)},
        widths=dict.fromkeys(toward, 0.5),
    ))
    assert lines[0].intersection(lines[1]).geom_type == 'Point'


@pytest.mark.parametrize('lean', [0.2, 0.35, 0.7])
@pytest.mark.parametrize('aside', [3, 3.6, 4.2])
def test_join_keeps_a_wide_bend_off_its_neighbour(
    lean: float, aside: float,
) -> None:
    """A bend that swings out does not lie on the line beside it."""
    down = np.linspace(-30, 0, 9)[:, None] * np.array([0, 1])
    wide, thin = (
        np.linspace(30, 0, 9)[:, None] * way / np.hypot(*way)
        for way in (np.array([-lean, 1]), np.array([lean, 1]))
    )
    toward = {
        (1, 'A'): down,
        (1, 'B'): down + [1.15, 0],
        (3, 'B'): thin + [aside + 1.7, 13],
        (2, 'A'): wide + [aside, 13],
    }
    lines, _ = join(junction=Junction(
        toward=toward,
        links=[((1, 'A'), (2, 'A')), ((1, 'B'), (3, 'B'))],
        spots={end: spot for spot, end in enumerate(toward)},
        widths={end: 1.5 if end[1] == 'A' else 0.4 for end in toward},
    ))
    assert not lines[0].intersects(lines[1])
    assert not hidden_parts(over=lines[0], under=lines[1], widths=(1.5, 0.4))


def test_join_lets_the_bends_of_a_strand_lie_on_each_other() -> None:
    """A slow fork takes no more off its lines than its bends need."""
    toward = {
        (1, 'A'): strand(side=WEST, shift=0),
        (2, 'A'): strand(side=EAST, shift=2) + [8, 0],
        (3, 'A'): strand(side=EAST, shift=-2) + [8, 0],
    }
    _, trims = join(junction=Junction(
        toward=toward,
        links=[((1, 'A'), (2, 'A')), ((1, 'A'), (3, 'A'))],
        spots={end: spot for spot, end in enumerate(toward)},
        widths=dict.fromkeys(toward, 1.5),
    ))
    assert set(trims.values()) == {0}
