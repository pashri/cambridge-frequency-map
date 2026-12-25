"""Tests for joining the ribbons that follow on from each other."""
from collections.abc import Sequence
from dataclasses import replace
from itertools import combinations, pairwise
from typing import Final

import numpy as np
import pytest
import shapely
from shapely import LineString
from shapely.geometry.base import BaseGeometry

from cfm.frequency import Frequency
from cfm.ribbons import Ribbon, Tip
from cfm.runs import Run, make_runs

RARE: Final = Frequency.RARE
REGULAR: Final = Frequency.REGULAR
WIDTHS: Final[dict[Frequency, float]] = {  # mm
    Frequency.FREQUENT: 1.5,
    Frequency.REGULAR: 1.05,
    Frequency.RARE: 0.4,
    Frequency.COACH: 0.35,
}

type Place = tuple[float, float]


def ribbon(
    *points: Place,
    tips: tuple[Tip, Tip],
    kind: Frequency = REGULAR,
    routes: Sequence[str] = ('A',),
) -> Ribbon:
    """Make a ribbon.

    Parameters
    ----------
    *points : Place
        Points of its line in mm.
    tips : tuple[Tip, Tip]
        Where it starts and ends.
    kind : Frequency
        Its class.
    routes : Sequence[str]
        Its routes.

    Returns
    -------
    Ribbon
        The ribbon.
    """
    return Ribbon(
        tips=tips,
        kind=kind,
        routes=tuple(routes),
        line=LineString(points),
        width=WIDTHS[kind],
    )


def tip(street: int, side: int) -> Tip:
    """Name the end of the only strand of a street.

    Parameters
    ----------
    street : int
        The street.
    side : int
        0 for its start, 1 for its end.

    Returns
    -------
    Tip
        The end.
    """
    return (street, 'A'), side


def along(
    street: int,
    *points: Place,
    kind: Frequency = REGULAR,
    routes: Sequence[str] = ('A',),
) -> Ribbon:
    """Make the ribbon of a street.

    Parameters
    ----------
    street : int
        The street.
    *points : Place
        Points of its line in mm.
    kind : Frequency
        Its class.
    routes : Sequence[str]
        Its routes.

    Returns
    -------
    Ribbon
        The ribbon.
    """
    return ribbon(
        *points,
        tips=(tip(street, 0), tip(street, 1)),
        kind=kind,
        routes=routes,
    )


def fork(*, kind: Frequency) -> list[Ribbon]:
    """Lay a line that goes straight on and also turns off slowly.

    Parameters
    ----------
    kind : Frequency
        Its class.

    Returns
    -------
    list[Ribbon]
        Streets 1, 2 and 3, and the bends from 1 to 2 and from 1 to 3.
        Street 2 is straight on.
    """
    return [
        along(1, (0, 0), (10, 0), kind=kind, routes='AB'),
        along(2, (14, 0), (24, 0), kind=kind),
        along(3, (20, 5), (30, 15), kind=kind, routes='B'),
        ribbon((10, 0), (14, 0), tips=(tip(1, 1), tip(2, 0)), kind=kind),
        ribbon(
            (10, 0), (12, 0.2), (14, 0.8), (16, 1.8), (18, 3.2), (20, 5),
            tips=(tip(1, 1), tip(3, 0)), kind=kind, routes='B',
        ),
    ]


def colour(*, run: Run) -> BaseGeometry:
    """Return the ground that a run colours.

    Parameters
    ----------
    run : Run
        The run.

    Returns
    -------
    BaseGeometry
        The shape in mm.
    """
    return shapely.union_all([
        part.line.buffer(run.width / 2, cap_style='flat')
        for part in run.parts
    ])


@pytest.mark.parametrize('flipped', [False, True])
def test_make_runs_one_path_for_what_follows_on(flipped: bool) -> None:
    """Two streets and their bend are one line, whichever way they point."""
    second = [(12, 2), (12, 10)]
    ribbons = [
        along(1, (0, 0), (10, 0), kind=RARE),
        along(2, *(second[::-1] if flipped else second), kind=RARE),
        ribbon(
            (10, 0), (12, 2),
            tips=(tip(1, 1), tip(2, int(flipped))), kind=RARE,
        ),
    ]
    run, = make_runs(ribbons=ribbons)
    part, = run.parts
    assert part.offset == 0
    assert part.line.equals_exact(
        LineString([(0, 0), (10, 0), (12, 2), (12, 10)]), 1e-9,
    )


def test_make_runs_cuts_where_the_routes_change() -> None:
    """The parts lap over, and each says how much of the run is before it."""
    run, = make_runs(ribbons=[
        along(1, (0, 0), (10, 0), kind=RARE, routes='AB'),
        along(2, (12, 0), (20, 0), kind=RARE),
        ribbon((10, 0), (12, 0), tips=(tip(1, 1), tip(2, 0)), kind=RARE),
    ])
    assert [part.routes for part in run.parts] == [('A', 'B'), ('A',)]
    assert [part.line.bounds[::2] for part in run.parts] == [
        (0, 10), (pytest.approx(9.9), 20),
    ]
    assert [part.offset for part in run.parts] == [0, pytest.approx(9.9)]


def test_make_runs_fork_goes_on_straight() -> None:
    """At a fork the straighter line goes on, and the other laps over it."""
    runs = make_runs(ribbons=fork(kind=REGULAR))
    bounds = [
        shapely.union_all([part.line for part in run.parts]).bounds
        for run in runs
    ]
    assert bounds[0] == (0, 0, 24, 0)
    assert bounds[1] == pytest.approx((9.9, 0, 30, 15), abs=0.02)


def test_make_runs_fork_has_no_white_cut() -> None:
    """The white edge of neither line at a fork is on the other one."""
    one, two = make_runs(ribbons=fork(kind=REGULAR))
    assert one.edge.intersection(colour(run=two)).area < 0.01
    assert two.edge.intersection(colour(run=one)).area < 0.01
    beside = LineString([(26, 11.9), (27, 12.9)])
    assert two.edge.covers(beside)


def test_make_runs_dashed_fork_starts_clear() -> None:
    """A dashed line that turns off starts where it is clear of the other."""
    one, two = make_runs(ribbons=fork(kind=RARE))
    start = shapely.Point(two.parts[0].line.coords[0])
    assert start.distance(one.parts[0].line) >= 0.4
    assert start.distance(LineString([(10, 0), (24, 0)])) < 0.45
    assert colour(run=one).intersection(colour(run=two)).area < 0.02


def test_make_runs_dashed_fan_keeps_its_lines_apart() -> None:
    """Dashed lines that fan out from one each start clear of the others."""
    across = [0, 0.6, 1.2, 1.8, 2.4]
    ribbons = [along(0, (0, 0), (10, 0), kind=RARE, routes='ABCDE')] + [
        along(street, (20, side), (30, side), kind=RARE)
        for street, side in enumerate(across, start=1)
    ] + [
        ribbon(
            (10, 0), (12, 0), (18, side), (20, side),
            tips=(tip(0, 1), tip(street, 0)), kind=RARE,
        )
        for street, side in enumerate(across, start=1)
    ]
    runs = make_runs(ribbons=ribbons)
    assert len(runs) == 5
    for one, two in combinations(runs, 2):
        assert colour(run=one).intersection(colour(run=two)).area < 0.02
    lines = [
        shapely.line_merge(shapely.union_all([
            part.line for part in run.parts
        ]))
        for run in runs
    ]
    for place, line in enumerate(lines[1:], start=1):
        others = shapely.union_all(lines[:place] + lines[place + 1:])
        assert shapely.Point(line.coords[0]).distance(others) < 0.8


def pieces(*, runs: Sequence[Run], route: str) -> int:
    """Count the pieces of a route by the names of the parts.

    Parameters
    ----------
    runs : Sequence[Run]
        The runs.
    route : str
        The route.

    Returns
    -------
    int
        Pieces further from each other than two dashed lines side by side.
    """
    return int(shapely.get_num_geometries(shapely.union_all([
        part.line.buffer(0.25)
        for run in runs
        for part in run.parts
        if route in part.routes
    ])))


def turned(*, ribbons: Sequence[Ribbon], place: int) -> list[Ribbon]:
    """Turn one of some ribbons round.

    Parameters
    ----------
    ribbons : Sequence[Ribbon]
        The ribbons.
    place : int
        Which one.

    Returns
    -------
    list[Ribbon]
        The ribbons, with that one from its end to its start.
    """
    one = ribbons[place]
    back = replace(one, tips=one.tips[::-1], line=one.line.reverse())
    return [*ribbons[:place], back, *ribbons[place + 1:]]


@pytest.mark.parametrize('place', range(5))
def test_make_runs_dashed_fork_names_both_routes(place: int) -> None:
    """The dashes that two routes share at a fork name both."""
    ribbons = turned(ribbons=fork(kind=RARE), place=place)
    runs = make_runs(ribbons=ribbons)
    assert [pieces(runs=runs, route=route) for route in 'AB'] == [1, 1]
    parts = [part for run in runs for part in run.parts]
    beyond = shapely.Point(13.6, 0)
    assert [
        part.routes for part in parts if part.line.distance(beyond) < 0.1
    ] == [('A',)]


def test_make_runs_dashed_fan_names_every_route() -> None:
    """Each route of a fan is one piece, whichever line it starts on."""
    names = 'ABCDE'
    across = [0, 0.6, 1.2, 1.8, 2.4]
    runs = make_runs(ribbons=[
        along(0, (0, 0), (10, 0), kind=RARE, routes=names),
        *(
            along(street, (20, side), (30, side), kind=RARE, routes=name)
            for street, (side, name) in enumerate(
                zip(across, names, strict=True), start=1,
            )
        ),
        *(
            ribbon(
                (10, 0), (12, 0), (18, side), (20, side),
                tips=(tip(0, 1), tip(street, 0)), kind=RARE, routes=name,
            )
            for street, (side, name) in enumerate(
                zip(across, names, strict=True), start=1,
            )
        ),
    ])
    assert [pieces(runs=runs, route=name) for name in names] == [1] * 5


def test_make_runs_dashed_fork_from_a_better_line() -> None:
    """Two dashed bends out of a wide line do not lie on each other."""
    ribbons = fork(kind=RARE)
    ribbons[0] = along(1, (0, 0), (10, 0), routes='AB')
    dashed = make_runs(ribbons=ribbons)[:2]
    assert [run.kind for run in dashed] == [RARE, RARE]
    one, two = (colour(run=run) for run in dashed)
    assert one.intersection(two).area < 0.02


def test_make_runs_dashed_line_that_never_gets_clear() -> None:
    """A dashed bend that lies on another one all along is left out."""
    bends = [
        ribbon((10, 0), (14, 0), tips=(tip(1, 1), tip(2, 0)), kind=RARE),
        ribbon((10, 0), (14, 0.1), tips=(tip(1, 1), tip(3, 0)), kind=RARE),
    ]
    runs = make_runs(ribbons=bends)
    assert [len(run.parts) for run in runs] == [1, 0]


def test_make_runs_crossing_lines_keep_their_edge() -> None:
    """Lines of a class that only cross have white between them."""
    runs = make_runs(ribbons=[
        along(1, (0, 0), (10, 0)),
        along(2, (20, 0), (30, 0)),
        along(3, (15, -10), (15, -5)),
        along(4, (15, 5), (15, 10)),
        ribbon((10, 0), (20, 0), tips=(tip(1, 1), tip(2, 0))),
        ribbon((15, -5), (15, 5), tips=(tip(3, 1), tip(4, 0))),
    ])
    assert len(runs) == 2
    under, over = runs
    assert over.edge.intersection(colour(run=under)).area == pytest.approx(
        1.05 * 1.45,
    )


@pytest.mark.parametrize(('reach', 'filled'), [(1.2, True), (4, False)])
def test_make_runs_fills_a_speck(reach: float, filled: bool) -> None:
    """A tiny hole between three bends is filled, and a larger one stays."""
    tips = {
        1: (-reach, 0.0), 2: (reach, 0.0), 3: (0.0, 1.7 * reach),
    }
    bends = [
        ribbon(
            tips[one], tips[two], tips=(tip(one, 1), tip(two, 1)),
        )
        for one, two in ((1, 2), (1, 3), (2, 3))
    ]
    runs = make_runs(ribbons=bends)
    specks = shapely.union_all([run.specks for run in runs])
    assert (not specks.is_empty) == filled
    inked = shapely.union_all([colour(run=run) for run in runs])
    whole = shapely.union(inked, specks)
    assert (shapely.get_num_interior_rings(whole) == 0) == filled


def test_make_runs_ring() -> None:
    """A ring of streets is one line that goes round and laps its start."""
    corners = [(0, 0), (10, 0), (10, 10), (0, 10), (0, 0)]
    ribbons = [
        along(street, one, two)
        for street, (one, two) in enumerate(pairwise(corners))
    ] + [
        ribbon(
            corner, (corner[0] + 0.001, corner[1]),
            tips=(tip(street, 1), tip((street + 1) % 4, 0)),
        )
        for street, corner in enumerate(corners[1:])
    ]
    run, = make_runs(ribbons=ribbons)
    part, = run.parts
    assert part.line.length == pytest.approx(40.1, abs=0.05)


def test_make_runs_best_class_last() -> None:
    """Coaches are drawn first, then rare lines up to frequent ones."""
    runs = make_runs(ribbons=[
        along(street, (0, street), (10, street), kind=kind)
        for street, kind in enumerate(
            (REGULAR, Frequency.COACH, Frequency.FREQUENT, RARE),
        )
    ])
    assert [run.kind for run in runs] == [
        Frequency.COACH, RARE, REGULAR, Frequency.FREQUENT,
    ]
    assert np.allclose(
        [run.edge.area for run in runs],
        [10 * (run.width + 0.4) for run in runs],
    )


def test_make_runs_streets_and_ends() -> None:
    """A part knows its streets, and which of its ends are real."""
    straight = [
        along(1, (0, 0), (10, 0)),
        along(2, (14, 0), (24, 0)),
        ribbon((10, 0), (14, 0), tips=(tip(1, 1), tip(2, 0))),
    ]
    (run,) = make_runs(ribbons=straight)
    (part,) = run.parts
    starts = dict(part.streets)
    assert part.ends == (True, True)
    assert starts in (
        {1: 0, 2: pytest.approx(12)}, {2: 0, 1: pytest.approx(12)},
    )


def test_make_runs_no_end_where_the_class_changes() -> None:
    """A line that goes on in another class does not end."""
    runs = make_runs(ribbons=[
        along(1, (0, 0), (10, 0)),
        along(2, (14, 0), (24, 0), kind=RARE),
        ribbon((10, 0), (14, 0), tips=(tip(1, 1), tip(2, 0))),
    ])
    parts = {run.kind: run.parts[0] for run in runs}
    assert sorted(parts[REGULAR].ends) == [False, True]
    assert sorted(parts[RARE].ends) == [False, True]


def test_make_runs_end_of_one_of_two_routes() -> None:
    """Inside a run only its first and last part can have an end."""
    (run,) = make_runs(ribbons=[
        along(1, (0, 0), (10, 0), routes='AB'),
        along(2, (14, 0), (24, 0), routes='A'),
        ribbon((10, 0), (14, 0), tips=(tip(1, 1), tip(2, 0)), routes='A'),
    ])
    assert len(run.parts) == 2
    assert run.parts[0].ends == (True, False)
    assert run.parts[1].ends == (False, True)
