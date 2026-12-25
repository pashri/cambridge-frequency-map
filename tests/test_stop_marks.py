"""Tests for where the dots of the stops go."""
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

import geopandas as gpd
import pandas as pd
import pytest
from shapely import LineString, Point, box

from cfm.frequency import Frequency
from cfm.label_settings import StopMarkSettings, load_labels
from cfm.osm import GRID
from cfm.ribbons import Cloth, Ribbon
from cfm.sheet import Sheet
from cfm.stop_marks import StopMark, place_stops

LABELS: Final[Path] = Path(__file__).parents[1] / 'config' / 'labels.toml'
SHEET: Final[Sheet] = Sheet(
    width=100, height=100, extent=(0, 0, 1000, 1000), scale=10000,
    origin=(0, 0),
)  # 1 mm is 10 m


def ribbon(
    *,
    street: int,
    routes: Sequence[str],
    line: Sequence[tuple[float, float]],
    kind: Frequency = Frequency.REGULAR,
    width: float = 1,
) -> Ribbon:
    """Make a line along a street.

    Parameters
    ----------
    street : int
        The street.
    routes : Sequence[str]
        Its routes.
    line : Sequence[tuple[float, float]]
        Its points in mm.
    kind : Frequency
        Its class.
    width : float
        Its width in mm.

    Returns
    -------
    Ribbon
        The line.
    """
    end = (street, routes[0])
    return Ribbon(
        tips=((end, 0), (end, 1)), kind=kind, routes=tuple(routes),
        line=LineString(line), width=width,
    )


def marks_of(
    *,
    ribbons: Sequence[Ribbon],
    kerbs: Mapping[str, tuple[str, float, float]],
    calls: Sequence[tuple[str, str]],
    gateways: Sequence[str] = (),
    boxes: Mapping[int, tuple[float, float, float, float]] | None = None,
) -> tuple[list[StopMark], list[str]]:
    """Place the stops of a small drawing.

    Parameters
    ----------
    ribbons : Sequence[Ribbon]
        The lines.
    kerbs : Mapping[str, tuple[str, float, float]]
        Name of each kerb, and where it is in mm.
    calls : Sequence[tuple[str, str]]
        Routes and the kerbs where they call.
    gateways : Sequence[str]
        Kerbs that are not stops, but places where the map is left.
    boxes : Mapping[int, tuple[float, float, float, float]] | None
        Boxes in mm.

    Returns
    -------
    tuple[list[StopMark], list[str]]
        The stops and the problems.
    """
    settings: StopMarkSettings = load_labels(path=LABELS).stops
    return place_stops(
        sheet=SHEET,
        cloth=Cloth(
            ribbons=tuple(ribbons),
            outlines={
                node: box(*sides) for node, sides in (boxes or {}).items()
            },
            labels={},
            tight=(),
        ),
        stops=gpd.GeoDataFrame(
            {'stop_id': list(kerbs), 'name': [k[0] for k in kerbs.values()]},
            geometry=[
                SHEET.to_ground(geometry=Point(x, y))
                for _, x, y in kerbs.values()
            ],
            crs=GRID,
        ),
        calls=pd.DataFrame({
            'pattern_id': [route for route, _ in calls],
            'stop_id': [stop for _, stop in calls],
            'gateway': [stop in gateways for _, stop in calls],
        }),
        routes={route: route for route, _ in calls},
        settings=settings,
    )


def spots(mark: StopMark) -> list[tuple[float, float]]:
    """Return where the dots of a stop are.

    Parameters
    ----------
    mark : StopMark
        The stop.

    Returns
    -------
    list[tuple[float, float]]
        Across and down in mm, sorted.
    """
    return sorted((round(dot.x, 2), round(dot.y, 2)) for dot in mark.dots)


TWO: Final[list[Ribbon]] = [
    ribbon(street=1, routes=['A:1'], line=[(10, 50), (90, 50)]),
    ribbon(street=1, routes=['A:2'], line=[(10, 51.2), (90, 51.2)]),
]


def test_place_stops_dots_line_up() -> None:
    """The two kerbs of a stop share a dot on each line."""
    marks, problems = marks_of(
        ribbons=TWO,
        kerbs={'a': ('High Street', 40, 49), 'b': ('High Street', 44, 52)},
        calls=[('A:1', 'a'), ('A:1', 'b'), ('A:2', 'b')],
    )
    assert not problems
    assert [mark.name for mark in marks] == ['High Street']
    assert spots(marks[0]) == [(42, 50), (42, 51.2)]


def test_place_stops_route_that_passes() -> None:
    """A route that does not call has no dot."""
    (mark,), _ = marks_of(
        ribbons=TWO, kerbs={'a': ('High Street', 40, 49)},
        calls=[('A:2', 'a')],
    )
    assert spots(mark) == [(40, 51.2)]


def test_place_stops_same_name_far_apart() -> None:
    """Stops of one name that are far apart are two stops."""
    marks, _ = marks_of(
        ribbons=TWO,
        kerbs={'a': ('The Green', 20, 49), 'b': ('The Green', 60, 49)},
        calls=[('A:1', 'a'), ('A:1', 'b')],
    )
    assert sorted(spots(mark) for mark in marks) == [[(20, 50)], [(60, 50)]]


def test_place_stops_chained_kerbs() -> None:
    """Kerbs are one stop when each is near the next."""
    marks, _ = marks_of(
        ribbons=TWO,
        kerbs={
            'a': ('Bay', 20, 49), 'b': ('Bay', 32, 49), 'c': ('Bay', 44, 49),
        },
        calls=[('A:1', 'a'), ('A:1', 'b'), ('A:1', 'c')],
    )
    assert [spots(mark) for mark in marks] == [[(32, 50)]]


def test_place_stops_at_a_corner() -> None:
    """The streets of a stop at a corner share the dots of the busier."""
    marks, _ = marks_of(
        ribbons=[
            *TWO,
            ribbon(street=2, routes=['A:3'], line=[(52, 54), (52, 90)]),
        ],
        kerbs={
            'a': ('Corner', 48, 49), 'b': ('Corner', 50, 52),
            'c': ('Corner', 52, 56),
        },
        calls=[('A:1', 'a'), ('A:2', 'b'), ('A:3', 'c')],
    )
    assert [len(mark.dots) for mark in marks] == [3]


@pytest.mark.parametrize(
    ('kerb', 'boxes'),
    [
        pytest.param(('In', 40, 49), {7: (30, 40, 50, 60)}, id='in a box'),
        pytest.param(('Off', 40, -3), None, id='off the sheet'),
    ],
)
def test_place_stops_not_drawn(
    kerb: tuple[str, float, float],
    boxes: dict[int, tuple[float, float, float, float]] | None,
) -> None:
    """A stop in a box or off the sheet is not drawn, and is no problem."""
    assert marks_of(
        ribbons=TWO, kerbs={'a': kerb}, calls=[('A:1', 'a')], boxes=boxes,
    ) == ([], [])


def test_place_stops_gateways_and_coaches() -> None:
    """Places where the map is left and calls of coaches are no stops."""
    assert marks_of(
        ribbons=[*TWO, ribbon(
            street=1, routes=['coach'], line=[(10, 53), (90, 53)],
            kind=Frequency.COACH,
        )],
        kerbs={'a': ('Edge', 40, 49), 'b': ('Coach stop', 60, 49)},
        calls=[('A:1', 'a'), ('coach', 'b')],
        gateways=['a'],
    ) == ([], [])


def test_place_stops_far_from_its_line() -> None:
    """A stop too far from the line of a route is named."""
    marks, problems = marks_of(
        ribbons=TWO,
        kerbs={'a': ('Far Lane', 40, 80), 'b': ('Near Lane', 40, 60)},
        calls=[('A:1', 'a'), ('A:2', 'b')],
    )
    assert [mark.name for mark in marks] == ['Near Lane']
    assert len(problems) == 1
    assert 'Far Lane' in problems[0] and 'A:1' in problems[0]


def test_place_stops_shared_line() -> None:
    """Routes on one line give one dot."""
    (mark,), _ = marks_of(
        ribbons=[ribbon(
            street=1, routes=['A:1', 'A:2'], line=[(10, 50), (90, 50)],
        )],
        kerbs={'a': ('High Street', 40, 49)},
        calls=[('A:1', 'a'), ('A:2', 'a')],
    )
    assert spots(mark) == [(40, 50)]
