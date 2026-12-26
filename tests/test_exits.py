"""Tests for where the lines leave the map."""
from collections.abc import Callable
from pathlib import Path
from typing import Final

import pytest
from shapely import LineString, Point

from cfm.exits import (
    CoachPlace,
    EdgePlaces,
    Side,
    exit_problems,
    find_exits,
    load_places,
    place_of,
)
from cfm.frequency import Frequency
from cfm.ribbons import Cloth, Ribbon
from cfm.settings import SettingsError
from cfm.sheet import Sheet

SHEET: Final[Sheet] = Sheet(
    width=140, height=140, extent=(0, 0, 1000, 1000), scale=10000,
    origin=(20, 20),
)  # 1 mm is 10 m, and the frame is from 20 to 120
PLACES: Final[EdgePlaces] = EdgePlaces(
    to={'A:1': 'Ely', 'A:2': 'Ely'},
    coaches=(
        CoachPlace(near=Point(1000, 500), place='Norwich'),
        CoachPlace(near=Point(1000, 700), place='Yarmouth', arrives=True),
    ),
)


def cloth_of(
    *lines: tuple[str, list[tuple[float, float]]], **options: object,
) -> Cloth:
    """Lay lines on the sheet, each on its own street.

    Parameters
    ----------
    *lines : tuple[str, list[tuple[float, float]]]
        Route, and points in mm.
    **options : object
        More of the cloth.

    Returns
    -------
    Cloth
        The lines, 1 mm wide.
    """
    return Cloth(
        ribbons=tuple(
            Ribbon(
                tips=(((street, route), 0), ((street, route), 1)),
                kind=(
                    Frequency.COACH if route == 'coach'
                    else Frequency.REGULAR
                ),
                routes=(route,), width=1, line=LineString(points),
            )
            for street, (route, points) in enumerate(lines)
        ),
        outlines={}, labels={}, tight=(),
        **options,  # type: ignore[arg-type]
    )


@pytest.mark.parametrize(
    ('end', 'side', 'along'),
    [
        ((70, 0), Side.TOP, 70), ((70, 140), Side.BOTTOM, 70),
        ((0, 70), Side.LEFT, 70), ((140, 70), Side.RIGHT, 70),
    ],
)
def test_find_exits_each_side(
    end: tuple[float, float], side: Side, along: float,
) -> None:
    """A line over a side leaves there."""
    found = find_exits(
        sheet=SHEET, cloth=cloth_of(('A:1', [(70, 70), end])),
    )[0]
    assert (found.side, found.along, found.routes) == (side, along, ('A:1',))
    assert found.width == 1


def test_find_exits_none_inside() -> None:
    """A line that ends inside the map does not leave."""
    assert not find_exits(
        sheet=SHEET, cloth=cloth_of(('A:1', [(70, 70), (80, 80)])),
    )


def test_find_exits_twice_at_one_place() -> None:
    """Two pieces of a line that leave together are one exit."""
    found = find_exits(sheet=SHEET, cloth=cloth_of(
        ('A:1', [(70, 70), (70, 0)]), ('A:1', [(71, 70), (71, 0)]),
        ('A:1', [(90, 70), (90, 0)]),
    ))
    assert [leaving.along for leaving in found] == [70, 90]


def test_find_exits_shared_line() -> None:
    """A line that stands for two routes has both."""
    found = find_exits(sheet=SHEET, cloth=cloth_of(
        ('A:1', [(70, 70), (70, 0)]), members={0: {'A:1': ('A:1', 'A:2')}},
    ))
    assert found[0].routes == ('A:1', 'A:2')


def test_place_of_coaches() -> None:
    """The coaches go to or come from the place of the nearest entry."""
    def look(spot: Point) -> str | None:
        return place_of(
            route='coach', spot=spot, sheet=SHEET, places=PLACES,
        )
    assert look(Point(120, 68)) == 'to Norwich'
    assert look(Point(120, 52)) == 'from Yarmouth'
    assert look(Point(20, 70)) is None


def test_exit_problems() -> None:
    """Exits without a place and places without an exit are found."""
    exits = find_exits(sheet=SHEET, cloth=cloth_of(
        ('A:1', [(70, 70), (70, 0)]), ('B:9', [(70, 70), (0, 70)]),
    ))
    assert exit_problems(sheet=SHEET, exits=exits, places=PLACES) == [
        'edge.toml has no place for B:9, which leaves at 0, 500',
        'edge.toml has a place for routes that do not leave: A:2',
        'edge.toml has coaches for Norwich where none cross the edge',
        'edge.toml has coaches for Yarmouth where none cross the edge',
    ]


def test_load_places(config: Path) -> None:
    """The file of the map has the places of the routes and the coaches."""
    places = load_places(path=config / 'edge.toml')
    assert places.to['SCCM:A'] == 'St Ives'
    assert len(places.coaches) == 5
    assert [coach.place for coach in places.coaches if coach.arrives] == [
        'Birmingham',
    ]


@pytest.mark.parametrize(
    ('text', 'problem'),
    [
        ('', 'to is not a table'),
        ('[to]\n"A:1" = ""', 'to is not a table'),
        ('[to]\n[other]', 'unknown other'),
        ('[to]\n[coach]', r'\[\[coach\]\]'),
        ('[to]\n[[coach]]\nnear = [1, 2]', 'missing coach 1 place'),
        ('[to]\n[[coach]]\nnear = 1\nplace = "Ely"', 'coach 1 needs a point'),
        (
            '[to]\n[[coach]]\nnear = [1, 2]\nplace = "Ely"\narrives = 1',
            'coach 1 needs a point',
        ),
    ],
)
def test_load_places_wrong(
    write: Callable[[str], Path], text: str, problem: str,
) -> None:
    """Each mistake is named."""
    with pytest.raises(SettingsError, match=problem):
        load_places(path=write(text))


@pytest.fixture(name='config', scope='module')
def _config() -> Path:
    """Return the folder of the map's settings.

    Returns
    -------
    Path
        The folder.
    """
    return Path(__file__).parents[1] / 'config'


@pytest.fixture(name='write')
def _write(tmp_path: Path) -> Callable[[str], Path]:
    """Return a way to write a file.

    Parameters
    ----------
    tmp_path : Path
        A folder.

    Returns
    -------
    Callable[[str], Path]
        Takes the text and returns the file.
    """
    def write(text: str) -> Path:
        path = tmp_path / 'edge.toml'
        path.write_text(text)
        return path

    return write
