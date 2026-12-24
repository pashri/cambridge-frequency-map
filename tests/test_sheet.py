"""Tests for placing the grid on the paper."""
from pathlib import Path
from typing import Final

import pytest
from shapely import LineString, Point

from cfm.settings import load_settings
from cfm.sheet import Sheet, grown, inset_sheet, sheet_from, to_grid

CONFIG: Final[Path] = Path(__file__).parents[1] / 'config'


@pytest.fixture(scope='module')
def sheet() -> Sheet:
    """Return the sheet that map.toml describes.

    Returns
    -------
    Sheet
        The sheet.
    """
    return sheet_from(settings=load_settings(path=CONFIG / 'map.toml'))


def test_sheet_from_paper_size(sheet: Sheet) -> None:
    """The sheet is A1 portrait."""
    assert (sheet.width, sheet.height) == (594, 841)


def test_sheet_corners(sheet: Sheet) -> None:
    """The extent's corners land on the frame's corners, north up."""
    assert sheet.frame == (27, 27, 567, 599)
    top_left = sheet.to_paper(geometry=Point(539500, 265200))
    assert (top_left.x, top_left.y) == (27, 27)
    bottom_right = sheet.to_paper(geometry=Point(553000, 250900))
    assert (bottom_right.x, bottom_right.y) == (567, 599)


def test_sheet_waterbeach_station_clears_the_top_edge(sheet: Sheet) -> None:
    """Waterbeach station sits just inside the top of the frame."""
    station = sheet.to_paper(geometry=Point(550018, 264953))
    assert station.y - sheet.frame[1] == pytest.approx(9.88, abs=0.01)


def test_sheet_to_ground_undoes_to_paper(sheet: Sheet) -> None:
    """A place on paper goes back to where it came from."""
    place = Point(545263, 258380)
    back = sheet.to_ground(geometry=sheet.to_paper(geometry=place))
    assert back.equals_exact(place, 1e-6)


def test_sheet_to_paper_scales_a_line(sheet: Sheet) -> None:
    """A kilometre is 40 mm on paper."""
    line = LineString([(540000, 260000), (541000, 260000)])
    assert sheet.to_paper(geometry=line).length == pytest.approx(40)


def test_sheet_metres(sheet: Sheet) -> None:
    """A tenth of a millimetre on paper is 2.5 m on the ground."""
    assert sheet.metres(millimetres=0.1) == 2.5


def test_to_grid_cambridge_station() -> None:
    """Cambridge station lands on its National Grid position."""
    east, north = to_grid(longitudes=[0.13772], latitudes=[52.19411])
    assert (east[0], north[0]) == pytest.approx((546213, 257250), abs=2)


def test_grown_moves_every_side_out() -> None:
    """A margin is added on all four sides."""
    assert grown(box=(10, 20, 30, 40), margin=5) == (5, 15, 35, 45)


def test_inset_sheet() -> None:
    """The frame is at the top of a page that is 6 mm taller."""
    page = inset_sheet(extent=(544700, 257700, 546100, 259300), scale=10000)
    assert page.frame == (0, 0, 140, 160)
    assert (page.width, page.height) == (140, 166)
