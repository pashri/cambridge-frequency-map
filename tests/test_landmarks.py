"""Tests for the landmarks: their file, their ground and their names."""
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

import geopandas as gpd
import pytest
import shapely
from shapely import LineString, Polygon, box

from cfm.cli import main
from cfm.cover import Cover
from cfm.frequency import Frequency
from cfm.landmark_names import FAR, SEEN, landmark_items
from cfm.landmarks import (
    Landmark,
    LandmarkError,
    ShapeOf,
    find_landmarks,
    load_landmarks,
    with_landmarks,
)
from cfm.names import GREEN, LANDMARK, LINE_GAP, PlaceName
from cfm.osm import GRID
from cfm.placing import Item
from cfm.ribbons import Cloth, Ribbon
from cfm.sheet import Sheet

CONFIG: Final[Path] = Path(__file__).parents[1] / 'config'
SHEET: Final[Sheet] = Sheet(
    width=100, height=100, extent=(540000, 260000, 541000, 261000),
    scale=10000, origin=(0, 0),
)  # 1 mm is 10 m
SITE: Final[Polygon] = box(540400, 260400, 540600, 260600)


def load(*, folder: Path, text: str) -> list[Landmark]:
    """Load a file of landmarks.

    Parameters
    ----------
    folder : Path
        Where to put it.
    text : str
        Its text.

    Returns
    -------
    list[Landmark]
        The landmarks.
    """
    path = folder / 'landmarks.toml'
    path.write_text(text, encoding='utf-8')
    return load_landmarks(path=path)


def test_load_landmarks_of_the_map() -> None:
    """The file of the map has every kind of shape."""
    landmarks = load_landmarks(path=CONFIG / 'landmarks.toml')
    assert {landmark.shape for landmark in landmarks} == set(ShapeOf)
    assert [
        landmark.name for landmark in landmarks if landmark.first
    ] == ["Addenbrooke's Hospital"]


def test_load_landmarks_fills_in_the_rest(tmp_path: Path) -> None:
    """A landmark needs no more than a name, its ground and a shape."""
    assert load(
        folder=tmp_path,
        text='[[landmark]]\nname = "A"\nosm = ["B"]\nshape = "none"\n',
    ) == [Landmark(name='A', osm=('B',), shape=ShapeOf.NONE)]


@pytest.mark.parametrize(
    ('text', 'problem'),
    [
        ('landmark = 1', 'landmark is not a list of [[landmark]] tables'),
        ('[other]', 'unknown other'),
        ('[[landmark]]\nosm = ["B"]', 'landmark 1 name is not a text'),
        ('[[landmark]]\nname = "A"', 'landmark "A" shape is not one of'),
        (
            '[[landmark]]\nname = "A"\nshape = "none"',
            'landmark "A" needs osm, a box or both',
        ),
        (
            '[[landmark]]\nname = "A"\nshape = "none"\nosm = []',
            'landmark "A" osm is not a list of names',
        ),
        (
            '[[landmark]]\nname = "A"\nshape = "outline"\n'
            'box = [1, 2, 3, 4]',
            'landmark "A" has no osm, so its shape has to be buildings',
        ),
        (
            '[[landmark]]\nname = "A"\nshape = "buildings"\n'
            'box = [3, 2, 1, 4]',
            'landmark "A" box is not [west, south, east, north]',
        ),
        (
            '[[landmark]]\nname = "A"\nshape = "none"\nosm = ["B"]\n'
            'least = 0',
            'landmark "A" least is not a number over 0',
        ),
        (
            '[[landmark]]\nname = "A"\nshape = "none"\nosm = ["B"]\n'
            'green = 1',
            'landmark "A" green is not true or false',
        ),
        (
            '[[landmark]]\nname = "A"\nshape = "none"\nosm = ["B"]\n'
            'colour = "red"',
            'unknown landmark "A" colour',
        ),
        (
            '[[landmark]]\nname = "A"\nshape = "none"\nosm = ["B"]\n'
            '[[landmark]]\nname = "A"\nshape = "none"\nosm = ["C"]\n',
            'landmark "A" is there twice',
        ),
    ],
)
def test_load_landmarks_problem(
    tmp_path: Path, text: str, problem: str,
) -> None:
    """A mistake in the file is named."""
    with pytest.raises(LandmarkError) as error:
        load(folder=tmp_path, text=text)
    assert problem in str(error.value)


def features(*shapes: tuple[str, Polygon]) -> gpd.GeoDataFrame:
    """List some features of OpenStreetMap.

    Parameters
    ----------
    *shapes : tuple[str, Polygon]
        Name and ground of each.

    Returns
    -------
    gpd.GeoDataFrame
        The features.
    """
    return gpd.GeoDataFrame(
        {'tags': [{'name': name} if name else {} for name, _ in shapes]},
        geometry=[shape for _, shape in shapes],
        crs=GRID,
    )


HOUSE: Final[Polygon] = box(540410, 260410, 540430, 260430)  # 400 m2
SHED: Final[Polygon] = box(540500, 260500, 540505, 260505)
AWAY: Final[Polygon] = box(540700, 260700, 540730, 260730)


def found(
    *, named: gpd.GeoDataFrame, **values: Any,
) -> tuple[gpd.GeoDataFrame, list[str]]:
    """Find a landmark called A among a house, a shed and one far away.

    Parameters
    ----------
    named : gpd.GeoDataFrame
        The features with a name.
    **values : Any
        What the landmark has but for its name.

    Returns
    -------
    tuple[gpd.GeoDataFrame, list[str]]
        The table and the problems.
    """
    return find_landmarks(
        landmarks=[Landmark(name='A', **values)],
        named=named,
        buildings=features(('', HOUSE), ('', SHED), ('', AWAY)),
    )


def test_find_landmarks_outline() -> None:
    """A landmark with an outline is every feature of its names."""
    other = box(540700, 260400, 540800, 260500)
    table, problems = found(
        named=features(('X', SITE), ('Y', other), ('Z', AWAY)),
        osm=('X', 'Y'), shape=ShapeOf.OUTLINE,
    )
    assert not problems
    assert table.geometry[0].equals(SITE | other)
    assert table['shape'][0].equals(SITE | other)


def test_find_landmarks_buildings() -> None:
    """Only the larger buildings in the grounds are its shape."""
    table, _ = found(
        named=features(('X', SITE)), osm=('X',), shape=ShapeOf.BUILDINGS,
    )
    assert table.geometry[0].equals(SITE)
    assert table['shape'][0].equals(HOUSE)


def test_find_landmarks_in_a_box() -> None:
    """The ground of a landmark with a box is round its buildings."""
    table, _ = found(
        named=features(('X', SITE)),
        box=(540000, 260000, 541000, 261000), least=300,
        shape=ShapeOf.BUILDINGS,
    )
    assert table['shape'][0].equals(HOUSE | AWAY)
    assert table.geometry[0].equals((HOUSE | AWAY).convex_hull)


def test_find_landmarks_of_a_name_in_a_box() -> None:
    """A box tells two features of one name apart."""
    table, _ = found(
        named=features(('X', SITE), ('X', box(540700, 260100, 540900, 260200))),
        osm=('X',), box=(540300, 260300, 540650, 260650),
        shape=ShapeOf.OUTLINE,
    )
    assert table.geometry[0].equals(SITE)
    assert table['shape'][0].equals(SITE)


def test_find_landmarks_name_only() -> None:
    """A landmark with no shape still has its ground."""
    table, _ = found(
        named=features(('X', SITE)), osm=('X',), shape=ShapeOf.NONE,
    )
    assert table.geometry[0].equals(SITE)
    assert table['shape'][0] is None


def test_find_landmarks_leaves_out_small_features() -> None:
    """A sign or a shelter of the same name is not part of the landmark."""
    table, problems = found(
        named=features(('X', SHED), ('X', AWAY)), osm=('X',),
        shape=ShapeOf.OUTLINE,
    )
    assert table.geometry[0].equals(AWAY)
    assert not problems


def test_find_landmarks_can_be_small() -> None:
    """A landmark whose only feature is small is still there."""
    table, problems = found(
        named=features(('X', SHED)), osm=('X',), shape=ShapeOf.OUTLINE,
    )
    assert table.geometry[0].equals(SHED)
    assert not problems


def test_find_landmarks_names_what_is_missing() -> None:
    """Each name with no feature is a problem, even if others have one."""
    table, problems = found(
        named=features(('X', SITE)), osm=('X', 'Y'), shape=ShapeOf.NONE,
    )
    assert len(table) == 1
    assert problems == ['landmarks not in the extract: A (Y)']
    table, problems = found(
        named=features(('X', SITE)), osm=('Z',), shape=ShapeOf.NONE,
    )
    assert table.empty
    assert problems == ['landmarks not in the extract: A (Z)']


def test_find_landmarks_filled() -> None:
    """A filled shape has no holes, and an outline keeps them."""
    ring = Polygon(SITE.exterior, [HOUSE.exterior])
    for shape, wanted in (
        (ShapeOf.FILLED, SITE), (ShapeOf.OUTLINE, ring),
    ):
        table, _ = found(named=features(('X', ring)), osm=('X',), shape=shape)
        assert table['shape'][0].equals(wanted)


def test_find_landmarks_no_buildings() -> None:
    """Grounds with no building are named, and that is a problem."""
    table, problems = found(
        named=features(('X', box(540100, 260100, 540200, 260200))),
        osm=('X',), shape=ShapeOf.BUILDINGS,
    )
    assert len(table) == 1
    assert problems == ['landmarks with no buildings: A']


def test_find_landmarks_can_be_stored(tmp_path: Path) -> None:
    """The table is the same after it is written and read."""
    table, _ = found(
        named=features(('X', SITE)), osm=('X',), shape=ShapeOf.NONE,
    )
    table.to_parquet(tmp_path / 'a.parquet')
    again = gpd.read_parquet(tmp_path / 'a.parquet')
    assert again['shape'].crs == GRID
    assert list(again['name']) == ['A']


def test_with_landmarks_adds_a_layer() -> None:
    """The shapes of all the landmarks are one layer of the base map."""
    base = gpd.GeoDataFrame({'layer': ['built']}, geometry=[SITE], crs=GRID)
    table, _ = found(
        named=features(('X', SITE)), osm=('X',), shape=ShapeOf.BUILDINGS,
    )
    layers = with_landmarks(base=base, landmarks=table)
    assert list(layers['layer']) == ['built', 'landmark']
    assert layers.geometry[1].equals(HOUSE)
    bare = table.assign(shape=None)
    assert list(with_landmarks(base=base, landmarks=bare)['layer']) == [
        'built',
    ]


def items(
    *, name: str = 'Coe Fen', site: Polygon = SITE,
    line: LineString | None = None, railway: Sequence[LineString] = (),
    **values: Any,
) -> list[Item[PlaceName]]:
    """Find where the name of a landmark can go.

    Parameters
    ----------
    name : str
        Its name.
    site : Polygon
        Its ground.
    line : LineString | None
        A line of the map in mm, if there is one.
    railway : Sequence[LineString]
        The railway in metres.
    **values : Any
        Its other columns.

    Returns
    -------
    list[Item[PlaceName]]
        The name, if it is on the sheet.
    """
    cloth = Cloth(
        ribbons=() if line is None else (
            Ribbon(
                tips=(((1, 'A'), 0), ((1, 'A'), 1)),
                kind=Frequency.REGULAR, routes=('A:1',), width=3, line=line,
            ),
        ),
        outlines={}, labels={}, tight=(),
    )
    row = {'name': name, 'short': '', 'green': False, 'first': False}
    return landmark_items(
        sheet=SHEET,
        cloth=cloth,
        landmarks=gpd.GeoDataFrame(
            [row | values], geometry=[site], crs=GRID,
        ),
        cover=Cover(sheet=SHEET, cloth=cloth, marks=[], railway=railway),
        size=2.1,
    )


def best(*, item: Item[PlaceName]) -> tuple[tuple[str, ...], Polygon]:
    """Find the cheapest position of a name.

    Parameters
    ----------
    item : Item[PlaceName]
        The name.

    Returns
    -------
    tuple[tuple[str, ...], Polygon]
        Its lines of text, and its place in mm.
    """
    number = int(item.costs.argmin())
    return (
        item.thing.lines[number], shapely.box(*item.rects[number][0].tolist()),
    )


def test_landmark_items_in_the_middle() -> None:
    """With nothing in the way a name is in the middle of its ground."""
    item, = items()
    lines, rect = best(item=item)
    assert lines == ('Coe Fen',)
    assert rect.centroid.distance(shapely.Point(50, 50)) < 0.5


def test_landmark_items_close_to_the_ground() -> None:
    """No position of a name is far from the ground."""
    item, = items()
    ground = SHEET.to_paper(geometry=SITE)
    assert max(
        ground.distance(shapely.box(*rects[0].tolist()))
        for rects in item.rects
    ) <= FAR[False]


def test_landmark_items_off_a_line() -> None:
    """A name does not go over a line when there is room beside it."""
    line = LineString([(0, 50), (100, 50)])
    item, = items(line=line)
    assert best(item=item)[1].distance(line) >= LINE_GAP


def test_landmark_items_off_the_railway() -> None:
    """A name does not go over the railway when there is room beside it."""
    railway = LineString([(540000, 260500), (541000, 260500)])
    item, = items(railway=[railway])
    track = SHEET.to_paper(geometry=railway)
    assert best(item=item)[1].distance(track) > 0


def test_landmark_items_texts() -> None:
    """A name can be on two lines, or be the short one."""
    item, = items(name='Coe Big Fen', short='Coe')
    assert set(item.thing.lines) == {
        ('Coe Big Fen',), ('Coe Big', 'Fen'), ('Coe',),
    }


def test_landmark_items_order() -> None:
    """Names go after everything else, but for one that is first."""
    (late,), (early,) = items(), items(first=True)
    assert late.rank > 20 and 0 < early.rank < 3
    assert early.limit > late.limit
    assert len(early.costs) > len(late.costs)
    assert not late.must and not early.must


def test_landmark_items_kinds() -> None:
    """Greens are of a kind of their own."""
    (built,), (green,) = items(), items(green=True)
    assert (built.thing.kind, green.thing.kind) == (LANDMARK, GREEN)


@pytest.mark.parametrize(
    ('share', 'count'), [(SEEN - 0.05, 0), (SEEN + 0.05, 1)],
)
def test_landmark_items_at_the_edge(share: float, count: int) -> None:
    """A landmark that is mostly off the sheet has no name on it."""
    west = 541000 - 200 * share
    assert len(items(site=box(west, 260400, west + 200, 260600))) == count


def test_main_landmarks_writes_table(
    tmp_path: Path, config: Path, south_pbf: Path,
) -> None:
    """The landmarks command writes what the file of the settings has."""
    (config / 'landmarks.toml').write_text(
        '[[landmark]]\nname = "South"\nbox = [539500, 250900, 553000, 265200]'
        '\nleast = 1\nshape = "buildings"\n',
        encoding='utf-8',
    )
    arguments = ['--data', str(tmp_path), '--config', str(config)]
    assert main([
        *arguments, 'adopt', 'osm', str(south_pbf), '--date', '2026-12-23',
    ]) == 0
    assert main([*arguments, 'landmarks']) == 0
    table = gpd.read_parquet(tmp_path / 'build' / 'landmarks.parquet')
    assert table['name'].tolist() == ['South']
