"""Tests for the icons: their file, where they are and how they look."""
from pathlib import Path
from typing import Any, Final
from xml.etree.ElementTree import Element

import geopandas as gpd
import pytest
import shapely
from shapely import LineString, Point, Polygon, box
from shapely.geometry.base import BaseGeometry

from cfm import names, street_names, tags
from cfm.cli import main
from cfm.cover import Cover
from cfm.frequency import Frequency
from cfm.icon_marks import (
    GLYPHS,
    RANKS,
    REACH,
    WORDS,
    Icon,
    draw_icons,
    icon_items,
)
from cfm.icons import IconError, IconKind, IconRule, find_icons, load_icons
from cfm.names import LINE_GAP
from cfm.osm import GRID
from cfm.placing import Item, Placed
from cfm.ribbons import Cloth, Ribbon
from cfm.sheet import Sheet

ROOT: Final[Path] = Path(__file__).parents[1]
SHEET: Final[Sheet] = Sheet(
    width=100, height=100, extent=(540000, 260000, 541000, 261000),
    scale=10000, origin=(0, 0),
)  # 1 mm is 10 m
CHURCH: Final[dict[str, str]] = {'amenity': 'place_of_worship'}


def load(*, folder: Path, text: str) -> list[IconRule]:
    """Load a file of icons.

    Parameters
    ----------
    folder : Path
        Where to put it.
    text : str
        Its text.

    Returns
    -------
    list[IconRule]
        What it has.
    """
    path = folder / 'icons.toml'
    path.write_text(text, encoding='utf-8')
    return load_icons(path=path)


def test_load_icons_of_the_map() -> None:
    """The file of the map has every kind, and one church goes first."""
    rules = load_icons(path=ROOT / 'config' / 'icons.toml')
    assert {rule.kind for rule in rules} == set(IconKind)
    assert [rule.osm for rule in rules if rule.first] == [
        ('Catholic Church of Our Lady and the English Martyrs',),
    ]
    schools = [rule for rule in rules if rule.kind is IconKind.SCHOOL]
    assert 'The Galfrid School' in schools[-1].osm


def test_load_icons_fills_in_the_rest(tmp_path: Path) -> None:
    """An icon needs a kind, tags, and names or a part of them."""
    start = '[[icon]]\nkind = "church"\ntags = ["a=b"]\n'
    assert load(
        folder=tmp_path,
        text=f'{start}osm = ["X"]\n{start}part = "Y"\nfirst = true\n',
    ) == [
        IconRule(kind=IconKind.CHURCH, tags=('a=b',), osm=('X',)),
        IconRule(kind=IconKind.CHURCH, tags=('a=b',), part='Y', first=True),
    ]


@pytest.mark.parametrize(
    ('text', 'problem'),
    [
        ('icon = 1', 'icon is not a list of [[icon]] tables'),
        ('[other]', 'unknown other'),
        ('[[icon]]\ntags = ["a=b"]', 'icon 1 kind is not one of hospital'),
        ('[[icon]]\nkind = "pub"\ntags = ["a=b"]', 'icon 1 kind is not one'),
        ('[[icon]]\nkind = "church"', 'icon 1 tags is not a list of key=val'),
        (
            '[[icon]]\nkind = "church"\ntags = ["a"]',
            'icon 1 tags is not a list of key=value',
        ),
        (
            '[[icon]]\nkind = "church"\ntags = ["a=b"]\nosm = "X"',
            'icon 1 osm is not a list of names',
        ),
        (
            '[[icon]]\nkind = "church"\ntags = ["a=b"]\npart = ""',
            'icon 1 part is not a text',
        ),
        (
            '[[icon]]\nkind = "church"\ntags = ["a=b"]\nfirst = 1',
            'icon 1 first is not true or false',
        ),
        (
            '[[icon]]\nkind = "church"\ntags = ["a=b"]\nsize = 3',
            'unknown icon 1 size',
        ),
        (
            '[[icon]]\nkind = "church"\ntags = ["a=b"]',
            'icon 1 needs either osm or part',
        ),
        (
            '[[icon]]\nkind = "church"\ntags = ["a=b"]\nosm = ["X"]\n'
            'part = "Y"',
            'icon 1 needs either osm or part',
        ),
    ],
)
def test_load_icons_problem(tmp_path: Path, text: str, problem: str) -> None:
    """A mistake in the file is named."""
    with pytest.raises(IconError) as error:
        load(folder=tmp_path, text=text)
    assert problem in str(error.value)


def features(
    *rows: tuple[str, dict[str, str], BaseGeometry],
) -> gpd.GeoDataFrame:
    """List some features of OpenStreetMap.

    Parameters
    ----------
    *rows : tuple[str, dict[str, str], BaseGeometry]
        Name, other tags and geometry of each.

    Returns
    -------
    gpd.GeoDataFrame
        The features.
    """
    return gpd.GeoDataFrame(
        {'tags': [{'name': name} | tags for name, tags, _ in rows]},
        geometry=[shape for *_, shape in rows],
        crs=GRID,
    )


def rule(**values: Any) -> IconRule:
    """Make a rule for churches.

    Parameters
    ----------
    **values : Any
        What it has but for its kind and its tags.

    Returns
    -------
    IconRule
        The rule.
    """
    return IconRule(
        kind=IconKind.CHURCH, tags=('amenity=place_of_worship',), **values,
    )


def test_find_icons_with_a_tag() -> None:
    """Only the features with one of the tags count, areas and points."""
    table, problems = find_icons(
        rules=[rule(osm=('Y', 'X'), first=True)],
        named=features(
            ('X', {'highway': 'bus_stop'}, Point(9, 9)),
            ('X', CHURCH, box(0, 0, 10, 20)),
            ('Y', CHURCH, Point(500, 500)),
            ('Z', CHURCH, Point(1, 1)),
        ),
    )
    assert not problems
    assert table['kind'].tolist() == ['church', 'church']
    assert table['name'].tolist() == ['Y', 'X']
    assert table['first'].tolist() == [True, True]
    assert table.geometry.tolist() == [Point(500, 500), Point(5, 10)]


def test_find_icons_of_one_name() -> None:
    """The far ones of a name each count, and those side by side are one."""
    table, _ = find_icons(
        rules=[rule(osm=('X',))],
        named=features(
            ('X', CHURCH, Point(20, 0)),
            ('X', CHURCH, box(0, 0, 10, 10)),
            ('X', CHURCH, Point(900, 0)),
        ),
    )
    assert table.geometry.tolist() == [Point(5, 5), Point(900, 0)]


def test_find_icons_by_a_part_of_the_name() -> None:
    """A part of a name finds every feature that has it."""
    table, _ = find_icons(
        rules=[rule(part='Primary')],
        named=features(
            ('Oak Primary School', CHURCH, Point(0, 0)),
            ('Elm Primary', CHURCH, Point(5, 0)),
            ('Oak College', CHURCH, Point(900, 0)),
        ),
    )
    assert table['name'].tolist() == ['Elm Primary', 'Oak Primary School']


def test_find_icons_in_a_bent_area() -> None:
    """The point is in the ground, even if its middle is not."""
    bent = box(0, 0, 100, 100) - box(10, 10, 100, 100)
    table, _ = find_icons(
        rules=[rule(osm=('X',))], named=features(('X', CHURCH, bent)),
    )
    assert table.geometry[0].within(bent)


def test_find_icons_names_what_is_missing() -> None:
    """Each name and part that no feature has is in one problem."""
    table, problems = find_icons(
        rules=[rule(osm=('X', 'Y')), rule(part='Primary')],
        named=features(('X', CHURCH, Point(0, 0))),
    )
    assert table['name'].tolist() == ['X']
    assert problems == [
        'icons not in the extract: church "Y", church "Primary"',
    ]


def cloth_of(*lines: LineString) -> Cloth:
    """Make the lines of a drawing.

    Parameters
    ----------
    *lines : LineString
        The lines in mm.

    Returns
    -------
    Cloth
        The lines, 3 mm wide.
    """
    return Cloth(ribbons=tuple(
        Ribbon(
            tips=(((number, 'A'), 0), ((number, 'A'), 1)),
            kind=Frequency.REGULAR, routes=('A:1',), width=3, line=line,
        )
        for number, line in enumerate(lines)
    ), outlines={}, labels={}, tight=())


def items(
    *lines: LineString, at: Point = Point(540500, 260500), first: bool = False,
    railway: LineString | None = None, wide: bool = False,
    kind: str = 'church',
) -> list[Item[Icon]]:
    """Find where an icon can go.

    Parameters
    ----------
    *lines : LineString
        The lines of the map in mm.
    at : Point
        Where it is, in metres.
    first : bool
        Whether it goes before the tags.
    railway : LineString | None
        The railway in metres.
    wide : bool
        Whether it is for an inset.
    kind : str
        Its kind.

    Returns
    -------
    list[Item[Icon]]
        The icon, if it is on the sheet.
    """
    cloth = cloth_of(*lines)
    return icon_items(
        sheet=SHEET,
        cloth=cloth,
        icons=gpd.GeoDataFrame(
            {'kind': [kind], 'name': ['X'], 'first': [first]},
            geometry=[at], crs=GRID,
        ),
        cover=Cover(
            sheet=SHEET, cloth=cloth, marks=[],
            railway=[railway] if railway else [],
        ),
        size=3,
        reach=REACH[wide],
    )


def best(*, item: Item[Icon]) -> Polygon:
    """Find the cheapest position of an icon.

    Parameters
    ----------
    item : Item[Icon]
        The icon.

    Returns
    -------
    Polygon
        Its place in mm.
    """
    return shapely.box(*item.rects[int(item.costs.argmin())][0].tolist())


def test_icon_items_on_the_spot() -> None:
    """With nothing in the way an icon is right where it should be."""
    item, = items()
    assert item.thing == Icon('X', IconKind.CHURCH)
    assert best(item=item).equals_exact(box(48.5, 48.5, 51.5, 51.5), 1e-6)


def test_icon_items_are_near() -> None:
    """No position is far off, and in an inset they can be further."""
    far = [
        max(
            shapely.box(*rects[0].tolist()).centroid.distance(Point(50, 50))
            for rects in items(wide=wide)[0].rects
        )
        for wide in (False, True)
    ]
    assert far[0] < REACH[False] + 0.01 < far[1] < REACH[True] + 0.01


def test_icon_items_off_the_lines_and_the_railway() -> None:
    """An icon does not go over a line or the railway if there is room."""
    line = LineString([(0, 50), (100, 50)])
    assert best(item=items(line)[0]).distance(line) >= LINE_GAP
    track = LineString([(540000, 260500), (541000, 260500)])
    assert not best(item=items(railway=track)[0]).intersects(line)


def test_icon_items_order() -> None:
    """Icons go after the tags and the villages, but for one that is first."""
    (school,), (church,), (early,) = (
        items(kind='school'), items(), items(first=True),
    )
    assert early.rank < 1 < 3 < church.rank < school.rank
    assert early.limit > church.limit
    assert early.must and not church.must
    others = (tags.MUST, tags.NORMAL, tags.CHEAP, names.UNDOTTED)
    last = max(*(rank for rank, _ in others), street_names.RANKS[1] + 1)
    assert set(RANKS) == set(IconKind) and min(RANKS.values()) > last


def test_icon_items_off_the_sheet() -> None:
    """An icon that is off the sheet is left out."""
    assert not items(at=Point(542000, 260500))


def test_draw_icons() -> None:
    """An icon is its glyph at its size, with its name to read out."""
    item, = items()
    root = Element('svg')
    draw_icons(
        parent=root,
        placed=[Placed(item, int(item.costs.argmin()))],
    )
    group, = root
    glyph, = group
    assert group.get('id') == 'icons'
    assert glyph.get('d') == GLYPHS[IconKind.CHURCH]
    assert glyph.get('transform') == 'translate(48.5 48.5) scale(0.3)'
    assert glyph.findtext('title') == 'X, church'


def test_every_kind_can_be_drawn() -> None:
    """Every kind has a glyph and words for the key."""
    assert set(GLYPHS) == set(WORDS) == set(IconKind)


def test_page_has_the_key() -> None:
    """The key of the web page has the glyphs and the words of the map."""
    page = (ROOT / 'site' / 'index.html').read_text(encoding='utf-8')
    for kind, words in WORDS.items():
        row, = (
            line for line in page.splitlines() if f'd="{GLYPHS[kind]}"' in line
        )
        assert row.endswith(f'</svg>{words.capitalize()}</li>')


def test_main_landmarks_writes_the_icons(
    tmp_path: Path, config: Path, south_pbf: Path,
) -> None:
    """The landmarks command writes the icons, of points and of areas."""
    (config / 'icons.toml').write_text(
        '[[icon]]\nkind = "library"\ntags = ["amenity=parking"]\n'
        'part = "Car Park"\n'
        '[[icon]]\nkind = "shop"\ntags = ["railway=station"]\npart = "a"\n',
        encoding='utf-8',
    )
    arguments = ['--data', str(tmp_path), '--config', str(config)]
    assert main([
        *arguments, 'adopt', 'osm', str(south_pbf), '--date', '2026-12-23',
    ]) == 0
    assert main([*arguments, 'landmarks']) == 0
    table = gpd.read_parquet(tmp_path / 'build' / 'icons.parquet')
    assert set(table['kind']) == {'library', 'shop'}
    assert set(table.geometry.geom_type) == {'Point'}
