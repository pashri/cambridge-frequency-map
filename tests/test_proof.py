"""Tests for the proof sheet."""
import re
from collections.abc import Mapping
from dataclasses import replace
from datetime import date
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Final
from xml.etree.ElementTree import Element, parse

import geopandas as gpd
import pandas as pd
import pytest
from shapely import LineString, Point, box

from cfm.basemap import build_base, find_places
from cfm.drawing import Tables
from cfm.osm import GRID, Extract
from cfm.paths import Fitter, Pattern, check_table, path_tables
from cfm.patterns import build_patterns
from cfm.picture import MARGIN, NUMBER_SIZE
from cfm.proof import draw_pattern, proof_entries, street_list, write_proof
from cfm.relations import Check, Verdict
from cfm.settings import Box, Settings
from cfm.streets import Graph
from cfm.timetable import Timetable, load_shapes

MONDAY: Final[date] = date(2027, 1, 4)
SCALE: Final[int] = 25_000
U1_LEG: Final[tuple[str, str]] = ('0500CCITY417', '0500CCITY419')
UNCHECKED: Final[Check] = Check(
    verdict=Verdict.UNCHECKED, relation_id=None, agreement=None, strays=(),
)
CORNER: Final[tuple[int, int]] = (545_200, 258_200)  # metres
GROUND: Final[Box] = (543_000, 257_000, 547_000, 260_000)


class Page(HTMLParser):
    """The tags and the text of a page.

    Attributes
    ----------
    tags : list[tuple[str, dict[str, str | None]]]
        Name and attributes of each tag, in order.
    text : str
        Everything between tags, unescaped.
    """

    def __init__(self) -> None:
        super().__init__()
        self.tags: list[tuple[str, dict[str, str | None]]] = []
        self.text = ''

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]],
    ) -> None:
        """Keep a tag.

        Parameters
        ----------
        tag : str
            Its name.
        attrs : list[tuple[str, str | None]]
            Its attributes.
        """
        self.tags.append((tag, dict(attrs)))

    def handle_data(self, data: str) -> None:
        """Keep some text.

        Parameters
        ----------
        data : str
            The text.
        """
        self.text += data

    def all(self, *, tag: str) -> list[dict[str, str | None]]:
        """Find the tags of one name.

        Parameters
        ----------
        tag : str
            The name.

        Returns
        -------
        list[dict[str, str | None]]
            Their attributes.
        """
        return [attrs for name, attrs in self.tags if name == tag]


def read_page(*, folder: Path) -> Page:
    """Read the page of a proof folder.

    Parameters
    ----------
    folder : Path
        The folder.

    Returns
    -------
    Page
        The page.
    """
    page = Page()
    page.feed((folder / 'index.html').read_text(encoding='utf-8'))
    return page


def pattern_of(*, tables: Tables, operator: str, route: str) -> str:
    """Return the first pattern of a route.

    Parameters
    ----------
    tables : Tables
        The tables.
    operator : str
        Operator code.
    route : str
        Route number.

    Returns
    -------
    str
        Its id.
    """
    table = tables.patterns
    rows = table['operator'].eq(operator) & table['route'].eq(route)
    return str(table.loc[rows, 'pattern_id'].iloc[0])


@pytest.fixture(scope='module')
def patterns(timetable: Timetable) -> pd.DataFrame:
    """Return the patterns of the timetable piece.

    Parameters
    ----------
    timetable : Timetable
        The piece.

    Returns
    -------
    pd.DataFrame
        The patterns.
    """
    return build_patterns(timetable=timetable, monday=MONDAY)


@pytest.fixture(scope='module')
def fitter(
    centre_graph: Graph,
    timetable: Timetable,
    patterns: pd.DataFrame,
    buses_zip: Path,
    map_settings: Settings,
) -> Fitter:
    """Return a fitter for the city centre.

    Parameters
    ----------
    centre_graph : Graph
        The streets.
    timetable : Timetable
        Has the stops.
    patterns : pd.DataFrame
        The stop patterns.
    buses_zip : Path
        Has their shapes.
    map_settings : Settings
        The settings.

    Returns
    -------
    Fitter
        The fitter.
    """
    return Fitter(
        graph=centre_graph,
        stops=timetable.stops,
        shapes=load_shapes(
            path=buses_zip, shape_ids=set(patterns['shape_id']),
        ),
        overrides=[],
        settings=replace(
            map_settings,
            sheet=replace(map_settings.sheet, extent=centre_graph.area),
        ),
    )


@pytest.fixture(scope='module')
def tables(
    fitter: Fitter,
    timetable: Timetable,
    patterns: pd.DataFrame,
    centre_extract: Extract,
    map_settings: Settings,
) -> Tables:
    """Return the tables of the city centre.

    Every pattern of SCCM:1 is made to disagree with OpenStreetMap, with its
    second and third edges off the relation.

    Parameters
    ----------
    fitter : Fitter
        Fits the patterns.
    timetable : Timetable
        Has the stops.
    patterns : pd.DataFrame
        The stop patterns.
    centre_extract : Extract
        Has the base map.
    map_settings : Settings
        The settings.

    Returns
    -------
    Tables
        The tables.
    """
    area = fitter.graph.area
    rows = patterns.assign(stops=patterns['stops'].map(tuple))
    paths = [
        fitter.fit(pattern=Pattern(*row))
        for row in rows[list(Pattern._fields)].itertuples(
            index=False, name=None,
        )
    ]
    steps, calls = path_tables(paths=paths, graph=fitter.graph)
    keys = zip(patterns['pattern_id'], patterns['operator'], patterns['route'])
    checks = [
        Check(
            verdict=Verdict.DISAGREES,
            relation_id=7,
            agreement=0.61,
            strays=tuple(
                steps.loc[steps['pattern_id'].eq(name), 'edge_id'][1:3],
            ),
        )
        if (operator, route) == ('SCCM', '1')
        else UNCHECKED
        for name, operator, route in keys
    ]
    return Tables(
        base=build_base(
            extract=centre_extract,
            box=area,
            scale=SCALE,
            settings=map_settings.base,
        ),
        places=find_places(
            extract=centre_extract, box=area, settings=map_settings.base,
        ),
        streets=fitter.graph.edges,
        stops=timetable.stops,
        patterns=patterns,
        week={
            'monday': MONDAY.isoformat(),
            'feed_version': '1',
            'extract_time': '2026-12-22T21:20:00Z',
        },
        steps=steps,
        calls=calls,
        checks=check_table(paths=paths, checks=checks),
    )


@pytest.fixture
def small() -> Tables:
    """Return one guessed route on two streets, east and then north.

    Returns
    -------
    Tables
        The tables. The path starts and ends part-way along its streets.
        Its third stop is beyond the graph, and its names hold markup.
    """
    east, north = CORNER
    return Tables(
        base=gpd.GeoDataFrame(
            {'layer': ['built']}, geometry=[box(*GROUND)], crs=GRID,
        ),
        places=gpd.GeoDataFrame(
            {'kind': [], 'name': []}, geometry=[], crs=GRID,
        ),
        streets=gpd.GeoDataFrame(
            {
                'edge_id': ['1', '2'],
                'kind': ['tertiary', 'bus_guideway'],
                'name': ['Mill <Road>', ''],
            },
            geometry=[
                LineString([(east - 1000, north), (east, north)]),
                LineString([(east, north + 1000), (east, north)]),
            ],
            crs=GRID,
        ),
        stops=gpd.GeoDataFrame(
            {
                'stop_id': ['A', 'B', 'FAR'],
                'name': ['Arms & <Legs>', 'Bridge', 'London'],
            },
            geometry=[
                Point(east - 900, north + 5),
                Point(east, north + 500),
                Point(530_000, 180_000),
            ],
            crs=GRID,
        ),
        patterns=pd.DataFrame({
            'pattern_id': ['p'],
            'operator': ['WHIP'],
            'route': ['X<1>'],
            'coach': [False],
            'direction': ['0'],
            'stops': [['A', 'B', 'FAR']],
            'monday': [3],
            **dict.fromkeys(
                (
                    'tuesday', 'wednesday', 'thursday', 'friday',
                    'saturday', 'sunday',
                ),
                [0],
            ),
        }),
        week={
            'monday': MONDAY.isoformat(),
            'feed_version': '1',
            'extract_time': '2026-12-22T21:20:00Z',
        },
        steps=pd.DataFrame(
            [
                ('p', 0, 0, 0, '1', True),
                ('p', 0, 0, 1, '2', False),
                ('p', 0, 1, 0, '2', False),
            ],
            columns=['pattern_id', 'run', 'leg', 'seq', 'edge_id', 'forward'],
        ),
        calls=pd.DataFrame({
            'pattern_id': 'p',
            'run': 0,
            'seq': [0, 1, 2],
            'stop_id': ['A', 'B', 'FAR'],
            'edge_id': ['1', '2', '2'],
            'forward': [True, False, False],
            'offset': [100.0, 500.0, 1000.0],
            'gateway': [False, False, True],
        }),
        checks=pd.DataFrame({
            'pattern_id': ['p'],
            'source': ['streets'],
            'via': [False],
            'shape_gap': [float('nan')],
            'off_shape': [float('nan')],
            'relation_id': pd.Series([pd.NA], dtype='Int64'),
            'agreement': [float('nan')],
            'verdict': ['unchecked'],
            'strays': [()],
            'problems': [()],
        }),
    )


def with_check(*, tables: Tables, **values: Any) -> Tables:
    """Change the check of the only pattern.

    Parameters
    ----------
    tables : Tables
        The tables.
    **values : Any
        Value by column.

    Returns
    -------
    Tables
        The tables with the new check.
    """
    checks = tables.checks.assign(
        **{name: [value] for name, value in values.items()},
    )
    return replace(tables, checks=checks)


def with_patterns(
    *,
    tables: Tables,
    trips: Mapping[str, int],
    directions: Mapping[str, str] | None = None,
    steps: Mapping[str, pd.DataFrame] | None = None,
    checks: Mapping[str, Mapping[str, Any]] | None = None,
) -> Tables:
    """Turn the only pattern into several.

    Parameters
    ----------
    tables : Tables
        The tables.
    trips : Mapping[str, int]
        Trips on Monday, by name of the new pattern.
    directions : Mapping[str, str] | None
        Directions that differ from the original's, by name.
    steps : Mapping[str, pd.DataFrame] | None
        Steps that differ from the original's, by name.
    checks : Mapping[str, Mapping[str, Any]] | None
        Values of the check that differ from the original's, by name.

    Returns
    -------
    Tables
        The tables with the new patterns.
    """
    directions, steps, checks = directions or {}, steps or {}, checks or {}
    return replace(
        tables,
        patterns=pd.concat([
            tables.patterns.assign(
                pattern_id=name,
                monday=count,
                direction=directions.get(name, '0'),
            )
            for name, count in trips.items()
        ]),
        steps=pd.concat([
            steps.get(name, tables.steps).assign(pattern_id=name)
            for name in trips
        ]),
        calls=pd.concat([
            tables.calls.assign(pattern_id=name) for name in trips
        ]),
        checks=pd.concat([
            with_check(tables=tables, **checks.get(name, {})).checks.assign(
                pattern_id=name,
            )
            for name in trips
        ]),
    )


def page_text(*, folder: Path) -> str:
    """Read the text of a page, with single spaces.

    Parameters
    ----------
    folder : Path
        The proof folder.

    Returns
    -------
    str
        The text.
    """
    return ' '.join(read_page(folder=folder).text.split())


def shown_numbers(*, root: Element) -> list[str | None]:
    """List the stop numbers on a drawing.

    Parameters
    ----------
    root : Element
        The drawing.

    Returns
    -------
    list[str | None]
        The numbers, in order.
    """
    return [
        text.text for text in root.iterfind('.//g[@class="numbers"]/text')
    ]


def test_proof_entries(tables: Tables) -> None:
    """Guessed and disputed routes are listed, and good ones are not."""
    entries = proof_entries(tables=tables)
    keys = [(entry.operator, entry.route) for entry in entries]
    for key in (
        ('WHIP', 'U1'), ('A2BR', '75'), ('FLIX', 'UK066'), ('SCCM', '1'),
    ):
        assert key in keys
    assert ('SCCM', '8') not in keys
    order = [(entry.coach, entry.operator, entry.route) for entry in entries]
    assert order == sorted(order) and entries[-1].coach


def test_proof_entries_reasons(tables: Tables) -> None:
    """Each pattern has its reasons, with long distances in kilometres."""
    reasons = {
        (entry.operator, entry.route): list(entry.reasons.values())
        for entry in proof_entries(tables=tables)
    }
    assert set(reasons['WHIP', 'U1']) == {('no shape in the feed',)}
    assert any(
        'shape rejected: a stop is 3.0 km from the shape' in each
        for each in reasons['A2BR', '75']
    )
    assert all(
        each.count('disagrees with the route in OpenStreetMap') == 1
        for each in reasons['SCCM', '1']
    )


def test_proof_entries_only_doubtful_patterns(tables: Tables) -> None:
    """A route's patterns that follow a good shape are left out."""
    entry = next(
        entry
        for entry in proof_entries(tables=tables)
        if (entry.operator, entry.route) == ('A2BR', '75')
    )
    checks = tables.checks.set_index('pattern_id')
    assert {checks.at[name, 'source'] for name in entry.patterns} == {
        'streets',
    }


def test_proof_entries_unused_override(small: Tables) -> None:
    """An override that cannot be used is among the reasons."""
    problem = 'override WHIP:X<1> from A to B: no street near (1, 2)'
    small = with_check(tables=small, source='shape', problems=(problem,))
    (entry,) = proof_entries(tables=small)
    assert entry.reasons == {'p': (problem,)}


def test_proof_entries_via_in_use(small: Tables) -> None:
    """A route with an override in use is listed when all else is fine."""
    small = with_check(tables=small, source='shape', via=True)
    (entry,) = proof_entries(tables=small)
    assert entry.patterns == ('p',)
    assert entry.reasons == {'p': ('uses a via point from overrides.toml',)}


def test_draw_pattern_crops_to_path(small: Tables) -> None:
    """The picture is the path and 500 m around it, at the scale."""
    root = draw_pattern(
        pattern_id='p', tables=small, extent=GROUND, scale=SCALE,
    )
    # 900 m by 1000 m of path
    assert root.get('width') == f'{1900 / 25 + 2 * MARGIN:g}mm'
    assert root.get('height') == f'{2000 / 25 + 2 * MARGIN:g}mm'


def test_draw_pattern_stays_within_extent(small: Tables) -> None:
    """The picture ends where the map does."""
    east, north = CORNER
    extent = (east - 500, north - 100, east + 100, north + 300)
    root = draw_pattern(
        pattern_id='p', tables=small, extent=extent, scale=SCALE,
    )
    assert root.get('width') == f'{600 / 25 + 2 * MARGIN:g}mm'
    assert root.get('height') == f'{400 / 25 + 2 * MARGIN:g}mm'
    assert shown_numbers(root=root) == []


def test_draw_pattern_clips_base(small: Tables) -> None:
    """Everything that can run past the frame is cut there."""
    root = draw_pattern(
        pattern_id='p', tables=small, extent=GROUND, scale=SCALE,
    )
    clip = root.find('.//clipPath')
    assert clip is not None
    cut = f'g[@clip-path="url(#{clip.get("id")})"]'
    assert root.find(f'{cut}/g[@id="built"]') is not None
    assert root.find(f'{cut}/path[@class="path"]') is not None


def test_draw_pattern_arrows_point_along_travel(small: Tables) -> None:
    """Arrows lie left of the path, every 20 mm, pointing the way it goes."""
    root = draw_pattern(
        pattern_id='p', tables=small, extent=GROUND, scale=SCALE,
    )
    turns = [
        re.findall(r'-?[\d.]+', arrow.get('transform', ''))
        for arrow in root.iterfind('.//g[@class="arrows"]/path')
    ]
    # East for 36 mm, then up the page for 40 mm.
    assert [float(turn[2]) for turn in turns] == [0, 0, -90, -90]
    corner = (MARGIN + 20 + 36, MARGIN + 20 + 40)
    assert float(turns[1][0]) - float(turns[0][0]) == pytest.approx(20)
    assert float(turns[0][1]) < corner[1]
    assert float(turns[2][0]) < corner[0]


def test_draw_pattern_marks_strays(tables: Tables) -> None:
    """Edges off the relation are a second path, over the first."""
    root = draw_pattern(
        pattern_id=pattern_of(tables=tables, operator='SCCM', route='1'),
        tables=tables,
        extent=tables.base.total_bounds,
        scale=SCALE,
    )
    drawn = [
        (path.get('class'), path.get('stroke'), path.get('stroke-width'))
        for path in root.iterfind('g/path[@class]')
    ]
    assert drawn == [
        ('path', '#C2316B', '1'), ('stray', '#1467B8', '1'),
    ]


def test_draw_pattern_no_strays(small: Tables) -> None:
    """A path with nothing off a relation is one colour."""
    root = draw_pattern(
        pattern_id='p', tables=small, extent=GROUND, scale=SCALE,
    )
    assert [path.get('class') for path in root.iterfind('g/path[@class]')] == [
        'path',
    ]


def test_draw_pattern_numbers_stops(tables: Tables) -> None:
    """Stops in the picture have the numbers of the pattern's calls."""
    name = pattern_of(tables=tables, operator='WHIP', route='U1')
    extent = tables.base.total_bounds
    root = draw_pattern(
        pattern_id=name, tables=tables, extent=extent, scale=SCALE,
    )
    calls = tables.calls[tables.calls['pattern_id'].eq(name)]
    places = tables.stops.set_index('stop_id').geometry
    inside = [
        str(number)
        for number, stop in enumerate(calls['stop_id'], start=1)
        if box(*extent).covers(places[stop])
    ]
    assert len(inside) > 2
    assert shown_numbers(root=root) == inside


def test_draw_pattern_numbers_apart(small: Tables) -> None:
    """Numbers of stops at one place do not cover each other."""
    stops = small.stops.set_geometry(
        [small.stops.geometry.iloc[0]] * 2 + [small.stops.geometry.iloc[2]],
    )
    root = draw_pattern(
        pattern_id='p',
        tables=replace(small, stops=stops),
        extent=GROUND,
        scale=SCALE,
    )
    first, second = (
        Point(float(text.get('x', '')), float(text.get('y', '')))
        for text in root.iterfind('.//g[@class="numbers"]/text')
    )
    assert first.distance(second) > NUMBER_SIZE / 2


def test_draw_pattern_grid(small: Tables) -> None:
    """Each kilometre line has its easting or northing at the edge."""
    root = draw_pattern(
        pattern_id='p', tables=small, extent=GROUND, scale=SCALE,
    )
    labels = [
        text.text for text in root.iterfind('.//g[@class="grid"]/text')
    ]
    assert labels[::2] == ['544000', '545000', '258000', '259000']
    assert labels[1::2] == labels[::2]


def test_street_list_u1(tables: Tables) -> None:
    """The bus turns from Silver Street into Trumpington Street."""
    name = pattern_of(tables=tables, operator='WHIP', route='U1')
    calls = tables.calls[tables.calls['pattern_id'].eq(name)]
    leg = calls['stop_id'].tolist().index(U1_LEG[0])
    assert calls['stop_id'].iloc[leg + 1] == U1_LEG[1]
    steps = tables.steps
    streets = street_list(
        leg=steps[steps['pattern_id'].eq(name) & steps['leg'].eq(leg)],
        streets=tables.streets,
    )
    assert streets == ['Silver Street', 'Trumpington Street']


def test_street_list_unnamed_and_doubling_back(small: Tables) -> None:
    """A street is listed again when the bus comes back to it."""
    leg = pd.DataFrame({'edge_id': ['1', '1', '2', '1']})
    assert street_list(leg=leg, streets=small.streets) == [
        'Mill <Road>', 'bus guideway', 'Mill <Road>',
    ]


def test_write_proof_page(tmp_path: Path, tables: Tables) -> None:
    """The page has a section per route, and pictures with a size."""
    count = write_proof(
        tables=tables, extent=tables.base.total_bounds, folder=tmp_path,
    )
    page = read_page(folder=tmp_path)
    assert len(page.all(tag='h1')) == 1
    sections = [
        section['id'] for section in page.all(tag='section')
        if 'id' in section
    ]
    assert len(sections) == count == len(proof_entries(tables=tables))
    links = [link['href'] for link in page.all(tag='a')]
    assert {f'#{name}' for name in sections} <= set(links)
    images = page.all(tag='img')
    assert len(images) >= count
    for image in images:
        assert image['alt']
        root = parse(tmp_path / str(image['src'])).getroot()
        for side in ('width', 'height'):
            millimetres = float(root.get(side, '').removesuffix('mm'))
            assert int(str(image[side])) == pytest.approx(
                millimetres * 96 / 25.4, abs=0.51,
            )
    assert {image['src'] for image in images} == {
        path.name for path in tmp_path.glob('*.svg')
    }
    assert set(U1_LEG) <= set(re.findall(r'\w+', page.text))
    assert '[[via]]' in page.text
    assert (tmp_path / 'proof.css').is_file()


def test_write_proof_only_tables_scroll(
    tmp_path: Path, small: Tables,
) -> None:
    """Maps shrink to the page, and only the table has a scroll box."""
    write_proof(tables=small, extent=GROUND, folder=tmp_path)
    boxes = read_page(folder=tmp_path).all(tag='div')
    assert [each.get('class') for each in boxes] == ['scroll']
    css = (tmp_path / 'proof.css').read_text(encoding='utf-8')
    rule = re.search(r'\nimg \{(.*?)\}', css, re.DOTALL)
    assert rule is not None
    assert 'max-width: 100%;' in rule[1] and 'height: auto;' in rule[1]


def test_write_proof_escapes_names(tmp_path: Path, small: Tables) -> None:
    """Names with markup in them are text."""
    write_proof(tables=small, extent=GROUND, folder=tmp_path)
    page = read_page(folder=tmp_path)
    for name in ('Arms & <Legs>', 'Mill <Road>', 'X<1>'):
        assert name in page.text
    assert not page.all(tag='legs') and not page.all(tag='road')


def test_write_proof_table_matches_numbers(
    tmp_path: Path, small: Tables,
) -> None:
    """Each leg has a row with its stops, even those off the map."""
    write_proof(tables=small, extent=GROUND, folder=tmp_path)
    text = ' '.join(read_page(folder=tmp_path).text.split())
    assert '1 to 2 Arms & <Legs> A Bridge B Mill <Road>, bus guideway' in text
    assert '2 to 3 Bridge B London FAR bus guideway' in text


@pytest.mark.parametrize('used', [True, False])
def test_write_proof_says_via_is_used(
    tmp_path: Path, small: Tables, used: bool,
) -> None:
    """The caption tells when an override moved the path."""
    small = with_check(tables=small, via=used)
    write_proof(tables=small, extent=GROUND, folder=tmp_path)
    text = read_page(folder=tmp_path).text
    assert ('Uses a via point' in text) == used


def test_write_proof_figures(tmp_path: Path, small: Tables) -> None:
    """A direction has its commonest pattern and any with new streets."""
    several = with_patterns(
        tables=small,
        trips={'rare': 1, 'common': 9, 'short': 5, 'back': 2},
        directions={'back': '1'},
        steps=dict.fromkeys(
            ('common', 'short', 'back'), small.steps.iloc[:1],
        ),
    )
    write_proof(tables=several, extent=GROUND, folder=tmp_path)
    captions = re.findall(
        r'(\d+) trips? a week', read_page(folder=tmp_path).text,
    )
    assert captions == ['9', '2', '1']


def test_write_proof_draws_every_via(tmp_path: Path, small: Tables) -> None:
    """Each pattern with an override is drawn, on streets shown or not."""
    several = with_patterns(
        tables=small,
        trips={'common': 9, 'fixed': 5, 'plain': 2},
        checks={'fixed': {'via': True}},
    )
    write_proof(tables=several, extent=GROUND, folder=tmp_path)
    page = read_page(folder=tmp_path)
    captions = re.findall(r'(\d+) trips? a week', page.text)
    assert captions == ['9', '5']


def test_write_proof_route_off_the_map(
    tmp_path: Path, small: Tables,
) -> None:
    """A route with nothing to draw still gives its reasons."""
    assert write_proof(
        tables=small, extent=(0, 0, 10, 10), folder=tmp_path,
    ) == 1
    text = page_text(folder=tmp_path)
    assert '0 of 1 stopping pattern shown.' in text
    assert '1 has no part on the map: no shape in the feed.' in text
    assert not read_page(folder=tmp_path).all(tag='img')


def test_write_proof_removes_old_pages(
    tmp_path: Path, small: Tables,
) -> None:
    """Pictures of an earlier run are gone, and other files stay."""
    for name in ('OLD-1-1.svg', 'notes.txt'):
        (tmp_path / name).write_text('old', encoding='utf-8')
    write_proof(tables=small, extent=GROUND, folder=tmp_path)
    assert not (tmp_path / 'OLD-1-1.svg').exists()
    assert (tmp_path / 'notes.txt').exists()


def test_write_proof_same_bytes_twice(
    tmp_path: Path, tables: Tables,
) -> None:
    """The same tables give the same files."""
    runs = []
    for name in ('first', 'second'):
        write_proof(
            tables=tables,
            extent=tables.base.total_bounds,
            folder=tmp_path / name,
        )
        runs.append({
            path.name: path.read_bytes()
            for path in (tmp_path / name).iterdir()
        })
    assert runs[0] == runs[1]


def test_write_proof_nothing_to_check(tmp_path: Path, small: Tables) -> None:
    """With no doubtful route the page says so."""
    small = with_check(tables=small, source='shape')
    assert write_proof(tables=small, extent=GROUND, folder=tmp_path) == 0
    assert 'Nothing to check' in read_page(folder=tmp_path).text


def test_write_proof_covered_part_off_the_map(
    tmp_path: Path, small: Tables,
) -> None:
    """A path whose edge is on the map only where unused is not drawn."""
    east, north = CORNER
    extent = (east - 1000, north - 50, east - 950, north + 50)
    write_proof(tables=small, extent=extent, folder=tmp_path)
    assert not read_page(folder=tmp_path).all(tag='img')


def test_write_proof_keeps_old_pages_on_error(
    tmp_path: Path, small: Tables,
) -> None:
    """Pictures of an earlier run stay when a new one cannot be drawn."""
    old = tmp_path / 'OLD-1-1.svg'
    old.write_text('old', encoding='utf-8')
    broken = replace(small, base=small.base.drop(columns='layer'))
    with pytest.raises(KeyError):
        write_proof(tables=broken, extent=GROUND, folder=tmp_path)
    assert [path.name for path in tmp_path.iterdir()] == [old.name]


@pytest.mark.parametrize(
    ('agreement', 'strays', 'share'),
    [(0.724, ('1',), '72%'), (0.997, ('1',), '99%'), (1.0, (), '100%')],
)
def test_write_proof_share_on_relation(
    tmp_path: Path,
    small: Tables,
    agreement: float,
    strays: tuple[str, ...],
    share: str,
) -> None:
    """The share is of the path on the map, and full only without strays."""
    small = with_check(
        tables=small, relation_id=7, agreement=agreement, strays=strays,
    )
    write_proof(tables=small, extent=GROUND, folder=tmp_path)
    text = page_text(folder=tmp_path)
    assert (
        f'{share} of the path on this map is on OpenStreetMap relation 7.'
        in text
    )
    assert 'Not compared' not in text


def test_write_proof_says_not_compared(tmp_path: Path, small: Tables) -> None:
    """A path without a relation is not taken for one that agrees."""
    write_proof(tables=small, extent=GROUND, folder=tmp_path)
    assert 'Not compared with OpenStreetMap.' in page_text(folder=tmp_path)


@pytest.mark.parametrize(
    ('stops', 'heading', 'note'),
    [
        (['A', 'B', 'FAR'], 'Arms & <Legs> to London', None),
        (['FAR', 'A', 'B', 'FAR'], 'London to London', 'from Arms & <Legs>'),
        (['A', 'B', 'FAR', 'B'], 'Arms & <Legs> to Bridge', 'to London'),
        (
            ['B', 'A', 'B', 'FAR', 'A'],
            'Bridge to Arms & <Legs>',
            'from Arms & <Legs> to London',
        ),
    ],
)
def test_write_proof_names_whole_pattern(
    tmp_path: Path,
    small: Tables,
    stops: list[str],
    heading: str,
    note: str | None,
) -> None:
    """The heading has the pattern's ends, and a note has the path's."""
    small = replace(small, patterns=small.patterns.assign(
        stops=pd.Series([stops], dtype=object),
    ))
    write_proof(tables=small, extent=GROUND, folder=tmp_path)
    text = page_text(folder=tmp_path)
    assert f'{heading} 3 trips a week.' in text
    if note is None:
        assert 'worked out only' not in text
    else:
        assert f'The path is worked out only {note}.' in text


def test_write_proof_tells_maps_apart(tmp_path: Path, small: Tables) -> None:
    """Maps with the same ends are numbered wherever they are named."""
    several = with_patterns(
        tables=small,
        trips={'first': 9, 'second': 5},
        directions={'second': '1'},
    )
    write_proof(tables=several, extent=GROUND, folder=tmp_path)
    page = read_page(folder=tmp_path)
    regions = [each['aria-label'] for each in page.all(tag='div')]
    pictures = [each['alt'] for each in page.all(tag='img')]
    for number, region, picture in zip(
        (1, 2), regions, pictures, strict=True,
    ):
        name = f'Arms & <Legs> to London (map {number} of 2)'
        assert page.text.count(name) == 2  # heading and link
        assert region is not None and name in region
        assert picture is not None and name in picture


def test_write_proof_counts_patterns(tmp_path: Path, small: Tables) -> None:
    """The page says how many patterns are shown and why others are not."""
    several = with_patterns(
        tables=small,
        trips={'common': 9, 'same': 5, 'good': 4, 'fine': 3, 'away': 2},
        steps={'away': small.steps.iloc[:0]},
        checks={
            'same': {'problems': ('a stop is 40 m from the path',)},
            'good': {'source': 'shape'},
            'fine': {'source': 'shape'},
        },
    )
    write_proof(tables=several, extent=GROUND, folder=tmp_path)
    text = page_text(folder=tmp_path)
    assert '1 of 5 stopping patterns shown.' in text
    assert '2 follow their shape in the timetable.' in text
    assert (
        '1 runs only on streets shown below: no shape in the feed; '
        'a stop is 40 m from the path.'
    ) in text
    assert '1 has no part on the map: no shape in the feed.' in text


def test_write_proof_reasons_with_their_map(
    tmp_path: Path, small: Tables,
) -> None:
    """Each map has the reasons of its own pattern."""
    several = with_patterns(
        tables=small,
        trips={'out': 9, 'back': 5},
        directions={'back': '1'},
        checks={'back': {'source': 'shape', 'problems': ('it is odd',)}},
    )
    write_proof(tables=several, extent=GROUND, folder=tmp_path)
    out, back = page_text(folder=tmp_path).split('5 trips a week.')
    assert 'No shape in the feed.' in out and 'It is odd.' not in out
    assert 'It is odd.' in back and 'No shape in the feed.' not in back


def test_write_proof_leaves_out_streets_not_covered(
    tmp_path: Path, small: Tables,
) -> None:
    """A street that a leg only touches at its end is not in its row."""
    calls = small.calls.assign(offset=[1000.0, 500.0, 1000.0])
    write_proof(
        tables=replace(small, calls=calls), extent=GROUND, folder=tmp_path,
    )
    text = page_text(folder=tmp_path)
    assert '1 to 2 Arms & <Legs> A Bridge B bus guideway' in text


def test_write_proof_override_help(tmp_path: Path, small: Tables) -> None:
    """The empty override says that it is for one direction."""
    write_proof(tables=small, extent=GROUND, folder=tmp_path)
    text = page_text(folder=tmp_path)
    assert 'from and to are in the order of travel' in text
    assert 'so the other direction needs a block of its own' in text
