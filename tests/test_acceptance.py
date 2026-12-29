"""Check of a whole build from the downloads of 2026-12-23."""
import logging
import re
from collections import defaultdict
from collections.abc import Sequence
from itertools import combinations, pairwise
from pathlib import Path
from typing import Final
from xml.etree.ElementTree import Element, fromstring

import geopandas as gpd
import pandas as pd
import pytest
import shapely
from shapely import LineString, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import substring

from cfm.cli import main
from cfm.drawing import Tables, load_tables
from cfm.lettering import SHOWN, SPARE
from cfm.network import Network, StreetChain, chains_from, load_network
from cfm.overrides import load_overrides
from cfm.paths import Fitter, PathSource, Pattern, path_tables
from cfm.relations import run_edges
from cfm.settings import Box, Settings
from cfm.sheet import grown
from cfm.streets import load_graph
from cfm.typeface import text_width

ROOT: Final[Path] = Path(__file__).parents[1]
SOURCE_FILES: Final[tuple[str, ...]] = (
    'osm/2026-12-23.osm.pbf',
    'buses/2026-12-23.zip',
    'naptan/2026-12-23.csv',
)
MOST_TIGHT: Final[dict[str, int]] = {
    'main': 9, 'centre': 2, 'station': 2, 'hospital': 2,
}
LEAST_NAMED: Final[dict[str, tuple[int, int]]] = {  # lines of
    # the names of places, and names of streets
    'map': (106, 133), 'centre': (11, 15), 'station': (3, 5), 'hospital': (9, 9),
}
LEAST_MARKED: Final[dict[str, int]] = {  # icons
    'map': 72, 'centre': 18, 'station': 3, 'hospital': 3,
}
CHURCHES: Final[dict[str, set[str]]] = {  # that have to have an icon
    'map': {'Holy Trinity', 'St Andrew The Great'},
    'centre': {
        'Holy Trinity', 'St Andrew The Great',
        'Catholic Church of Our Lady and the English Martyrs',
    },
}
MOST_COVERED: Final[dict[str, float]] = {  # share of the lines under tags
    'map': 0.1, 'centre': 0.22, 'station': 0.22, 'hospital': 0.13,
}
MOST_HIDDEN: Final[dict[str, int]] = {  # stops with every dot under a tag
    'map': 1, 'centre': 0, 'station': 0, 'hospital': 0,
}
SVG: Final[str] = '{http://www.w3.org/2000/svg}'
NEAR: Final[float] = 0.6  # mm between lines that count as one
WIDEST: Final[float] = 20  # mm; pieces further apart are other branches
LEAST_AGREEMENT: Final[float] = 0.95  # share of a path


@pytest.fixture(scope='module')
def _built(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Run the build command on the downloads.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Where the build goes.

    Returns
    -------
    Path
        Folder of the tables.
    """
    stored = ROOT / 'data' / 'sources'
    absent = [name for name in SOURCE_FILES if not (stored / name).is_file()]
    if absent:
        pytest.skip(f'not in {stored}: {", ".join(absent)}')
    data = tmp_path_factory.mktemp('data')
    for name in SOURCE_FILES:
        link = data / 'sources' / name
        link.parent.mkdir(parents=True)
        link.symlink_to(stored / name)
    assert main([
        '--data', str(data), '--config', str(ROOT / 'config'), 'build',
    ]) == 0
    return data / 'build'


@pytest.fixture(scope='module')
def built_tables(_built: Path) -> Tables:
    """Return the tables of the build.

    Parameters
    ----------
    _built : Path
        Folder of the tables.

    Returns
    -------
    Tables
        The tables.
    """
    return load_tables(folder=_built)


@pytest.fixture(scope='module')
def free_edges(
    _built: Path, built_tables: Tables, map_settings: Settings,
) -> gpd.GeoDataFrame:
    """Fit the local patterns that follow a shape again, without it.

    Parameters
    ----------
    _built : Path
        Folder of the tables.
    built_tables : Tables
        The tables.
    map_settings : Settings
        The map's settings.

    Returns
    -------
    gpd.GeoDataFrame
        Edges of the new paths, from `run_edges`.
    """
    fitter = Fitter(
        graph=load_graph(
            path=_built / 'streets.parquet',
            area=grown(
                box=map_settings.sheet.extent,
                margin=map_settings.streets.margin,
            ),
        ),
        stops=built_tables.stops,
        shapes={},
        overrides=load_overrides(path=ROOT / 'config' / 'overrides.toml'),
        settings=map_settings,
    )
    patterns, checks = built_tables.patterns, built_tables.checks
    shaped = checks.loc[
        checks['source'].eq(PathSource.SHAPE), 'pattern_id',
    ]
    rows = patterns[
        patterns['pattern_id'].isin(shaped) & ~patterns['coach']
    ].assign(shape_id='')
    paths = [
        fitter.fit(pattern=Pattern(*row)._replace(stops=tuple(stops)))
        for row, stops in zip(
            rows[list(Pattern._fields)].itertuples(index=False, name=None),
            rows['stops'],
        )
    ]
    steps, _ = path_tables(paths=paths, graph=fitter.graph)
    return run_edges(steps=steps, streets=fitter.graph.edges)


def free_agreement(
    *, free: gpd.GeoDataFrame, shaped: pd.DataFrame, extent: Box,
) -> pd.Series:
    """Measure how much of each path is where its shape puts it.

    Parameters
    ----------
    free : gpd.GeoDataFrame
        Edges of the paths fitted without shapes.
    shaped : pd.DataFrame
        ``pattern_id`` and ``edge_id`` of the paths fitted to shapes.
    extent : Box
        Ground to compare on, in metres.

    Returns
    -------
    pd.Series
        Share of the length by pattern id.
    """
    shown = free[free.intersects(shapely.box(*extent))]
    used = pd.MultiIndex.from_frame(shaped[['pattern_id', 'edge_id']])
    same = pd.MultiIndex.from_frame(
        shown[['pattern_id', 'edge_id']],
    ).isin(used)
    lengths = shown['length'].groupby(shown['pattern_id']).sum()
    shared = shown['length'].where(same, 0).groupby(shown['pattern_id']).sum()
    return shared / lengths


def routes_on_guideway(*, tables: Tables) -> set[tuple[str, str]]:
    """Find the routes with a path on the guideway.

    Parameters
    ----------
    tables : Tables
        The tables.

    Returns
    -------
    set[tuple[str, str]]
        Operator codes and route numbers.
    """
    streets, steps = tables.streets, tables.steps
    guideway = streets.loc[streets['kind'].eq('bus_guideway'), 'edge_id']
    guided = steps.loc[steps['edge_id'].isin(guideway), 'pattern_id']
    patterns = tables.patterns[tables.patterns['pattern_id'].isin(guided)]
    return set(zip(patterns['operator'], patterns['route']))


def stations_within(*, places: gpd.GeoDataFrame, extent: Box) -> set[str]:
    """Find the stations on the map.

    Parameters
    ----------
    places : gpd.GeoDataFrame
        The places.
    extent : Box
        Ground the map shows, in metres.

    Returns
    -------
    set[str]
        Their codes.
    """
    shown = places.intersects(shapely.box(*extent))
    return set(places.loc[places['kind'].eq('station') & shown, 'crs_code'])


@pytest.mark.data
def test_acceptance_december_feed(
    built_tables: Tables, free_edges: gpd.GeoDataFrame, map_extent: Box,
) -> None:
    """The build finds the known week, routes and stations."""
    patterns, steps = built_tables.patterns, built_tables.steps
    coaches = patterns.drop_duplicates(['operator', 'route'])['coach']
    unroutable = [
        problem
        for problem in built_tables.checks['problems'].explode().dropna()
        if problem.startswith('no way')
    ]
    agreement = free_agreement(
        free=free_edges, shaped=steps, extent=map_extent,
    )
    median_free_agreement = float(agreement.median())
    print(
        f'median_free_agreement {median_free_agreement:.4f} '
        f'over {len(agreement)} patterns',
    )
    assert built_tables.week['monday'] == '2027-01-04'
    assert ((~coaches).sum(), coaches.sum()) == (48, 8)
    assert unroutable == []
    assert set(steps['pattern_id']) == set(patterns['pattern_id'])
    assert routes_on_guideway(tables=built_tables) == {
        ('SCCM', 'A'), ('SCCM', 'B'), ('SCCM', 'H'), ('WHIP', 'T1'),
    }
    assert stations_within(
        places=built_tables.places, extent=map_extent,
    ) == {'WBC', 'CMB', 'CBG', 'CMS', 'SED'}
    assert median_free_agreement >= LEAST_AGREEMENT


def gaps(*, network: Network, chains: Sequence[StreetChain]) -> int:
    """Count the neighbouring visits that do not share a node.

    Parameters
    ----------
    network : Network
        The network.
    chains : Sequence[StreetChain]
        The chains.

    Returns
    -------
    int
        How many visits start where the one before did not end.
    """
    count = 0
    for chain in chains:
        for before, after in pairwise(chain.visits):
            last = network.streets[before.street]
            following = network.streets[after.street]
            left = last.end if before.forward else last.start
            joined = following.start if after.forward else following.end
            count += left != joined
    return count


@pytest.mark.data
def test_acceptance_network(_built: Path) -> None:
    """Every pattern follows joined streets of a network of known size."""
    network = load_network(folder=_built)
    chains = chains_from(table=pd.read_parquet(_built / 'chains.parquet'))
    patterns = pd.read_parquet(_built / 'patterns.parquet')
    print(
        f'{len(network.nodes)} nodes, {len(network.streets)} streets, '
        f'{len(chains)} pieces',
    )
    assert 240 <= len(network.nodes) <= 270
    assert 320 <= len(network.streets) <= 352
    assert {chain.pattern_id for chain in chains} == set(
        patterns['pattern_id'],
    )
    assert gaps(network=network, chains=chains) == 0
    assert all(
        street.start != street.end for street in network.streets.values()
    )


@pytest.mark.data
def test_acceptance_counts(
    _built: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """The known routes have known counts, and no street is lost."""
    counts = pd.read_parquet(_built / 'counts.parquet')
    best = counts.groupby('route')['hourly'].max()
    assert len(best) == 46
    assert 'coach' in best and 'A2BR:114' in best
    assert not {'STCB:114', 'WHIP:U2', 'SCCM:13'} & set(best.index)
    assert best['SCCM:1'] == pytest.approx(5.2, abs=0.2)
    assert best['WHIP:U1'] == pytest.approx(4.2, abs=0.2)
    caplog.set_level(logging.INFO)
    assert main([
        '--data', str(_built.parent), '--config', str(ROOT / 'config'),
        'counts',
    ]) == 0
    network = load_network(folder=_built)
    empty = {
        number: network.streets[number].line.interpolate(0.5, normalized=True)
        for number in network.streets.keys() - set(counts['street'])
    }
    assert len(empty) < 5
    for middle in empty.values():
        assert f'at ({middle.x:.0f}, {middle.y:.0f})' in caplog.text


def breaks(*, text: str) -> dict[str, float]:
    """Find the routes of a drawing with a break inside its frame.

    Parameters
    ----------
    text : str
        The SVG.

    Returns
    -------
    dict[str, float]
        Widest break in mm by route. One that a box covers, or whose sides
        are at the frame, does not count.
    """
    inside = frame_of(text=text)
    boxes = shapely.union_all([
        shapely.Polygon(points_of(data=path.attrib['d']))
        for path in layer(
            root=fromstring(text), name='boxes',
        ).iter(f'{SVG}path')
    ])
    lines = defaultdict(list)
    for routes, data in re.findall('data-routes="(.*?)" d="(.*?)"', text):
        for route in routes.split():
            lines[route].append(shapely.LineString(points_of(data=data)))
    widest = {
        route: widest_gap(
            line=shapely.union_all(parts), boxes=boxes, inside=inside,
        )
        for route, parts in lines.items()
    }
    return {route: gap for route, gap in widest.items() if gap}


def frame_of(*, text: str) -> shapely.Polygon:
    """Read the map frame of a drawing.

    Parameters
    ----------
    text : str
        The SVG.

    Returns
    -------
    shapely.Polygon
        The frame in mm.
    """
    frame = re.search(
        '<rect x="(.*?)" y="(.*?)" width="(.*?)" height="(.*?)"', text,
    )
    assert frame
    left, top, width, height = map(float, frame.groups())
    return shapely.box(left, top, left + width, top + height)


def widest_gap(
    *, line: BaseGeometry, boxes: BaseGeometry, inside: shapely.Polygon,
) -> float:
    """Measure the widest gap between the pieces of a line.

    Parameters
    ----------
    line : BaseGeometry
        The line in mm.
    boxes : BaseGeometry
        Ground where gaps do not count.
    inside : shapely.Polygon
        The frame.

    Returns
    -------
    float
        Its width in mm, 0 when there is none away from the frame.
    """
    whole = shapely.union(line.buffer(NEAR / 2), boxes).intersection(inside)
    gaps = [
        shapely.shortest_line(one, two)
        for one, two in combinations(
            [
                part
                for part in shapely.get_parts(whole)
                if part.intersects(line)
            ],
            2,
        )
    ]
    return max((
        gap.length
        for gap in gaps
        if gap.length < WIDEST and any(
            shapely.Point(end).distance(inside.boundary) > NEAR
            for end in gap.coords
        )
    ), default=0)


def points_of(*, data: str) -> list[tuple[float, float]]:
    """Read the points of a path with one line.

    Parameters
    ----------
    data : str
        Its ``d``.

    Returns
    -------
    list[tuple[float, float]]
        The points in mm.
    """
    numbers = [float(text) for text in re.findall(r'-?[\d.]+', data)]
    return list(zip(numbers[::2], numbers[1::2], strict=True))


def layer(*, root: Element, name: str) -> Element:
    """Find a layer of a drawing.

    Parameters
    ----------
    root : Element
        The drawing.
    name : str
        The id of the layer.

    Returns
    -------
    Element
        The layer.
    """
    return next(
        group for group in root.iter(f'{SVG}g') if group.get('id') == name
    )


def rectangle(*, shape: Element) -> Polygon:
    """Read a rectangle of a drawing.

    Parameters
    ----------
    shape : Element
        The ``rect``.

    Returns
    -------
    Polygon
        The rectangle in mm, without its edge.
    """
    left, top, width, height = (
        float(shape.attrib[key]) for key in ('x', 'y', 'width', 'height')
    )
    return shapely.box(left, top, left + width, top + height)


def tags_of(*, root: Element) -> list[tuple[str, Polygon]]:
    """Read the tags of a drawing.

    Parameters
    ----------
    root : Element
        The drawing.

    Returns
    -------
    list[tuple[str, Polygon]]
        The route and the outline of each, with its white edge.
    """
    return [
        (tag.attrib['data-route'], rectangle(shape=shape))
        for tag in layer(root=root, name='tags')
        if (shape := tag.find(f'{SVG}rect')) is not None
    ]


def lines_of(*, root: Element) -> list[tuple[list[str], BaseGeometry]]:
    """Read the lines of the buses in a drawing.

    Parameters
    ----------
    root : Element
        The drawing.

    Returns
    -------
    list[tuple[list[str], BaseGeometry]]
        The routes of each and the part in the frame, in mm.
    """
    frame = rectangle(shape=next(root.iter(f'{SVG}rect')))
    return [
        (
            line.attrib['data-routes'].split(),
            LineString(points_of(data=line.attrib['d'])).intersection(frame),
        )
        for line in layer(root=root, name='lines')
        if line.get('data-routes') and line.get('class') != 'coach'
    ]


def names_of(*, root: Element) -> tuple[list[Polygon], list[BaseGeometry]]:
    """Read the names of a drawing.

    Parameters
    ----------
    root : Element
        The drawing.

    Returns
    -------
    tuple[list[Polygon], list[BaseGeometry]]
        The room of each line of the places' names, and the line that each
        street's name is written along, in mm.
    """
    places = layer(root=root, name='places')
    rooms = []
    for text in places.iter(f'{SVG}text'):
        size = float(text.get('font-size', places.attrib['font-size']))
        half = text_width(text=text.text or '', size=size) / 2
        across, down = float(text.attrib['x']), float(text.attrib['y'])
        rooms.append(shapely.box(
            across - half, down - size * 0.7, across + half, down,
        ))
    paths = [
        LineString(points_of(data=path.attrib['d']))
        for path in root.iter(f'{SVG}path')
        if path.get('id', '').startswith('street-')
    ]
    return rooms, [
        substring(path, SPARE, path.length - SPARE) for path in paths
    ]


def icons_of(*, root: Element) -> dict[str, BaseGeometry]:
    """Find the icons of a drawing.

    Parameters
    ----------
    root : Element
        The root of the SVG.

    Returns
    -------
    dict[str, BaseGeometry]
        The place of each in mm, by its title.
    """
    places: dict[str, BaseGeometry] = {}
    for number, path in enumerate(layer(root=root, name='icons')):
        left, top, scale = map(
            float, re.findall(r'[\d.]+', path.attrib['transform']),
        )
        title = path.findtext(f'{SVG}title')
        places[f'{title} {number}'] = shapely.box(
            left, top, left + 10 * scale, top + 10 * scale,
        )
    return places


def check_icons(
    *, name: str, root: Element, others: Sequence[BaseGeometry],
) -> None:
    """Check that the icons are there and touch nothing.

    Parameters
    ----------
    name : str
        The drawing.
    root : Element
        The root of the SVG.
    others : Sequence[BaseGeometry]
        The tags, the boxes and the names.
    """
    icons = icons_of(root=root)
    assert len(icons) >= LEAST_MARKED[name]
    for church in CHURCHES.get(name, set()):
        assert any(title.startswith(f'{church}, ') for title in icons)
    around = shapely.union_all(others)
    assert not any(icon.intersects(around) for icon in icons.values())
    assert not touching(shapes=list(icons.values()))


def check_lettering(*, name: str, text: str) -> None:
    """Check the tags, the stops, the names and the icons of a drawing.

    Parameters
    ----------
    name : str
        The drawing.
    text : str
        The SVG.
    """
    root = fromstring(text)
    tags = tags_of(root=root)
    routes = {route for route, _ in tags}
    lines = lines_of(root=root)
    shown = {
        route
        for on_line, line in lines
        if line.length > SHOWN
        for route in on_line
    }
    assert shown | {'WHIP:U2', 'SCCM:13'} <= routes
    boxes = [
        shapely.Polygon(points_of(data=path.attrib['d']))
        for path in layer(root=root, name='boxes').iter(f'{SVG}path')
    ]
    rooms, streets = names_of(root=root)
    solid = [tag.buffer(-0.16) for _, tag in tags]
    assert not touching(shapes=[*solid, *boxes, *rooms])
    assert not touching(shapes=[*rooms, *streets])
    check_icons(name=name, root=root, others=[
        *solid, *boxes, *rooms, *streets,
    ])
    covered = shapely.union_all(solid)
    assert not any(street.intersects(covered) for street in streets)
    assert len(rooms) >= LEAST_NAMED[name][0]
    assert len(streets) >= LEAST_NAMED[name][1]
    under = sum(line.intersection(covered).length for _, line in lines)
    share = under / sum(line.length for _, line in lines)
    hidden = [
        stop.get('data-stop')
        for stop in layer(root=root, name='stops')
        if all(
            covered.contains(Point(
                float(dot.attrib['cx']), float(dot.attrib['cy']),
            ))
            for dot in stop
        )
    ]
    print(f'{name}: {share:.1%} of the lines under tags, hidden: {hidden}')
    assert share <= MOST_COVERED[name]
    assert len(hidden) <= MOST_HIDDEN[name]


def touching(*, shapes: Sequence[BaseGeometry]) -> list[tuple[int, int]]:
    """Find the shapes that touch.

    Parameters
    ----------
    shapes : Sequence[BaseGeometry]
        The shapes.

    Returns
    -------
    list[tuple[int, int]]
        The numbers of each pair.
    """
    tree = shapely.STRtree(shapes)
    pairs = tree.query(shapes, predicate='intersects').T.tolist()
    return [(one, two) for one, two in pairs if one < two]


@pytest.mark.data
def test_acceptance_drawings(
    _built: Path, map_extent: Box, caplog: pytest.LogCaptureFixture,
) -> None:
    """Every route on the sheet is drawn, and few junctions are tight."""
    assert main([
        '--data', str(_built.parent), '--config', str(ROOT / 'config'),
        'draw',
    ]) == 0
    out = _built.parent / 'out'
    texts = {
        name: (out / f'{name}.svg').read_text(encoding='utf-8')
        for name in ('map', 'centre', 'station', 'hospital')
    }
    network = load_network(folder=_built)
    counts = pd.read_parquet(_built / 'counts.parquet')
    shown = [
        number
        for number, street in network.streets.items()
        if street.line.intersects(shapely.box(*map_extent))
    ]
    wanted = set(counts.loc[counts['street'].isin(shown), 'route'])
    drawn = {
        route
        for routes in re.findall('data-routes="([^"]*)"', texts['map'])
        for route in routes.split()
    }
    assert wanted <= drawn
    assert {name: breaks(text=text) for name, text in texts.items()} == {
        'map': {}, 'centre': {}, 'station': {}, 'hospital': {},
    }
    for name, text in texts.items():
        check_lettering(name=name, text=text)
    warnings = [record.getMessage() for record in caplog.records]
    assert not [
        text for text in warnings if text.startswith('poster')
    ]
    assert 'every 30 min, 15 with U2' in (out / 'poster.svg').read_text('utf-8')
    for name, most in MOST_TIGHT.items():
        tight = [
            text
            for text in warnings
            if text.startswith(f'{name}: the lines overlap')
        ]
        print(f'{name}: {len(tight)} tight junctions')
        assert len(tight) <= most
