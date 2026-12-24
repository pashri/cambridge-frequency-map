"""Tests for fitting stop patterns to the streets."""
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import replace
from datetime import date
from functools import partial
from pathlib import Path
from typing import Final

import geopandas as gpd
import pytest
from conftest import graph_of_streets
from pandas.testing import assert_frame_equal
from shapely import LineString, Point

from cfm.osm import GRID
from cfm.overrides import Via
from cfm.paths import (
    Fitter,
    PathSource,
    Pattern,
    RoutePath,
    check_table,
    path_tables,
    shape_gap,
    shape_problems,
    split_runs,
    unused_overrides,
)
from cfm.patterns import build_patterns
from cfm.relations import Check, Verdict
from cfm.settings import Box, Settings
from cfm.streets import Graph
from cfm.timetable import Timetable, load_shapes

GUIDEWAY_STEP: Final[str] = '89350182:1036418171-1036418111'
HILLS_ROAD: Final[float] = 257_700  # metres north
EXTENT: Final[Box] = (0, 0, 1000, 1000)
AREA: Final[Box] = (-500, -500, 1500, 1500)
PLACES: Final[dict[str, Point]] = {
    'A': Point(100, 500),
    'B': Point(900, 500),
    'C': Point(3000, 500),
    'D': Point(3000, 600),
    'E': Point(900, 600),
    'F': Point(100, 600),
    'EDGE': Point(1400, 1400),
    'NORTH': Point(1400, 3000),
}
# 3 4   7 8
# 1 2   5 6
BLOCK: Final[dict[int, tuple[float, float]]] = {
    1: (0, 0), 2: (400, 0), 3: (0, 200), 4: (400, 200),
    5: (600, 0), 6: (1000, 0), 7: (600, 200), 8: (1000, 200),
    9: (500, 15), 10: (500, 200),
}
LOOP: Final[list[tuple[int, int, bool]]] = [
    (1, 2, True), (1, 3, True), (3, 4, True), (4, 2, True),
]
STOPS: Final[dict[str, tuple[float, float]]] = {
    'S1': (100, 0), 'S2': (300, 0), 'S3': (700, 0), 'S4': (900, 0),
    'GUIDED': (500, 0),
}


def simple_pattern(
    *, stops: Sequence[str], route: str = 'U1', shape_id: str = '',
) -> Pattern:
    """Make a pattern of a local route.

    Parameters
    ----------
    stops : Sequence[str]
        Its stops.
    route : str
        Its route number.
    shape_id : str
        Its shape.

    Returns
    -------
    Pattern
        The pattern.
    """
    return Pattern(
        pattern_id='P',
        operator='WHIP',
        route=route,
        coach=False,
        stops=tuple(stops),
        shape_id=shape_id,
    )


def edge_ids(*, path: RoutePath, graph: Graph) -> list[str]:
    """List the edges of a path.

    Parameters
    ----------
    path : RoutePath
        The path.
    graph : Graph
        Its streets.

    Returns
    -------
    list[str]
        Edge ids in order of travel.
    """
    steps, _ = path_tables(paths=[path], graph=graph)
    return steps['edge_id'].tolist()


@pytest.fixture(scope='module')
def patterns(timetable: Timetable) -> list[Pattern]:
    """Return the patterns of the timetable piece.

    Parameters
    ----------
    timetable : Timetable
        The piece.

    Returns
    -------
    list[Pattern]
        The patterns.
    """
    table = build_patterns(timetable=timetable, monday=date(2027, 1, 4))
    return [
        Pattern(*row)
        for row in table[list(Pattern._fields)].itertuples(
            index=False, name=None,
        )
    ]


@pytest.fixture(scope='module')
def pattern(patterns: list[Pattern]) -> Callable[..., Pattern]:
    """Give a function that finds a pattern of the timetable piece.

    Parameters
    ----------
    patterns : list[Pattern]
        The patterns.

    Returns
    -------
    Callable[..., Pattern]
        Takes ``route``, such as ``SCCM:1``, and ``count``, a number of
        stops, and returns the first that fits.
    """
    def find(*, route: str, count: int) -> Pattern:
        """Find the pattern.

        Parameters
        ----------
        route : str
            Operator code and route number.
        count : int
            Number of stops.

        Returns
        -------
        Pattern
            The pattern.
        """
        return next(
            each
            for each in patterns
            if f'{each.operator}:{each.route}' == route
            and len(each.stops) == count
        )

    return find


@pytest.fixture(scope='module')
def shapes(
    buses_zip: Path, patterns: list[Pattern],
) -> dict[str, LineString]:
    """Return the shapes of the timetable piece.

    Parameters
    ----------
    buses_zip : Path
        The piece.
    patterns : list[Pattern]
        Its patterns.

    Returns
    -------
    dict[str, LineString]
        Lines by shape id.
    """
    return load_shapes(
        path=buses_zip, shape_ids={each.shape_id for each in patterns},
    )


@pytest.fixture(scope='module')
def fitter(
    centre_graph: Graph,
    timetable: Timetable,
    shapes: dict[str, LineString],
    map_settings: Settings,
) -> Fitter:
    """Return a fitter for the city centre.

    The map ends north of where the piece cuts Hills Road short.

    Parameters
    ----------
    centre_graph : Graph
        The streets.
    timetable : Timetable
        Has the stops.
    shapes : dict[str, LineString]
        Timetable shapes.
    map_settings : Settings
        The settings.

    Returns
    -------
    Fitter
        The fitter.
    """
    west, _, east, north = centre_graph.area
    sheet = replace(
        map_settings.sheet, extent=(west, HILLS_ROAD, east, north),
    )
    return Fitter(
        graph=centre_graph,
        stops=timetable.stops,
        shapes=shapes,
        overrides=[],
        settings=replace(map_settings, sheet=sheet),
    )


@pytest.fixture(scope='module')
def south_fitter(
    south_graph: Graph, timetable: Timetable, map_settings: Settings,
) -> Fitter:
    """Return a fitter for the south of the city, without shapes.

    Parameters
    ----------
    south_graph : Graph
        The streets.
    timetable : Timetable
        Has the stops.
    map_settings : Settings
        The settings.

    Returns
    -------
    Fitter
        The fitter.
    """
    return Fitter(
        graph=south_graph,
        stops=timetable.stops,
        shapes={},
        overrides=[],
        settings=map_settings,
    )


@pytest.fixture
def make_fitter(
    tmp_path: Path, map_settings: Settings,
) -> Callable[..., Fitter]:
    """Give a function that makes a fitter for a few straight streets.

    Parameters
    ----------
    tmp_path : Path
        Where the table of streets goes.
    map_settings : Settings
        The settings.

    Returns
    -------
    Callable[..., Fitter]
        Takes ``streets`` between the nodes of `BLOCK`, and optionally
        ``overrides``, ``shapes``, ``extent`` and ``guideway``, the
        streets that are guideway. The stops are `STOPS`.
    """
    def make(
        *,
        streets: Sequence[tuple[int, int, bool]],
        overrides: Sequence[Via] = (),
        shapes: Mapping[str, LineString] | None = None,
        extent: Box = AREA,
        guideway: Collection[tuple[int, int]] = (),
    ) -> Fitter:
        """Make the fitter.

        Parameters
        ----------
        streets : Sequence[tuple[int, int, bool]]
            Start, end and whether it is two-way.
        overrides : Sequence[Via]
            The overrides.
        shapes : Mapping[str, LineString] | None
            Lines by shape id.
        extent : Box
            Ground the map shows.
        guideway : Collection[tuple[int, int]]
            Start and end of the streets that are guideway.

        Returns
        -------
        Fitter
            The fitter.
        """
        sheet = replace(map_settings.sheet, extent=extent)
        return Fitter(
            graph=graph_of_streets(
                nodes=BLOCK,
                streets=streets,
                area=AREA,
                folder=tmp_path,
                guideway=guideway,
            ),
            stops=gpd.GeoDataFrame(
                {'stop_id': list(STOPS), 'bearing': ''},
                geometry=[Point(place) for place in STOPS.values()],
                crs=GRID,
            ),
            shapes=shapes or {},
            overrides=overrides,
            settings=replace(map_settings, sheet=sheet),
        )

    return make


def via_of(
    *, points: Sequence[tuple[float, float]], end: str = 'S2',
) -> Via:
    """Make an override of route U1 from S1.

    Parameters
    ----------
    points : Sequence[tuple[float, float]]
        Points to pass.
    end : str
        The stop it leads to.

    Returns
    -------
    Via
        The override.
    """
    return Via(
        operator='WHIP',
        route='U1',
        start='S1',
        end=end,
        points=tuple(Point(point) for point in points),
        note='',
    )


@pytest.mark.parametrize(('stops', 'runs'), [
    pytest.param('A B', ['A B'], id='inside'),
    pytest.param('A B C D E F', ['A B C', 'D E F'], id='out and back'),
    pytest.param('A B C E F', ['A B C', 'C E F'], id='one far stop'),
    pytest.param(
        'A NORTH EDGE B', ['A NORTH', 'EDGE B'], id='back off the extent',
    ),
    pytest.param('B EDGE A', ['B EDGE A'], id='off the extent only'),
    pytest.param('A C', ['A C'], id='a single leg'),
    pytest.param('C D', [], id='all far'),
    pytest.param('A B A', ['A B A'], id='loop'),
    pytest.param('A', [], id='one stop'),
])
def test_split_runs(stops: str, runs: list[str]) -> None:
    """Runs end where the bus is out of the area."""
    assert split_runs(
        stops=stops.split(), places=PLACES, area=AREA, extent=EXTENT,
    ) == [tuple(run.split()) for run in runs]


def test_split_runs_far_leg_that_misses_the_extent() -> None:
    """A far stop is left out when the way to it is not on the map."""
    assert split_runs(
        stops=['A', 'EDGE', 'NORTH'],
        places=PLACES,
        area=AREA,
        extent=EXTENT,
    ) == [('A', 'EDGE')]


@pytest.mark.parametrize(('route', 'gap'), [
    (('SCCM:1', 45), None),
    (('A2BR:75', 33), 3003),
    (('A2BR:75', 44), 5899),
])
def test_shape_problems(
    fitter: Fitter,
    pattern: Callable[..., Pattern],
    route: tuple[str, int],
    gap: int | None,
) -> None:
    """A shape that misses one of its stops by far is not trusted."""
    found = pattern(route=route[0], count=route[1])
    problems = shape_problems(
        shape=fitter.shapes[found.shape_id],
        stops=[fitter.places[stop] for stop in found.stops],
        settings=fitter.settings.shapes,
    )
    assert bool(problems) == bool(gap)
    if gap:
        assert f'{gap} m from the shape' in problems[0]


def test_shape_problems_too_long(map_settings: Settings) -> None:
    """A shape that wanders is not trusted, though it passes each stop."""
    stops = [Point(0, 0), Point(100, 0)]
    settings = replace(map_settings.shapes, longest=1.7, worst_gap=200)
    for side, count in ((30, 0), (40, 1)):
        shape = LineString([(0, 0), (0, side), (100, side), (100, 0)])
        problems = shape_problems(
            shape=shape, stops=stops, settings=settings,
        )
        assert len(problems) == count
    assert '180 m long for 100 m' in problems[0]


def test_shape_gap_is_the_furthest_stop() -> None:
    """The gap is that of the worst stop."""
    assert shape_gap(
        shape=LineString([(0, 0), (100, 0)]),
        stops=[Point(0, 5), Point(50, 30), Point(110, 0)],
    ) == 30


def test_fit_uses_shape(
    fitter: Fitter, pattern: Callable[..., Pattern],
) -> None:
    """A good shape is followed."""
    path = fitter.fit(pattern=pattern(route='SCCM:1', count=45))
    assert path.source is PathSource.SHAPE
    assert path.off_shape is not None and path.off_shape < 0.10
    assert path.shape_gap is not None and path.shape_gap < 20
    assert not path.problems and not path.via


def test_fit_follows_the_shape_not_the_shorter_street(
    make_fitter: Callable[..., Fitter],
) -> None:
    """The bus goes the long way round when its shape does."""
    fitter = make_fitter(
        streets=[
            (1, 2, True), (2, 5, True), (5, 6, True), (2, 4, True),
            (4, 7, True), (7, 5, True),
        ],
        shapes={'ROUND': LineString([
            (100, 0), (400, 0), (400, 200), (600, 200), (600, 0), (900, 0),
        ])},
    )
    stops = ['S1', 'S4']
    for shape_id, ids in (
        ('', ['1-2', '2-5', '5-6']),
        ('ROUND', ['1-2', '2-4', '4-7', '7-5', '5-6']),
    ):
        path = fitter.fit(
            pattern=simple_pattern(stops=stops, shape_id=shape_id),
        )
        assert edge_ids(path=path, graph=fitter.graph) == ids


def test_fit_off_shape_ignores_edges_outside_the_extent(
    make_fitter: Callable[..., Fitter],
) -> None:
    """Only the part of a path on the map is compared with the shape."""
    streets = [(1, 2, True), (2, 5, True), (5, 6, True)]
    shape = {'HALF': LineString([(0, 0), (600, 0), (600, 100), (900, 100)])}
    found = simple_pattern(stops=['S1', 'S4'], shape_id='HALF')
    whole = make_fitter(streets=streets, shapes=shape).fit(pattern=found)
    part = make_fitter(
        streets=streets, shapes=shape, extent=(-500, -500, 500, 500),
    ).fit(pattern=found)
    assert whole.source is part.source is PathSource.SHAPE
    assert whole.off_shape == pytest.approx(0.4)
    assert whole.problems == ('40% of the path is away from the shape',)
    assert part.off_shape == 0
    assert not part.problems


@pytest.mark.parametrize('count', [33, 44])
def test_fit_bad_shape_falls_back(
    fitter: Fitter, pattern: Callable[..., Pattern], count: int,
) -> None:
    """A shape that is not trusted is not used, and that is a problem."""
    path = fitter.fit(pattern=pattern(route='A2BR:75', count=count))
    assert path.source is PathSource.STREETS
    assert 'from the shape' in path.problems[0]
    assert path.shape_gap is not None and path.shape_gap > 3000
    assert path.off_shape is None


def test_fit_unknown_shape_falls_back(
    make_fitter: Callable[..., Fitter],
) -> None:
    """A shape that the timetable does not have is a problem."""
    path = make_fitter(streets=LOOP).fit(
        pattern=simple_pattern(stops=['S1', 'S2'], shape_id='GONE'),
    )
    assert path.source is PathSource.STREETS and len(path.runs) == 1
    assert path.problems == ('the timetable does not have its shape',)


def test_fit_without_shape(
    fitter: Fitter, pattern: Callable[..., Pattern],
) -> None:
    """A route without a shape takes the cheapest streets."""
    path = fitter.fit(pattern=pattern(route='WHIP:U1', count=30))
    assert path.source is PathSource.STREETS and path.runs
    assert path.shape_gap is None and path.off_shape is None
    assert not path.problems


def test_fit_coach_costs_less_on_main_roads(
    make_fitter: Callable[..., Fitter],
) -> None:
    """Only a coach has the coach factor of a street."""
    fitter = make_fitter(streets=[(1, 2, True)])
    streets = replace(
        fitter.settings.streets, coach_factors={'secondary': 0.5},
    )
    fitter.settings = replace(fitter.settings, streets=streets)
    bus = simple_pattern(stops=['S1', 'S2'])
    costs = [
        fitter.fit(pattern=found).runs[0].chain.legs[0].cost
        for found in (bus, bus._replace(coach=True))
    ]
    assert costs == [200, 100]


def test_guideway_open_only_to_its_routes(
    south_fitter: Fitter,
    south_graph: Graph,
    pattern: Callable[..., Pattern],
) -> None:
    """A route with a stop on the guideway uses it, and others do not."""
    found = pattern(route='SCCM:H', count=9)
    path = south_fitter.fit(pattern=found._replace(shape_id=''))
    assert GUIDEWAY_STEP in edge_ids(path=path, graph=south_graph)
    other = south_fitter.fit(
        pattern=simple_pattern(stops=[found.stops[0], found.stops[4]]),
    )
    kinds = south_graph.edges.set_index('edge_id')['kind']
    used = edge_ids(path=other, graph=south_graph)
    assert used and 'bus_guideway' not in kinds[used].tolist()


def test_fit_shape_beside_the_guideway(
    make_fitter: Callable[..., Fitter],
) -> None:
    """Only a route of the guideway takes it when its shape is near both."""
    fitter = make_fitter(
        streets=[
            (1, 2, True), (2, 5, True), (2, 9, True), (9, 5, True),
            (5, 6, True),
        ],
        guideway=[(2, 5)],
        shapes={'BESIDE': LineString([
            (0, 0), (400, 0), (500, 15), (600, 0), (1000, 0),
        ])},
    )
    for stops, ids, cost in (
        (['S1', 'S4'], ['1-2', '2-9', '9-5', '5-6'], 802),
        (['S1', 'GUIDED', 'S4'], ['1-2', '2-5', '2-5', '5-6'], 800),
    ):
        path = fitter.fit(
            pattern=simple_pattern(stops=stops, shape_id='BESIDE'),
        )
        assert path.source is PathSource.SHAPE
        assert edge_ids(path=path, graph=fitter.graph) == ids
        assert sum(
            leg.cost for leg in path.runs[0].chain.legs
        ) == pytest.approx(cost, abs=1)


def test_fit_guideway_off_the_shape_costs_both(
    make_fitter: Callable[..., Fitter], map_settings: Settings,
) -> None:
    """The factor of the guideway is multiplied onto that of the shape."""
    path = make_fitter(
        streets=[(1, 2, True), (2, 5, True), (5, 6, True)],
        guideway=[(2, 5)],
        shapes={'AWAY': LineString([
            (0, 0), (400, 0), (400, 60), (600, 60), (600, 0), (1000, 0),
        ])},
    ).fit(pattern=simple_pattern(stops=['S1', 'S4'], shape_id='AWAY'))
    factor = (
        map_settings.shapes.off_corridor
        * map_settings.streets.guideway_detour
    )
    assert path.runs[0].chain.legs[0].cost == pytest.approx(
        300 + 200 * factor + 300,
    )


def test_fit_loop_is_whole(
    south_fitter: Fitter, pattern: Callable[..., Pattern],
) -> None:
    """A route that ends where it began is one run."""
    path = south_fitter.fit(
        pattern=pattern(route='SCCM:H', count=9)._replace(shape_id=''),
    )
    assert len(path.runs) == 1 and len(path.runs[0].chain.legs) == 8


def test_fit_via_point_changes_the_street(
    make_fitter: Callable[..., Fitter],
) -> None:
    """The bus goes by the point, and the leg is still one leg."""
    found = simple_pattern(stops=['S1', 'S2'])
    plain = make_fitter(streets=LOOP)
    path = plain.fit(pattern=found)
    assert edge_ids(path=path, graph=plain.graph) == ['1-2']
    assert not path.via
    changed = make_fitter(
        streets=LOOP, overrides=[via_of(points=[(100, 200), (300, 200)])],
    )
    path = changed.fit(pattern=found)
    assert path.via and not path.problems
    assert edge_ids(path=path, graph=changed.graph) == [
        '1-2', '1-3', '3-4', '4-2', '1-2',
    ]
    chain = path.runs[0].chain
    assert len(chain.spots) == 2 and len(chain.legs) == 1
    assert chain.spots[0].step == chain.legs[0].steps[0]
    assert chain.spots[1].step == chain.legs[0].steps[-1]
    assert chain.legs[0].cost == pytest.approx(100 + 200 + 400 + 200 + 100)


def test_fit_via_applies_to_one_leg_of_one_route(
    make_fitter: Callable[..., Fitter],
) -> None:
    """Other routes, and other legs of the route, keep their streets."""
    fitter = make_fitter(
        streets=[*LOOP, (2, 5, True), (5, 6, True)],
        overrides=[via_of(points=[(200, 200)])],
    )
    stops = ['S1', 'S2', 'S3']
    path = fitter.fit(pattern=simple_pattern(stops=stops))
    round_block, onward = path.runs[0].chain.legs
    ids = fitter.graph.edges['edge_id']
    assert '3-4' in [ids[row] for row, _ in round_block.steps]
    assert [ids[row] for row, _ in onward.steps] == ['1-2', '2-5', '5-6']
    for other in (
        simple_pattern(stops=stops, route='U2'),
        simple_pattern(stops=['S2', 'S1']),
    ):
        path = fitter.fit(pattern=other)
        assert not path.via
        assert '3-4' not in edge_ids(path=path, graph=fitter.graph)


def test_fit_via_leaves_the_shape(
    make_fitter: Callable[..., Fitter],
) -> None:
    """A leg with an override does not pay for leaving the shape."""
    fitter = make_fitter(
        streets=LOOP,
        overrides=[via_of(points=[(200, 200)])],
        shapes={'ROAD': LineString([(100, 0), (300, 0)])},
    )
    path = fitter.fit(
        pattern=simple_pattern(stops=['S1', 'S2'], shape_id='ROAD'),
    )
    assert path.source is PathSource.SHAPE and path.via
    assert path.runs[0].chain.legs[0].cost == pytest.approx(1000)


def test_fit_via_with_no_street_is_left_out(
    make_fitter: Callable[..., Fitter],
) -> None:
    """The override is named, and the leg keeps to its shape."""
    fitter = make_fitter(
        streets=[*LOOP, (2, 5, True), (5, 6, True)],
        overrides=[via_of(points=[(200, 200), (5000, 200)])],
        shapes={'ROAD': LineString([(0, 0), (1000, 0)])},
    )
    path = fitter.fit(pattern=simple_pattern(
        stops=['S1', 'S2', 'S3'], shape_id='ROAD',
    ))
    assert path.problems == (
        'override WHIP:U1 from S1 to S2: no street near (5000, 200)',
    )
    assert not path.via and len(path.runs) == 1
    assert [leg.cost for leg in path.runs[0].chain.legs] == [200, 400]


@pytest.mark.parametrize(('streets', 'point'), [
    pytest.param([(3, 4, True)], (200, 200), id='cut off'),
    pytest.param([(4, 2, False)], (400, 100), id='no way in'),
    pytest.param([(2, 4, False)], (400, 100), id='no way out'),
])
def test_fit_via_with_no_way_is_left_out(
    make_fitter: Callable[..., Fitter],
    streets: list[tuple[int, int, bool]],
    point: tuple[float, float],
) -> None:
    """An override that would cut the run is named and not used."""
    fitter = make_fitter(
        streets=[(1, 2, True), (2, 5, True), (5, 6, True), *streets],
        overrides=[via_of(points=[point])],
    )
    path = fitter.fit(pattern=simple_pattern(stops=['S1', 'S2', 'S3']))
    assert path.problems == (
        'override WHIP:U1 from S1 to S2: no way through '
        f'({point[0]}, {point[1]})',
    )
    assert not path.via
    assert [run.stops for run in path.runs] == [('S1', 'S2', 'S3')]


def test_fit_via_cannot_cut_the_leg_after(
    make_fitter: Callable[..., Fitter],
) -> None:
    """An override that leads into a dead end is used only at the end."""
    fitter = make_fitter(
        streets=[
            (1, 2, True), (2, 5, True), (5, 6, True), (2, 10, False),
            (10, 9, False),
        ],
        overrides=[via_of(points=[(500, 100)], end='GUIDED')],
    )
    stops = ['S1', 'GUIDED', 'S4']
    path = fitter.fit(pattern=simple_pattern(stops=stops[:2]))
    assert path.via and not path.problems
    path = fitter.fit(pattern=simple_pattern(stops=stops))
    assert path.problems == (
        'override WHIP:U1 from S1 to GUIDED: no way through (500, 100)',
    )
    assert not path.via and len(path.runs) == 1


def test_fit_leaves_out_one_override_and_keeps_another(
    make_fitter: Callable[..., Fitter],
) -> None:
    """A bad override does not take a good one with it."""
    fitter = make_fitter(
        streets=[*LOOP, (2, 5, True), (5, 6, True)],
        overrides=[
            via_of(points=[(200, 200)]),
            replace(via_of(points=[(0, 5000)]), start='S2', end='S3'),
        ],
    )
    path = fitter.fit(pattern=simple_pattern(stops=['S1', 'S2', 'S3']))
    assert path.via
    assert path.problems == (
        'override WHIP:U1 from S2 to S3: no street near (0, 5000)',
    )
    assert '3-4' in edge_ids(path=path, graph=fitter.graph)


def test_fit_override_is_not_blamed_for_the_stops(
    make_fitter: Callable[..., Fitter],
) -> None:
    """A leg with no way at all is a problem of the stops alone."""
    path = make_fitter(
        streets=[(1, 2, True), (5, 6, True)],
        overrides=[via_of(points=[(200, 0)], end='S3')],
    ).fit(pattern=simple_pattern(stops=['S1', 'S3']))
    assert path.problems == ('no way from S1 to S3',)
    assert not path.via


@pytest.mark.parametrize(('stops', 'problems'), [
    pytest.param(['S1', 'S2'], [], id='used'),
    pytest.param(['S2', 'S1'], [], id='not in the timetable'),
    pytest.param(['FAR', 'S1', 'S2'], [], id='another leg off the map'),
    pytest.param(
        ['S1', 'FAR', 'S2'],
        [
            'override WHIP:U1 from S1 to FAR: not used, as the leg is off '
            'the map or has no way through',
        ],
        id='off the map',
    ),
])
def test_unused_overrides_leg_not_fitted(
    make_fitter: Callable[..., Fitter],
    stops: list[str],
    problems: list[str],
) -> None:
    """An override is named when its leg is in no path."""
    fitter = make_fitter(
        streets=LOOP,
        overrides=[
            via_of(points=[(200, 200)]),
            via_of(points=[(200, 200)], end='FAR'),
        ],
        extent=(0, 0, 1000, 300),
    )
    fitter.places['FAR'] = Point(100, -9000)
    pattern = simple_pattern(stops=stops)
    assert unused_overrides(
        overrides=list(fitter.vias.values()),
        patterns=[pattern],
        paths=[fitter.fit(pattern=pattern)],
    ) == problems


def test_unused_overrides_named_once(
    make_fitter: Callable[..., Fitter],
) -> None:
    """One that several patterns cannot follow is one problem."""
    via = via_of(points=[(5000, 200)])
    fitter = make_fitter(streets=[*LOOP, (2, 5, True)], overrides=[via])
    pattern = simple_pattern(stops=['S1', 'S2'])
    path = fitter.fit(pattern=pattern)
    assert unused_overrides(
        overrides=[via], patterns=[pattern] * 2, paths=[path] * 2,
    ) == ['override WHIP:U1 from S1 to S2: no street near (5000, 200)']


def test_fit_off_shape_leaves_out_overrides(
    make_fitter: Callable[..., Fitter],
) -> None:
    """A leg that an override takes off the shape does not count."""
    make = partial(
        make_fitter,
        streets=[*LOOP, (2, 5, True), (5, 6, True)],
        shapes={'ROAD': LineString([(0, 0), (1000, 0)])},
        overrides=[via_of(points=[(200, 200)])],
    )
    path = make().fit(pattern=simple_pattern(
        stops=['S1', 'S2', 'S3'], shape_id='ROAD',
    ))
    assert path.via and not path.problems
    assert path.off_shape == 0
    path = make().fit(pattern=simple_pattern(
        stops=['S1', 'S2'], shape_id='ROAD',
    ))
    assert path.via and path.off_shape is None


def test_fit_unroutable_leg_is_a_problem(
    make_fitter: Callable[..., Fitter],
) -> None:
    """The stops are named and the pieces on either side are fitted."""
    path = make_fitter(streets=[(1, 2, True), (5, 6, True)]).fit(
        pattern=simple_pattern(stops=['S1', 'S2', 'S3', 'S4']),
    )
    assert path.problems == ('no way from S2 to S3',)
    assert [run.stops for run in path.runs] == [('S1', 'S2'), ('S3', 'S4')]


def test_fit_stop_with_no_street_is_a_problem(
    make_fitter: Callable[..., Fitter],
) -> None:
    """A stop with no street near is cut out of the run."""
    path = make_fitter(streets=[(1, 2, True)]).fit(
        pattern=simple_pattern(stops=['S2', 'S1', 'S4', 'S1', 'S2']),
    )
    assert path.problems == (
        'no way from S1 to S4', 'no way from S4 to S1',
    )
    assert [run.stops for run in path.runs] == [('S2', 'S1'), ('S1', 'S2')]


def test_fit_does_not_depend_on_the_order(
    fitter: Fitter, patterns: list[Pattern], timetable: Timetable,
) -> None:
    """Fitting backwards with a new fitter gives the same paths."""
    other = Fitter(
        graph=fitter.graph,
        stops=timetable.stops,
        shapes=fitter.shapes,
        overrides=[],
        settings=fitter.settings,
    )
    backwards = [other.fit(pattern=each) for each in reversed(patterns)]
    assert backwards[::-1] == [
        fitter.fit(pattern=each) for each in patterns
    ]


def test_path_tables_same_twice(
    fitter: Fitter, patterns: list[Pattern],
) -> None:
    """The tables have their columns and come out the same again."""
    first, second = (
        path_tables(
            paths=[fitter.fit(pattern=each) for each in patterns],
            graph=fitter.graph,
        )
        for _ in range(2)
    )
    for before, after in zip(first, second, strict=True):
        assert_frame_equal(before, after)
    steps, calls = first
    assert steps.columns.tolist() == [
        'pattern_id', 'run', 'leg', 'seq', 'edge_id', 'forward',
    ]
    assert calls.columns.tolist() == [
        'pattern_id', 'run', 'seq', 'stop_id', 'edge_id', 'forward',
        'offset', 'gateway',
    ]


def test_path_tables_agree(
    fitter: Fitter, pattern: Callable[..., Pattern],
) -> None:
    """Each leg runs from the edge of one call to the edge of the next."""
    path = fitter.fit(pattern=pattern(route='SCCM:1', count=45))
    steps, calls = path_tables(paths=[path], graph=fitter.graph)
    way = ['edge_id', 'forward']
    legs = steps.groupby(['run', 'leg'])
    assert steps['seq'].tolist() == legs.cumcount().tolist()
    ends = calls.groupby('run')
    for edges, stops in (
        (legs.head(1), calls.drop(ends.tail(1).index)),
        (legs.tail(1), calls.drop(ends.head(1).index)),
    ):
        assert len(edges) == len(path.runs[0].stops) - 1
        assert edges[way].to_numpy().tolist() == (
            stops[way].to_numpy().tolist()
        )


def test_path_tables_gateway(
    fitter: Fitter, pattern: Callable[..., Pattern],
) -> None:
    """The calls beyond the graph are those of the stops beyond it."""
    path = fitter.fit(pattern=pattern(route='SCCM:1', count=45))
    _, calls = path_tables(paths=[path], graph=fitter.graph)
    west, south, east, north = fitter.graph.area
    beyond = [
        not (west <= place.x <= east and south <= place.y <= north)
        for place in calls['stop_id'].map(fitter.places)
    ]
    assert calls['gateway'].tolist() == beyond
    assert beyond[0] and not all(beyond)
    assert calls['offset'].iloc[0] == 0


def test_path_tables_empty(fitter: Fitter) -> None:
    """Without paths the tables still have their columns."""
    steps, calls = path_tables(paths=[], graph=fitter.graph)
    assert steps.empty and 'edge_id' in steps
    assert calls.empty and 'gateway' in calls


def test_check_table(fitter: Fitter, patterns: list[Pattern]) -> None:
    """There is a row per path, blank where nothing is known."""
    paths = [fitter.fit(pattern=each) for each in patterns]
    results = [
        Check(
            verdict=Verdict.UNCHECKED,
            relation_id=None,
            agreement=None,
            strays=(),
        ),
        *(
            Check(
                verdict=Verdict.DISAGREES,
                relation_id=number,
                agreement=0.5,
                strays=('e1', 'e2'),
            )
            for number in range(1, len(paths))
        ),
    ]
    checks = check_table(paths=paths, checks=results)
    assert checks.columns.tolist() == [
        'pattern_id', 'source', 'via', 'shape_gap', 'off_shape',
        'relation_id', 'agreement', 'verdict', 'strays', 'problems',
    ]
    assert checks['pattern_id'].tolist() == [
        each.pattern_id for each in patterns
    ]
    assert checks['source'].tolist() == [path.source for path in paths]
    for name in ('shape_gap', 'off_shape'):
        blank = [getattr(path, name) is None for path in paths]
        assert checks[name].isna().tolist() == blank
        assert any(blank) and not all(blank)
    assert checks['relation_id'].dtype == 'Int64'
    for name in ('relation_id', 'agreement'):
        assert checks[name].isna().tolist() == [
            getattr(result, name) is None for result in results
        ]
        assert checks[name].dropna().tolist() == [
            getattr(result, name) for result in results[1:]
        ]
    for name in ('verdict', 'strays'):
        assert checks[name].tolist() == [
            getattr(result, name) for result in results
        ]
    assert checks['problems'].tolist() == [path.problems for path in paths]
