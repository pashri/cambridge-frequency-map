"""Tests for laying the lines on paper."""
from collections.abc import Callable, Iterable, Mapping, Sequence
from itertools import combinations, pairwise
from math import atan2, cos, degrees, hypot, radians, remainder, sin, tau
from typing import Final

import numpy as np
import pytest
import shapely
from shapely import LineString, Point

from cfm.bundles import End, Strand, Weave
from cfm.frequency import Frequency
from cfm.network import Network, Street
from cfm.ribbons import Cloth, Ribbon, lay
from cfm.room import Ground
from cfm.settings import LineSettings, Settings
from cfm.sheet import Sheet

FREQUENT: Final = Frequency.FREQUENT
REGULAR: Final = Frequency.REGULAR
HOURLY: Final = Frequency.HOURLY
FEW: Final = Frequency.FEW
RARE: Final = Frequency.RARE
COACH: Final = Frequency.COACH
SHEET: Final = Sheet(  # 1 mm of paper is 1 metre of ground
    width=200,
    height=200,
    extent=(-100, -100, 100, 100),
    scale=1000,
    origin=(0, 0),
)
CROSS: Final[dict[int, tuple[int, int]]] = {
    1: (0, 1), 2: (2, 0), 3: (0, 3), 4: (4, 0),
}
TYPE: Final[float] = 1.9  # mm

type NetworkMaker = Callable[..., Network]
type Layer = Callable[..., Cloth]
type Links = Mapping[int, tuple[tuple[End, End], ...]]


def route(name: str, kind: Frequency) -> Strand:
    """Make the strand of one route.

    Parameters
    ----------
    name : str
        The route.
    kind : Frequency
        Its class.

    Returns
    -------
    Strand
        The strand.
    """
    return Strand(name=name, kind=kind, routes=(name,))


def shared(kind: Frequency, *routes: str) -> Strand:
    """Make the strand of a class.

    Parameters
    ----------
    kind : Frequency
        The class.
    *routes : str
        The routes it carries.

    Returns
    -------
    Strand
        The strand.
    """
    return Strand(name=kind.value, kind=kind, routes=routes)


def star(
    *, bearings: Mapping[int, float], length: float,
) -> dict[int, tuple[float, float]]:
    """Place nodes round node 0.

    Parameters
    ----------
    bearings : Mapping[int, float]
        Degrees from east, counterclockwise on the ground, by node.
    length : float
        Metres from node 0.

    Returns
    -------
    dict[int, tuple[float, float]]
        Position by node.
    """
    return {0: (0, 0)} | {
        node: (length * cos(radians(way)), length * sin(radians(way)))
        for node, way in bearings.items()
    }


def through(
    *, names: Iterable[str], pairs: Iterable[tuple[int, int]],
) -> tuple[tuple[End, End], ...]:
    """Link each of some strands between pairs of streets.

    Parameters
    ----------
    names : Iterable[str]
        Names of the strands.
    pairs : Iterable[tuple[int, int]]
        The streets, the smaller first.

    Returns
    -------
    tuple[tuple[End, End], ...]
        The links.
    """
    names = tuple(names)
    return tuple(
        ((one, name), (two, name)) for one, two in pairs for name in names
    )


def sharpest_turn(*, line: LineString) -> float:
    """Measure how much a line turns at most from one point to the next.

    Parameters
    ----------
    line : LineString
        The line.

    Returns
    -------
    float
        Degrees.
    """
    moves = np.diff(shapely.get_coordinates(line), axis=0)
    ways = [atan2(y, x) for x, y in moves]
    return max(
        (
            abs(degrees(remainder(after - before, tau)))
            for before, after in pairwise(ways)
        ),
        default=0,
    )


def ends_of(*, line: LineString) -> tuple[Point, Point]:
    """Return the ends of a line.

    Parameters
    ----------
    line : LineString
        The line.

    Returns
    -------
    tuple[Point, Point]
        Its first and last point.
    """
    return Point(line.coords[0]), Point(line.coords[-1])


def laid_on(*, cloth: Cloth, routes: Sequence[str]) -> list[Ribbon]:
    """Find the ribbons of some routes.

    Parameters
    ----------
    cloth : Cloth
        The cloth.
    routes : Sequence[str]
        All the routes that a ribbon carries.

    Returns
    -------
    list[Ribbon]
        The ribbons, those along the streets first.
    """
    return [
        ribbon for ribbon in cloth.ribbons if ribbon.routes == tuple(routes)
    ]


@pytest.fixture(name='lines', scope='module')
def _lines(map_settings: Settings) -> LineSettings:
    """Return the line settings of map.toml.

    Parameters
    ----------
    map_settings : Settings
        Every setting.

    Returns
    -------
    LineSettings
        The settings.
    """
    return map_settings.lines


@pytest.fixture(name='lay_on', scope='module')
def _lay_on(lines: LineSettings) -> Layer:
    """Give a function that lays strands on a network.

    Parameters
    ----------
    lines : LineSettings
        The line settings.

    Returns
    -------
    Layer
        Takes the ``network``, the ``strands`` of each street, and maybe
        the ``links`` and the ``boxes``.
    """
    def build(
        *,
        network: Network,
        strands: Mapping[int, tuple[Strand, ...]],
        links: Links | None = None,
        boxes: Mapping[int, tuple[str, ...]] | None = None,
    ) -> Cloth:
        """Lay the strands.

        Parameters
        ----------
        network : Network
            The network.
        strands : Mapping[int, tuple[Strand, ...]]
            Strands of each street.
        links : Links | None
            Strands that go on into each other, by node.
        boxes : Mapping[int, tuple[str, ...]] | None
            Label of each box.

        Returns
        -------
        Cloth
            The cloth.
        """
        return lay(
            weave=Weave(
                ground=Ground(
                    network=network, chains=(), boxes=boxes or {},
                ),
                strands=strands,
                links=links or {},
            ),
            sheet=SHEET,
            settings=lines,
        )

    return build


def test_lay_strands_do_not_overlap(
    make_network: NetworkMaker, lay_on: Layer,
) -> None:
    """Lines of a street have a gap of 0.2 mm, in the order of the strands."""
    cloth = lay_on(
        network=make_network(
            nodes={1: (-90, 0), 2: (90, 0)}, streets={1: (1, 2)},
        ),
        strands={1: (
            route('A', RARE),
            route('B', FREQUENT),
            route('C', FEW),
            route('D', REGULAR),
            route('E', COACH),
        )},
    )
    assert [ribbon.routes for ribbon in cloth.ribbons] == [
        ('A',), ('B',), ('C',), ('D',), ('E',),
    ]
    assert [ribbon.width for ribbon in cloth.ribbons] == [
        0.4, 1.5, 0.5, 1.05, 0.35,
    ]
    heights = [ribbon.line.centroid.y for ribbon in cloth.ribbons]
    assert np.diff(heights) == pytest.approx(
        [
            (one.width + two.width) / 2 + 0.2
            for one, two in pairwise(cloth.ribbons)
        ],
        abs=0.01,
    )
    outer = heights[0] - 0.4 / 2, heights[-1] + 0.35 / 2
    assert sum(outer) / 2 == pytest.approx(100, abs=0.01)


def test_lay_curve_keeps_the_gap(lay_on: Layer) -> None:
    """Lines stay side by side round a bend of the street."""
    angles = np.linspace(0, np.pi, 90)
    line = LineString(np.column_stack([
        30 * np.cos(angles), 30 * np.sin(angles),
    ]))
    cloth = lay_on(
        network=Network(
            nodes={1: Point(30, 0), 2: Point(line.coords[-1])},
            streets={1: Street(start=1, end=2, line=line)},
        ),
        strands={1: (
            route('A', FREQUENT), route('B', REGULAR), route('C', FREQUENT),
        )},
    )
    for one, two in pairwise(cloth.ribbons):
        gaps = shapely.distance(
            shapely.points(shapely.get_coordinates(one.line)), two.line,
        )
        assert gaps == pytest.approx((1.5 + 1.05) / 2 + 0.2, abs=0.02)
    assert max(
        sharpest_turn(line=ribbon.line) for ribbon in cloth.ribbons
    ) < 10


def street_of(*points: tuple[float, float]) -> Network:
    """Make a network of one street.

    Parameters
    ----------
    *points : tuple[float, float]
        Points of its line in metres.

    Returns
    -------
    Network
        The network.
    """
    return Network(
        nodes={1: Point(points[0]), 2: Point(points[-1])},
        streets={1: Street(start=1, end=2, line=LineString(points))},
    )


def test_lay_corner_is_round_on_the_inside(lay_on: Layer) -> None:
    """The lines on the inside of a corner go round it smoothly."""
    angles = np.linspace(0, np.pi / 2, 20)
    corner = [(20 - cos(way), sin(way)) for way in angles]
    cloth = lay_on(
        network=street_of((19, -30), *corner, (50, 1)),
        strands={1: tuple(route(name, REGULAR) for name in 'ABCDE')},
    )
    for ribbon in cloth.ribbons:
        assert sharpest_turn(line=ribbon.line) < 10
    for one, two in pairwise(cloth.ribbons):
        assert 1.24 < one.line.distance(two.line) < 1.26
    assert cloth.ribbons[-1].line.length < cloth.ribbons[0].line.length


@pytest.mark.parametrize('size', [0.1, 1, 2, 3, 5, 8])
@pytest.mark.parametrize('length', [0.1, 3, 10])
def test_lay_street_that_turns_back(
    lay_on: Layer, size: float, length: float,
) -> None:
    """Each line goes from end to end where a wide bundle turns back."""
    turn = [
        (length + size * sin(way), size * cos(way))
        for way in np.linspace(0, np.pi, 30)
    ]
    cloth = lay_on(
        network=street_of((0, size), *turn, (0, -size)),
        strands={1: tuple(route(name, FREQUENT) for name in 'ABCDE')},
    )
    for ribbon, shift in zip(cloth.ribbons, (3.4, 1.7, 0, -1.7, -3.4)):
        ends = [
            Point(100, 100 - size - shift), Point(100, 100 + size + shift),
        ]
        for tip, end in zip(ends_of(line=ribbon.line), ends):
            assert tip.distance(end) <= abs(shift) + 1.6
        assert ribbon.line.length > 0


def test_lay_street_that_almost_closes(lay_on: Layer) -> None:
    """A loop with a narrow neck is not cut off at the neck."""
    loop = [
        (6 * sin(way), 6 * cos(way) + 8)
        for way in np.linspace(radians(192), radians(528), 60)
    ]
    network = street_of((-1.3, -20), *loop, (1.3, -20))
    cloth = lay_on(
        network=network,
        strands={1: (route('A', COACH), route('B', COACH))},
    )
    for ribbon in cloth.ribbons:
        assert ribbon.line.length == pytest.approx(
            network.streets[1].line.length, abs=4,
        )


@pytest.mark.parametrize('bearing', [0, 45, 90, 180, 250])
def test_lay_left_is_left(
    make_network: NetworkMaker, lay_on: Layer, bearing: float,
) -> None:
    """The first strand is on the left for whoever leaves the start."""
    cloth = lay_on(
        network=make_network(
            nodes=star(bearings={1: bearing}, length=80),
            streets={1: (0, 1)},
        ),
        strands={1: (route('A', REGULAR), route('B', REGULAR))},
    )
    first, second = (ribbon.line for ribbon in cloth.ribbons)
    start, end = ends_of(line=first)
    ahead = end.x - start.x, end.y - start.y
    across = second.coords[0][0] - start.x, second.coords[0][1] - start.y
    assert ahead == pytest.approx(
        (80 * cos(radians(bearing)), -80 * sin(radians(bearing))), abs=0.01,
    )
    assert ahead[0] * across[1] - ahead[1] * across[0] > 0


def test_lay_bends_meet_their_lines(
    make_network: NetworkMaker, lay_on: Layer,
) -> None:
    """A bend goes from the end of one line to the end of the other."""
    pairs = ((1, 3), (2, 4), (1, 2), (3, 4))
    links = through(names=('A', 'B'), pairs=pairs)
    cloth = lay_on(
        network=make_network(
            nodes=star(bearings={1: 0, 2: 90, 3: 180, 4: 270}, length=80),
            streets=CROSS,
        ),
        strands={
            1: (route('A', FREQUENT), route('B', HOURLY)),
            2: (route('B', HOURLY), route('A', FREQUENT)),
            3: (route('B', HOURLY), route('A', FREQUENT)),
            4: (route('B', HOURLY), route('A', FREQUENT)),
        },
        links={0: links},
    )
    along, bends = cloth.ribbons[:8], cloth.ribbons[8:]
    order = [
        (street, ribbon.routes[0])
        for street, ribbon in zip((1, 1, 2, 2, 3, 3, 4, 4), along)
    ]
    assert len(bends) == len(links)
    for link, bend in zip(links, bends):
        for end, tip in zip(link, ends_of(line=bend.line)):
            gaps = [
                tip.distance(spot)
                for spot in ends_of(line=along[order.index(end)].line)
            ]
            assert min(gaps) < 0.05
        assert sharpest_turn(line=bend.line) < 20
        assert bend.line.is_simple
    assert not cloth.tight


def swap_sides(*, one: LineString, two: LineString) -> bool:
    """Tell whether two lines cross after they have parted.

    Parameters
    ----------
    one, two : LineString
        The lines, from the same side of a junction.

    Returns
    -------
    bool
        Whether the first is off the second before it meets it for the
        last time.
    """
    meets = shapely.get_parts(one.intersection(two))
    if not meets.size:
        return False
    last = max(one.project(meet.centroid) for meet in meets)
    before = shapely.line_interpolate_point(one, np.linspace(0, last, 50))
    return bool((shapely.distance(before, two) > 0.1).any())


@pytest.mark.parametrize(('bearing', 'most'), [
    (-30, 1), (-20, 0), (-10, 0), (0, 0), (10, 0), (20, 0), (30, 0),
])
@pytest.mark.parametrize('length', [20, 80])
def test_lay_bends_between_two_streets_keep_their_order(
    make_network: NetworkMaker,
    lay_on: Layer,
    bearing: float,
    most: int,
    length: float,
) -> None:
    """Bends from a narrow bundle to a wide one hardly ever cross."""
    narrow = (
        shared(REGULAR, 'A', 'B'),
        shared(RARE, *'CDEFG'),
        shared(FREQUENT, *'HIJK'),
        shared(HOURLY, *'LMN'),
        shared(FEW, *'OPQRST'),
        shared(COACH, 'U'),
    )
    fan = [(strand, name) for strand in narrow for name in strand.routes]
    cloth = lay_on(
        network=make_network(
            nodes=star(bearings={1: 180, 2: bearing}, length=length),
            streets={1: (1, 0), 2: (0, 2)},
        ),
        strands={
            1: narrow,
            2: tuple(route(name, strand.kind) for strand, name in fan),
        },
        links={0: tuple(
            ((1, strand.name), (2, name)) for strand, name in fan
        )},
    )
    bends = cloth.ribbons[-len(fan):]
    crossed = [
        (one.routes, two.routes)
        for one, two in combinations(bends, 2)
        if swap_sides(one=one.line, two=two.line)
    ]
    assert len(crossed) <= most
    assert max(sharpest_turn(line=bend.line) for bend in bends) < 15


@pytest.mark.parametrize(('bearing', 'length', 'most', 'longest'), [
    (-30, 8, 0, 42), (-60, 8, 0, 42), (0, 5, 2, 20),
])
def test_lay_bends_between_three_streets_keep_their_order(
    make_network: NetworkMaker,
    lay_on: Layer,
    *,
    bearing: float,
    length: float,
    most: int,
    longest: float,
) -> None:
    """A line that turns back is moved off its neighbours, if that helps."""
    back, on = route('A', HOURLY), route('B', HOURLY)
    others = route('C', REGULAR), route('D', FREQUENT)
    over = route('E', REGULAR)
    cloth = lay_on(
        network=make_network(
            nodes=star(bearings={1: 180, 2: 160, 3: bearing}, length=length),
            streets={1: (1, 0), 2: (0, 2), 3: (0, 3)},
        ),
        strands={
            1: (back, on, *others),
            2: (back, over),
            3: (over, on, *others),
        },
        links={0: (
            ((1, 'A'), (2, 'A')),
            ((2, 'E'), (3, 'E')),
            *through(names='BCD', pairs=((1, 3),)),
        )},
    )
    lines = [ribbon.line for ribbon in cloth.ribbons[-5:]]
    assert sum(one.crosses(two) for one, two in combinations(lines, 2)) <= most
    assert sum(line.length for line in lines) < longest
    assert max(sharpest_turn(line=line) for line in lines) < 20


def test_lay_bend_leaves_the_way_its_line_goes(
    make_network: NetworkMaker, lay_on: Layer,
) -> None:
    """There is no corner where a bend meets its lines."""
    cloth = lay_on(
        network=make_network(
            nodes=star(bearings={1: 0, 2: 70}, length=80),
            streets={1: (1, 0), 2: (0, 2)},
        ),
        strands={1: (route('A', REGULAR),), 2: (route('A', REGULAR),)},
        links={0: (((1, 'A'), (2, 'A')),)},
    )
    one, two, bend = (ribbon.line for ribbon in cloth.ribbons)
    whole = LineString([*one.coords, *bend.coords[1:-1], *two.coords])
    assert sharpest_turn(line=whole) < 10
    assert whole.is_simple


@pytest.mark.parametrize('bearing', [40, 70, 100, 130])
@pytest.mark.parametrize('place', [0, 5])
def test_lay_bend_far_from_its_corner(
    make_network: NetworkMaker, lay_on: Layer, bearing: float, place: int,
) -> None:
    """A bend stays gentle where one line has farther to go to the corner."""
    fill = tuple(route(name, FREQUENT) for name in 'BCDEF')
    strands = (*fill[:place], route('A', FREQUENT), *fill[place:])
    cloth = lay_on(
        network=make_network(
            nodes=star(bearings={1: 180, 2: bearing, 3: -90}, length=60),
            streets={1: (1, 0), 2: (0, 2), 3: (0, 3)},
        ),
        strands={1: strands, 2: strands[::-1], 3: fill[:3]},
        links={0: (((1, 'A'), (2, 'A')),)},
    )
    bend = cloth.ribbons[-1].line
    assert sharpest_turn(line=bend) < 20
    assert bend.is_simple


def test_lay_bend_without_room(
    make_network: NetworkMaker, lay_on: Layer,
) -> None:
    """A bend between short streets is as gentle as it can be."""
    strands = tuple(route(name, REGULAR) for name in 'ABCD')
    cloth = lay_on(
        network=make_network(
            nodes=star(bearings={1: 180, 2: 100}, length=6),
            streets={1: (1, 0), 2: (0, 2)},
        ),
        strands={1: strands, 2: strands[::-1]},
        links={0: (((1, 'A'), (2, 'A')), ((1, 'D'), (2, 'D')))},
    )
    for ribbon in cloth.ribbons[-2:]:
        assert sharpest_turn(line=ribbon.line) < 45


def test_lay_bend_takes_the_lesser_class(
    make_network: NetworkMaker, lay_on: Layer,
) -> None:
    """A bend has the class, the width and the routes that go round it."""
    cloth = lay_on(
        network=make_network(
            nodes=star(bearings={1: 0, 2: 180}, length=80),
            streets={1: (0, 1), 2: (2, 0)},
        ),
        strands={
            1: (shared(REGULAR, 'A', 'B', 'C'),),
            2: (shared(COACH, 'B', 'C', 'D'),),
        },
        links={0: (((1, 'regular'), (2, 'coach')),)},
    )
    bend = cloth.ribbons[-1]
    assert (bend.kind, bend.width, bend.routes) == (COACH, 0.35, ('B', 'C'))


def test_lay_tips(make_network: NetworkMaker, lay_on: Layer) -> None:
    """Each bend starts and ends where the strands at its tips do."""
    cloth = lay_on(
        network=make_network(
            nodes=star(bearings={1: 0, 2: 180, 3: 100}, length=80),
            streets={1: (0, 1), 2: (2, 0), 3: (3, 0)},
        ),
        strands={
            1: (shared(REGULAR, 'A', 'B'),),
            2: (route('A', REGULAR),),
            3: (route('B', REGULAR),),
        },
        links={0: (
            ((1, 'regular'), (2, 'A')), ((1, 'regular'), (3, 'B')),
        )},
    )
    along, bends = cloth.ribbons[:3], cloth.ribbons[3:]
    places = {
        tip: place
        for ribbon in along
        for tip, place in zip(
            ribbon.tips, ends_of(line=ribbon.line), strict=True,
        )
    }
    assert len(places) == 6
    assert [bend.tips for bend in bends] == [
        (((1, 'regular'), 0), ((2, 'A'), 1)),
        (((1, 'regular'), 0), ((3, 'B'), 1)),
    ]
    for bend in bends:
        for tip, place in zip(
            bend.tips, ends_of(line=bend.line), strict=True,
        ):
            assert places[tip].distance(place) < 0.05


@pytest.mark.parametrize(
    ('strands', 'tight'),
    [
        (tuple(route(name, REGULAR) for name in 'ABCDE'), (0,)),
        ((route('A', RARE), route('B', RARE)), ()),
    ],
)
def test_lay_reports_a_crowded_junction(
    make_network: NetworkMaker,
    lay_on: Layer,
    strands: tuple[Strand, ...],
    tight: tuple[int, ...],
) -> None:
    """Bundles of 6 mm do not fit on streets of 2 mm; those of 1 mm do."""
    cloth = lay_on(
        network=make_network(
            nodes=star(bearings={1: 0, 2: 90, 3: 180, 4: 270}, length=2),
            streets=CROSS,
        ),
        strands=dict.fromkeys(CROSS, strands),
        links={0: through(names='AB', pairs=[(1, 3), (2, 4)])},
    )
    assert cloth.tight == tight
    assert len(cloth.ribbons) == 4 * len(strands) + 4
    assert all(ribbon.line.length > 0 for ribbon in cloth.ribbons)


def test_lay_bundles_are_clear_of_each_other(
    make_network: NetworkMaker, lay_on: Layer,
) -> None:
    """Bundles stop where the next one is 0.7 mm away."""
    strands = tuple(route(name, FREQUENT) for name in 'ABCD')
    cloth = lay_on(
        network=make_network(
            nodes=star(bearings={1: 0, 2: 40}, length=80),
            streets={1: (0, 1), 2: (0, 2)},
        ),
        strands={1: strands, 2: strands},
    )
    one, two = (
        shapely.union_all([
            ribbon.line.buffer(ribbon.width / 2, cap_style='flat')
            for ribbon in ribbons
        ])
        for ribbons in (cloth.ribbons[:4], cloth.ribbons[4:])
    )
    assert 0.65 < one.distance(two) < 1.4


def test_lay_dead_end_reaches_its_node(
    make_network: NetworkMaker, lay_on: Layer,
) -> None:
    """A line that nothing meets goes to the very end of its street."""
    cloth = lay_on(
        network=make_network(
            nodes={1: (-50, 0), 2: (50, 0)}, streets={1: (1, 2)},
        ),
        strands={1: (route('A', REGULAR),)},
    )
    assert shapely.get_coordinates(cloth.ribbons[0].line)[[0, -1]] == (
        pytest.approx(np.array([[50, 100], [150, 100]]))
    )


def label_box(
    *, shape: shapely.Polygon, label: Sequence[str],
) -> shapely.Polygon:
    """Return the rectangle of a label in the middle of a shape.

    Parameters
    ----------
    shape : shapely.Polygon
        The shape.
    label : Sequence[str]
        Lines of the label.

    Returns
    -------
    shapely.Polygon
        The rectangle in mm.
    """
    middle = shape.centroid
    wide = max(map(len, label)) * TYPE * 0.63 + 0.8
    high = len(label) * TYPE * 1.15 + 0.6
    return shapely.box(
        middle.x - wide / 2,
        middle.y - high / 2,
        middle.x + wide / 2,
        middle.y + high / 2,
    )


@pytest.mark.parametrize(
    'label', [('Bus',), ('Drummer', 'Street'), ('A very long name',)],
)
def test_lay_box(
    make_network: NetworkMaker, lay_on: Layer, label: tuple[str, ...],
) -> None:
    """Lines stop inside the outline of a box, and nothing bends there."""
    names = 'ABCDEF'
    cloth = lay_on(
        network=make_network(
            nodes=star(bearings={1: 0, 2: 100, 3: 170, 4: 185}, length=80),
            streets=CROSS,
        ),
        strands=dict.fromkeys(
            CROSS, tuple(route(name, FREQUENT) for name in names),
        ),
        links={0: through(names=names, pairs=[(1, 3), (2, 4)])},
        boxes={0: label},
    )
    outline = cloth.outlines[0]
    assert len(cloth.ribbons) == 4 * 6
    for place, ribbon in enumerate(cloth.ribbons):
        near = ends_of(line=ribbon.line)[(place // 6) % 2]
        assert near.buffer(ribbon.width / 2).within(outline.buffer(0.45))
        assert near.within(outline)
    assert label_box(shape=outline, label=label).within(outline.buffer(0.01))
    assert outline.convex_hull.equals(outline)
    assert outline.contains(Point(100, 100))
    assert (cloth.labels, cloth.tight) == ({0: label}, ())


def test_lay_box_grows_for_its_label(
    make_network: NetworkMaker, lay_on: Layer,
) -> None:
    """The label has its room in the middle of a box that few lines reach."""
    label = ('Madingley Road', 'Park & Ride')
    cloth = lay_on(
        network=make_network(
            nodes=star(bearings={1: 20, 2: 80}, length=80),
            streets={1: (0, 1), 2: (0, 2)},
        ),
        strands={1: (route('A', FREQUENT),), 2: (route('B', FREQUENT),)},
        boxes={0: label},
    )
    outline = cloth.outlines[0]
    assert label_box(shape=outline, label=label).within(outline.buffer(0.01))


def test_lay_crowded_box_is_not_tight(
    make_network: NetworkMaker, lay_on: Layer,
) -> None:
    """A box covers the bundles that have no room."""
    strands = tuple(route(name, REGULAR) for name in 'ABCDE')
    cloth = lay_on(
        network=make_network(
            nodes=star(bearings={1: 0, 2: 90, 3: 180, 4: 270}, length=2),
            streets=CROSS,
        ),
        strands=dict.fromkeys(CROSS, strands),
        boxes={0: ('Bus',)},
    )
    assert not cloth.tight


def test_lay_thin_line_does_not_swell_a_box(
    make_network: NetworkMaker, lay_on: Layer,
) -> None:
    """One dashed line close to a wide bundle leaves the box as it was."""
    wide = tuple(route(name, FREQUENT) for name in 'ABCDEFG')
    network = make_network(
        nodes=star(bearings={1: 0, 2: 180, 3: 13}, length=90),
        streets={1: (0, 1), 2: (2, 0), 3: (0, 3)},
    )
    sizes = []
    for thin in ((), (route('Z', RARE),)):
        west, north, east, south = lay_on(
            network=network,
            strands={
                1: (*wide, route('H', REGULAR)),
                2: (*wide, route('H', REGULAR)),
                3: thin,
            },
            boxes={0: ('Bus', 'Station')},
        ).outlines[0].bounds
        sizes.append((east - west, south - north))
    assert sizes[1] == pytest.approx(sizes[0], abs=2)


def test_lay_turning_back(
    make_network: NetworkMaker, lay_on: Layer,
) -> None:
    """A route that goes back along its street, or almost, has a line."""
    cloth = lay_on(
        network=make_network(
            nodes=star(bearings={1: 0, 2: 180, 3: 178}, length=80),
            streets={1: (0, 1), 2: (2, 0), 3: (0, 3)},
        ),
        strands={
            1: (route('A', REGULAR),),
            2: (route('A', REGULAR),),
            3: (route('A', REGULAR),),
        },
        links={0: (((1, 'A'), (2, 'A')), ((2, 'A'), (3, 'A')))},
    )
    assert len(cloth.ribbons) == 5
    for ribbon in cloth.ribbons:
        points = shapely.get_coordinates(ribbon.line)
        assert np.isfinite(points).all()
        assert np.hypot(*np.diff(points, axis=0).T).min() > 0


def test_lay_leaves_out_streets_far_from_the_sheet(
    make_network: NetworkMaker, lay_on: Layer,
) -> None:
    """A street 250 m from the extent is not laid, nor is a bend to it."""
    cloth = lay_on(
        network=make_network(
            nodes={
                1: (0, 0), 2: (340, 0), 3: (360, 0), 4: (500, 0),
            },
            streets={1: (1, 2), 2: (2, 3), 3: (3, 4), 4: (4, 3)},
        ),
        strands={
            1: (route('A', REGULAR),),
            2: (route('A', REGULAR),),
            3: (route('A', REGULAR),),
            4: (),
        },
        links={
            2: through(names='A', pairs=[(1, 2)]),
            3: through(names='A', pairs=[(2, 3)]),
        },
        boxes={4: ('Far', 'away')},
    )
    assert len(cloth.ribbons) == 3
    assert max(ribbon.line.bounds[2] for ribbon in cloth.ribbons) < 461
    assert (cloth.outlines, cloth.labels) == ({}, {})


def test_lay_street_without_lines(
    make_network: NetworkMaker, lay_on: Layer,
) -> None:
    """A street with no lines draws nothing and takes no room."""
    cloth = lay_on(
        network=make_network(
            nodes=star(bearings={1: 0, 2: 180, 3: 1}, length=80),
            streets={1: (0, 1), 2: (2, 0), 3: (0, 3)},
        ),
        strands={
            1: (route('A', FREQUENT),), 2: (route('A', FREQUENT),), 3: (),
        },
        links={0: through(names='A', pairs=[(1, 2)])},
    )
    one, two, bend = cloth.ribbons
    assert one.line.distance(two.line) < 10
    assert bend.line.length == pytest.approx(
        hypot(one.line.distance(two.line)), abs=0.01,
    )


def test_lay_same_for_any_order_of_the_tables(
    make_network: NetworkMaker, lines: LineSettings,
) -> None:
    """The order of streets, nodes and links changes nothing."""
    network = make_network(
        nodes=star(bearings={1: 0, 2: 80, 3: 170, 4: 300}, length=30) | {
            5: (60, 5),
        },
        streets={**CROSS, 5: (1, 5)},
    )
    strands = dict.fromkeys(
        network.streets, (route('A', FREQUENT), route('B', FEW)),
    )
    links: dict[int, tuple[tuple[End, End], ...]] = {
        0: through(names='AB', pairs=[(1, 2), (3, 4)]),
        1: through(names='AB', pairs=[(1, 5)]),
    }
    cloths = [
        lay(
            weave=Weave(
                ground=Ground(
                    network=Network(
                        nodes=dict(turn(network.nodes.items())),
                        streets=dict(turn(network.streets.items())),
                    ),
                    chains=(),
                    boxes=dict(turn({3: ('Far',), 4: ('Off',)}.items())),
                ),
                strands=dict(turn(strands.items())),
                links=dict(turn(links.items())),
            ),
            sheet=SHEET,
            settings=lines,
        )
        for turn in (list, lambda items: reversed(list(items)))
    ]
    assert cloths[0] == cloths[1]
    assert list(cloths[0].outlines) == list(cloths[1].outlines)
