"""Tests for planning the lines of each drawing."""
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Final

import pandas as pd
import pytest
from shapely import LineString, Point, Polygon

from cfm.corrections import Area, BusBox, Corrections
from cfm.frequency import Frequency
from cfm.network import Network, StreetChain, Visit
from cfm.plan import LayoutTables, View, plan_view, views
from cfm.ribbons import Cloth, Ribbon
from cfm.settings import Settings

NONE: Final[Corrections] = Corrections(
    joins=(), collapses=(), keeps=(), boxes=(), areas=(), shared=(),
)
SIX: Final[tuple[str, ...]] = tuple(f'SCCM:{number}' for number in range(6))
MIDDLE: Final[Point] = Point(546000, 256000)

type Kinds = Mapping[int, Mapping[str, str]]


@pytest.fixture(name='by_name', scope='module')
def _by_name(map_settings: Settings) -> dict[str, View]:
    """Return the drawings of map.toml.

    Parameters
    ----------
    map_settings : Settings
        The settings.

    Returns
    -------
    dict[str, View]
        The drawings by name.
    """
    return {view.name: view for view in views(settings=map_settings)}


def tables_of(
    *,
    network: Network,
    kinds: Kinds,
    chains: Mapping[str, Sequence[int]] | None = None,
) -> LayoutTables:
    """Make the tables of a small network.

    Parameters
    ----------
    network : Network
        The network.
    kinds : Kinds
        Class of each route on each street, as text.
    chains : Mapping[str, Sequence[int]] | None
        Streets that each route follows forward.

    Returns
    -------
    LayoutTables
        The tables. Each route has one pattern, with its name.
    """
    return LayoutTables(
        network=network,
        chains=tuple(
            StreetChain(
                pattern_id=route,
                run=0,
                piece=0,
                visits=tuple(
                    Visit(street=street, forward=True, begin=0, end=1)
                    for street in streets
                ),
            )
            for route, streets in (chains or {}).items()
        ),
        counts=pd.DataFrame(
            [
                (street, route, kind)
                for street, routes in kinds.items()
                for route, kind in routes.items()
            ],
            columns=['street', 'route', 'kind'],
        ),
        routes={route: route for route in chains or {}},
        tagged={route: route for route in chains or {}},
    )


@pytest.fixture(name='one_street')
def _one_street(make_network: Callable[..., Network]) -> LayoutTables:
    """Return a street in the hospital inset with six regular routes.

    Parameters
    ----------
    make_network : Callable[..., Network]
        Joins nodes with straight streets.

    Returns
    -------
    LayoutTables
        The tables. The street is 400 m long, round ``MIDDLE``.
    """
    return tables_of(
        network=make_network(
            nodes={1: (545800, 256000), 2: (546200, 256000)},
            streets={1: (1, 2)},
        ),
        kinds={1: dict.fromkeys(SIX, 'regular')},
    )


def test_views(by_name: dict[str, View]) -> None:
    """There are four drawings, and the insets have the size they ask."""
    assert list(by_name) == [
        'main', 'centre', 'station', 'hospital',
    ]
    assert [view.own for view in by_name.values()] == [
        False, True, True, True,
    ]
    assert by_name['main'].sheet.frame == (27, 27, 567, 599)
    assert by_name['centre'].sheet.frame == (0, 0, 140, 160)
    assert by_name['station'].sheet.frame == (0, 0, 90, 160)
    assert by_name['hospital'].sheet.frame == (0, 0, 180, 160)
    assert by_name['centre'].sheet.scale == 10000


def test_plan_view_main_and_inset_differ(
    by_name: dict[str, View],
    one_street: LayoutTables,
    map_settings: Settings,
) -> None:
    """Six routes share a line on the main map and not in the inset."""
    for name, routes in (
        ('main', [SIX]), ('hospital', [(route,) for route in SIX]),
    ):
        cloth, problems = plan_view(
            view=by_name[name],
            tables=one_street,
            corrections=NONE,
            settings=map_settings,
        )
        assert sorted(ribbon.routes for ribbon in cloth.ribbons) == routes
        assert {ribbon.kind for ribbon in cloth.ribbons} == {
            Frequency.REGULAR,
        }
        assert not problems


def test_plan_view_members(
    by_name: dict[str, View],
    make_network: Callable[..., Network],
    map_settings: Settings,
) -> None:
    """A shared line knows which of its routes are on each street."""
    tables = tables_of(
        network=make_network(
            nodes={
                1: (545400, 256000), 2: (546000, 256000), 3: (546600, 256000),
            },
            streets={1: (1, 2), 2: (2, 3)},
        ),
        kinds={1: {'WHIP:U1': 'frequent'}, 2: {'WHIP:U1': 'regular'}},
        chains={'WHIP:U1': [1], 'WHIP:U2': [1, 2]},
    )
    cloth, _ = plan_view(
        view=by_name['hospital'],
        tables=replace(
            tables, routes=dict.fromkeys(tables.routes, 'WHIP:U1'),
        ),
        corrections=NONE,
        settings=map_settings,
    )
    assert cloth.members == {
        1: {'WHIP:U1': ('WHIP:U1', 'WHIP:U2')}, 2: {'WHIP:U1': ('WHIP:U2',)},
    }


@pytest.mark.parametrize(
    ('named', 'lines'), [('hospital', 1), ('centre', 6)],
)
def test_plan_view_areas_of_the_view(
    *,
    by_name: dict[str, View],
    one_street: LayoutTables,
    map_settings: Settings,
    named: str,
    lines: int,
) -> None:
    """An area counts only in the views that it names."""
    area = Area(name='Middle', centre=MIDDLE, radius=50, views=(named,))
    cloth, _ = plan_view(
        view=by_name['hospital'],
        tables=one_street,
        corrections=Corrections(
            joins=(), collapses=(), keeps=(), boxes=(), areas=(area,),
            shared=(),
        ),
        settings=map_settings,
    )
    assert len(cloth.ribbons) == lines


@pytest.mark.parametrize(('named', 'place', 'found'), [
    ('hospital', MIDDLE, []),
    ('hospital', Point(546000, 257000), [
        'hospital: by_class "Middle": no street under 600 m has its middle '
        'in it',
    ]),
    ('main', MIDDLE, [
        'main: by_class "Middle": does nothing in this drawing',
    ]),
])
def test_plan_view_reports_an_idle_area(
    *,
    by_name: dict[str, View],
    one_street: LayoutTables,
    map_settings: Settings,
    named: str,
    place: Point,
    found: list[str],
) -> None:
    """An area that changes nothing is named, in the views it asks for."""
    area = Area(name='Middle', centre=place, radius=50, views=(named,))
    assert [
        problem
        for view in by_name.values()
        for problem in plan_view(
            view=view,
            tables=one_street,
            corrections=replace(NONE, areas=(area,)),
            settings=map_settings,
        )[1]
    ] == found


def test_plan_view_boxes_of_the_view(
    by_name: dict[str, View],
    make_network: Callable[..., Network],
    map_settings: Settings,
) -> None:
    """A box is in the views that it names, and its problems have a place."""
    corrections = Corrections(
        joins=(), collapses=(), keeps=(), areas=(), shared=(),
        boxes=(BusBox(
            name='Stands',
            label=('Bus', 'Stands'),
            points=(
                Point(546000, 256000), Point(546100, 256000),
                Point(546500, 257000),
            ),
            views=('hospital',),
        ),),
    )
    tables = tables_of(
        network=make_network(
            nodes={
                1: (545600, 256000), 2: (546000, 256000),
                3: (546100, 256000), 4: (546500, 256000),
            },
            streets={1: (1, 2), 2: (2, 3), 3: (3, 4)},
        ),
        kinds={street: {'A': 'frequent'} for street in (1, 2, 3)},
        chains={'A': [1, 2, 3]},
    )
    drawn = {
        name: plan_view(
            view=view,
            tables=tables,
            corrections=corrections,
            settings=map_settings,
        )
        for name, view in by_name.items()
    }
    assert {name: list(cloth.labels.values()) for name, (cloth, _) in (
        drawn.items()
    )} == {
        'main': [], 'centre': [], 'station': [],
        'hospital': [('Bus', 'Stands')],
    }
    assert drawn['main'][1] == []
    problem, = drawn['hospital'][1]
    assert problem.startswith('hospital: box "Stands"')
    assert '546500, 257000' in problem


def test_plan_view_reports_the_place_of_a_tight_node(
    by_name: dict[str, View],
    make_network: Callable[..., Network],
    map_settings: Settings,
) -> None:
    """Wide streets that leave a junction almost side by side are named.

    A junction just off the sheet is not.
    """
    tables = tables_of(
        network=make_network(
            nodes={
                1: (545300, 256000), 2: (546000, 256000),
                3: (546700, 256020), 4: (546700, 255980),
            },
            streets={1: (1, 2), 2: (2, 3), 3: (2, 4)},
        ),
        kinds={
            1: {'A': 'frequent', 'B': 'frequent'},
            2: {'A': 'frequent'},
            3: {'B': 'frequent'},
        },
        chains={'A': [1, 2], 'B': [1, 3]},
    )
    _, problems = plan_view(
        view=by_name['main'],
        tables=tables,
        corrections=NONE,
        settings=map_settings,
    )
    assert [problem for problem in problems if 'junction' in problem] == [
        'main: the lines overlap at the junction at 546000, 256000',
    ]
    main = by_name['main']
    _, elsewhere = plan_view(
        view=replace(main, sheet=replace(
            main.sheet, extent=(530000, 250000, 545900, 260000),
        )),
        tables=tables,
        corrections=NONE,
        settings=map_settings,
    )
    assert not elsewhere


def test_plan_view_reports_a_street_that_changes(
    by_name: dict[str, View],
    one_street: LayoutTables,
    map_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A street with other lines after room was made is named."""
    choices = iter([{1: False}, {1: True}])
    monkeypatch.setattr(
        'cfm.plan.choose_modes', lambda **_: next(choices),
    )
    cloth, problems = plan_view(
        view=by_name['main'],
        tables=one_street,
        corrections=NONE,
        settings=map_settings,
    )
    assert len(cloth.ribbons) == 1
    assert problems == [
        'main: the street at 546000, 256000 has a line per class, but room '
        'was made for one per route',
    ]


def ribbon(
    *points: tuple[float, float],
    streets: tuple[int, int],
    kind: Frequency = Frequency.RARE,
    route: str = 'B',
) -> Ribbon:
    """Make a ribbon for the hospital inset.

    Parameters
    ----------
    *points : tuple[float, float]
        Points of its line in mm.
    streets : tuple[int, int]
        The streets it joins, both the same for one along a street.
    kind : Frequency
        Its class.
    route : str
        Its route.

    Returns
    -------
    Ribbon
        The ribbon.
    """
    one, two = streets
    return Ribbon(
        tips=(((one, route), int(one != two)), ((two, route), 0))
        if one != two else (((one, route), 0), ((one, route), 1)),
        kind=kind,
        routes=(route,),
        line=LineString(points),
        width=1.5 if kind == Frequency.FREQUENT else 0.4,
    )


@pytest.fixture(name='problems_of')
def _problems_of(
    by_name: dict[str, View],
    one_street: LayoutTables,
    map_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[..., list[str]]:
    """Return a function that lists the problems of given lines.

    Parameters
    ----------
    by_name : dict[str, View]
        The drawings.
    one_street : LayoutTables
        Any tables.
    map_settings : Settings
        The settings.
    monkeypatch : pytest.MonkeyPatch
        Puts the lines in place of those of the tables.

    Returns
    -------
    Callable[..., list[str]]
        Takes the ribbons, the boxes by node and the left of the frame.
    """
    def problems_of(
        *ribbons: Ribbon,
        boxes: Mapping[int, Polygon] | None = None,
        left: float = 0,
    ) -> list[str]:
        """Plan the hospital inset with some lines.

        Parameters
        ----------
        *ribbons : Ribbon
            The lines.
        boxes : Mapping[int, Polygon] | None
            The boxes.
        left : float
            Left of the frame in mm.

        Returns
        -------
        list[str]
            The problems.
        """
        view = by_name['hospital']
        monkeypatch.setattr('cfm.plan.lay', lambda **_: Cloth(
            ribbons=ribbons, outlines=boxes or {}, labels={}, tight=(),
        ))
        return plan_view(
            view=replace(view, sheet=replace(view.sheet, origin=(left, 0))),
            tables=one_street,
            corrections=NONE,
            settings=map_settings,
        )[1]

    return problems_of


WIDE: Final[Ribbon] = ribbon(
    (50, 50), (60, 50), streets=(1, 1), kind=Frequency.FREQUENT, route='A',
)


@pytest.mark.parametrize(
    ('thin', 'boxes', 'found'),
    [
        (ribbon((45, 50.5), (65, 50.5), streets=(2, 2)), {}, [255595]),
        (ribbon((45, 51.2), (65, 51.2), streets=(2, 2)), {}, []),
        (ribbon((55, 45), (56, 55), streets=(2, 2)), {}, []),
        (ribbon((45, 49), (65, 51), streets=(2, 2)), {}, [255600]),
        (ribbon((60, 50), (52, 50.5), streets=(1, 2), route='A'), {}, []),
        (
            ribbon((45, 50.5), (65, 50.5), streets=(2, 2)),
            {1: Point(55, 50).buffer(8)}, [],
        ),
    ],
    ids=['on it', 'beside it', 'steep', 'slow', 'joined', 'in a box'],
)
def test_plan_view_reports_a_hidden_line(
    thin: Ribbon,
    boxes: Mapping[int, Polygon],
    found: list[int],
    problems_of: Callable[..., list[str]],
) -> None:
    """A line under a wide one is named, unless they join or just cross."""
    assert problems_of(thin, WIDE, boxes=boxes) == [
        'hospital: the frequent line of A hides the rare line of B '
        f'at 545750, {northing}'
        for northing in found
    ]


def test_plan_view_hidden_line_off_the_sheet(
    problems_of: Callable[..., list[str]],
) -> None:
    """A line that is hidden outside the frame is not named."""
    thin = ribbon((45, 50.5), (65, 50.5), streets=(2, 2))
    assert not problems_of(thin, WIDE, left=70)


def test_plan_view_tied_lines_do_not_hide(
    problems_of: Callable[..., list[str]],
) -> None:
    """Lines of one class that a junction makes one do not hide each other."""
    one = ribbon((50, 50), (60, 50), streets=(1, 2))
    two = ribbon((50, 50.2), (60, 50.2), streets=(3, 4))
    tie = ribbon((50, 50), (60, 50.2), streets=(1, 4))
    assert len(problems_of(one, two)) == 1
    assert not problems_of(one, two, tie)
