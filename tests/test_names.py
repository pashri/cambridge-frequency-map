"""Tests for where the names of places and streets can go."""
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Final

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
from shapely import LineString, Point, box

from cfm.cover import Cover
from cfm.drawing import Tables
from cfm.frequency import Frequency
from cfm.label_settings import LabelSettings, load_labels
from cfm.names import PlaceName, park_and_ride_points, place_items
from cfm.network import Network
from cfm.osm import GRID
from cfm.placing import Item
from cfm.plan import LayoutTables, View
from cfm.ribbons import Cloth, Ribbon
from cfm.sheet import Sheet
from cfm.street_names import StreetName, street_items, street_names

LABELS: Final[LabelSettings] = load_labels(
    path=Path(__file__).parents[1] / 'config' / 'labels.toml',
)
VIEW: Final[View] = View(
    name='main',
    sheet=Sheet(
        width=300, height=100, extent=(540000, 260000, 543000, 261000),
        scale=10000, origin=(0, 0),
    ),
    own=True,
)  # 1 mm is 10 m

type Place = tuple[float, float]


def ground(*points: Place) -> list[Place]:
    """Turn places on the paper into places on the ground.

    Parameters
    ----------
    *points : Place
        Across and down in mm.

    Returns
    -------
    list[Place]
        Eastings and northings.
    """
    return [(540000 + 10 * x, 261000 - 10 * y) for x, y in points]


def cloth_of(
    *lines: Sequence[Place], kind: Frequency = Frequency.REGULAR,
) -> Cloth:
    """Lay a line along each street.

    Parameters
    ----------
    *lines : Sequence[Place]
        Their points in mm. The streets are numbered from 1.
    kind : Frequency
        Their class.

    Returns
    -------
    Cloth
        The lines, 1 mm wide.
    """
    return Cloth(
        ribbons=tuple(
            Ribbon(
                tips=(((street, 'A'), 0), ((street, 'A'), 1)),
                kind=kind, routes=('A:1',), width=1, line=LineString(line),
            )
            for street, line in enumerate(lines, start=1)
        ),
        outlines={}, labels={}, tight=(),
    )


def places_of(*places: tuple[str, str, Place]) -> gpd.GeoDataFrame:
    """List some places.

    Parameters
    ----------
    *places : tuple[str, str, Place]
        Kind, name, and where it is in mm.

    Returns
    -------
    gpd.GeoDataFrame
        The places.
    """
    return gpd.GeoDataFrame(
        {
            'kind': [kind for kind, _, _ in places],
            'name': [name for _, name, _ in places],
        },
        geometry=[Point(*ground(point)) for *_, point in places],
        crs=GRID,
    )


def named(
    *places: tuple[str, str, Place], cloth: Cloth,
) -> dict[str, Item[PlaceName]]:
    """Find where the names of some places can go.

    Parameters
    ----------
    *places : tuple[str, str, Place]
        Kind, name, and where it is in mm.
    cloth : Cloth
        The lines.

    Returns
    -------
    dict[str, Item[PlaceName]]
        The names, with those of the districts of labels.toml left out if
        they are off the sheet.
    """
    return {
        item.thing.name: item
        for item in place_items(
            sheet=VIEW.sheet, cloth=cloth, places=places_of(*places),
            cover=Cover(sheet=VIEW.sheet, cloth=cloth, marks=[]),
            labels=LABELS,
        )
    }


def best(item: Item[PlaceName]) -> tuple[float, float, float, float]:
    """Return where a name goes if it is alone.

    Parameters
    ----------
    item : Item[PlaceName]
        The name.

    Returns
    -------
    tuple[float, float, float, float]
        Left, top, right and bottom in mm.
    """
    left, top, right, bottom = item.rects[int(np.argmin(item.costs))][0]
    return float(left), float(top), float(right), float(bottom)


def test_place_items_village() -> None:
    """A village is named at its middle, or beside a line through it."""
    cloth = cloth_of([(0, 50), (300, 50)])
    items = named(
        ('village', 'Coton', (100, 20)), ('village', 'Milton', (100, 50)),
        ('city', 'Cambridge', (200, 20)), ('village', 'Ely', (400, 20)),
        cloth=cloth,
    )
    assert set(items) == {'Coton', 'Milton'}
    left, top, right, bottom = best(items['Coton'])
    assert ((left + right) / 2, (top + bottom) / 2) == pytest.approx(
        (100, 20), abs=0.01,
    )
    _, top, _, bottom = best(items['Milton'])
    assert bottom < 50 or top > 50


def test_place_items_station_is_beside_its_dot() -> None:
    """The name of a station is clear of its dot, and goes first."""
    items = named(
        ('station', 'Shelford', (100, 20)), ('suburb', 'Romsey', (50, 20)),
        cloth=cloth_of(),
    )
    station = items['Shelford']
    assert station.thing.spot == Point(100, 20)
    assert (station.rank, station.must, station.limit) == (0, True, 30)
    assert not shapely.intersects(
        shapely.box(*station.rects.reshape(-1, 4).T),
        Point(100, 20).buffer(0.6),
    ).any()
    left, *_ = best(station)
    assert left == pytest.approx(101.1)
    assert items['Romsey'].thing.spot is None
    assert (items['Romsey'].rank, items['Romsey'].limit) == (3, 12)


def test_place_items_park_and_ride_on_two_lines() -> None:
    """The name of a Park & Ride can be on one line or two."""
    items = named(
        ('park_and_ride', 'Madingley Road Park & Ride', (100, 20)),
        cloth=cloth_of(),
    )
    assert set(items['Madingley Road Park & Ride'].thing.lines) == {
        ('Madingley Road Park & Ride',), ('Madingley Road', 'Park & Ride'),
    }


def test_place_items_districts() -> None:
    """The districts of labels.toml that are on the sheet are named."""
    sheet = Sheet(
        width=100, height=100, extent=(544000, 260000, 545500, 261500),
        scale=15000, origin=(0, 0),
    )
    cloth = cloth_of()
    items = place_items(
        sheet=sheet, cloth=cloth, places=places_of(),
        cover=Cover(sheet=sheet, cloth=cloth, marks=[]), labels=LABELS,
    )
    assert [item.thing.name for item in items] == ['Arbury']


def test_park_and_ride_points() -> None:
    """Only Park & Rides on the sheet have a dot."""
    assert park_and_ride_points(sheet=VIEW.sheet, places=places_of(
        ('station', 'Shelford', (100, 20)), ('village', 'Coton', (50, 20)),
        ('park_and_ride', 'Milton Park & Ride', (400, 20)),
        ('park_and_ride', 'Madingley Road Park & Ride', (70, 20)),
    )) == [Point(70, 20)]


def streets_of(
    *,
    network: Network,
    lines: Mapping[str, Sequence[Place]],
    coaches: Sequence[str] = (),
    kinds: Mapping[str, str] | None = None,
    called: Mapping[str, str] | None = None,
) -> tuple[LayoutTables, Tables]:
    """Make the tables of some streets with a bus on each.

    Parameters
    ----------
    network : Network
        The merged streets.
    lines : Mapping[str, Sequence[Place]]
        The streets by name, in mm.
    coaches : Sequence[str]
        Streets that only a coach uses.
    kinds : Mapping[str, str] | None
        Kinds of the streets that are not residential.
    called : Mapping[str, str] | None
        Names of the streets whose key in `lines` is not their name.

    Returns
    -------
    tuple[LayoutTables, Tables]
        The tables. One bus an hour runs on each merged street.
    """
    names = list(lines)
    empty = pd.DataFrame()
    return LayoutTables(
        network=network,
        chains=(),
        counts=pd.DataFrame({
            'street': list(network.streets),
            'route': 'A:1',
            'hourly': 1.0,
        }),
        routes={}, tagged={},
    ), Tables(
        base=gpd.GeoDataFrame(), places=gpd.GeoDataFrame(),
        streets=gpd.GeoDataFrame(
            {
                'edge_id': names,
                'name': [(called or {}).get(name, name) for name in names],
                'kind': [
                    (kinds or {}).get(name, 'residential') for name in names
                ],
            },
            geometry=[LineString(ground(*lines[name])) for name in names],
            crs=GRID,
        ),
        stops=gpd.GeoDataFrame(),
        patterns=pd.DataFrame({
            'pattern_id': ['bus', 'coach'], 'coach': [False, True],
        }),
        week={'monday': '', 'feed_version': '', 'extract_time': ''},
        steps=pd.DataFrame({
            'pattern_id': [
                'coach' if name in coaches else 'bus' for name in names
            ],
            'edge_id': names,
        }),
        calls=empty, checks=empty,
    )


@pytest.fixture(name='find')
def _find(
    make_network: Callable[..., Network],
) -> Callable[..., dict[str, list[Item[StreetName]]]]:
    """Return a way to find where the names of streets can go.

    Parameters
    ----------
    make_network : Callable[..., Network]
        Joins nodes with straight streets.

    Returns
    -------
    Callable[..., dict[str, list[Item[StreetName]]]]
        Takes the ends of one merged street in mm and what `streets_of`
        takes, and returns the items by name.
    """
    def find(
        start: Place, end: Place, **options: object,
    ) -> dict[str, list[Item[StreetName]]]:
        one, two = ground(start, end)
        network = make_network(nodes={1: one, 2: two}, streets={1: (1, 2)})
        cloth = cloth_of([start, end])
        layout, tables = streets_of(
            network=network, **options,  # type: ignore[arg-type]
        )
        found: dict[str, list[Item[StreetName]]] = {}
        for item in street_items(
            view=VIEW, cloth=cloth, layout=layout,
            names=street_names(network=network, tables=tables),
            cover=Cover(sheet=VIEW.sheet, cloth=cloth, marks=[]),
            settings=LABELS.names,
        ):
            found.setdefault(item.thing.name, []).append(item)
        return found

    return find


@pytest.mark.parametrize(
    ('start', 'end'),
    [
        ((50, 50), (130, 50)), ((130, 50), (50, 50)),
        ((100, 90), (100, 10)), ((60, 80), (120, 20)),
    ],
)
def test_street_items_read_left_to_right(
    find: Callable[..., dict[str, list[Item[StreetName]]]],
    start: Place,
    end: Place,
) -> None:
    """A street's name is beside its line and never upside down."""
    line = [start, end]
    (item,) = find(start, end, lines={'Mill Road': line})['Mill Road']
    assert len(item.costs)
    assert len(item.thing.paths) == len(item.costs)
    for path, rects in zip(item.thing.paths, item.rects, strict=True):
        first, last = path.coords[0], path.coords[-1]
        assert last[0] > first[0] - 1e-6
        assert last[0] > first[0] + 1e-6 or last[1] < first[1]
        assert LineString(line).distance(path) < 5
        assert shapely.length(shapely.intersection(
            shapely.box(*rects.T), LineString(line),
        )).sum() < 1


def test_street_items_too_short(
    find: Callable[..., dict[str, list[Item[StreetName]]]],
) -> None:
    """A street that is shorter than its name has nowhere for it."""
    (item,) = find(
        (50, 50), (60, 50), lines={'Corn Exchange Street': [
            (50, 50), (60, 50),
        ]},
    )['Corn Exchange Street']
    assert item.costs.size == 0


def test_street_items_long_street_twice(
    find: Callable[..., dict[str, list[Item[StreetName]]]],
) -> None:
    """A very long street is named twice, far apart."""
    items = find(
        (10, 50), (290, 50), lines={'Huntingdon Road': [(10, 50), (290, 50)]},
    )['Huntingdon Road']
    assert len(items) == 2
    assert items[0].twins == items[1].twins
    assert items[0].apart[0] == 110 and items[0].apart[1] > 1000


def test_street_items_one_name_in_two_villages(
    find: Callable[..., dict[str, list[Item[StreetName]]]],
) -> None:
    """Streets far apart that share a name are each named where they are."""
    items = find((10, 50), (290, 50), lines={
        'High Street': [(10, 50.5), (70, 50.5)],
        'Mill Road': [(70, 50.5), (200, 50.5)],
        'high': [(200, 50.5), (270, 50.5)],
    }, called={'high': 'High Street'})['High Street']
    assert len(items) == 2
    assert items[0].twins != items[1].twins
    assert {item.name for item in items} == {
        'High Street (540400 260500)', 'High Street (542360 260500)',
    }
    sides = sorted(item.rects[..., 0].mean() for item in items)
    assert sides[0] < 70 and sides[1] > 200


def test_street_items_gap_in_a_street(
    find: Callable[..., dict[str, list[Item[StreetName]]]],
) -> None:
    """A short gap does not make two streets of one."""
    (item,) = find((10, 50), (290, 50), lines={
        'High Street': [(10, 50.5), (60, 50.5)],
        'Mill Road': [(60, 50.5), (80, 50.5)],
        'high': [(80, 50.5), (130, 50.5)],
    }, called={'high': 'High Street'})['High Street']
    assert item.name == 'High Street'


def test_street_items_only_streets_with_buses(
    find: Callable[..., dict[str, list[Item[StreetName]]]],
) -> None:
    """Streets of coaches are not named."""
    assert not find(
        (50, 50), (130, 50), lines={'M11': [(50, 50), (130, 50)]},
        coaches=['M11'],
    )


def test_street_items_busway(
    find: Callable[..., dict[str, list[Item[StreetName]]]],
) -> None:
    """The Busway is named again and again, clear of the street's edge."""
    items = find(
        (10, 50), (290, 50), lines={'old': [(10, 50), (290, 50)]},
        called={'old': 'Cambridgeshire Guided Busway'},
        kinds={'old': 'bus_guideway'},
    )['Guided Busway']
    assert len(items) == 3
    assert items[0].apart[0] == 110
    away = shapely.distance(
        shapely.box(*np.concatenate(items[0].rects).T),
        LineString([(10, 50), (290, 50)]),
    )
    assert away.min() > 1
    assert not find(
        (50, 50), (130, 50), lines={
            'Cambridgeshire Guided Busway': [(50, 50), (130, 50)],
        },
    )


def test_street_items_name_changes_on_the_way(
    find: Callable[..., dict[str, list[Item[StreetName]]]],
) -> None:
    """Each name stays on its own stretch, and side streets have none."""
    found = find((20, 50), (180, 50), lines={
        'High Street': [(20, 50.5), (100, 50.5)],
        'Mill Road': [(100, 49.5), (180, 49.5)],
        'Side Lane': [(60, 48), (60, 20)],
    })
    assert set(found) == {'High Street', 'Mill Road'}
    ground_of = {
        name: shapely.union_all(shapely.box(*np.concatenate(items[0].rects).T))
        for name, items in found.items()
    }
    assert ground_of['High Street'].within(box(15, 0, 105, 100))
    assert ground_of['Mill Road'].within(box(95, 0, 185, 100))
