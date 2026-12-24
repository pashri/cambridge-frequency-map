"""Tests for loading the timetable of the map's extent."""
from collections.abc import Callable
from datetime import date
from itertools import pairwise
from pathlib import Path
from typing import Final

import pytest

from cfm.timetable import Timetable, load_shapes

TIMES: Final[str] = (
    'trip_id,arrival_time,departure_time,stop_id,stop_sequence\n'
)


def test_load_timetable_columns(timetable: Timetable) -> None:
    """The tables have the columns that later stages read."""
    assert timetable.trips.columns.tolist() == [
        'trip_id', 'service_id', 'operator', 'route', 'coach', 'direction',
        'shape_id', 'departure', 'stops', 'times',
    ]
    assert timetable.stops.columns.tolist() == [
        'stop_id', 'name', 'bearing', 'geometry',
    ]
    assert timetable.stops.crs == 'EPSG:27700'
    assert timetable.version == '20261223_053954'
    assert set(timetable.trips['direction']) == {'0', '1'}


def test_load_timetable_keys(timetable: Timetable) -> None:
    """Two operators' routes with one number stay apart."""
    keys = {(row.operator, row.route) for row in timetable.trips.itertuples()}
    assert {('SCCM', '8'), ('SESX', '8')} <= keys


def test_load_timetable_coach_flag(timetable: Timetable) -> None:
    """Coaches are told by their route type."""
    trips = timetable.trips
    assert set(trips.loc[trips['coach'], 'operator']) == {'FLIX'}
    assert not trips.loc[trips['operator'].ne('FLIX'), 'coach'].any()


def test_load_timetable_repeated_call_is_one_stop(
    timetable: Timetable,
) -> None:
    """A stop listed twice in a row is one stop."""
    trips = timetable.trips
    assert any('0500CCITY488' in stops for stops in trips['stops'])
    for stops in trips['stops']:
        assert all(a != b for a, b in pairwise(stops))


def test_load_timetable_repeated_call_keeps_times_in_step(
    load_feed: Callable[..., Timetable],
) -> None:
    """A stop listed twice in a row has one time, the first."""
    trips = load_feed(stop_times=(
        f'{TIMES}T1,10:00:00,10:00:00,S1,0\n'
        'T1,10:05:00,10:05:00,S2,1\n'
        'T1,10:07:00,10:07:00,S2,2\n'
        'T1,10:30:00,10:30:00,FAR,3\n'
    )).trips
    assert trips['stops'].tolist() == [('S1', 'S2', 'FAR')]
    assert trips['times'].tolist() == [(36000, 36300, 37800)]


def test_load_timetable_blank_departure(
    load_feed: Callable[..., Timetable],
) -> None:
    """A trip needs a time at its first stop."""
    with pytest.raises(ValueError, match='invalid literal'):
        load_feed(stop_times=f'{TIMES}T1,,,S1,0\nT1,,10:05:00,S2,1\n')


def test_load_timetable_loop_keeps_both_ends(
    load_feed: Callable[..., Timetable],
) -> None:
    """A stop called at again later is listed again."""
    trips = load_feed(stop_times=(
        f'{TIMES}T1,10:00:00,10:00:00,S1,0\n'
        'T1,10:05:00,10:05:00,S2,1\n'
        'T1,10:09:00,10:09:00,S1,2\n'
    )).trips
    assert trips['stops'].tolist() == [('S1', 'S2', 'S1')]


def test_load_timetable_sorts_by_stop_sequence(
    load_feed: Callable[..., Timetable],
) -> None:
    """Stops and the departure follow the sequence, read as numbers."""
    trips = load_feed(stop_times=(
        f'{TIMES}T1,10:30:00,10:30:00,FAR,10\n'
        'T1,09:58:00,10:00:00,S1,2\n'
        'T1,10:05:00,10:05:00,S2,9\n'
    )).trips
    assert trips['stops'].tolist() == [('S1', 'S2', 'FAR')]
    assert trips['departure'].tolist() == [36000]


def test_load_timetable_drops_trip_outside_extent(
    load_feed: Callable[..., Timetable],
) -> None:
    """A trip needs one stop on the map, and then keeps them all."""
    timetable = load_feed(
        trips='route_id,service_id,trip_id\nR1,WK,T1\nR1,WK,T2\n',
        stop_times=(
            f'{TIMES}T1,10:00:00,10:00:00,FAR,0\n'
            'T1,11:00:00,11:00:00,S1,1\n'
            'T2,10:00:00,10:00:00,FAR,0\n'
            'T2,11:00:00,11:00:00,AWAY,1\n'
        ),
    )
    assert timetable.trips['trip_id'].tolist() == ['T1']
    assert timetable.trips['stops'].tolist() == [('FAR', 'S1')]
    assert timetable.stops['stop_id'].tolist() == ['FAR', 'S1']


@pytest.mark.parametrize(
    ('agency', 'operator'),
    [
        ('agency_id,agency_name,agency_noc\nA1,Stagecoach,SCCM\n', 'SCCM'),
        ('agency_id,agency_name,agency_noc\nA1,Stagecoach,\n', 'A1'),
        ('agency_id,agency_name\nA1,Stagecoach\n', 'A1'),
    ],
)
def test_load_timetable_operator(
    load_feed: Callable[..., Timetable], agency: str, operator: str,
) -> None:
    """The agency id stands in for a missing operator code."""
    assert load_feed(agency=agency).trips['operator'].tolist() == [operator]


def test_load_timetable_bearing_from_naptan(timetable: Timetable) -> None:
    """The way a stop faces comes from NaPTAN."""
    stops = timetable.stops.set_index('stop_id')
    assert stops.loc['0500CCITY320', 'bearing'] == 'SE'


def test_load_timetable_stop_not_in_naptan(
    load_feed: Callable[..., Timetable],
) -> None:
    """A stop that NaPTAN does not have keeps its place in the table."""
    stops = load_feed(stop_times=(
        f'{TIMES}T1,10:00:00,10:00:00,S1,0\n'
        'T1,10:05:00,10:05:00,S2,1\n'
    )).stops
    assert stops['bearing'].tolist() == ['N', '']
    assert stops['name'].tolist() == ['Drummer St', 'Hills Rd']


def test_running(timetable: Timetable) -> None:
    """The Tuesday market bus runs on Tuesday only."""
    tuesday = timetable.running(day=date(2027, 1, 19))
    wednesday = timetable.running(day=date(2027, 1, 20))
    market = ('A2BR', '18')
    assert market in set(zip(tuesday['operator'], tuesday['route']))
    assert market not in set(zip(wednesday['operator'], wednesday['route']))
    assert set(wednesday['service_id']) <= timetable.calendar.services_on(
        day=date(2027, 1, 20),
    )


def test_load_shapes(make_feed: Callable[..., Path]) -> None:
    """Points are put in order on the grid, and only for shapes asked for."""
    feed = make_feed(shapes=(
        'shape_id,shape_pt_lat,shape_pt_lon,shape_pt_sequence\n'
        'A,52.22,0.12,10\nB,52.2,0.12,0\nA,52.2,0.12,0\nA,52.21,0.12,9\n'
        'B,52.3,0.12,1\nDOT,52.2,0.12,0\n'
    ))
    shapes = load_shapes(path=feed, shape_ids=['A', 'DOT', 'NONE', ''])
    assert list(shapes) == ['A']
    northings = [north for _, north in shapes['A'].coords]
    assert len(northings) == 3
    assert northings == sorted(northings)
    assert shapes['A'].coords[0] == pytest.approx((544990, 257914), abs=100)


def test_load_shapes_pass_their_stops(
    timetable: Timetable, buses_zip: Path,
) -> None:
    """The shape of a busway trip passes close to its stops."""
    trips = timetable.trips
    trip = trips[trips['route'].eq('H')].iloc[0]
    shape = load_shapes(path=buses_zip, shape_ids={trip.shape_id})[
        trip.shape_id
    ]
    points = timetable.stops.set_index('stop_id').geometry
    assert max(shape.distance(points[stop]) for stop in trip.stops) < 100
