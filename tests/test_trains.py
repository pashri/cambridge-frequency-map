"""Tests for counting trains, on a timetable that is made up."""
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path
from typing import Final

import pandas as pd
import pytest

from cfm.settings import SettingsError
from cfm.trains import count_trains, load_train_names

MONDAY: Final[date] = date(2026, 11, 2)
STOPS: Final[str] = (
    'stop_id,stop_code,stop_name,stop_lat,stop_lon\n'
    'a1,AAA,Alder Platform 1,52,0\na2,AAA,Alder Platform 2,52,0\n'
    'b,BBB,Birch,52,0\nc,CCC,Cedar Platform 9A,52,0\n'
)
type Call = tuple[str, str, str, str]  # stop, time, pickup and drop-off


@pytest.fixture(name='count')
def _count(make_feed: Callable[..., Path]) -> Callable[..., pd.DataFrame]:
    """Return a way to count the trains of a timetable.

    Parameters
    ----------
    make_feed : Callable[..., Path]
        Writes a feed.

    Returns
    -------
    Callable[..., pd.DataFrame]
        Takes the calls of each train, with the route and the service of
        those that differ, and counts from 10:00 to 15:00.
    """
    def count(
        *trains: Sequence[Call], route: str = 'R', service: str = 'week',
    ) -> pd.DataFrame:
        times = [
            f'{number},{when}:00,{when}:00,{stop},{place},{up},{down}'
            for number, calls in enumerate(trains)
            for place, (stop, when, up, down) in enumerate(calls)
        ]
        return count_trains(
            feed=make_feed(
                stops=STOPS,
                routes='route_id,agency_id,route_type\nR,X,2\nB,X,714\n',
                trips='trip_id,route_id,service_id\n' + ''.join(
                    f'{number},{route},{service}\n'
                    for number in range(len(trains))
                ),
                stop_times='trip_id,arrival_time,departure_time,stop_id,'
                'stop_sequence,pickup_type,drop_off_type\n'
                + '\n'.join(times) + '\n',
                calendar='service_id,monday,tuesday,wednesday,thursday,'
                'friday,saturday,sunday,start_date,end_date\n'
                'week,1,1,1,1,1,1,1,20261101,20261130\n'
                'once,0,1,0,0,0,1,1,20261101,20261130\n'
                'later,1,1,1,1,1,1,1,20261201,20261230\n',
                calendar_dates=None,
            ),
            monday=MONDAY, band=(10, 15), codes=['AAA', 'BBB'],
        )
    return count


def test_count_trains_by_last_stop(count: Callable[..., pd.DataFrame]) -> None:
    """A train counts at each station that it leaves, for its last stop."""
    found = count([
        ('a1', '10:00', '0', '1'), ('b', '10:10', '0', '0'),
        ('c', '10:30', '1', '0'),
    ], [
        ('a2', '14:59', '0', '1'), ('b', '15:10', '1', '0'),
    ])
    assert found.to_dict('records') == [
        {'station': 'AAA', 'end': 'Birch', 'hourly': 0.2},
        {'station': 'AAA', 'end': 'Cedar', 'hourly': 0.2},
        {'station': 'BBB', 'end': 'Cedar', 'hourly': 0.2},
    ]


def test_count_trains_some_days(count: Callable[..., pd.DataFrame]) -> None:
    """Only the weekdays that a train runs count."""
    found = count([
        ('a1', '10:00', '0', '1'), ('c', '10:30', '1', '0'),
    ], service='once')
    assert found['hourly'].tolist() == pytest.approx([0.04])


@pytest.mark.parametrize(
    ('calls', 'options'),
    [
        ([('a1', '10:00', '0', '1'), ('c', '11:00', '1', '0')],
         {'route': 'B'}),
        ([('a1', '10:00', '0', '1'), ('c', '11:00', '1', '0')],
         {'service': 'later'}),
        ([('a1', '09:59', '0', '1'), ('c', '11:00', '1', '0')], {}),
        ([('a1', '15:00', '0', '1'), ('c', '16:00', '1', '0')], {}),
        ([('c', '10:00', '0', '1'), ('a1', '10:30', '1', '1'),
          ('c', '11:00', '1', '0')], {}),
        ([('c', '10:00', '0', '1'), ('a1', '10:30', '1', '0'),
          ('c', '11:00', '1', '0')], {}),
        ([('c', '10:00', '0', '1'), ('b', '10:30', '1', '0')], {}),
    ],
    ids=[
        'replacement bus', 'another month', 'early', 'late', 'passes',
        'sets down only', 'ends',
    ],
)
def test_count_trains_none(
    count: Callable[..., pd.DataFrame], calls: list[Call],
    options: dict[str, str],
) -> None:
    """Trains that nobody can board there then are left out."""
    assert count(calls, **options).empty


def test_load_train_names(tmp_path: Path) -> None:
    """The file of the map is right, and mistakes are named."""
    config = Path(__file__).parents[1] / 'config' / 'trains.toml'
    assert load_train_names(path=config).stations['Cambridge'] == 'CBG'
    path = tmp_path / 'trains.toml'
    path.write_text('[stations]\nAlder = 1\n[other]\n', encoding='utf-8')
    with pytest.raises(SettingsError) as error:
        load_train_names(path=path)
    assert str(error.value).endswith(
        'unknown other, stations is not a table of names, '
        'ends is not a table of names',
    )
