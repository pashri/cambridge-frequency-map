"""How many trains an hour go from each station, by where they end."""
from collections.abc import Mapping, Sequence
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Final, NamedTuple

import pandas as pd

from cfm.config import read_toml
from cfm.gtfs import SECONDS_PER_HOUR, load_calendar, parse_time, read_table
from cfm.settings import SettingsError

REPLACEMENT_BUS: Final[str] = '714'
NEVER: Final[str] = '1'  # of picking up or setting down
WEEKDAYS: Final[int] = 5
PLATFORM: Final[str] = r' Platform .*$'
TABLES: Final[tuple[str, ...]] = ('stations', 'ends')


class TrainNames(NamedTuple):
    """Everything in ``trains.toml``.

    Attributes
    ----------
    stations : Mapping[str, str]
        Code of each station in the rail timetable, by its name on the map.
    ends : Mapping[str, str]
        How a last station is written, by its name in the timetable.
    """

    stations: Mapping[str, str]
    ends: Mapping[str, str]


def load_train_names(*, path: Path) -> TrainNames:
    """Read the names of the stations.

    Parameters
    ----------
    path : Path
        A TOML file with the tables ``stations`` and ``ends``.

    Returns
    -------
    TrainNames
        The names.

    Raises
    ------
    SettingsError
        If a table is missing or unknown, or a value is not text.
    """
    tables: dict[str, Any] = read_toml(path=path)
    problems = [
        *(f'unknown {name}' for name in sorted(tables.keys() - set(TABLES))),
        *(
            f'{name} is not a table of names'
            for name in TABLES
            if not isinstance(tables.get(name), dict)
            or not all(isinstance(text, str) for text in tables[name].values())
        ),
    ]
    if problems:
        raise SettingsError(f'{path}: {", ".join(problems)}')
    return TrainNames(stations=tables['stations'], ends=tables['ends'])


def count_trains(
    *,
    feed: Path,
    monday: date,
    band: tuple[float, float],
    codes: Sequence[str],
) -> pd.DataFrame:
    """Count the trains that people can board at each station.

    Parameters
    ----------
    feed : Path
        The rail timetable, a GTFS zip.
    monday : date
        First day of the week. Its five weekdays are counted.
    band : tuple[float, float]
        Hours of the day between which trains leave.
    codes : Sequence[str]
        Codes of the stations.

    Returns
    -------
    pd.DataFrame
        ``station``, ``end`` and ``hourly``. Replacement buses, trains that
        only pass and those that end at the station are left out. Empty when
        the timetable does not cover the week.
    """
    calendar = load_calendar(path=feed)
    days = pd.Series([
        service
        for day in range(WEEKDAYS)
        for service in calendar.services_on(day=monday + timedelta(days=day))
    ], dtype=str).value_counts()
    calls = _load_calls(feed=feed, services=days.index, codes=codes)
    begin, end = (hour * SECONDS_PER_HOUR for hour in band)
    leaving = calls[
        calls['stop_code'].isin(codes)
        & calls['pickup_type'].ne(NEVER)
        & calls['order'].ne(calls['last'])
        & calls['time'].ge(begin) & calls['time'].lt(end)
    ].drop_duplicates(['trip_id', 'stop_code'])
    runs = leaving['service_id'].map(days).astype(float)
    return leaving.assign(
        hourly=runs / WEEKDAYS / (band[1] - band[0]),
    ).rename(
        columns={'stop_code': 'station'},
    ).groupby(['station', 'end'])['hourly'].sum().reset_index()


def _load_calls(
    *, feed: Path, services: pd.Index, codes: Sequence[str],
) -> pd.DataFrame:
    """Load the calls of the trains that call at some stations.

    Parameters
    ----------
    feed : Path
        The rail timetable.
    services : pd.Index
        Services that run.
    codes : Sequence[str]
        Codes of the stations.

    Returns
    -------
    pd.DataFrame
        One row for each call, with ``trip_id``, ``service_id``,
        ``stop_code``, ``pickup_type``, ``time`` in seconds, ``order``, and
        the ``last`` order and the ``end`` of its train.
    """
    trips = read_table(
        path=feed, name='trips', columns=['trip_id', 'route_id', 'service_id'],
    ).merge(read_table(
        path=feed, name='routes', columns=['route_id', 'route_type'],
    ), on='route_id')
    trips = trips[
        trips['service_id'].isin(services)
        & trips['route_type'].ne(REPLACEMENT_BUS)
    ]
    stops = read_table(
        path=feed, name='stops', columns=['stop_id', 'stop_code', 'stop_name'],
    )
    calls = read_table(path=feed, name='stop_times', columns=[
        'trip_id', 'departure_time', 'stop_id', 'stop_sequence',
        'pickup_type', 'drop_off_type',
    ])
    near = stops.loc[stops['stop_code'].isin(codes), 'stop_id']
    wanted = calls.loc[calls['stop_id'].isin(near), 'trip_id']
    calls = calls[
        calls['trip_id'].isin(wanted)
        & (calls['pickup_type'].ne(NEVER) | calls['drop_off_type'].ne(NEVER))
    ].merge(trips[['trip_id', 'service_id']], on='trip_id').merge(
        stops, on='stop_id',
    )
    calls = calls.assign(
        order=calls['stop_sequence'].astype(int),
        time=[parse_time(value=text) for text in calls['departure_time']],
        end=calls['stop_name'].str.replace(PLATFORM, '', regex=True),
    ).sort_values(['trip_id', 'order'], ignore_index=True)
    trains = calls.groupby('trip_id')
    return calls.assign(
        last=trains['order'].transform('last'),
        end=trains['end'].transform('last'),
    )
