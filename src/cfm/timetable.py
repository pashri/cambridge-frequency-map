"""The bus timetable of the ground that the map shows."""
from collections.abc import Collection
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Final

import geopandas as gpd
import pandas as pd
import shapely
from shapely import LineString

from cfm.gtfs import (
    Calendar,
    feed_version,
    load_calendar,
    parse_time,
    read_table,
)
from cfm.settings import Box
from cfm.sheet import to_grid
from cfm.sources import NAPTAN_COLUMNS

COACH: Final[str] = '200'  # route_type
TRIP_COLUMNS: Final[tuple[str, ...]] = (
    'trip_id', 'service_id', 'operator', 'route', 'coach', 'direction',
    'shape_id', 'departure', 'stops', 'times',
)
STOP_COLUMNS: Final[tuple[str, ...]] = (
    'stop_id', 'name', 'bearing', 'geometry',
)


@dataclass(frozen=True, kw_only=True)
class Timetable:
    """The trips that call on the map, and their stops.

    Attributes
    ----------
    trips : pd.DataFrame
        One row per trip: ``trip_id``, ``service_id``, ``operator``,
        ``route``, ``coach``, ``direction``, ``shape_id``, ``departure``
        (seconds after midnight), ``stops`` (ids in order, on and off
        the map) and ``times`` (departure from each of ``stops``, ``nan``
        where the feed has none). A route number alone is not unique: two
        operators can use the same one.
    stops : gpd.GeoDataFrame
        One row per stop of those trips: ``stop_id``, ``name``,
        ``bearing`` and geometry.
    calendar : Calendar
        The days that each service runs.
    version : str
        The version the feed gives itself.
    """

    trips: pd.DataFrame
    stops: gpd.GeoDataFrame
    calendar: Calendar
    version: str

    def running(self, *, day: date) -> pd.DataFrame:
        """Find the trips that run on a day.

        Parameters
        ----------
        day : date
            The day.

        Returns
        -------
        pd.DataFrame
            Rows of ``trips``.
        """
        services = self.calendar.services_on(day=day)
        return self.trips[self.trips['service_id'].isin(services)]


def load_timetable(*, buses: Path, naptan: Path, extent: Box) -> Timetable:
    """Load the trips with at least one stop on the map.

    Parameters
    ----------
    buses : Path
        Feed zip.
    naptan : Path
        CSV file of stops.
    extent : Box
        Ground the map shows, in metres.

    Returns
    -------
    Timetable
        The trips, whole, and all their stops.
    """
    stops = _load_stops(path=buses)
    west, south, east, north = extent
    inside = stops.intersects(shapely.box(west, south, east, north))
    calls = _load_calls(path=buses, inside=stops.loc[inside, 'stop_id'])
    trips = _load_trips(path=buses).merge(
        calls, on='trip_id', validate='one_to_one',
    )
    used = stops[stops['stop_id'].isin(trips['stops'].explode())]
    bearings = _load_bearings(path=naptan)
    return Timetable(
        trips=trips[list(TRIP_COLUMNS)],
        stops=used.assign(
            bearing=used['stop_id'].map(bearings).fillna(''),
        )[list(STOP_COLUMNS)].sort_values('stop_id', ignore_index=True),
        calendar=load_calendar(path=buses),
        version=feed_version(path=buses),
    )


def load_shapes(
    *, path: Path, shape_ids: Collection[str],
) -> dict[str, LineString]:
    """Load the lines that some trips follow.

    Parameters
    ----------
    path : Path
        Feed zip.
    shape_ids : Collection[str]
        Shapes to load.

    Returns
    -------
    dict[str, LineString]
        Lines in EPSG:27700 by shape id. A shape that the feed does not
        have, or that has a single point, is left out.
    """
    rows = read_table(
        path=path,
        name='shapes',
        columns=[
            'shape_id', 'shape_pt_lat', 'shape_pt_lon', 'shape_pt_sequence',
        ],
    )
    rows = rows[rows['shape_id'].isin(shape_ids)]
    rows = rows[rows['shape_id'].duplicated(keep=False)]
    rows = rows.assign(
        order=rows['shape_pt_sequence'].astype(int),
    ).sort_values(['shape_id', 'order'], ignore_index=True)
    east, north = to_grid(
        longitudes=rows['shape_pt_lon'].astype(float),
        latitudes=rows['shape_pt_lat'].astype(float),
    )
    return {
        str(shape_id): LineString(list(zip(east[index], north[index])))
        for shape_id, index in rows.groupby('shape_id').indices.items()
    }


def _load_stops(*, path: Path) -> gpd.GeoDataFrame:
    """Load every stop of a feed.

    Parameters
    ----------
    path : Path
        Feed zip.

    Returns
    -------
    gpd.GeoDataFrame
        ``stop_id``, ``name`` and geometry.
    """
    rows = read_table(
        path=path,
        name='stops',
        columns=['stop_id', 'stop_name', 'stop_lat', 'stop_lon'],
    )
    east, north = to_grid(
        longitudes=rows['stop_lon'].astype(float),
        latitudes=rows['stop_lat'].astype(float),
    )
    return gpd.GeoDataFrame(
        {'stop_id': rows['stop_id'], 'name': rows['stop_name']},
        geometry=gpd.points_from_xy(east, north),
        crs='EPSG:27700',
    )


def _load_calls(*, path: Path, inside: pd.Series) -> pd.DataFrame:
    """Load the stops of the trips that call on the map.

    Parameters
    ----------
    path : Path
        Feed zip.
    inside : pd.Series
        Ids of the stops on the map.

    Returns
    -------
    pd.DataFrame
        ``trip_id``, ``departure`` from the first stop in seconds,
        ``stops``, and ``times`` at each of them. A stop listed twice in
        a row is there once, with its first time.
    """
    rows = read_table(
        path=path,
        name='stop_times',
        columns=['trip_id', 'stop_id', 'stop_sequence', 'departure_time'],
    )
    wanted = rows.loc[rows['stop_id'].isin(inside), 'trip_id'].unique()
    rows = rows[rows['trip_id'].isin(wanted)]
    rows = rows.assign(
        order=rows['stop_sequence'].astype(int),
    ).sort_values(['trip_id', 'order'], ignore_index=True)
    repeated = (
        rows[['trip_id', 'stop_id']]
        .eq(rows[['trip_id', 'stop_id']].shift())
        .all(axis='columns')
    )
    rows = rows[~repeated]
    calls = rows.assign(
        time=_seconds(times=rows['departure_time']),
    ).groupby('trip_id', as_index=False).agg(
        departure=('departure_time', 'first'),
        stops=('stop_id', tuple),
        times=('time', tuple),
    )
    return calls.assign(
        departure=[parse_time(value=text) for text in calls['departure']],
    )


def _seconds(*, times: pd.Series) -> pd.Series:
    """Convert times of day to seconds.

    Parameters
    ----------
    times : pd.Series
        Times as ``HH:MM:SS``, or ``''``.

    Returns
    -------
    pd.Series
        Seconds after midnight, ``nan`` where blank.
    """
    seconds = {
        text: parse_time(value=text) for text in times.unique() if text
    }
    return times.map(seconds).astype(float)


def _load_trips(*, path: Path) -> pd.DataFrame:
    """Load every trip of a feed with its operator and route.

    Parameters
    ----------
    path : Path
        Feed zip.

    Returns
    -------
    pd.DataFrame
        The trip columns of a timetable but ``departure``, ``stops`` and
        ``times``.
    """
    agencies = read_table(
        path=path, name='agency', columns=['agency_id', 'agency_noc'],
    )
    routes = read_table(
        path=path,
        name='routes',
        columns=['route_id', 'agency_id', 'route_short_name', 'route_type'],
    )
    trips = read_table(
        path=path,
        name='trips',
        columns=[
            'trip_id', 'route_id', 'service_id', 'direction_id', 'shape_id',
        ],
    )
    rows = trips.merge(routes, on='route_id', validate='many_to_one').merge(
        agencies, on='agency_id', validate='many_to_one',
    )
    return rows.assign(
        operator=rows['agency_noc'].where(
            rows['agency_noc'].ne(''), rows['agency_id'],
        ),
        coach=rows['route_type'].eq(COACH),
    ).rename(
        columns={'route_short_name': 'route', 'direction_id': 'direction'},
    )


def _load_bearings(*, path: Path) -> pd.Series:
    """Load the way that traffic passes each stop.

    Parameters
    ----------
    path : Path
        CSV file of stops.

    Returns
    -------
    pd.Series
        Compass point such as ``SE``, or ``''``, by stop id.
    """
    rows = pd.read_csv(
        path,
        dtype=str,
        encoding='utf-8-sig',
        na_filter=False,
        usecols=list(NAPTAN_COLUMNS),
    )
    return rows.drop_duplicates('ATCOCode').set_index('ATCOCode')['Bearing']
