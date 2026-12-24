"""Cut the test fixtures from the stored downloads."""
import argparse
import subprocess
import tempfile
import zipfile
from collections.abc import Iterable
from pathlib import Path
from typing import Final

import osmium
import pandas as pd
import shapely

from cfm.gtfs import (
    CALENDAR_COLUMNS,
    CHANGE_COLUMNS,
    SECONDS_PER_HOUR,
    read_table,
)
from cfm.settings import Box, load_settings
from cfm.sheet import to_grid
from cfm.sources import NAPTAN_COLUMNS, SourceName, latest
from cfm.timetable import load_timetable

OSM_BOXES: Final[dict[str, Box]] = {  # degrees
    'centre': (0.1105, 52.1960, 0.1370, 52.2095),
    'south': (0.1050, 52.1655, 0.1460, 52.1800),
}
OSM_FILTERS: Final[tuple[str, ...]] = (
    'w/railway=rail,proposed',
    'w/waterway=river',
    'a/landuse=residential',
    'a/leisure=park',
    'a/natural=water',
    'a/amenity=parking',
    'n/place',
    'n/railway=station',
)

WHOLE_ROUTES: Final[tuple[str, ...]] = ('A2BR:75', 'A2BR:18', 'SESX:8')
HOUR_ROUTES: Final[tuple[str, ...]] = (
    'SCCM:1', 'SCCM:8', 'SCCM:A', 'SCCM:H', 'SCCM:PR5',
    'WHIP:U1', 'WHIP:T1', 'FLIX:UK066',
)
HOUR: Final[int] = 10  # first departure, for HOUR_ROUTES
NATIONAL_GRID: Final[Box] = (0, 0, 700_000, 1_300_000)  # metres
BUS_COLUMNS: Final[dict[str, tuple[str, ...]]] = {
    'agency': ('agency_id', 'agency_name', 'agency_noc'),
    'stops': (
        'stop_id', 'stop_name', 'stop_lat', 'stop_lon', 'location_type',
        'parent_station',
    ),
    'routes': ('route_id', 'agency_id', 'route_short_name', 'route_type'),
    'trips': (
        'route_id', 'service_id', 'trip_id', 'trip_headsign',
        'direction_id', 'shape_id',
    ),
    'stop_times': (
        'trip_id', 'arrival_time', 'departure_time', 'stop_id',
        'stop_sequence', 'pickup_type', 'drop_off_type',
    ),
    'calendar': CALENDAR_COLUMNS,
    'calendar_dates': CHANGE_COLUMNS,
    'shapes': (
        'shape_id', 'shape_pt_lat', 'shape_pt_lon', 'shape_pt_sequence',
    ),
    'feed_info': (
        'feed_publisher_name', 'feed_start_date', 'feed_end_date',
        'feed_version',
    ),
}
SHAPE_TOLERANCE: Final[float] = 2  # metres
DEGREE_PLACES: Final[int] = 5  # about a metre


def street_filter(*, kinds: Iterable[str]) -> str:
    """Write the filter that keeps streets and their link roads.

    Parameters
    ----------
    kinds : Iterable[str]
        Values of the ``highway`` tag.

    Returns
    -------
    str
        An osmium-tool filter expression.
    """
    values = [value for kind in kinds for value in (kind, f'{kind}_link')]
    return f'w/highway={",".join(values)}'


def cut_osm(*, source: Path, target: Path, box: Box, streets: str) -> None:
    """Cut one piece out of an OSM extract.

    Parameters
    ----------
    source : Path
        The extract.
    target : Path
        File to write.
    box : Box
        Ground to keep, in degrees. Ways that touch it are kept whole.
    streets : str
        Filter for the streets.
    """
    time = osmium.FileProcessor(str(source)).header.get('timestamp')
    with tempfile.TemporaryDirectory() as folder:
        piece = Path(folder) / 'piece.osm.pbf'
        subprocess.run(
            [
                'osmium', 'extract', '--strategy', 'complete_ways',
                '--bbox', ','.join(map(str, box)),
                '--output', str(piece), str(source),
            ],
            check=True,
        )
        subprocess.run(
            [
                'osmium', 'tags-filter', '--overwrite',
                '--output-header', f'osmosis_replication_timestamp={time}',
                '--output', str(target),
                str(piece), streets, *OSM_FILTERS,
            ],
            check=True,
        )


def make_osm(*, store: Path, out: Path, config: Path) -> None:
    """Cut every OSM fixture.

    Parameters
    ----------
    store : Path
        Folder with one folder per source.
    out : Path
        Folder to write to.
    config : Path
        Folder of the map's settings.
    """
    settings = load_settings(path=config / 'map.toml')
    for name, box in OSM_BOXES.items():
        cut_osm(
            source=latest(store=store, name=SourceName.OSM),
            target=out / f'{name}.osm.pbf',
            box=box,
            streets=street_filter(kinds=settings.streets.factors),
        )


def thinned(*, shapes: pd.DataFrame) -> pd.DataFrame:
    """Drop the points a shape does not need and round the rest.

    Parameters
    ----------
    shapes : pd.DataFrame
        Rows of ``shapes.txt``, as text.

    Returns
    -------
    pd.DataFrame
        The kept rows, by shape and then in order.
    """
    points = shapes.assign(
        shape_pt_sequence=shapes['shape_pt_sequence'].astype(int),
        shape_pt_lat=shapes['shape_pt_lat'].astype(float),
        shape_pt_lon=shapes['shape_pt_lon'].astype(float),
    ).sort_values(['shape_id', 'shape_pt_sequence'], ignore_index=True)
    east, north = to_grid(
        longitudes=points['shape_pt_lon'], latitudes=points['shape_pt_lat'],
    )
    kept: list[int] = []
    for rows in points.groupby('shape_id').indices.values():
        # The row number travels as the height of each point.
        line = shapely.linestrings(east[rows], north[rows], rows)
        thin = shapely.simplify(line, SHAPE_TOLERANCE)
        heights = shapely.get_coordinates(thin, include_z=True)[:, 2]
        kept.extend(heights.astype(int))
    return points.loc[kept].round(DEGREE_PLACES)


def cut_buses(*, source: Path, target: Path, trips: pd.DataFrame) -> None:
    """Cut some trips out of a feed, with all they refer to.

    Parameters
    ----------
    source : Path
        Feed zip.
    target : Path
        Zip to write. The same input gives the same bytes.
    trips : pd.DataFrame
        The ``trips`` of a timetable to keep.
    """
    tables = {
        name: read_table(path=source, name=name, columns=columns)
        for name, columns in BUS_COLUMNS.items()
    }
    for name, column, wanted in (
        ('trips', 'trip_id', trips['trip_id']),
        ('stop_times', 'trip_id', trips['trip_id']),
        ('calendar', 'service_id', trips['service_id']),
        ('calendar_dates', 'service_id', trips['service_id']),
        ('shapes', 'shape_id', trips['shape_id']),
        ('stops', 'stop_id', trips['stops'].explode()),
    ):
        rows = tables[name]
        tables[name] = rows[rows[column].isin(wanted)]
    for name, column, user in (
        ('routes', 'route_id', 'trips'),
        ('agency', 'agency_id', 'routes'),
    ):
        rows = tables[name]
        tables[name] = rows[rows[column].isin(tables[user][column])]
    tables['shapes'] = thinned(shapes=tables['shapes'])
    with zipfile.ZipFile(target, 'w') as archive:
        for name, rows in tables.items():
            archive.writestr(
                zipfile.ZipInfo(f'{name}.txt'),  # dated 1980
                rows.to_csv(index=False, lineterminator='\n'),
                compress_type=zipfile.ZIP_DEFLATED,
                compresslevel=9,
            )


def make_buses(*, store: Path, out: Path) -> None:
    """Cut the timetable fixture and the NaPTAN rows of its stops.

    Parameters
    ----------
    store : Path
        Folder with one folder per source.
    out : Path
        Folder to write to.
    """
    buses = latest(store=store, name=SourceName.BUSES)
    naptan = latest(store=store, name=SourceName.NAPTAN)
    trips = load_timetable(
        buses=buses, naptan=naptan, extent=NATIONAL_GRID,
    ).trips
    keys = trips['operator'] + ':' + trips['route']
    in_hour = trips['departure'].floordiv(SECONDS_PER_HOUR).eq(HOUR)
    kept = trips[
        keys.isin(WHOLE_ROUTES) | (keys.isin(HOUR_ROUTES) & in_hour)
    ]
    cut_buses(source=buses, target=out / 'buses.zip', trips=kept)
    rows = pd.read_csv(
        naptan,
        dtype=str,
        encoding='utf-8-sig',
        na_filter=False,
        usecols=list(NAPTAN_COLUMNS),
    )
    rows[rows['ATCOCode'].isin(kept['stops'].explode())].to_csv(
        out / 'naptan.csv', index=False, lineterminator='\n',
    )


def main() -> None:
    """Cut the fixtures named on the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind', choices=['osm', 'buses'])
    parser.add_argument('--store', type=Path, default=Path('data/sources'))
    parser.add_argument('--out', type=Path, default=Path('tests/fixtures'))
    parser.add_argument('--config', type=Path, default=Path('config'))
    args = parser.parse_args()
    if args.kind == 'osm':
        make_osm(store=args.store, out=args.out, config=args.config)
    else:
        make_buses(store=args.store, out=args.out)


if __name__ == '__main__':
    main()
