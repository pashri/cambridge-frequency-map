"""Shared fixtures: small timetable feeds and pieces of OpenStreetMap."""
import io
import zipfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Final

import pytest

from cfm.osm import Extract, read_extract
from cfm.settings import BaseSettings, Box, load_settings
from cfm.sheet import to_grid

CONFIG: Final[Path] = Path(__file__).parents[1] / 'config'
FIXTURES: Final[Path] = Path(__file__).parent / 'fixtures'
FEED_TABLES: Final[dict[str, str]] = {
    'agency': 'agency_id,agency_name,agency_noc\nA1,Stagecoach,SCCM\n',
    'stops': 'stop_id,stop_name,stop_lat,stop_lon\nS1,Drummer St,52.2,0.12\n',
    'routes': 'route_id,agency_id,route_short_name\nR1,A1,8\n',
    'trips': 'route_id,service_id,trip_id\nR1,WK,T1\n',
    'stop_times': (
        'trip_id,arrival_time,departure_time,stop_id,stop_sequence\n'
        'T1,10:00:00,10:00:00,S1,0\n'
    ),
    'calendar': (
        'service_id,monday,tuesday,wednesday,thursday,friday,saturday,'
        'sunday,start_date,end_date\n'
        'WK,1,1,1,1,1,0,0,20261201,20270131\n'
    ),
}


def zip_tables(
    *,
    tables: Mapping[str, str | None],
    compression: int = zipfile.ZIP_DEFLATED,
) -> bytes:
    """Zip the standard tables, with some changed.

    Parameters
    ----------
    tables : Mapping[str, str | None]
        Text by table name. None leaves the table out.
    compression : int
        Compression method of the ``zipfile`` module.

    Returns
    -------
    bytes
        The zip.
    """
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', compression) as archive:
        for name, text in {**FEED_TABLES, **tables}.items():
            if text is not None:
                archive.writestr(f'{name}.txt', text)
    return buffer.getvalue()


@pytest.fixture
def make_feed(tmp_path: Path) -> Callable[..., Path]:
    """Give a function that writes a feed with some tables changed.

    Parameters
    ----------
    tmp_path : Path
        Where the feed goes.

    Returns
    -------
    Callable[..., Path]
        Takes the text of each changed table by keyword, or None to leave
        the table out, and returns the path of the zip.
    """
    def build(**tables: str | None) -> Path:
        """Write the feed.

        Parameters
        ----------
        **tables : str | None
            Text by table name.

        Returns
        -------
        Path
            The zip.
        """
        path = tmp_path / 'feed.zip'
        path.write_bytes(zip_tables(tables=tables))
        return path

    return build


def grid_box(*, west: float, south: float, east: float, north: float) -> Box:
    """Convert the corners of a box to the National Grid.

    Parameters
    ----------
    west, south, east, north : float
        Sides in degrees.

    Returns
    -------
    Box
        Sides in metres.
    """
    eastings, northings = to_grid(
        longitudes=[west, east], latitudes=[south, north],
    )
    return (
        float(eastings[0]),
        float(northings[0]),
        float(eastings[1]),
        float(northings[1]),
    )


@pytest.fixture(scope='session')
def base_settings() -> BaseSettings:
    """Return the base settings of map.toml.

    Returns
    -------
    BaseSettings
        The settings.
    """
    return load_settings(path=CONFIG / 'map.toml').base


@pytest.fixture(scope='session')
def centre_pbf() -> Path:
    """Return the piece of OpenStreetMap around the city centre.

    Returns
    -------
    Path
        A PBF file.
    """
    return FIXTURES / 'centre.osm.pbf'


@pytest.fixture(scope='session')
def centre_box() -> Box:
    """Return the ground the centre piece was cut to.

    Returns
    -------
    Box
        Sides in metres.
    """
    return grid_box(west=0.1105, south=52.1960, east=0.1370, north=52.2095)


@pytest.fixture(scope='session')
def centre_extract(centre_pbf: Path, centre_box: Box) -> Extract:
    """Return the features of the centre piece.

    Parameters
    ----------
    centre_pbf : Path
        The piece.
    centre_box : Box
        Its ground.

    Returns
    -------
    Extract
        The features.
    """
    return read_extract(path=centre_pbf, area=centre_box)


@pytest.fixture(scope='session')
def south_pbf() -> Path:
    """Return the piece of OpenStreetMap south of the city.

    Returns
    -------
    Path
        A PBF file.
    """
    return FIXTURES / 'south.osm.pbf'


@pytest.fixture(scope='session')
def south_box() -> Box:
    """Return the ground the south piece was cut to.

    Returns
    -------
    Box
        Sides in metres.
    """
    return grid_box(west=0.1050, south=52.1655, east=0.1460, north=52.1800)


@pytest.fixture(scope='session')
def south_extract(south_pbf: Path, south_box: Box) -> Extract:
    """Return the features of the south piece.

    Parameters
    ----------
    south_pbf : Path
        The piece.
    south_box : Box
        Its ground.

    Returns
    -------
    Extract
        The features.
    """
    return read_extract(path=south_pbf, area=south_box)
