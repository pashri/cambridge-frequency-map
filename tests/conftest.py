"""Shared fixtures that build small timetable feeds."""
import io
import zipfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Final

import pytest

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
