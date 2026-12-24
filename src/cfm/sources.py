"""Dated copies of the downloads the map is made from."""
import csv
import logging
import shutil
import zipfile
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from http import HTTPStatus
from pathlib import Path
from typing import Final

import osmium
import pandas as pd
import requests

from cfm.gtfs import feed_problems

FETCH_TIMEOUT: Final[int] = 60  # seconds without a byte
CHUNK_SIZE: Final[int] = 1 << 20  # bytes
NAPTAN_COLUMNS: Final[tuple[str, ...]] = (
    'ATCOCode', 'CommonName', 'Street', 'Bearing',
)
CAMBRIDGESHIRE: Final[str] = '0500'  # start of an ATCO code
ZIP_METHODS: Final[tuple[int, ...]] = (
    zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED,
)
DATE_PATTERN: Final[str] = (
    '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]'
)

logger = logging.getLogger(__name__)
urllib3_logger = logging.getLogger('urllib3')  # its records can hold a URL
urllib3_logger.addHandler(logging.NullHandler())
urllib3_logger.propagate = False


class SourceError(Exception):
    """A source has no usable file."""


class SourceName(StrEnum):
    """Names of the sources, which are also their folders."""

    OSM = 'osm'
    BUSES = 'buses'
    NAPTAN = 'naptan'


@dataclass(frozen=True, kw_only=True)
class Source:
    """Where a download comes from and how it is checked.

    Attributes
    ----------
    url : str
        Address of the download.
    suffix : str
        End of the stored file's name.
    size_limit : int
        Largest download accepted, in bytes.
    problems : Callable[..., list[str]]
        Takes the file as ``path`` and returns what is wrong with it.
    """

    url: str
    suffix: str
    size_limit: int
    problems: Callable[..., list[str]]


@dataclass(frozen=True, kw_only=True)
class Fetched:
    """What a fetch left in the store.

    Attributes
    ----------
    path : Path
        The newest good copy.
    fresh : bool
        True when the copy was downloaded by this fetch.
    problem : str
        Why the download was not kept, or ``''``.
    """

    path: Path
    fresh: bool
    problem: str


def osm_problems(*, path: Path) -> list[str]:
    """Read a whole OSM extract and look for a way.

    Parameters
    ----------
    path : Path
        A PBF file, whatever its name ends in.

    Returns
    -------
    list[str]
        The problems, empty when fine.
    """
    try:
        ways = sum(
            1
            for _ in osmium.FileProcessor(
                osmium.io.File(str(path), 'pbf'),
            ).with_filter(osmium.filter.EntityFilter(osmium.osm.WAY))
        )
    except RuntimeError as error:
        return [_unreadable(error=error)]
    return [] if ways else ['no way in the file']


def gtfs_problems(*, path: Path) -> list[str]:
    """Read a whole timetable zip and check its tables.

    Parameters
    ----------
    path : Path
        Feed zip.

    Returns
    -------
    list[str]
        The problems, empty when fine.
    """
    try:
        with zipfile.ZipFile(path) as archive:
            odd = [
                f'{member.filename} has compression method '
                f'{member.compress_type}'
                for member in archive.infolist()
                if member.compress_type not in ZIP_METHODS
            ]
            if odd:
                return odd
            damaged = archive.testzip()
        if damaged is not None:
            return [f'{damaged} is damaged']
        return feed_problems(path=path)
    except (
        zipfile.BadZipFile,
        zlib.error,
        EOFError,
        OSError,
        RuntimeError,
        UnicodeDecodeError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
    ) as error:
        return [_unreadable(error=error)]


def naptan_problems(*, path: Path) -> list[str]:
    """Check the columns of a stop list and look for a local stop.

    Parameters
    ----------
    path : Path
        CSV file of stops.

    Returns
    -------
    list[str]
        The problems, empty when fine.
    """
    try:
        with path.open(encoding='utf-8-sig', newline='') as lines:
            rows = csv.DictReader(lines)
            header = rows.fieldnames or ()
            missing = [name for name in NAPTAN_COLUMNS if name not in header]
            if missing:
                return [f'no {", ".join(missing)} column']
            local = any(
                (row['ATCOCode'] or '').startswith(CAMBRIDGESHIRE)
                for row in rows
            )
    except (UnicodeDecodeError, csv.Error) as error:
        return [_unreadable(error=error)]
    return [] if local else [f'no {CAMBRIDGESHIRE} stop']


def _unreadable(*, error: Exception) -> str:
    """Describe a file that could not be read.

    Parameters
    ----------
    error : Exception
        What reading it raised.

    Returns
    -------
    str
        The problem, with the class of the error and not its message.
    """
    return f'cannot be read ({type(error).__name__})'


SOURCES: Final[dict[SourceName, Source]] = {
    SourceName.OSM: Source(
        url=(
            'https://download.geofabrik.de/europe/united-kingdom/england/'
            'cambridgeshire-latest.osm.pbf'
        ),
        suffix='.osm.pbf',
        size_limit=100_000_000,
        problems=osm_problems,
    ),
    SourceName.BUSES: Source(
        url=(
            'https://data.bus-data.dft.gov.uk/timetable/download/gtfs-file/'
            'east_anglia/'
        ),
        suffix='.zip',
        size_limit=250_000_000,
        problems=gtfs_problems,
    ),
    SourceName.NAPTAN: Source(
        url='https://naptan.api.dft.gov.uk/v1/access-nodes?dataFormat=csv',
        suffix='.csv',
        size_limit=300_000_000,
        problems=naptan_problems,
    ),
}


def fetch(*, store: Path, name: SourceName, day: date) -> Fetched:
    """Download a source, keeping the stored copy if that goes wrong.

    Parameters
    ----------
    store : Path
        Folder with one folder per source.
    name : SourceName
        Source to download.
    day : date
        Date to store it under.

    Returns
    -------
    Fetched
        The new copy, or the newest stored one and the problem.

    Raises
    ------
    SourceError
        If the download is no good and nothing is stored.
    """
    source = SOURCES[name]
    target = _dated_path(store=store, name=name, day=day)
    part = _part_path(target=target)
    try:
        problems = (
            _download(source=source, path=part)
            or source.problems(path=part)
        )
        if not problems:
            part.replace(target)
            return Fetched(path=target, fresh=True, problem='')
    finally:
        part.unlink(missing_ok=True)
    problem = f'{name}: {", ".join(problems)}'
    try:
        kept = latest(store=store, name=name)
    except SourceError:
        raise SourceError(f'{problem}; nothing stored') from None
    logger.warning('%s; kept %s', problem, kept.name)
    return Fetched(path=kept, fresh=False, problem=problem)


def adopt(*, store: Path, name: SourceName, path: Path, day: date) -> Path:
    """Copy a file that is already downloaded into the store.

    Parameters
    ----------
    store : Path
        Folder with one folder per source.
    name : SourceName
        Source the file came from.
    path : Path
        The file. It is left where it is.
    day : date
        Date it was downloaded.

    Returns
    -------
    Path
        The stored copy.

    Raises
    ------
    SourceError
        If the file is absent or fails its check.
    """
    if not path.is_file():
        raise SourceError(f'{name}: {path} is not a file')
    problems = SOURCES[name].problems(path=path)
    if problems:
        raise SourceError(f'{name}: {", ".join(problems)}')
    target = _dated_path(store=store, name=name, day=day)
    part = _part_path(target=target)
    try:
        shutil.copyfile(path, part)
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)
    return target


def latest(*, store: Path, name: SourceName) -> Path:
    """Find the stored copy with the newest date.

    Parameters
    ----------
    store : Path
        Folder with one folder per source.
    name : SourceName
        Source to look for.

    Returns
    -------
    Path
        The copy.

    Raises
    ------
    SourceError
        If nothing is stored.
    """
    copies = (store / name).glob(f'{DATE_PATTERN}{SOURCES[name].suffix}')
    newest = max(copies, default=None)
    if newest is None:
        raise SourceError(f'{name}: nothing stored; run cfm fetch')
    return newest


def _dated_path(*, store: Path, name: SourceName, day: date) -> Path:
    """Give the path a source is stored at.

    Parameters
    ----------
    store : Path
        Folder with one folder per source.
    name : SourceName
        The source.
    day : date
        Date of the copy.

    Returns
    -------
    Path
        The path.
    """
    return store / name / f'{day.isoformat()}{SOURCES[name].suffix}'


def _part_path(*, target: Path) -> Path:
    """Give the path a copy is written to before it is known to be good.

    Parameters
    ----------
    target : Path
        Where the finished copy goes. Its folder is made if need be.

    Returns
    -------
    Path
        The path, in the same folder.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    return target.with_name(f'{target.name}.part')


def _download(*, source: Source, path: Path) -> list[str]:
    """Write a download to a file.

    Parameters
    ----------
    source : Source
        What to download.
    path : Path
        File to write.

    Returns
    -------
    list[str]
        What went wrong, without the address. Empty when fine.
    """
    size = 0
    try:
        with (
            requests.get(
                source.url, stream=True, timeout=FETCH_TIMEOUT,
            ) as response,
            path.open('wb') as part,
        ):
            if response.status_code != HTTPStatus.OK:
                return [f'status {response.status_code}']
            for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
                size += len(chunk)
                if size > source.size_limit:
                    return [f'larger than {source.size_limit} bytes']
                part.write(chunk)
    except requests.RequestException as error:
        return [type(error).__name__]
    return []
