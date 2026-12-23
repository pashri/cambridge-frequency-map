"""Command line of the map."""
import argparse
import logging
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from cfm.basemap import build_base, find_places
from cfm.osm import read_extract
from cfm.settings import load_settings
from cfm.sheet import grown
from cfm.sources import SourceError, SourceName, adopt, fetch, latest
from cfm.streets import build_streets

logger = logging.getLogger(__name__)


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command.

    Parameters
    ----------
    argv : Sequence[str] | None
        Arguments, or None for those of the process.

    Returns
    -------
    int
        Exit code: 0 when the command did its work.
    """
    logging.basicConfig(
        level=logging.INFO, format='%(levelname)s: %(message)s',
    )
    args = _parser().parse_args(argv)
    store = args.data / 'sources'
    if args.command == 'fetch':
        return _fetch(store=store, names=args.names or list(SourceName))
    if args.command == 'base':
        return _base(data=args.data, config=args.config)
    if args.command == 'streets':
        return _streets(data=args.data, config=args.config)
    return _adopt(store=store, name=args.name, path=args.path, day=args.date)


def _parser() -> argparse.ArgumentParser:
    """Describe the commands and their arguments.

    Returns
    -------
    argparse.ArgumentParser
        The parser.
    """
    names = ', '.join(SourceName)
    parser = argparse.ArgumentParser(prog='cfm', description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--config', type=Path, default=Path('config'))
    commands = parser.add_subparsers(dest='command', required=True)
    fetching = commands.add_parser('fetch', help='download sources')
    fetching.add_argument(
        'names',
        metavar='name',
        nargs='*',
        type=SourceName,
        help=f'{names}; all of them when none is given',
    )
    adopting = commands.add_parser('adopt', help='store a downloaded file')
    adopting.add_argument('name', type=SourceName, help=names)
    adopting.add_argument('path', type=Path)
    adopting.add_argument(
        '--date',
        type=date.fromisoformat,
        required=True,
        metavar='YYYY-MM-DD',
        help='when it was downloaded',
    )
    commands.add_parser('base', help='build the base map layers')
    commands.add_parser('streets', help='build the street graph')
    return parser


def _fetch(*, store: Path, names: Sequence[SourceName]) -> int:
    """Download sources.

    Parameters
    ----------
    store : Path
        Folder with one folder per source.
    names : Sequence[SourceName]
        Sources to download.

    Returns
    -------
    int
        1 when a source has no copy at all, and 0 otherwise.
    """
    code = 0
    for name in names:
        try:
            fetched = fetch(store=store, name=name, day=date.today())
        except SourceError as error:
            logger.error('%s', error)
            code = 1
        else:
            if fetched.fresh:
                logger.info('%s: stored %s', name, fetched.path)
    return code


def _adopt(*, store: Path, name: SourceName, path: Path, day: date) -> int:
    """Copy a downloaded file into the store.

    Parameters
    ----------
    store : Path
        Folder with one folder per source.
    name : SourceName
        Source the file came from.
    path : Path
        The file.
    day : date
        Date it was downloaded.

    Returns
    -------
    int
        1 when the file is refused, and 0 otherwise.
    """
    try:
        stored = adopt(store=store, name=name, path=path, day=day)
    except SourceError as error:
        logger.error('%s', error)
        return 1
    logger.info('%s: stored %s', name, stored)
    return 0


def _base(*, data: Path, config: Path) -> int:
    """Build the base map layers and the list of places.

    Parameters
    ----------
    data : Path
        Folder with the sources. The tables go in its ``build`` folder.
    config : Path
        Folder of the map's settings.

    Returns
    -------
    int
        1 when there is no extract to read, and 0 otherwise.
    """
    settings = load_settings(path=config / 'map.toml')
    try:
        source = latest(store=data / 'sources', name=SourceName.OSM)
    except SourceError as error:
        logger.error('%s', error)
        return 1
    box = grown(box=settings.sheet.extent, margin=settings.base.margin)
    extract = read_extract(path=source, area=box)
    base = build_base(
        extract=extract,
        box=box,
        scale=settings.sheet.scale,
        settings=settings.base,
    )
    places = find_places(extract=extract, box=box, settings=settings.base)
    build = data / 'build'
    build.mkdir(parents=True, exist_ok=True)
    base.to_parquet(build / 'base.parquet')
    places.to_parquet(build / 'places.parquet')
    logger.info('base: %d layers, %d places', len(base), len(places))
    return 0


def _streets(*, data: Path, config: Path) -> int:
    """Build the edges of the street graph.

    Parameters
    ----------
    data : Path
        Folder with the sources. The table goes in its ``build`` folder.
    config : Path
        Folder of the map's settings.

    Returns
    -------
    int
        1 when there is no extract to read, and 0 otherwise.
    """
    settings = load_settings(path=config / 'map.toml')
    try:
        source = latest(store=data / 'sources', name=SourceName.OSM)
    except SourceError as error:
        logger.error('%s', error)
        return 1
    area = grown(
        box=settings.sheet.extent, margin=settings.streets.margin,
    )
    extract = read_extract(path=source, area=area)
    streets = build_streets(lines=extract.lines, settings=settings.streets)
    build = data / 'build'
    build.mkdir(parents=True, exist_ok=True)
    streets.to_parquet(build / 'streets.parquet')
    logger.info('streets: %d edges', len(streets))
    return 0
