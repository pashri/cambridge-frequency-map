"""Command line of the map."""
import argparse
import logging
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from cfm.sources import SourceError, SourceName, adopt, fetch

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
