"""Command line of the map."""
import argparse
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import geopandas as gpd
import pandas as pd

from cfm.basemap import build_base, find_places
from cfm.osm import extract_time, read_extract
from cfm.overrides import OverrideError, load_overrides, override_problems
from cfm.paths import Fitter, PathSource, Pattern, check_table, path_tables
from cfm.patterns import build_patterns
from cfm.relations import Check, check_path, read_relations, run_edges
from cfm.settings import Settings, load_settings
from cfm.sheet import grown
from cfm.sources import SourceError, SourceName, adopt, fetch, latest
from cfm.streets import build_streets, load_graph
from cfm.timetable import Timetable, load_shapes, load_timetable
from cfm.week import (
    WeekError,
    covers_week,
    load_terms,
    pick_week,
    week_problems,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, kw_only=True)
class Job:
    """What a build command works with.

    Attributes
    ----------
    settings : Settings
        The map's settings.
    sources : dict[SourceName, Path]
        Newest stored copy of each source the command reads.
    build : Path
        Folder for the tables. It exists.
    """

    settings: Settings
    sources: dict[SourceName, Path]
    build: Path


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
    try:
        match args.command:
            case 'fetch':
                return _fetch(
                    store=store, names=args.names or list(SourceName),
                )
            case 'adopt':
                return _adopt(
                    store=store,
                    name=args.name,
                    path=args.path,
                    day=args.date,
                )
            case 'base':
                _base(data=args.data, config=args.config)
            case 'streets':
                _streets(data=args.data, config=args.config)
            case 'timetable':
                _timetable(
                    data=args.data, config=args.config, day=args.week,
                )
            case 'paths':
                _paths(data=args.data, config=args.config)
    except (OverrideError, SourceError, WeekError) as error:
        logger.error('%s', error)
        return 1
    return 0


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
    timing = commands.add_parser(
        'timetable', help='build the stop patterns of one week',
    )
    timing.add_argument(
        '--week',
        type=date.fromisoformat,
        metavar='YYYY-MM-DD',
        help='any day of the week to use; the first normal one if left out',
    )
    commands.add_parser('paths', help='fit every route to the streets')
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


def _prepare(*, data: Path, config: Path, names: Sequence[SourceName]) -> Job:
    """Gather what a build command works with.

    Parameters
    ----------
    data : Path
        Folder with the sources. Its ``build`` folder is made if needed.
    config : Path
        Folder of the map's settings.
    names : Sequence[SourceName]
        Sources the command reads.

    Returns
    -------
    Job
        The settings, the sources and the build folder.

    Raises
    ------
    SourceError
        If a source has no stored copy.
    """
    settings = load_settings(path=config / 'map.toml')
    sources = {
        name: latest(store=data / 'sources', name=name) for name in names
    }
    build = data / 'build'
    build.mkdir(parents=True, exist_ok=True)
    return Job(settings=settings, sources=sources, build=build)


def _base(*, data: Path, config: Path) -> None:
    """Build the base map layers and the list of places.

    Parameters
    ----------
    data : Path
        Folder with the sources. The tables go in its ``build`` folder.
    config : Path
        Folder of the map's settings.
    """
    job = _prepare(data=data, config=config, names=[SourceName.OSM])
    sheet, settings = job.settings.sheet, job.settings.base
    box = grown(box=sheet.extent, margin=settings.margin)
    extract = read_extract(path=job.sources[SourceName.OSM], area=box)
    base = build_base(
        extract=extract, box=box, scale=sheet.scale, settings=settings,
    )
    places = find_places(extract=extract, box=box, settings=settings)
    base.to_parquet(job.build / 'base.parquet')
    places.to_parquet(job.build / 'places.parquet')
    logger.info('base: %d layers, %d places', len(base), len(places))


def _streets(*, data: Path, config: Path) -> None:
    """Build the edges of the street graph.

    Parameters
    ----------
    data : Path
        Folder with the sources. The table goes in its ``build`` folder.
    config : Path
        Folder of the map's settings.
    """
    job = _prepare(data=data, config=config, names=[SourceName.OSM])
    settings = job.settings.streets
    area = grown(box=job.settings.sheet.extent, margin=settings.margin)
    extract = read_extract(path=job.sources[SourceName.OSM], area=area)
    streets = build_streets(lines=extract.lines, settings=settings)
    streets.to_parquet(job.build / 'streets.parquet')
    logger.info('streets: %d edges', len(streets))


def _timetable(*, data: Path, config: Path, day: date | None) -> None:
    """Build the stop patterns of one week.

    Parameters
    ----------
    data : Path
        Folder with the sources. The tables go in its ``build`` folder.
    config : Path
        Folder of the map's settings.
    day : date | None
        A day of the week to use, or None to find the first normal week.
    """
    job = _prepare(data=data, config=config, names=list(SourceName))
    timetable = load_timetable(
        buses=job.sources[SourceName.BUSES],
        naptan=job.sources[SourceName.NAPTAN],
        extent=job.settings.sheet.extent,
    )
    monday = _choose_week(timetable=timetable, config=config, day=day)
    patterns = build_patterns(timetable=timetable, monday=monday)
    week = {
        'monday': monday.isoformat(),
        'feed_version': timetable.version,
        'extract_time': extract_time(path=job.sources[SourceName.OSM]),
    }
    patterns.to_parquet(job.build / 'patterns.parquet')
    timetable.stops.to_parquet(job.build / 'stops.parquet')
    (job.build / 'week.json').write_text(
        f'{json.dumps(week, indent=2)}\n', encoding='utf-8',
    )
    logger.info('timetable: week of %s, %d patterns', monday, len(patterns))


def _choose_week(
    *, timetable: Timetable, config: Path, day: date | None,
) -> date:
    """Take the week asked for, or find a normal one.

    Parameters
    ----------
    timetable : Timetable
        The timetable.
    config : Path
        Folder with the school terms.
    day : date | None
        A day of the week to use. What is not normal about it is logged.

    Returns
    -------
    date
        The Monday.

    Raises
    ------
    WeekError
        If the timetable does not cover the whole week, or has no normal
        one to find.
    """
    terms = load_terms(path=config / 'terms.toml')
    if day is None:
        return pick_week(timetable=timetable, terms=terms)
    monday = day - timedelta(days=day.weekday())
    if not covers_week(timetable=timetable, monday=monday):
        first, last = timetable.calendar.span
        raise WeekError(
            f'week of {monday}: the timetable covers {first} to {last}',
        )
    for problem in week_problems(
        timetable=timetable, monday=monday, terms=terms,
    ):
        logger.warning('week of %s: %s', monday, problem)
    return monday


def _paths(*, data: Path, config: Path) -> None:
    """Fit the stop patterns to the streets and check them.

    Parameters
    ----------
    data : Path
        Folder with the sources, and the tables of the ``streets`` and
        ``timetable`` commands in its ``build`` folder.
    config : Path
        Folder of the map's settings and the overrides.
    """
    job = _prepare(
        data=data, config=config, names=[SourceName.OSM, SourceName.BUSES],
    )
    patterns = pd.read_parquet(job.build / 'patterns.parquet')
    overrides = load_overrides(path=config / 'overrides.toml')
    for problem in override_problems(overrides=overrides, patterns=patterns):
        logger.warning('override %s', problem)
    fitter = Fitter(
        graph=load_graph(
            path=job.build / 'streets.parquet',
            area=grown(
                box=job.settings.sheet.extent,
                margin=job.settings.streets.margin,
            ),
        ),
        stops=gpd.read_parquet(job.build / 'stops.parquet'),
        shapes=load_shapes(
            path=job.sources[SourceName.BUSES],
            shape_ids=set(patterns['shape_id']),
        ),
        overrides=overrides,
        settings=job.settings,
    )
    rows = patterns.assign(stops=patterns['stops'].map(tuple))
    paths = [
        fitter.fit(pattern=Pattern(*row))
        for row in rows[list(Pattern._fields)].itertuples(
            index=False, name=None,
        )
    ]
    steps, calls = path_tables(paths=paths, graph=fitter.graph)
    steps.to_parquet(job.build / 'steps.parquet')
    calls.to_parquet(job.build / 'calls.parquet')
    checks = check_table(
        paths=paths,
        checks=_checks(
            job=job,
            patterns=patterns,
            edges=run_edges(steps=steps, streets=fitter.graph.edges),
        ),
    )
    checks.to_parquet(job.build / 'checks.parquet')
    logger.info(
        'paths: %d patterns, %d guessed, %d with problems',
        len(paths),
        sum(path.source is PathSource.STREETS for path in paths),
        sum(bool(path.problems) for path in paths),
    )


def _checks(
    *, job: Job, patterns: pd.DataFrame, edges: gpd.GeoDataFrame,
) -> list[Check]:
    """Compare every path with OpenStreetMap's bus routes.

    Parameters
    ----------
    job : Job
        The settings and the sources.
    patterns : pd.DataFrame
        The stop patterns.
    edges : gpd.GeoDataFrame
        Edges of every path, from `run_edges`.

    Returns
    -------
    list[Check]
        One result per pattern, in the same order.
    """
    relations = read_relations(path=job.sources[SourceName.OSM])
    columns = ['pattern_id', 'operator', 'route']
    return [
        check_path(
            edges=edges[edges['pattern_id'] == pattern_id],
            operator=operator,
            route=route,
            relations=relations,
            extent=job.settings.sheet.extent,
            settings=job.settings.checks,
        )
        for pattern_id, operator, route in patterns[columns].itertuples(
            index=False, name=None,
        )
    ]
