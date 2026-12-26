"""Command line of the map."""
import argparse
import json
import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Final
from xml.etree.ElementTree import Element

import geopandas as gpd
import pandas as pd

from cfm.basemap import build_base, find_places
from cfm.config import ConfigError
from cfm.corrections import SharedRoute, load_corrections
from cfm.counts import route_keys, tag_routes
from cfm.counts_stage import run_counts
from cfm.cover import Cover
from cfm.drawing import TableError, load_drawable, write_svg
from cfm.exits import load_places
from cfm.gtfs import feed_version
from cfm.label_settings import load_labels
from cfm.lettering import LabelInputs, Lettering, letter_view
from cfm.linework import draw_map
from cfm.network import chains_from, load_network
from cfm.network_stage import run_network
from cfm.order import OrderError
from cfm.osm import extract_time, read_extract
from cfm.overrides import load_overrides, override_problems
from cfm.paths import (
    Fitter,
    PathSource,
    Pattern,
    check_table,
    path_tables,
    unused_overrides,
)
from cfm.patterns import build_patterns
from cfm.plan import LayoutTables, View, plan_view, views
from cfm.proof import write_proof
from cfm.railway import track_lines
from cfm.records import recording
from cfm.relations import Check, check_path, read_relations, run_edges
from cfm.settings import Settings, load_settings
from cfm.sheet import grown
from cfm.signs import make_signs, sign_problems
from cfm.sources import (
    SourceError,
    SourceName,
    adopt,
    fetch,
    gtfs_problems,
    latest,
)
from cfm.stages import input_problems, stage_record
from cfm.station_notes import draw_notes, main_rows, note_rows, place_notes
from cfm.street_names import street_names
from cfm.streets import build_streets, load_graph
from cfm.times import build_times
from cfm.timetable import Timetable, load_shapes, load_timetable
from cfm.trains import count_trains, load_train_names
from cfm.week import (
    WeekError,
    covers_week,
    load_terms,
    pick_week,
    week_problems,
)

DRAWINGS: Final[dict[str, str]] = {  # files by view
    'main': 'map.svg',
    'centre': 'centre.svg',
    'hospital': 'hospital.svg',
}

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
    record : dict[str, str]
        Digests of what the command reads, from before it did.
    """

    settings: Settings
    sources: dict[SourceName, Path]
    build: Path
    record: dict[str, str]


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
    try:
        problems = input_problems(
            command=args.command,
            build=args.data / 'build',
            config=args.config,
        )
        for problem in problems:
            logger.error('%s: %s', args.command, problem)
        if problems:
            return 1
        match args.command:
            case 'fetch' | 'adopt':
                return _store(args=args)
            case 'trains':
                return _trains(
                    data=args.data, config=args.config, feed=args.feed,
                )
            case 'timetable':
                _timetable(
                    data=args.data, config=args.config, day=args.week,
                )
            case 'build':
                return _build(
                    data=args.data,
                    config=args.config,
                    day=args.week,
                    refresh=args.refresh,
                )
            case stage:
                _run_stage(name=stage, data=args.data, config=args.config)
    except (
        ConfigError, OrderError, SourceError, TableError, WeekError,
    ) as error:
        logger.error('%s', error)
        return 1
    return 0


def _store(*, args: argparse.Namespace) -> int:
    """Run a command that stores sources.

    Parameters
    ----------
    args : argparse.Namespace
        Its arguments.

    Returns
    -------
    int
        The exit code.
    """
    store = args.data / 'sources'
    if args.command == 'fetch':
        return _fetch(store=store, names=args.names or list(SourceName))
    return _adopt(
        store=store, name=args.name, path=args.path, day=args.date,
    )


def _run_stage(*, name: str, data: Path, config: Path) -> None:
    """Run a stage that has no arguments of its own.

    Parameters
    ----------
    name : str
        The command.
    data : Path
        Folder with the sources, the tables and the drawings.
    config : Path
        Folder of the map's settings.

    Raises
    ------
    ValueError
        If no stage has that name.
    """
    match name:
        case 'base':
            _base(data=data, config=config)
        case 'streets':
            _streets(data=data, config=config)
        case 'paths':
            _paths(data=data, config=config)
        case 'network':
            run_network(data=data, config=config)
        case 'counts':
            run_counts(data=data, config=config)
        case 'draw':
            _draw(data=data, config=config)
        case 'proof':
            _proof(data=data, config=config)
        case _:
            raise ValueError(f'no stage for the command {name}')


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
    commands.add_parser('paths', help='fit every route to the streets')
    commands.add_parser(
        'network', help='merge the streets and follow every route on them',
    )
    commands.add_parser(
        'counts', help='class every route by street from its midday buses',
    )
    commands.add_parser('draw', help='draw the map and its insets')
    training = commands.add_parser(
        'trains',
        help='draw them with the trains an hour at each station, in a '
        'private folder',
    )
    training.add_argument('feed', type=Path, help='rail timetable, GTFS zip')
    commands.add_parser(
        'proof', help='write a page to check guessed and disputed routes',
    )
    building = commands.add_parser(
        'build', help='run every command from base to proof',
    )
    building.add_argument(
        '--refresh', action='store_true', help='download the sources first',
    )
    for command in (timing, building):
        command.add_argument(
            '--week',
            type=date.fromisoformat,
            metavar='YYYY-MM-DD',
            help='any day of the week to use; '
            'the first normal one if left out',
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


def _prepare(
    *, stage: str, data: Path, config: Path, names: Sequence[SourceName],
) -> Job:
    """Gather what a build command works with.

    Parameters
    ----------
    stage : str
        The command.
    data : Path
        Folder with the sources. Its ``build`` folder is made if needed.
    config : Path
        Folder of the map's settings.
    names : Sequence[SourceName]
        Sources the command reads.

    Returns
    -------
    Job
        The settings, the sources, the build folder and the record.

    Raises
    ------
    SourceError
        If a source has no stored copy.
    """
    build = data / 'build'
    record = stage_record(name=stage, build=build, config=config)
    settings = load_settings(path=config / 'map.toml')
    sources = {
        name: latest(store=data / 'sources', name=name) for name in names
    }
    build.mkdir(parents=True, exist_ok=True)
    return Job(
        settings=settings, sources=sources, build=build, record=record,
    )


def _base(*, data: Path, config: Path) -> None:
    """Build the base map layers and the list of places.

    Parameters
    ----------
    data : Path
        Folder with the sources. The tables go in its ``build`` folder.
    config : Path
        Folder of the map's settings.
    """
    job = _prepare(
        stage='base', data=data, config=config, names=[SourceName.OSM],
    )
    sheet, settings = job.settings.sheet, job.settings.base
    box = grown(box=sheet.extent, margin=settings.margin)
    extract = read_extract(path=job.sources[SourceName.OSM], area=box)
    base = build_base(
        extract=extract, box=box, scale=sheet.scale, settings=settings,
    )
    places = find_places(extract=extract, box=box, settings=settings)
    with recording(record=job.record, path=job.build / 'base.json'):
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
    job = _prepare(
        stage='streets', data=data, config=config, names=[SourceName.OSM],
    )
    settings = job.settings.streets
    area = grown(box=job.settings.sheet.extent, margin=settings.margin)
    extract = read_extract(path=job.sources[SourceName.OSM], area=area)
    streets = build_streets(lines=extract.lines, settings=settings)
    with recording(record=job.record, path=job.build / 'streets.json'):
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
    job = _prepare(
        stage='timetable',
        data=data,
        config=config,
        names=list(SourceName),
    )
    timetable, monday = _load_week(job=job, config=config, day=day)
    _write_week(job=job, timetable=timetable, monday=monday)


def _load_week(
    *, job: Job, config: Path, day: date | None,
) -> tuple[Timetable, date]:
    """Load the timetable and choose its week.

    Parameters
    ----------
    job : Job
        The settings and the sources.
    config : Path
        Folder with the school terms.
    day : date | None
        A day of the week to use, or None to find the first normal week.

    Returns
    -------
    tuple[Timetable, date]
        The timetable and the Monday.
    """
    timetable = load_timetable(
        buses=job.sources[SourceName.BUSES],
        naptan=job.sources[SourceName.NAPTAN],
        extent=job.settings.sheet.extent,
    )
    return timetable, _choose_week(
        timetable=timetable, config=config, day=day,
    )


def _write_week(*, job: Job, timetable: Timetable, monday: date) -> None:
    """Write the patterns of a week, its times, stops and versions.

    Parameters
    ----------
    job : Job
        The sources, and the folder to write to.
    timetable : Timetable
        The timetable.
    monday : date
        First day of the week.
    """
    patterns = build_patterns(timetable=timetable, monday=monday)
    times = build_times(timetable=timetable, monday=monday)
    week = {
        'monday': monday.isoformat(),
        'feed_version': timetable.version,
        'extract_time': extract_time(path=job.sources[SourceName.OSM]),
    }
    with recording(record=job.record, path=job.build / 'timetable.json'):
        patterns.to_parquet(job.build / 'patterns.parquet')
        times.to_parquet(job.build / 'times.parquet')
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

    Raises
    ------
    TableError
        If the timetable was not made from the newest feed. Another feed
        can have other shapes under the same ids.
    """
    job = _prepare(
        stage='paths',
        data=data,
        config=config,
        names=[SourceName.OSM, SourceName.BUSES],
    )
    week = json.loads((job.build / 'week.json').read_text(encoding='utf-8'))
    if week['feed_version'] != feed_version(
        path=job.sources[SourceName.BUSES],
    ):
        raise TableError(
            'the timetable is from another feed than the newest download; '
            'run cfm timetable',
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
    routes = [
        Pattern(*row)
        for row in rows[list(Pattern._fields)].itertuples(
            index=False, name=None,
        )
    ]
    paths = [fitter.fit(pattern=pattern) for pattern in routes]
    for problem in unused_overrides(
        overrides=overrides, patterns=routes, paths=paths,
    ):
        logger.warning('%s', problem)
    steps, calls = path_tables(paths=paths, graph=fitter.graph)
    checks = check_table(
        paths=paths,
        checks=_checks(
            job=job,
            patterns=patterns,
            edges=run_edges(steps=steps, streets=fitter.graph.edges),
        ),
    )
    with recording(record=job.record, path=job.build / 'paths.json'):
        steps.to_parquet(job.build / 'steps.parquet')
        calls.to_parquet(job.build / 'calls.parquet')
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


def _draw(*, data: Path, config: Path) -> None:
    """Draw the map and its insets from the tables of the build commands.

    Parameters
    ----------
    data : Path
        Folder with the tables in its ``build`` folder. The drawings go in
        its ``out`` folder.
    config : Path
        Folder of the map's settings and the corrections.
    """
    for drawing in _drawings(data=data, config=config):
        path = data / 'out' / DRAWINGS[drawing.view.name]
        write_svg(root=drawing.root, path=path)
        logger.info('draw: wrote %s', path)


def _trains(*, data: Path, config: Path, feed: Path) -> int:
    """Draw the map and its insets with the trains an hour at each station.

    Parameters
    ----------
    data : Path
        Folder with the tables in its ``build`` folder. The drawings go in
        the ``private`` folder of its ``out`` folder.
    config : Path
        Folder of the map's settings and the corrections.
    feed : Path
        The rail timetable.

    Returns
    -------
    int
        1 when the timetable cannot be used, and 0 otherwise.
    """
    problems = (
        gtfs_problems(path=feed) if feed.is_file()
        else [f'{feed} is not a file']
    )
    if problems:
        logger.error('trains: %s', ', '.join(problems))
        return 1
    names = load_train_names(path=config / 'trains.toml')
    week = json.loads((data / 'build' / 'week.json').read_text('utf-8'))
    trains = count_trains(
        feed=feed,
        monday=date.fromisoformat(week['monday']),
        band=load_settings(path=config / 'map.toml').lines.band,
        codes=list(names.stations.values()),
    )
    if trains.empty:
        logger.error('trains: none in the week of %s', week['monday'])
        return 1
    rows = {
        station: note_rows(trains=trains, code=code, ends=names.ends)
        for station, code in names.stations.items()
    }
    insets = load_settings(path=config / 'map.toml').insets
    on_main = main_rows(
        rows=rows,
        places=gpd.read_parquet(data / 'build' / 'places.parquet'),
        insets=(insets.centre, insets.hospital),
    )
    for drawing in _drawings(data=data, config=config):
        draw_notes(parent=drawing.root, notes=place_notes(
            sheet=drawing.view.sheet, cover=drawing.cover,
            lettering=drawing.lettering,
            rows=on_main if drawing.view.name == 'main' else rows,
        ))
        path = data / 'out' / 'private' / DRAWINGS[drawing.view.name]
        write_svg(root=drawing.root, path=path)
        logger.info('trains: wrote %s', path)
    return 0


@dataclass(frozen=True, kw_only=True)
class Drawing:
    """A drawing that is not written yet.

    Attributes
    ----------
    view : View
        What it shows.
    root : Element
        The root of its SVG.
    lettering : Lettering
        What is over its lines.
    cover : Cover
        What a label would hide.
    """

    view: View
    root: Element
    lettering: Lettering
    cover: Cover


def _drawings(*, data: Path, config: Path) -> Iterator[Drawing]:
    """Make the map and its insets, and log their problems.

    Parameters
    ----------
    data : Path
        Folder with the tables in its ``build`` folder.
    config : Path
        Folder of the map's settings and the corrections.

    Yields
    ------
    Drawing
        Each drawing.
    """
    corrections = load_corrections(path=config / 'layout.toml')
    inputs = _label_inputs(
        data=data, config=config, shared=corrections.shared,
    )
    settings = inputs.settings
    for problem in sign_problems(
        signs=inputs.signs, settings=inputs.labels.tags,
    ):
        logger.warning('%s', problem)
    for view in views(settings=settings):
        cloth, problems = plan_view(
            view=view,
            tables=inputs.layout,
            corrections=corrections,
            settings=settings,
        )
        lettering, unplaced = letter_view(
            view=view, cloth=cloth, inputs=inputs,
        )
        for problem in problems + unplaced:
            logger.warning('%s', problem)
        root = draw_map(
            sheet=view.sheet,
            tables=inputs.tables,
            cloth=cloth,
            settings=settings.lines,
            lettering=lettering,
            railway=inputs.railway,
        )
        yield Drawing(view=view, root=root, lettering=lettering, cover=Cover(
            sheet=view.sheet, cloth=cloth, marks=lettering.marks,
            railway=inputs.railway,
        ))


def _label_inputs(
    *, data: Path, config: Path, shared: Sequence[SharedRoute],
) -> LabelInputs:
    """Load what the drawings are made from.

    Parameters
    ----------
    data : Path
        Folder with the tables in its ``build`` folder.
    config : Path
        Folder of the map's settings.
    shared : Sequence[SharedRoute]
        Routes to draw as one.

    Returns
    -------
    LabelInputs
        The settings and the tables.
    """
    build = data / 'build'
    labels = load_labels(path=config / 'labels.toml')
    settings = load_settings(path=config / 'map.toml')
    tables = load_drawable(folder=build)
    layout = _layout_tables(
        build=build, patterns=tables.patterns, shared=shared,
    )
    return LabelInputs(
        layout=layout,
        tables=tables,
        signs=make_signs(
            tagged=layout.tagged,
            times=pd.read_parquet(build / 'times.parquet'),
            settings=labels.tags,
        ),
        labels=labels,
        settings=settings,
        railway=track_lines(base=tables.base, settings=settings.network),
        names=street_names(network=layout.network, tables=tables),
        places=load_places(path=config / 'edge.toml'),
    )


def _layout_tables(
    *, build: Path, patterns: pd.DataFrame, shared: Sequence[SharedRoute],
) -> LayoutTables:
    """Load the network and the counts.

    Parameters
    ----------
    build : Path
        Folder of the tables.
    patterns : pd.DataFrame
        The stop patterns.
    shared : Sequence[SharedRoute]
        Routes to draw as one.

    Returns
    -------
    LayoutTables
        The tables.
    """
    return LayoutTables(
        network=load_network(folder=build),
        chains=tuple(chains_from(
            table=pd.read_parquet(build / 'chains.parquet'),
        )),
        counts=pd.read_parquet(build / 'counts.parquet'),
        routes=route_keys(patterns=patterns, shared=shared),
        tagged=tag_routes(patterns=patterns, shared=shared),
    )


def _proof(*, data: Path, config: Path) -> None:
    """Write the page of guessed and disputed routes.

    Parameters
    ----------
    data : Path
        Folder with the tables in its ``build`` folder. The page goes in its
        ``out/proof`` folder.
    config : Path
        Folder of the map's settings.
    """
    folder = data / 'out' / 'proof'
    count = write_proof(
        tables=load_drawable(folder=data / 'build'),
        extent=load_settings(path=config / 'map.toml').sheet.extent,
        folder=folder,
    )
    logger.info('proof: %d routes in %s', count, folder / 'index.html')


def _build(
    *, data: Path, config: Path, day: date | None, refresh: bool,
) -> int:
    """Run every stage, once the config and the week are known to be good.

    Parameters
    ----------
    data : Path
        Folder with the sources. The tables go in its ``build`` folder, and
        the map and the page in its ``out`` folder.
    config : Path
        Folder of the map's settings.
    day : date | None
        A day of the week to use, or None to find the first normal week.
    refresh : bool
        Whether to download the sources first.

    Returns
    -------
    int
        1 when a source has no copy at all after a download, and 0
        otherwise.
    """
    load_settings(path=config / 'map.toml')
    load_terms(path=config / 'terms.toml')
    load_overrides(path=config / 'overrides.toml')
    load_corrections(path=config / 'layout.toml')
    load_labels(path=config / 'labels.toml')
    load_places(path=config / 'edge.toml')
    names = list(SourceName)
    if refresh and _fetch(store=data / 'sources', names=names):
        return 1
    job = _prepare(
        stage='timetable', data=data, config=config, names=names,
    )
    timetable, monday = _load_week(job=job, config=config, day=day)
    _base(data=data, config=config)
    _streets(data=data, config=config)
    _write_week(job=job, timetable=timetable, monday=monday)
    _paths(data=data, config=config)
    run_network(data=data, config=config)
    run_counts(data=data, config=config)
    _draw(data=data, config=config)
    _proof(data=data, config=config)
    return 0
