"""The command that classes every route by street."""
import logging
from pathlib import Path
from typing import Final

import geopandas as gpd
import pandas as pd

from cfm.corrections import load_corrections
from cfm.counts import (
    call_positions,
    classify,
    empty_streets,
    hourly_counts,
    route_keys,
    shared_problems,
)
from cfm.drawing import TableError, pattern_problems
from cfm.frequency import Frequency
from cfm.network import load_network
from cfm.network_stage import network_inputs
from cfm.records import stale, take_record, write_record
from cfm.settings import Settings, load_settings

COLUMNS: Final[list[str]] = ['street', 'route', 'hourly', 'kind']

logger = logging.getLogger(__name__)


def run_counts(*, data: Path, config: Path) -> None:
    """Count the buses of every route on every street, and class them.

    Parameters
    ----------
    data : Path
        Folder with the tables in its ``build`` folder, where the new one
        goes too.
    config : Path
        Folder of the map's settings and the corrections.

    Raises
    ------
    TableError
        If the network was made from other files, or the paths were fitted
        to other stop patterns.
    """
    build = data / 'build'
    record = take_record(paths=counts_inputs(build=build, config=config))
    settings = load_settings(path=config / 'map.toml')
    shared = load_corrections(path=config / 'layout.toml').shared
    patterns = pd.read_parquet(build / 'patterns.parquet')
    checks = pd.read_parquet(build / 'checks.parquet')
    problems = pattern_problems(checks=checks, patterns=patterns)
    if problems:
        raise TableError(f'{", ".join(problems)}; run cfm paths')
    if stale(
        record=build / 'network.json',
        paths=network_inputs(build=build, config=config),
    ):
        raise TableError('the network is out of date; run cfm network')
    for problem in shared_problems(patterns=patterns, shared=shared):
        logger.warning('%s', problem)
    counts = _counted(
        build=build,
        patterns=patterns,
        routes=route_keys(patterns=patterns, shared=shared),
        settings=settings,
    )
    counts[COLUMNS].to_parquet(build / 'counts.parquet')
    write_record(record=record, path=build / 'counts.json')
    _report(counts=counts, build=build)


def counts_inputs(*, build: Path, config: Path) -> list[Path]:
    """List the files that the counts are made from.

    Parameters
    ----------
    build : Path
        Folder of the tables.
    config : Path
        Folder of the map's settings and the corrections.

    Returns
    -------
    list[Path]
        The files that ``counts.json`` has the digests of.
    """
    return [
        build / 'chains.parquet',
        build / 'times.parquet',
        build / 'patterns.parquet',
        build / 'steps.parquet',
        config / 'map.toml',
        config / 'layout.toml',
    ]


def _counted(
    *,
    build: Path,
    patterns: pd.DataFrame,
    routes: dict[str, str],
    settings: Settings,
) -> pd.DataFrame:
    """Count and class the routes on each street.

    Parameters
    ----------
    build : Path
        Folder of the tables.
    patterns : pd.DataFrame
        The stop patterns.
    routes : dict[str, str]
        Route of each pattern.
    settings : Settings
        The map's settings.

    Returns
    -------
    pd.DataFrame
        One row per street and route, sorted.
    """
    streets = gpd.read_parquet(build / 'streets.parquet')
    positions = call_positions(
        steps=pd.read_parquet(build / 'steps.parquet'),
        calls=pd.read_parquet(build / 'calls.parquet'),
        patterns=patterns,
        lengths=streets.set_index('edge_id').geometry.length,
    )
    return classify(
        counts=hourly_counts(
            chains=pd.read_parquet(build / 'chains.parquet'),
            times=pd.read_parquet(build / 'times.parquet'),
            positions=positions,
            patterns=patterns,
            routes=routes,
            band=settings.lines.band,
        ),
        settings=settings.lines,
    )


def _report(*, counts: pd.DataFrame, build: Path) -> None:
    """Log the streets with no route and how many rows each class has.

    Parameters
    ----------
    counts : pd.DataFrame
        The classes.
    build : Path
        Folder of the tables.
    """
    network = load_network(folder=build)
    for street in empty_streets(network=network, counts=counts):
        logger.info('%s', street)
    sizes = counts['kind'].value_counts()
    logger.info(
        'counts: %d routes on %d streets: %s',
        counts['route'].nunique(),
        counts['street'].nunique(),
        ', '.join(f'{sizes.get(kind.value, 0)} {kind}' for kind in Frequency),
    )
