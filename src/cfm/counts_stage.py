"""The command that classes every route by street."""
import logging
from pathlib import Path
from typing import Final

import geopandas as gpd
import pandas as pd

from cfm.corrections import load_corrections
from cfm.counts import (
    Passes,
    call_positions,
    classify,
    empty_streets,
    hourly_counts,
    route_keys,
    shared_problems,
)
from cfm.frequency import Frequency
from cfm.network import load_network
from cfm.records import recording
from cfm.settings import Settings, load_settings
from cfm.stages import stage_record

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
    """
    build = data / 'build'
    record = stage_record(name='counts', build=build, config=config)
    settings = load_settings(path=config / 'map.toml')
    shared = load_corrections(path=config / 'layout.toml').shared
    patterns = pd.read_parquet(build / 'patterns.parquet')
    for problem in shared_problems(patterns=patterns, shared=shared):
        logger.warning('%s', problem)
    counts = _counted(
        build=build,
        patterns=patterns,
        routes=route_keys(patterns=patterns, shared=shared),
        settings=settings,
    )
    with recording(record=record, path=build / 'counts.json'):
        counts[COLUMNS].to_parquet(build / 'counts.parquet')
    _report(counts=counts, build=build)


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
        counts=hourly_counts(passes=Passes(
            chains=pd.read_parquet(build / 'chains.parquet'),
            times=pd.read_parquet(build / 'times.parquet'),
            positions=positions,
            patterns=patterns,
            routes=routes,
        ), band=settings.lines.band),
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
