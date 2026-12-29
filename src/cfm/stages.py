"""The commands that write tables, and which of them to run again."""
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from cfm.records import stale, take_record
from cfm.settings import load_settings


@dataclass(frozen=True, kw_only=True)
class Stage:
    """What a command writes, and what it is made from.

    Attributes
    ----------
    tables : tuple[str, ...]
        Files that it writes in the build folder, but for its record.
    inputs : tuple[str, ...]
        Files of the build and config folders that it reads.
    groups : tuple[str, ...]
        Groups of ``map.toml`` that it reads. Empty when the whole file is
        one of the inputs.
    """

    tables: tuple[str, ...]
    inputs: tuple[str, ...] = ()
    groups: tuple[str, ...] = ()


STAGES: Final[Mapping[str, Stage]] = {  # by command, in the order they run
    'base': Stage(
        tables=('base.parquet', 'places.parquet'),
        groups=('sheet', 'base'),
    ),
    'landmarks': Stage(
        tables=('landmarks.parquet', 'icons.parquet'),
        inputs=('landmarks.toml', 'icons.toml'),
        groups=('sheet',),
    ),
    'streets': Stage(
        tables=('streets.parquet',), groups=('sheet', 'streets'),
    ),
    'timetable': Stage(
        tables=(
            'patterns.parquet', 'times.parquet', 'stops.parquet', 'week.json',
        ),
        inputs=('terms.toml',),
        groups=('sheet',),
    ),
    'paths': Stage(
        tables=('steps.parquet', 'calls.parquet', 'checks.parquet'),
        inputs=(
            'streets.parquet',
            'patterns.parquet',
            'stops.parquet',
            'week.json',
            'overrides.toml',
        ),
        groups=('sheet', 'streets', 'stops', 'shapes', 'checks'),
    ),
    'network': Stage(
        tables=('nodes.parquet', 'network.parquet', 'chains.parquet'),
        inputs=(
            'streets.parquet',
            'steps.parquet',
            'calls.parquet',
            'layout.toml',
            'map.toml',
        ),
    ),
    'counts': Stage(
        tables=('counts.parquet',),
        inputs=(
            'chains.parquet',
            'times.parquet',
            'patterns.parquet',
            'steps.parquet',
            'calls.parquet',
            'streets.parquet',
            'map.toml',
            'layout.toml',
        ),
    ),
}
INPUTS: Final[Mapping[str, tuple[str, ...]]] = {  # commands to run before
    'paths': ('streets', 'timetable'),
    'network': ('base', 'streets', 'timetable', 'paths'),
    'counts': ('base', 'streets', 'timetable', 'paths', 'network'),
    'draw': tuple(STAGES),
    'trains': tuple(STAGES),
    'proof': ('base', 'streets', 'timetable', 'paths'),
}


def stage_record(*, name: str, build: Path, config: Path) -> dict[str, str]:
    """Return the digests of what a stage is about to read.

    Take them before the stage reads anything, so that a file saved while
    it runs makes its tables out of date.

    Parameters
    ----------
    name : str
        The command.
    build : Path
        Folder of the tables.
    config : Path
        Folder of the map's settings and the corrections.

    Returns
    -------
    dict[str, str]
        The digests, but for those of the downloads.

    Raises
    ------
    ConfigError
        If a file cannot be opened, or the settings are wrong.
    """
    stage = STAGES[name]
    groups = {}
    if stage.groups:
        settings = load_settings(path=config / 'map.toml')
        groups = {group: getattr(settings, group) for group in stage.groups}
    return take_record(
        paths=[
            (config if file.endswith('.toml') else build) / file
            for file in stage.inputs
        ],
        groups=groups,
    )


def input_problems(
    *, command: str, build: Path, config: Path,
) -> list[str]:
    """Find the commands to run before another one.

    Parameters
    ----------
    command : str
        The command.
    build : Path
        Folder of the tables.
    config : Path
        Folder of the map's settings and the corrections.

    Returns
    -------
    list[str]
        One problem for each command whose tables are not there, or one for
        the first whose tables are out of date. Empty when fine.

    Raises
    ------
    ConfigError
        If a settings file cannot be opened, or ``map.toml`` is wrong.
    """
    problems = []
    for name in INPUTS.get(command, ()):
        missing = [
            file
            for file in (*STAGES[name].tables, f'{name}.json')
            if not (build / file).is_file()
        ]
        if missing:
            problems.append(f'no {", ".join(missing)}; run cfm {name}')
        elif not problems and stale(
            path=build / f'{name}.json',
            record=stage_record(name=name, build=build, config=config),
        ):
            return [f'the tables of {name} are out of date; run cfm {name}']
    return problems
