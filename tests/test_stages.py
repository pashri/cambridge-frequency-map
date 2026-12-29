"""Tests for finding the command to run again after a change."""
import shutil
from dataclasses import fields
from pathlib import Path
from typing import Any, Final

import pytest

from cfm.cli import main
from cfm.records import recording
from cfm.settings import Settings, load_settings
from cfm.stages import INPUTS, STAGES, input_problems, stage_record

CONFIG: Final[Path] = Path(__file__).parents[1] / 'config'
LATER: Final[tuple[str, ...]] = (
    'paths', 'network', 'counts', 'draw', 'proof',
)

type Change = tuple[str, str, str]  # file, and its text before and after


@pytest.fixture(name='_whole', scope='module')
def _whole_build(
    tmp_path_factory: pytest.TempPathFactory,
    south_pbf: Path,
    buses_zip: Path,
    naptan_csv: Path,
) -> Path:
    """Build the map from the small sources.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Where the build goes.
    south_pbf : Path
        A piece of OpenStreetMap.
    buses_zip : Path
        A piece of the bus timetable.
    naptan_csv : Path
        Its stops in NaPTAN.

    Returns
    -------
    Path
        Folder with the ``data`` and the ``config``.
    """
    folder = tmp_path_factory.mktemp('whole')
    shutil.copytree(CONFIG, folder / 'config')
    for name, path in (
        ('osm', south_pbf), ('buses', buses_zip), ('naptan', naptan_csv),
    ):
        run(folder, 'adopt', name, str(path), '--date', '2026-12-23')
    run(folder, 'build')
    return folder


@pytest.fixture(name='built')
def _built_copy(_whole: Path, tmp_path: Path) -> Path:
    """Return a copy of the build to change.

    Parameters
    ----------
    _whole : Path
        The build.
    tmp_path : Path
        Where the copy goes.

    Returns
    -------
    Path
        Folder with the ``data`` and the ``config``.
    """
    return Path(shutil.copytree(_whole, tmp_path / 'built'))


def run(folder: Path, *words: str, code: int = 0) -> None:
    """Run a command and check its exit code.

    Parameters
    ----------
    folder : Path
        Folder with the ``data`` and the ``config``.
    *words : str
        The command and its arguments.
    code : int
        The exit code to expect.
    """
    assert main([
        '--data', str(folder / 'data'), '--config', str(folder / 'config'),
        *words,
    ]) == code


def named(*, folder: Path) -> list[str]:
    """List the command that each later one says to run.

    Parameters
    ----------
    folder : Path
        Folder with the ``data`` and the ``config``.

    Returns
    -------
    list[str]
        One name for each of ``LATER``, or ``''`` when it can run.
    """
    return [
        ' '.join(
            problem.partition('; run cfm ')[2]
            for problem in input_problems(
                command=command,
                build=folder / 'data' / 'build',
                config=folder / 'config',
            )
        )
        for command in LATER
    ]


def edit(*, folder: Path, change: Change) -> None:
    """Change a settings file.

    Parameters
    ----------
    folder : Path
        Folder with the ``config``.
    change : Change
        The file, and its text before and after. With nothing before, the
        whole file is replaced.
    """
    name, before, after = change
    path = folder / 'config' / name
    text = path.read_text(encoding='utf-8')
    assert before in text
    path.write_text(
        text.replace(before, after, 1) if before else after,
        encoding='utf-8',
    )


@pytest.mark.parametrize(('change', 'commands'), [
    pytest.param(
        ('map.toml', '[539500', '[541500'),
        ['streets', 'base', 'base', 'base', 'base'],
        id='sheet',
    ),
    pytest.param(
        ('map.toml', 'closing = 18', 'closing = 19'),
        ['', 'base', 'base', 'base', 'base'],
        id='base',
    ),
    pytest.param(
        ('map.toml', 'private = 4.0', 'private = 5.0'),
        ['streets'] * 5,
        id='streets',
    ),
    pytest.param(
        ('map.toml', 'kerb = 1.0', 'kerb = 2.0'),
        ['', 'paths', 'paths', 'paths', 'paths'],
        id='stops',
    ),
    pytest.param(
        ('map.toml', 'corridor = 22', 'corridor = 23'),
        ['', 'paths', 'paths', 'paths', 'paths'],
        id='shapes',
    ),
    pytest.param(
        ('map.toml', 'agreement = 0.90', 'agreement = 0.91'),
        ['', 'paths', 'paths', 'paths', 'paths'],
        id='checks',
    ),
    pytest.param(
        ('map.toml', 'smooth = 14', 'smooth = 15'),
        ['', '', 'network', 'network', ''],
        id='network',
    ),
    pytest.param(
        ('map.toml', '#40106E', '#40106F'),
        ['', '', 'network', 'network', ''],
        id='colour',
    ),
    pytest.param(
        ('terms.toml', '', '# later\n'), ['timetable'] * 5, id='terms',
    ),
    pytest.param(
        ('overrides.toml', '', ''),
        ['', 'paths', 'paths', 'paths', 'paths'],
        id='overrides',
    ),
    pytest.param(
        ('landmarks.toml', '', ''),
        ['', '', '', 'landmarks', ''],
        id='landmarks',
    ),
    pytest.param(
        ('icons.toml', '', ''),
        ['', '', '', 'landmarks', ''],
        id='icons',
    ),
    pytest.param(
        ('layout.toml', '', ''),
        ['', '', 'network', 'network', ''],
        id='layout',
    ),
])
def test_input_problems_after_a_change_of_settings(
    built: Path, change: Change, commands: list[str],
) -> None:
    """Each command names the first one that read what has changed."""
    assert named(folder=built) == [''] * 5
    edit(folder=built, change=change)
    assert named(folder=built) == commands


@pytest.mark.parametrize(('table', 'commands'), [
    ('streets', ['', 'paths', 'paths', 'paths', 'paths']),
    ('patterns', ['', 'paths', 'paths', 'paths', 'paths']),
    ('stops', ['', 'paths', 'paths', 'paths', 'paths']),
    ('times', ['', '', '', 'counts', '']),
    ('steps', ['', '', 'network', 'network', '']),
    ('calls', ['', '', 'network', 'network', '']),
    ('chains', ['', '', '', 'counts', '']),
])
def test_input_problems_after_a_change_of_tables(
    built: Path, table: str, commands: list[str],
) -> None:
    """Each command names the first one that read an older table."""
    path = built / 'data' / 'build' / f'{table}.parquet'
    path.write_bytes(path.read_bytes() + b'\n')
    assert named(folder=built) == commands


@pytest.mark.parametrize('table', ['calls', 'streets'])
def test_input_problems_when_only_the_counts_are_old(
    built: Path, table: str,
) -> None:
    """The counts are old even when a new network has the same chains."""
    build, config = built / 'data' / 'build', built / 'config'
    path = build / f'{table}.parquet'
    path.write_bytes(path.read_bytes() + b'\n')
    for stage in ('paths', 'network'):
        record = stage_record(name=stage, build=build, config=config)
        with recording(record=record, path=build / f'{stage}.json'):
            pass
    assert named(folder=built) == ['', '', '', 'counts', '']


@pytest.mark.parametrize('stage', STAGES)
@pytest.mark.parametrize('text', [None, '', '{"map.toml": "8', '[]', '\0'])
def test_input_problems_with_a_bad_record(
    built: Path, stage: str, text: str | None,
) -> None:
    """A record that is missing or damaged is one of an old run."""
    record = built / 'data' / 'build' / f'{stage}.json'
    record.unlink()
    if text is not None:
        record.write_text(text, encoding='utf-8')
    assert named(folder=built) == [
        stage if stage in INPUTS[command] else '' for command in LATER
    ]


def test_input_problems_without_downloads(built: Path) -> None:
    """The tables are good without the files they were made from."""
    shutil.rmtree(built / 'data' / 'sources')
    assert named(folder=built) == [''] * 5


@pytest.mark.parametrize(('change', 'commands'), [
    pytest.param(
        ('map.toml', '[539500', '[541500'),
        [
            'base', 'landmarks', 'streets', 'timetable', 'paths', 'network',
            'counts',
        ],
        id='sheet',
    ),
    pytest.param(
        ('map.toml', 'worst_gap = 200', 'worst_gap = 1'),
        ['paths', 'network', 'counts'],
        id='shapes',
    ),
])
def test_following_the_messages_ends_in_a_right_map(
    built: Path,
    caplog: pytest.LogCaptureFixture,
    change: Change,
    commands: list[str],
) -> None:
    """Running what `draw` names, until it draws, is a whole build."""
    edit(folder=built, change=change)
    for command in commands:
        caplog.clear()
        run(built, 'draw', code=1)
        assert [record.getMessage() for record in caplog.records] == [
            f'draw: the tables of {command} are out of date; '
            f'run cfm {command}',
        ]
        run(built, command)
    run(built, 'draw')
    ended = files_in(folder=built / 'data')
    run(built, 'build')
    assert ended.items() <= files_in(folder=built / 'data').items()


def files_in(*, folder: Path) -> dict[str, bytes]:
    """Read the tables and the drawings.

    Parameters
    ----------
    folder : Path
        The ``data`` folder.

    Returns
    -------
    dict[str, bytes]
        Contents by path within the folder.
    """
    return {
        str(path.relative_to(folder)): path.read_bytes()
        for pattern in ('build/*', 'out/*.svg')
        for path in folder.glob(pattern)
    }


@pytest.mark.parametrize('stage', [
    'base', 'landmarks', 'streets', 'timetable', 'paths',
])
def test_stage_reads_only_groups_in_its_record(
    built: Path, monkeypatch: pytest.MonkeyPatch, stage: str,
) -> None:
    """No early stage reads a group of settings that it does not record."""
    names = {field.name for field in fields(Settings)}
    read = set()

    class Watched(Settings):
        """Settings that note which groups are read."""

        def __getattribute__(self, name: str) -> Any:
            """Note the name of a group, and return its value.

            Parameters
            ----------
            name : str
                The attribute.

            Returns
            -------
            Any
                Its value.
            """
            if name in names:
                read.add(name)
            return super().__getattribute__(name)

    def load_watched(*, path: Path) -> Settings:
        """Read the settings file.

        Parameters
        ----------
        path : Path
            The file.

        Returns
        -------
        Settings
            Settings that note what is read.
        """
        settings = load_settings(path=path)
        return Watched(**{name: getattr(settings, name) for name in names})

    monkeypatch.setattr('cfm.cli.load_settings', load_watched)
    run(built, stage)
    assert read == set(STAGES[stage].groups)
