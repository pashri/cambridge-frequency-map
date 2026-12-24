"""Tests for the counts command."""
import json
from pathlib import Path

import pandas as pd
import pytest

from cfm.cli import main


@pytest.fixture
def network_store(fitted_store: list[str]) -> list[str]:
    """Run every command that comes before the counts.

    Parameters
    ----------
    fitted_store : list[str]
        Arguments that point to the small sources and their tables.

    Returns
    -------
    list[str]
        What goes before the name of a command.
    """
    assert main([*fitted_store, 'network']) == 0
    return fitted_store


def test_counts_writes_table_and_digests(
    tmp_path: Path, network_store: list[str],
) -> None:
    """The counts command writes one row per route and street it is on."""
    assert main([*network_store, 'counts']) == 0
    build = tmp_path / 'build'
    counts = pd.read_parquet(build / 'counts.parquet')
    chains = pd.read_parquet(build / 'chains.parquet')
    assert counts.columns.tolist() == ['street', 'route', 'hourly', 'kind']
    assert set(counts['street']) == set(chains['street'])
    keys = list(zip(counts['street'], counts['route'], strict=True))
    assert keys == sorted(set(keys))
    assert 'WHIP:U1' in set(counts['route'])
    record = json.loads((build / 'counts.json').read_text(encoding='utf-8'))
    assert set(record) == {
        'chains.parquet', 'times.parquet', 'patterns.parquet',
        'steps.parquet', 'calls.parquet', 'streets.parquet', 'map.toml',
        'layout.toml',
    }


def test_counts_refuses_old_chains(
    tmp_path: Path,
    config: Path,
    network_store: list[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """With a correction since the network was made, it says what to run."""
    (config / 'layout.toml').write_text('# later\n', encoding='utf-8')
    caplog.clear()
    assert main([*network_store, 'counts']) == 1
    message, = [record.getMessage() for record in caplog.records]
    assert message.endswith('; run cfm network')
    assert not (tmp_path / 'build' / 'counts.parquet').exists()
    assert not (tmp_path / 'build' / 'counts.json').exists()


def test_counts_refuses_another_week(
    network_store: list[str], caplog: pytest.LogCaptureFixture,
) -> None:
    """With the timetable of another week, it says what to run."""
    assert main([
        *network_store, 'timetable', '--week', '2027-02-18',
    ]) == 0
    caplog.clear()
    assert main([*network_store, 'counts']) == 1
    message, = [record.getMessage() for record in caplog.records]
    assert message.endswith('; run cfm paths')


def test_counts_bad_setting(
    config: Path, network_store: list[str], caplog: pytest.LogCaptureFixture,
) -> None:
    """A wrong setting is one line with its key, not a stale network."""
    path = config / 'map.toml'
    text = path.read_text(encoding='utf-8')
    path.write_text(text.replace('few = 0.5', 'few = ""'), encoding='utf-8')
    caplog.clear()
    assert main([*network_store, 'counts']) == 1
    assert [record.getMessage() for record in caplog.records] == [
        f'{path}: lines.widths.few is not a number above 0',
    ]


def test_counts_unknown_shared_route(
    config: Path, fitted_store: list[str], caplog: pytest.LogCaptureFixture,
) -> None:
    """A shared route that is not in the timetable is a warning."""
    (config / 'layout.toml').write_text(
        '[[shared]]\nname = "Both"\nroutes = ["WHIP:U1", "NONE:1"]\n',
        encoding='utf-8',
    )
    assert main([*fitted_store, 'network']) == 0
    caplog.clear()
    assert main([*fitted_store, 'counts']) == 0
    assert [
        record.getMessage()
        for record in caplog.records
        if record.levelname == 'WARNING'
    ] == ['shared "Both": no route NONE:1 in the timetable']
