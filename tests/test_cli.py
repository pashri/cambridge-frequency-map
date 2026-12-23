"""Tests for the command line."""
from collections.abc import Callable
from datetime import date
from http import HTTPStatus
from pathlib import Path
from typing import Final

import geopandas as gpd
import pytest
import responses

from cfm.cli import main
from cfm.sources import SOURCES, SourceName

CONFIG: Final[Path] = Path(__file__).parents[1] / 'config'


@responses.activate
def test_main_fetch_stores_today(
    tmp_path: Path, make_feed: Callable[..., Path],
) -> None:
    """A named source is stored under today's date."""
    responses.get(
        SOURCES[SourceName.BUSES].url, body=make_feed().read_bytes(),
    )
    assert main(['--data', str(tmp_path), 'fetch', 'buses']) == 0
    folder = tmp_path / 'sources' / 'buses'
    assert [path.name for path in folder.iterdir()] == [
        f'{date.today()}.zip',
    ]


@responses.activate
def test_main_fetch_warns_when_old_copy_kept(
    tmp_path: Path,
    make_feed: Callable[..., Path],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Keeping the old copy is a warning, not a failure."""
    arguments = ['--data', str(tmp_path)]
    adopted = main([
        *arguments, 'adopt', 'buses', str(make_feed()),
        '--date', '2026-12-20',
    ])
    assert adopted == 0
    responses.get(
        SOURCES[SourceName.BUSES].url, status=HTTPStatus.BAD_GATEWAY,
    )
    assert main([*arguments, 'fetch', 'buses']) == 0
    assert [record.levelname for record in caplog.records] == ['WARNING']


@responses.activate
def test_main_fetch_tries_every_source(tmp_path: Path) -> None:
    """With no names every source is tried, even after one fails."""
    for source in SOURCES.values():
        responses.get(source.url, status=HTTPStatus.BAD_GATEWAY)
    assert main(['--data', str(tmp_path), 'fetch']) == 1
    assert len(responses.calls) == len(SourceName)


def test_main_adopt_stores_dated_copy(
    tmp_path: Path, make_feed: Callable[..., Path],
) -> None:
    """An adopted file goes under the date given."""
    assert main([
        '--data', str(tmp_path), 'adopt', 'buses', str(make_feed()),
        '--date', '2026-12-20',
    ]) == 0
    assert (tmp_path / 'sources' / 'buses' / '2026-12-20.zip').is_file()


def test_main_adopt_bad_file(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """A refused file gives a failure code and a message."""
    path = tmp_path / 'bad.zip'
    path.write_bytes(b'not a zip')
    assert main([
        '--data', str(tmp_path), 'adopt', 'buses', str(path),
        '--date', '2026-12-20',
    ]) == 1
    assert 'buses' in caplog.text


def test_main_unknown_source(tmp_path: Path) -> None:
    """A name that is not a source is a usage error."""
    with pytest.raises(SystemExit):
        main(['--data', str(tmp_path), 'fetch', 'rail'])


def test_main_base_writes_tables(tmp_path: Path, south_pbf: Path) -> None:
    """The base command writes the layers and the places."""
    arguments = ['--data', str(tmp_path), '--config', str(CONFIG)]
    assert main([
        *arguments, 'adopt', 'osm', str(south_pbf), '--date', '2026-12-23',
    ]) == 0
    assert main([*arguments, 'base']) == 0
    base = gpd.read_parquet(tmp_path / 'build' / 'base.parquet')
    assert 'guideway' in base['layer'].tolist()
    places = gpd.read_parquet(tmp_path / 'build' / 'places.parquet')
    assert 'CMS' in places['crs_code'].tolist()


def test_main_base_nothing_stored(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """With no extract the base command fails with a message."""
    assert main([
        '--data', str(tmp_path), '--config', str(CONFIG), 'base',
    ]) == 1
    assert 'osm: nothing stored' in caplog.text


def test_main_streets_writes_table(tmp_path: Path, south_pbf: Path) -> None:
    """The streets command writes the street edges."""
    arguments = ['--data', str(tmp_path), '--config', str(CONFIG)]
    assert main([
        *arguments, 'adopt', 'osm', str(south_pbf), '--date', '2026-12-23',
    ]) == 0
    assert main([*arguments, 'streets']) == 0
    streets = gpd.read_parquet(tmp_path / 'build' / 'streets.parquet')
    assert 'bus_guideway' in streets['kind'].tolist()


def test_main_streets_nothing_stored(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """With no extract the streets command fails with a message."""
    assert main([
        '--data', str(tmp_path), '--config', str(CONFIG), 'streets',
    ]) == 1
    assert 'osm: nothing stored' in caplog.text
