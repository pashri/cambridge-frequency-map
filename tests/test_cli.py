"""Tests for the command line."""
import json
import shutil
from collections.abc import Callable
from datetime import date
from http import HTTPStatus
from pathlib import Path
from typing import Final

import geopandas as gpd
import pandas as pd
import pytest
import responses

from cfm.cli import main
from cfm.relations import Relation, Verdict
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


@pytest.fixture
def _stored(
    tmp_path: Path, south_pbf: Path, buses_zip: Path, naptan_csv: Path,
) -> None:
    """Store a copy of every source.

    Parameters
    ----------
    tmp_path : Path
        Folder of the data.
    south_pbf : Path
        A piece of OpenStreetMap.
    buses_zip : Path
        A piece of the bus timetable.
    naptan_csv : Path
        Its stops in NaPTAN.
    """
    for name, path in (
        ('osm', south_pbf), ('buses', buses_zip), ('naptan', naptan_csv),
    ):
        assert main([
            '--data', str(tmp_path), 'adopt', name, str(path),
            '--date', '2026-12-23',
        ]) == 0


@pytest.mark.usefixtures('_stored')
def test_main_timetable_writes_tables(tmp_path: Path) -> None:
    """The timetable command writes the patterns, stops and week."""
    assert main([
        '--data', str(tmp_path), '--config', str(CONFIG), 'timetable',
    ]) == 0
    build = tmp_path / 'build'
    week = json.loads((build / 'week.json').read_text(encoding='utf-8'))
    assert week == {
        'monday': '2027-01-04',
        'feed_version': '20261223_053954',
        'extract_time': '2026-12-22T21:21:12Z',
    }
    patterns = pd.read_parquet(build / 'patterns.parquet')
    stops = gpd.read_parquet(build / 'stops.parquet')
    assert set(patterns['stops'].explode()) <= set(stops['stop_id'])
    assert stops.columns.tolist() == [
        'stop_id', 'name', 'bearing', 'geometry',
    ]


@pytest.mark.usefixtures('_stored')
def test_main_timetable_named_week(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """Any day names its week, which is used with a warning."""
    assert main([
        '--data', str(tmp_path), '--config', str(CONFIG), 'timetable',
        '--week', '2027-02-18',
    ]) == 0
    text = (tmp_path / 'build' / 'week.json').read_text(encoding='utf-8')
    assert json.loads(text)['monday'] == '2027-02-15'
    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.levelname == 'WARNING'
    ]
    assert len(warnings) == 1
    assert 'not in term' in warnings[0]


@pytest.mark.usefixtures('_stored')
@pytest.mark.parametrize(
    ('day', 'monday'),
    [
        ('2026-12-24', '2026-12-21'),
        ('2027-10-04', '2027-10-04'),
        ('2028-06-08', '2028-06-05'),
    ],
)
def test_main_timetable_week_not_covered(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, day: str, monday: str,
) -> None:
    """A week the feed does not cover is refused and changes no table."""
    arguments = [
        '--data', str(tmp_path), '--config', str(CONFIG), 'timetable',
    ]
    assert main(arguments) == 0
    build = tmp_path / 'build'
    before = {path.name: path.read_bytes() for path in build.iterdir()}
    caplog.clear()
    assert main([*arguments, '--week', day]) == 1
    assert [record.levelname for record in caplog.records] == ['ERROR']
    for text in (monday, '2026-12-23', '2027-10-03'):
        assert text in caplog.text
    assert before == {
        path.name: path.read_bytes() for path in build.iterdir()
    }


@pytest.mark.usefixtures('_stored')
def test_main_timetable_last_week_covered(tmp_path: Path) -> None:
    """A week that ends on the feed's last day is used."""
    assert main([
        '--data', str(tmp_path), '--config', str(CONFIG), 'timetable',
        '--week', '2027-10-03',
    ]) == 0


@pytest.mark.usefixtures('_stored')
def test_main_timetable_no_normal_week(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """With no normal week the command fails and points to --week."""
    config = tmp_path / 'config'
    config.mkdir()
    shutil.copy(CONFIG / 'map.toml', config)
    (config / 'terms.toml').write_text(
        'terms = []\nbreaks = []\n', encoding='utf-8',
    )
    assert main([
        '--data', str(tmp_path), '--config', str(config), 'timetable',
    ]) == 1
    assert '--week' in caplog.text


def test_main_timetable_nothing_stored(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """With no sources the timetable command fails with a message."""
    assert main([
        '--data', str(tmp_path), '--config', str(CONFIG), 'timetable',
    ]) == 1
    assert 'nothing stored' in caplog.text


@pytest.mark.usefixtures('_stored')
def test_main_paths_writes_tables(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """The paths command fits every pattern and warns of old overrides."""
    config = tmp_path / 'config'
    shutil.copytree(CONFIG, config)
    (config / 'overrides.toml').write_text(
        '[[via]]\noperator = "WHIP"\nroute = "U1"\nfrom = "OLD"\n'
        'to = "GONE"\npoints = [[544870, 257790]]\nnote = ""\n',
        encoding='utf-8',
    )
    arguments = ['--data', str(tmp_path), '--config', str(config)]
    for command in ('streets', 'timetable', 'paths'):
        assert main([*arguments, command]) == 0
    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.levelname == 'WARNING'
    ]
    assert len(warnings) == 1
    assert 'WHIP:U1' in warnings[0] and 'OLD' in warnings[0]
    build = tmp_path / 'build'
    patterns, streets, steps, calls, checks = (
        pd.read_parquet(build / f'{name}.parquet')
        for name in ('patterns', 'streets', 'steps', 'calls', 'checks')
    )
    assert checks['pattern_id'].tolist() == patterns['pattern_id'].tolist()
    assert set(checks['source']) == {'shape', 'streets'}
    assert set(checks['verdict']) <= set(Verdict)
    assert not steps.empty and not calls.empty
    assert set(steps['edge_id']) <= set(streets['edge_id'])


@pytest.mark.usefixtures('_stored')
def test_main_paths_checks_relations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each pattern is checked against the relations of its own route."""
    arguments = ['--data', str(tmp_path), '--config', str(CONFIG)]
    for command in ('streets', 'timetable'):
        assert main([*arguments, command]) == 0
    build = tmp_path / 'build'
    streets = pd.read_parquet(build / 'streets.parquet')
    relation = Relation(
        osm_id=7,
        ref='U1',
        operator='Whippet',
        ways=frozenset(streets['way_id']),
        complete=True,
    )
    monkeypatch.setattr('cfm.cli.read_relations', lambda *, path: [relation])
    assert main([*arguments, 'paths']) == 0
    checks = pd.read_parquet(build / 'checks.parquet').merge(
        pd.read_parquet(build / 'patterns.parquet'), on='pattern_id',
    )
    checked = checks['operator'].eq('WHIP') & checks['route'].eq('U1')
    assert set(checks.loc[checked, 'verdict']) == {'agrees'}
    assert set(checks.loc[checked, 'agreement']) == {1}
    assert set(checks.loc[~checked, 'verdict']) == {'unchecked'}


@pytest.mark.usefixtures('_stored')
def test_main_paths_bad_overrides(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """An unknown key in the overrides fails with a message."""
    config = tmp_path / 'config'
    shutil.copytree(CONFIG, config)
    (config / 'overrides.toml').write_text(
        '[[via]]\nshape_id = "9"\n', encoding='utf-8',
    )
    arguments = ['--data', str(tmp_path), '--config', str(config)]
    for command, code in (('streets', 0), ('timetable', 0), ('paths', 1)):
        assert main([*arguments, command]) == code
    assert 'unknown via 1 shape_id' in caplog.text
