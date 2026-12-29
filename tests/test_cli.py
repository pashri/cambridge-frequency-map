"""Tests for the command line."""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from datetime import date
from http import HTTPStatus
from pathlib import Path
from typing import Final
from zipfile import ZipFile

import geopandas as gpd
import pandas as pd
import pytest
import responses
from conftest import warnings_in

from cfm.cli import main
from cfm.proof import VIA_BLOCK
from cfm.relations import Relation, Verdict
from cfm.sources import SOURCES, SourceName

CONFIG: Final[Path] = Path(__file__).parents[1] / 'config'
CONFIG_FILES: Final[tuple[str, ...]] = (
    'map.toml', 'terms.toml', 'overrides.toml', 'layout.toml', 'labels.toml',
    'edge.toml', 'landmarks.toml', 'icons.toml',
)


def other_warnings(*, caplog: pytest.LogCaptureFixture) -> list[str]:
    """List the warnings but those about names and the words round the map.

    Parameters
    ----------
    caplog : pytest.LogCaptureFixture
        What was logged.

    Returns
    -------
    list[str]
        The other warnings.
    """
    return [
        warning
        for warning in warnings_in(caplog=caplog)
        if not any(
            words in warning
            for words in (
                'no room to name', 'edge.toml', 'poster.toml',
                'run all the way', 'landmarks not in',
                'icons not in', 'no room for the icons',
            )
        )
    ]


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
    assert 'osm: nothing stored; run cfm fetch' in caplog.text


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
    assert 'osm: nothing stored; run cfm fetch' in caplog.text


@pytest.mark.usefixtures('_stored')
def test_main_timetable_writes_tables(tmp_path: Path) -> None:
    """The timetable command writes the patterns, times, stops and week."""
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
    times = pd.read_parquet(build / 'times.parquet')
    assert set(patterns['stops'].explode()) <= set(stops['stop_id'])
    assert set(times['pattern_id']) == set(patterns['pattern_id'])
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
    assert 'nothing stored; run cfm fetch' in caplog.text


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


def test_paths_refuses_another_feed(
    tmp_path: Path,
    fitted_store: list[str],
    buses_zip: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Shapes of a newer feed are not used for an older timetable."""
    newer = tmp_path / 'sources' / 'buses' / '2026-12-30.zip'
    with ZipFile(buses_zip) as old, ZipFile(newer, 'w') as new:
        for name in old.namelist():
            new.writestr(name, old.read(name).replace(
                b'20261223_053954', b'20261230_053954',
            ))
    before = files_in(folder=tmp_path / 'build')
    caplog.clear()
    assert main([*fitted_store, 'paths']) == 1
    assert [record.getMessage() for record in caplog.records] == [
        'the timetable is from another feed than the newest download; '
        'run cfm timetable',
    ]
    assert files_in(folder=tmp_path / 'build') == before
    for command in ('timetable', 'paths'):
        assert main([*fitted_store, command]) == 0


@pytest.fixture
def counted_store(fitted_store: list[str]) -> list[str]:
    """Run every command that comes before the drawings.

    Parameters
    ----------
    fitted_store : list[str]
        Arguments that point to the small sources and their tables.

    Returns
    -------
    list[str]
        What goes before the name of a command.
    """
    for command in ('network', 'counts'):
        assert main([*fitted_store, command]) == 0
    return fitted_store


def test_draw_writes_every_file(
    tmp_path: Path, counted_store: list[str],
) -> None:
    """The map has every route that is on a street, and has two insets."""
    assert main([*counted_store, 'draw']) == 0
    out = tmp_path / 'out'
    assert {path.name for path in out.glob('*.svg')} == {
        'map.svg', 'centre.svg', 'station.svg', 'hospital.svg',
        'network.svg', 'poster.svg',
        *(
            f'{view}-{band}.svg'
            for view in ('map', 'centre', 'station', 'hospital')
            for band in ('evening', 'saturday', 'sunday')
        ),
    }
    assert routes_drawn(path=out / 'map-evening.svg') == routes_drawn(
        path=out / 'map.svg',
    )
    words = json.loads((out / 'web.json').read_text(encoding='utf-8'))
    assert {
        key
        for route in words['routes'].values()
        for key in route['stops']
    } <= words['stops'].keys()
    counts = pd.read_parquet(tmp_path / 'build' / 'counts.parquet')
    patterns = pd.read_parquet(tmp_path / 'build' / 'patterns.parquet')
    assert counts['route'].nunique() < len(patterns)
    assert routes_drawn(path=out / 'map.svg') == set(counts['route'])
    assert routes_drawn(path=out / 'hospital.svg')


def routes_drawn(*, path: Path) -> set[str]:
    """List the routes in a drawing.

    Parameters
    ----------
    path : Path
        The drawing.

    Returns
    -------
    set[str]
        The routes of all its lines.
    """
    return {
        route
        for routes in re.findall(
            'data-routes="([^"]*)"', path.read_text(encoding='utf-8'),
        )
        for route in routes.split()
    }


@pytest.mark.parametrize(
    ('table', 'command'), [('steps', 'network'), ('chains', 'counts')],
)
def test_draw_refuses_old_chains(
    *,
    tmp_path: Path,
    counted_store: list[str],
    caplog: pytest.LogCaptureFixture,
    table: str,
    command: str,
) -> None:
    """With a table that changed later, it says what to run."""
    path = tmp_path / 'build' / f'{table}.parquet'
    pd.read_parquet(path).iloc[:-1].to_parquet(path)
    caplog.clear()
    assert main([*counted_store, 'draw']) == 1
    message, = [record.getMessage() for record in caplog.records]
    assert message.endswith(f'; run cfm {command}')
    assert not (tmp_path / 'out' / 'map.svg').exists()


def test_draw_has_the_landmarks(
    tmp_path: Path, config: Path, counted_store: list[str],
) -> None:
    """A landmark has its name and its shape on the map."""
    (config / 'landmarks.toml').write_text(
        '[[landmark]]\nname = "Big Car Park"\nosm = ["Car Park 1"]\n'
        'shape = "outline"\n',
        encoding='utf-8',
    )
    (config / 'icons.toml').write_text(
        '[[icon]]\nkind = "library"\ntags = ["amenity=parking"]\n'
        'osm = ["Car Park 1"]\n',
        encoding='utf-8',
    )
    for command in ('landmarks', 'draw'):
        assert main([*counted_store, command]) == 0
    text = (tmp_path / 'out' / 'hospital.svg').read_text(encoding='utf-8')
    assert 'Car Park</text>' in text
    assert '<g id="landmark"><path' in text
    assert '<title>Car Park 1, library</title>' in text


def test_draw_logs_problems(
    config: Path, fitted_store: list[str], caplog: pytest.LogCaptureFixture,
) -> None:
    """A box that is not where buses go is a warning of its view."""
    (config / 'layout.toml').write_text(
        '[[box]]\nname = "Far"\nlabel = ["Far"]\n'
        'points = [[1, 2]]\nviews = ["centre"]\n',
        encoding='utf-8',
    )
    for command in ('network', 'counts'):
        assert main([*fitted_store, command]) == 0
    caplog.clear()
    assert main([*fitted_store, 'draw']) == 0
    assert other_warnings(caplog=caplog)[:2] == [
        'centre: box "Far": no junction within 60 m of 1, 2',
        'centre: box "Far": not made, its points are at fewer than two '
        'junctions',
    ]


def test_draw_no_order_is_one_line(
    counted_store: list[str],
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the solver runs out of time, the command says so and fails."""
    monkeypatch.setattr('cfm.order.TIME_LIMIT', 0)
    caplog.clear()
    assert main([*counted_store, 'draw']) == 1
    assert [record.levelname for record in caplog.records] == ['ERROR']


def test_draw_same_for_any_hash_seed(
    tmp_path: Path, counted_store: list[str],
) -> None:
    """The drawings do not depend on how Python hashes text."""
    drawn = []
    for seed in ('1', '2'):
        subprocess.run(
            [
                sys.executable, '-c',
                'import sys; from cfm.cli import main; '
                'sys.exit(main(sys.argv[1:]))',
                *counted_store, 'draw',
            ],
            env={**os.environ, 'PYTHONHASHSEED': seed},
            check=True,
            timeout=120,
        )
        drawn.append(files_in(folder=tmp_path / 'out'))
    assert 'hospital.svg' in drawn[0]
    assert drawn[0] == drawn[1]


@pytest.mark.usefixtures('_stored')
def test_main_proof_writes_page(tmp_path: Path) -> None:
    """The proof command writes a page within the extent of the settings."""
    arguments = ['--data', str(tmp_path), '--config', str(CONFIG)]
    for command in ('base', 'streets', 'timetable', 'paths', 'proof'):
        assert main([*arguments, command]) == 0
    folder = tmp_path / 'out' / 'proof'
    text = (folder / 'index.html').read_text(encoding='utf-8')
    assert 'id="WHIP-U1"' in text
    assert (folder / 'WHIP-U1-1.svg').is_file()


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


def files_in(*, folder: Path) -> dict[str, bytes]:
    """Read every file in a folder and the folders in it.

    Parameters
    ----------
    folder : Path
        The folder.

    Returns
    -------
    dict[str, bytes]
        Contents by path within the folder.
    """
    return {
        str(path.relative_to(folder)): path.read_bytes()
        for path in sorted(folder.rglob('*'))
        if path.is_file()
    }


def test_build_runs_every_stage(
    tmp_path: Path, small_store: list[str],
) -> None:
    """The build command writes every table, the map and the page."""
    assert main([*small_store, 'build']) == 0
    assert set(files_in(folder=tmp_path / 'build')) == {
        'base.parquet', 'places.parquet', 'landmarks.parquet',
        'icons.parquet', 'landmarks.json', 'streets.parquet',
        'stops.parquet', 'patterns.parquet', 'week.json', 'steps.parquet',
        'calls.parquet', 'checks.parquet', 'times.parquet',
        'nodes.parquet', 'network.parquet', 'chains.parquet',
        'network.json', 'counts.parquet', 'counts.json', 'base.json',
        'streets.json', 'timetable.json', 'paths.json',
    }
    assert {
        'map.svg', 'centre.svg', 'station.svg', 'hospital.svg',
        'network.svg', 'poster.svg',
        'proof/index.html', 'proof/WHIP-U1-1.svg',
    } <= set(files_in(folder=tmp_path / 'out'))
    checks = pd.read_parquet(tmp_path / 'build' / 'checks.parquet')
    assert set(checks['verdict']) == {'unchecked'}


def test_build_twice_same_output(
    tmp_path: Path, small_store: list[str],
) -> None:
    """A second build gives the same files, byte for byte."""
    assert main([*small_store, 'build']) == 0
    first = files_in(folder=tmp_path)
    shutil.rmtree(tmp_path / 'build')
    shutil.rmtree(tmp_path / 'out')
    assert main([*small_store, 'build']) == 0
    assert files_in(folder=tmp_path) == first


def test_trains_only_in_the_private_folder(
    tmp_path: Path, small_store: list[str], make_feed: Callable[..., Path],
) -> None:
    """The drawings with trains are apart, and the others do not change."""
    assert main([*small_store, 'build']) == 0
    public = files_in(folder=tmp_path / 'out')
    feed = make_feed(
        stops='stop_id,stop_code,stop_name\na,CBG,Cambridge\nb,ELY,Elm\n',
        routes='route_id,agency_id,route_type\nR,X,2\n',
        trips='trip_id,route_id,service_id\n1,R,s\n',
        stop_times='trip_id,departure_time,stop_id,stop_sequence\n'
        '1,11:00:00,a,1\n1,12:00:00,b,2\n',
        calendar='service_id,monday,tuesday,wednesday,thursday,friday,'
        'saturday,sunday,start_date,end_date\n'
        's,1,1,1,1,1,1,1,20260101,20271231\n',
        calendar_dates=None,
    )
    assert main([*small_store, 'trains', str(feed)]) == 0
    after = files_in(folder=tmp_path / 'out')
    private = {name for name in after if name.startswith('private/')}
    assert private == {
        'private/map.svg', 'private/centre.svg', 'private/station.svg',
        'private/hospital.svg',
    }
    assert {
        name: text for name, text in after.items() if name not in private
    } == public
    assert not any(b'id="trains"' in text for text in public.values())
    assert all(b'id="trains"' in after[name] for name in private)


def test_trains_timetable_is_no_good(
    tmp_path: Path,
    small_store: list[str],
    make_feed: Callable[..., Path],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """No timetable, or one of another week, is an error."""
    assert main([*small_store, 'build']) == 0
    assert main([*small_store, 'trains', str(tmp_path / 'none.zip')]) == 1
    assert 'is not a file' in caplog.text
    assert main([*small_store, 'trains', str(make_feed())]) == 1
    assert 'trains: none in the week of' in caplog.text
    assert not (tmp_path / 'out' / 'private').exists()


def test_build_named_week(tmp_path: Path, small_store: list[str]) -> None:
    """Any day names the week that is built."""
    assert main([*small_store, 'build', '--week', '2027-01-20']) == 0
    text = (tmp_path / 'build' / 'week.json').read_text(encoding='utf-8')
    assert json.loads(text)['monday'] == '2027-01-18'
    page = tmp_path / 'out' / 'proof' / 'index.html'
    assert '2027-01-18' in page.read_text(encoding='utf-8')


def test_build_week_not_covered(
    tmp_path: Path,
    small_store: list[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A week the feed does not cover is refused before any stage runs."""
    assert main([*small_store, 'build', '--week', '2028-06-08']) == 1
    assert [record.levelname for record in caplog.records] == ['ERROR']
    assert '2028-06-05' in caplog.text
    assert not files_in(folder=tmp_path / 'build')
    assert not (tmp_path / 'out').exists()


def test_build_no_normal_week(
    tmp_path: Path,
    small_store: list[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """With no normal week the build fails and points to --week."""
    config = tmp_path / 'config'
    shutil.copytree(CONFIG, config)
    (config / 'terms.toml').write_text(
        'terms = []\nbreaks = []\n', encoding='utf-8',
    )
    assert main([*small_store, '--config', str(config), 'build']) == 1
    assert '--week' in caplog.text
    assert not files_in(folder=tmp_path / 'build')


@responses.activate
def test_build_refresh_uses_downloads(
    tmp_path: Path, south_pbf: Path, buses_zip: Path, naptan_csv: Path,
) -> None:
    """With --refresh the sources are downloaded and then built from."""
    for name, path in (
        (SourceName.OSM, south_pbf),
        (SourceName.BUSES, buses_zip),
        (SourceName.NAPTAN, naptan_csv),
    ):
        responses.get(SOURCES[name].url, body=path.read_bytes())
    assert main([
        '--data', str(tmp_path), '--config', str(CONFIG),
        'build', '--refresh',
    ]) == 0
    assert (tmp_path / 'out' / 'map.svg').is_file()


@responses.activate
def test_build_refresh_failed_download(
    tmp_path: Path,
    small_store: list[str],
    config: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A failed download is a warning, and the stored copy is built."""
    for name in ('overrides.toml', 'layout.toml'):
        (config / name).write_text('', encoding='utf-8')
    for source in SOURCES.values():
        responses.get(source.url, status=HTTPStatus.BAD_GATEWAY)
    arguments = [*small_store, '--config', str(config)]
    assert main([*arguments, 'build', '--refresh']) == 0
    warnings = other_warnings(caplog=caplog)
    assert len(warnings) == len(SourceName)
    assert all('kept 2026-12-23' in warning for warning in warnings)
    assert (tmp_path / 'out' / 'map.svg').is_file()


@responses.activate
def test_build_refresh_nothing_stored(tmp_path: Path) -> None:
    """A failed download with no stored copy stops the build."""
    for source in SOURCES.values():
        responses.get(source.url, status=HTTPStatus.BAD_GATEWAY)
    assert main([
        '--data', str(tmp_path), '--config', str(CONFIG),
        'build', '--refresh',
    ]) == 1
    assert not (tmp_path / 'build').exists()


def test_main_command_without_a_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A command that has no stage is an error, not a silent success."""
    parser = argparse.ArgumentParser()
    parser.set_defaults(command='later', data=tmp_path, config=CONFIG)
    monkeypatch.setattr('cfm.cli._parser', lambda: parser)
    with pytest.raises(ValueError, match='later'):
        main([])


@pytest.mark.parametrize(
    ('command', 'needed'),
    [
        ('paths', ['streets', 'timetable']),
        ('network', ['base', 'streets', 'timetable', 'paths']),
        (
            'counts',
            ['base', 'streets', 'timetable', 'paths', 'network'],
        ),
        (
            'draw',
            [
                'base', 'landmarks', 'streets', 'timetable', 'paths',
                'network', 'counts',
            ],
        ),
        ('proof', ['base', 'streets', 'timetable', 'paths']),
    ],
)
def test_stage_without_its_input(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    command: str,
    needed: list[str],
) -> None:
    """A stage names each command to run first."""
    assert main([
        '--data', str(tmp_path), '--config', str(CONFIG), command,
    ]) == 1
    messages = [record.getMessage() for record in caplog.records]
    assert [text.partition('; run ')[2] for text in messages] == [
        f'cfm {name}' for name in needed
    ]


def test_stage_without_one_table(
    tmp_path: Path,
    small_store: list[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Only the command of the missing table is named."""
    assert main([*small_store, 'build']) == 0
    (tmp_path / 'build' / 'stops.parquet').unlink()
    caplog.clear()
    assert main([*small_store, 'draw']) == 1
    assert [record.getMessage() for record in caplog.records] == [
        'draw: no stops.parquet; run cfm timetable',
    ]


@pytest.mark.parametrize('name', CONFIG_FILES)
@pytest.mark.parametrize(
    ('text', 'problem'),
    [
        pytest.param(b'good = 1\nbad = = 2\n', 'line 2', id='two signs'),
        pytest.param(VIA_BLOCK.encode(), 'line 6', id='empty override'),
        pytest.param(b'note = "\xe9"\n', 'utf-8', id='not UTF-8'),
    ],
)
def test_build_broken_toml(
    *,
    tmp_path: Path,
    config: Path,
    caplog: pytest.LogCaptureFixture,
    name: str,
    text: bytes,
    problem: str,
) -> None:
    """A file that is not TOML is one line with its path and the reason."""
    (config / name).write_bytes(text)
    assert main([
        '--data', str(tmp_path), '--config', str(config), 'build',
    ]) == 1
    message, = [record.getMessage() for record in caplog.records]
    assert message.startswith(f'{config / name}: ')
    assert problem in message and '\n' not in message


@pytest.mark.parametrize('name', CONFIG_FILES)
def test_build_missing_config_file(
    tmp_path: Path,
    config: Path,
    caplog: pytest.LogCaptureFixture,
    name: str,
) -> None:
    """A settings file that is not there is named."""
    (config / name).unlink()
    assert main([
        '--data', str(tmp_path), '--config', str(config), 'build',
    ]) == 1
    assert [record.getMessage() for record in caplog.records] == [
        f'{config / name}: No such file or directory',
    ]


@pytest.mark.parametrize('command', ['base', 'streets', 'timetable', 'build'])
def test_main_wrong_config_folder(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, command: str,
) -> None:
    """A wrong folder of settings gives the path that was tried."""
    assert main([
        '--data', str(tmp_path), '--config', str(tmp_path / 'no'), command,
    ]) == 1
    assert [record.getMessage() for record in caplog.records] == [
        f'{tmp_path / "no" / "map.toml"}: No such file or directory',
    ]


def test_build_mistyped_setting(
    tmp_path: Path, config: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """A mistyped key is named with its table and its file."""
    path = config / 'map.toml'
    text = path.read_text(encoding='utf-8')
    path.write_text(text.replace('kerb =', 'curb ='), encoding='utf-8')
    assert main([
        '--data', str(tmp_path), '--config', str(config), 'build',
    ]) == 1
    assert [record.getMessage() for record in caplog.records] == [
        f'{path}: unknown stops.curb, missing stops.kerb',
    ]


def test_build_bad_overrides_changes_no_table(
    tmp_path: Path,
    config: Path,
    small_store: list[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A mistake in the overrides is found before any table is written."""
    path = config / 'overrides.toml'
    path.write_text('[via]\noperator = "WHIP"\n', encoding='utf-8')
    arguments = [*small_store, '--config', str(config), 'build']
    assert main(arguments) == 1
    assert not files_in(folder=tmp_path / 'build')
    assert main([*small_store, 'build']) == 0
    before = files_in(folder=tmp_path / 'build')
    caplog.clear()
    assert main([*arguments, '--week', '2027-01-20']) == 1
    assert files_in(folder=tmp_path / 'build') == before
    assert [record.getMessage() for record in caplog.records] == [
        f'{path}: via is not a list of [[via]] tables',
    ]


@pytest.mark.parametrize('command', ['network', 'draw', 'proof'])
@pytest.mark.parametrize(
    ('table', 'problem'),
    [
        ('patterns', 'tables of paths are'),
        ('checks', 'stop patterns'),
        ('streets', 'tables of paths are'),
    ],
)
def test_stage_with_tables_of_different_runs(
    *,
    tmp_path: Path,
    small_store: list[str],
    caplog: pytest.LogCaptureFixture,
    command: str,
    table: str,
    problem: str,
) -> None:
    """Paths of another week or other streets are refused, not drawn."""
    for name in (
        'base', 'landmarks', 'streets', 'timetable', 'paths', 'network',
        'counts',
    ):
        assert main([*small_store, name]) == 0
    build = tmp_path / 'build'
    path = build / f'{table}.parquet'
    if table == 'streets':
        streets = gpd.read_parquet(path)
        used = pd.read_parquet(build / 'steps.parquet')['edge_id'].iloc[0]
        streets[streets['edge_id'] != used].to_parquet(path)
    else:
        pd.read_parquet(path).iloc[1:].to_parquet(path)
    before = files_in(folder=tmp_path)
    caplog.clear()
    assert main([*small_store, command]) == 1
    message, = [record.getMessage() for record in caplog.records]
    assert problem in message and message.endswith('; run cfm paths')
    assert files_in(folder=tmp_path) == before


@pytest.mark.parametrize(
    ('route', 'leg', 'problem'),
    [
        (
            '75',
            ('0500CCITY060', '0500CCITY036'),
            'no street near (257790, 544870)',
        ),
        (
            '18',
            ('0500SFENN003', '0500STEVE017'),
            'not used, as the leg is off the map or has no way through',
        ),
    ],
)
def test_build_names_unusable_override(
    *,
    small_store: list[str],
    config: Path,
    caplog: pytest.LogCaptureFixture,
    route: str,
    leg: tuple[str, str],
    problem: str,
) -> None:
    """An override that is not used is named once, and the build goes on."""
    start, end = leg
    (config / 'layout.toml').write_text('', encoding='utf-8')
    (config / 'overrides.toml').write_text(
        f'[[via]]\noperator = "A2BR"\nroute = "{route}"\nfrom = "{start}"\n'
        f'to = "{end}"\npoints = [[257790, 544870]]\nnote = ""\n',
        encoding='utf-8',
    )
    assert main([*small_store, '--config', str(config), 'build']) == 0
    assert other_warnings(caplog=caplog) == [
        f'override A2BR:{route} from {start} to {end}: {problem}',
    ]
