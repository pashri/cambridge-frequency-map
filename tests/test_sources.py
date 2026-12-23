"""Tests for the dated store of downloads."""
import io
import logging
import zipfile
from collections.abc import Callable
from dataclasses import replace
from datetime import date
from http import HTTPStatus
from pathlib import Path
from typing import Any, Final

import osmium
import pytest
import requests
import responses
from conftest import zip_tables

from cfm.sources import (
    SOURCES,
    SourceError,
    SourceName,
    adopt,
    fetch,
    gtfs_problems,
    latest,
    naptan_problems,
    osm_problems,
)

DAY: Final[date] = date(2026, 12, 23)
NAPTAN_HEADER: Final[str] = 'ATCOCode,CommonName,Street,Bearing\n'


def _damaged(*, body: bytes) -> bytes:
    """Change bytes inside the first member of a zip.

    Parameters
    ----------
    body : bytes
        The zip.

    Returns
    -------
    bytes
        A zip of the same length whose directory is intact.
    """
    start = body.index(b'agency.txt') + len('agency.txt')
    return body[:start] + b'\xff' * 10 + body[start + 10:]


def _changed(*, body: bytes, mark: bytes, offset: int, value: int) -> bytes:
    """Change one byte of a record in a zip.

    Parameters
    ----------
    body : bytes
        The zip.
    mark : bytes
        Signature of the record. The first one is changed.
    offset : int
        Byte of the record to change.
    value : int
        Its new value.

    Returns
    -------
    bytes
        A zip of the same length.
    """
    place = body.index(mark) + offset
    return body[:place] + bytes([value]) + body[place + 1:]


GOOD_ZIP: Final[bytes] = zip_tables(tables={})
TRUNCATED_ZIP: Final[bytes] = GOOD_ZIP[:len(GOOD_ZIP) // 2]
DAMAGED_ZIP: Final[bytes] = _damaged(body=GOOD_ZIP)
ENTRY_MARK: Final[bytes] = b'PK\x01\x02'
END_MARK: Final[bytes] = b'PK\x05\x06'
NEWER_VERSION_ZIP: Final[bytes] = _changed(
    body=GOOD_ZIP, mark=ENTRY_MARK, offset=6, value=255,
)
ENCRYPTED_ZIP: Final[bytes] = _changed(
    body=GOOD_ZIP, mark=ENTRY_MARK, offset=8, value=1,
)
FAR_DIRECTORY_ZIP: Final[bytes] = _changed(
    body=GOOD_ZIP, mark=END_MARK, offset=19, value=255,
)


@pytest.fixture
def stored(tmp_path: Path) -> Path:
    """Put an older copy of the bus feed in the store.

    Parameters
    ----------
    tmp_path : Path
        The store.

    Returns
    -------
    Path
        The copy.
    """
    path = tmp_path / 'buses' / '2026-12-20.zip'
    path.parent.mkdir()
    path.write_bytes(GOOD_ZIP)
    return path


@pytest.fixture
def tiny_pbf(tmp_path: Path) -> Path:
    """Write an OSM file of two nodes and one way.

    Parameters
    ----------
    tmp_path : Path
        Where the file goes.

    Returns
    -------
    Path
        The file.
    """
    path = tmp_path / 'tiny.osm.pbf'
    with osmium.SimpleWriter(str(path)) as writer:
        for node_id in (1, 2):
            writer.add_node(
                osmium.osm.mutable.Node(
                    id=node_id, location=(0.12, 52.2 + node_id / 1000),
                ),
            )
        writer.add_way(
            osmium.osm.mutable.Way(
                id=1, nodes=[1, 2], tags={'highway': 'primary'},
            ),
        )
    return path


@responses.activate
def test_fetch_stores_dated_copy(
    tmp_path: Path, make_feed: Callable[..., Path],
) -> None:
    """A good download is stored under its date."""
    body = make_feed().read_bytes()
    responses.get(SOURCES[SourceName.BUSES].url, body=body)
    fetched = fetch(store=tmp_path, name=SourceName.BUSES, day=DAY)
    assert fetched.path == tmp_path / 'buses' / '2026-12-23.zip'
    assert fetched.fresh and fetched.problem == ''
    assert fetched.path.read_bytes() == body
    assert list(fetched.path.parent.iterdir()) == [fetched.path]


@responses.activate
def test_fetch_stores_osm(tmp_path: Path, tiny_pbf: Path) -> None:
    """An OSM download passes its check before it has its final name."""
    responses.get(
        SOURCES[SourceName.OSM].url, body=tiny_pbf.read_bytes(),
    )
    fetched = fetch(store=tmp_path, name=SourceName.OSM, day=DAY)
    assert fetched.fresh
    assert fetched.path == tmp_path / 'osm' / '2026-12-23.osm.pbf'


@responses.activate
def test_fetch_keeps_older_copy(tmp_path: Path, stored: Path) -> None:
    """A good download leaves the older copy in place."""
    responses.get(SOURCES[SourceName.BUSES].url, body=GOOD_ZIP)
    fetched = fetch(store=tmp_path, name=SourceName.BUSES, day=DAY)
    assert sorted(stored.parent.iterdir()) == [stored, fetched.path]


@responses.activate
@pytest.mark.parametrize(
    ('reply', 'named'),
    [
        ({'status': HTTPStatus.SERVICE_UNAVAILABLE}, '503'),
        (
            {'body': requests.ConnectionError(
                'GET https://x/?api_key=SECRET',
            )},
            'ConnectionError',
        ),
        ({'body': b'<html>Sorry</html>'}, 'BadZipFile'),
        ({'body': TRUNCATED_ZIP}, 'BadZipFile'),
        ({'body': DAMAGED_ZIP}, 'cannot be read (error)'),
        ({'body': NEWER_VERSION_ZIP}, 'NotImplementedError'),
        ({'body': ENCRYPTED_ZIP}, 'RuntimeError'),
        ({'body': FAR_DIRECTORY_ZIP}, 'OSError'),
        *(
            (
                {'body': _changed(
                    body=DAMAGED_ZIP,
                    mark=ENTRY_MARK,
                    offset=10,
                    value=method,
                )},
                f'agency.txt has compression method {method}',
            )
            for method in (12, 14, 93)
        ),
        ({'body': zip_tables(tables={'trips': None})}, 'trips.txt'),
    ],
)
def test_fetch_keeps_stored_copy(
    tmp_path: Path,
    stored: Path,
    caplog: pytest.LogCaptureFixture,
    reply: dict[str, Any],
    named: str,
) -> None:
    """A failed or bad download leaves the store as it was."""
    before = stored.read_bytes()
    responses.get(SOURCES[SourceName.BUSES].url, **reply)
    fetched = fetch(store=tmp_path, name=SourceName.BUSES, day=DAY)
    assert fetched.path == stored and not fetched.fresh
    assert stored.read_bytes() == before
    assert list(stored.parent.iterdir()) == [stored]
    assert 'buses' in caplog.text
    assert 'SECRET' not in caplog.text and 'http' not in caplog.text
    assert named in fetched.problem
    assert 'SECRET' not in fetched.problem and 'http' not in fetched.problem


def test_urllib3_records_are_not_logged() -> None:
    """A urllib3 warning, which can hold an address, goes nowhere.

    ``caplog`` also listens to loggers that do not propagate, so the root
    logger gets a handler of its own.
    """
    output = io.StringIO()
    handler = logging.StreamHandler(output)
    logging.getLogger().addHandler(handler)
    logging.getLogger('urllib3.connection').warning(
        'Failed to parse headers (url=%s)', 'https://x/?api_key=SECRET',
    )
    logging.getLogger().removeHandler(handler)
    assert output.getvalue() == ''


@responses.activate
def test_fetch_bad_reply_keeps_copy_of_same_day(tmp_path: Path) -> None:
    """A second download on one day cannot spoil the first."""
    responses.get(SOURCES[SourceName.BUSES].url, body=GOOD_ZIP)
    first = fetch(store=tmp_path, name=SourceName.BUSES, day=DAY)
    responses.replace(
        responses.GET, SOURCES[SourceName.BUSES].url, body=TRUNCATED_ZIP,
    )
    second = fetch(store=tmp_path, name=SourceName.BUSES, day=DAY)
    assert second.path == first.path and not second.fresh
    assert first.path.read_bytes() == GOOD_ZIP


@responses.activate
def test_fetch_nothing_stored(tmp_path: Path) -> None:
    """With no copy to fall back on the error hides the address."""
    responses.get(
        SOURCES[SourceName.BUSES].url,
        body=requests.ConnectionError('GET https://x/?api_key=SECRET'),
    )
    with pytest.raises(SourceError, match='buses') as caught:
        fetch(store=tmp_path, name=SourceName.BUSES, day=DAY)
    assert 'http' not in str(caught.value)
    assert caught.value.__cause__ is None
    assert caught.value.__suppress_context__


@responses.activate
def test_fetch_over_size_limit(
    tmp_path: Path, stored: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A download larger than its limit is refused."""
    source = SOURCES[SourceName.BUSES]
    monkeypatch.setitem(
        SOURCES,
        SourceName.BUSES,
        replace(source, size_limit=len(GOOD_ZIP) - 1),
    )
    responses.get(source.url, body=GOOD_ZIP)
    fetched = fetch(store=tmp_path, name=SourceName.BUSES, day=DAY)
    assert fetched.path == stored and not fetched.fresh
    assert 'larger than' in fetched.problem
    assert list(stored.parent.iterdir()) == [stored]


def test_adopt_copies(
    tmp_path: Path, make_feed: Callable[..., Path],
) -> None:
    """An adopted file is copied under its date."""
    original = make_feed()
    path = adopt(
        store=tmp_path, name=SourceName.BUSES, path=original, day=DAY,
    )
    assert path == tmp_path / 'buses' / '2026-12-23.zip'
    assert path.read_bytes() == original.read_bytes()
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.parametrize('body', [TRUNCATED_ZIP, None])
def test_adopt_refuses_bad_file(tmp_path: Path, body: bytes | None) -> None:
    """A file that is damaged or absent is not stored."""
    store = tmp_path / 'store'
    path = tmp_path / 'bad.zip'
    if body is not None:
        path.write_bytes(body)
    with pytest.raises(SourceError, match='buses'):
        adopt(store=store, name=SourceName.BUSES, path=path, day=DAY)
    assert not list(store.rglob('*'))


def test_latest_picks_newest_date(tmp_path: Path) -> None:
    """The newest date wins, whatever else is in the folder."""
    folder = tmp_path / 'buses'
    folder.mkdir()
    for name in (
        '2027-01-02.zip',
        '2026-12-23.zip',
        '2027-02-01.zip.part',
        'notes.zip',
    ):
        (folder / name).touch()
    path = latest(store=tmp_path, name=SourceName.BUSES)
    assert path == folder / '2027-01-02.zip'


def test_latest_nothing_stored(tmp_path: Path) -> None:
    """An empty store is an error that names the source."""
    with pytest.raises(SourceError, match='naptan'):
        latest(store=tmp_path, name=SourceName.NAPTAN)


def test_gtfs_problems_changed_member(tmp_path: Path) -> None:
    """A member that no longer matches its checksum is named."""
    path = tmp_path / 'feed.zip'
    path.write_bytes(
        _damaged(
            body=zip_tables(tables={}, compression=zipfile.ZIP_STORED),
        ),
    )
    assert gtfs_problems(path=path) == ['agency.txt is damaged']


def test_osm_problems_whole_file(tiny_pbf: Path) -> None:
    """A whole file with a way is fine."""
    assert not osm_problems(path=tiny_pbf)


def test_osm_problems_truncated(tmp_path: Path, tiny_pbf: Path) -> None:
    """Half a file is a problem."""
    body = tiny_pbf.read_bytes()
    half = tmp_path / 'half.osm.pbf'
    half.write_bytes(body[:len(body) // 2])
    assert osm_problems(path=half) == ['cannot be read (RuntimeError)']


def test_osm_problems_no_way(tmp_path: Path) -> None:
    """A file with no way in it is a problem."""
    path = tmp_path / 'empty.osm.pbf'
    with osmium.SimpleWriter(str(path)) as writer:
        writer.add_node(osmium.osm.mutable.Node(id=1, location=(0.1, 52.2)))
    assert osm_problems(path=path) == ['no way in the file']


@pytest.mark.parametrize(
    ('body', 'problems'),
    [
        (f'\ufeff{NAPTAN_HEADER}0500CCITY1,Drummer St,,N\n', []),
        (f'{NAPTAN_HEADER}0100BRP1,Temple Meads,,E\n', ['no 0500 stop']),
        ('', ['no ATCOCode, CommonName, Street, Bearing column']),
    ],
)
def test_naptan_problems(
    tmp_path: Path, body: str, problems: list[str],
) -> None:
    """The list needs its columns and a Cambridgeshire stop."""
    path = tmp_path / 'stops.csv'
    path.write_text(body, encoding='utf-8')
    assert naptan_problems(path=path) == problems


def test_naptan_problems_wrong_header(tmp_path: Path) -> None:
    """Missing columns are named."""
    path = tmp_path / 'stops.csv'
    path.write_text('ATCOCode,CommonName\n0500CCITY1,Drummer St\n')
    assert naptan_problems(path=path) == ['no Street, Bearing column']


def test_naptan_problems_not_text(tmp_path: Path) -> None:
    """A file that is not UTF-8 is a problem."""
    path = tmp_path / 'stops.csv'
    path.write_bytes(b'\xff\xfe\x00')
    assert naptan_problems(path=path) == [
        'cannot be read (UnicodeDecodeError)',
    ]
