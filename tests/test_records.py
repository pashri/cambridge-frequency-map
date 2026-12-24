"""Tests for the records of what a table was made from."""
from pathlib import Path

import pytest

from cfm.config import ConfigError
from cfm.records import digests, stale, take_record, write_record


def test_digests_by_file_name(tmp_path: Path) -> None:
    """Each file name has the SHA-256 of the file's bytes."""
    path = tmp_path / 'a.txt'
    path.write_bytes(b'abc')
    assert digests(paths=[path]) == {
        'a.txt': 'ba7816bf8f01cfea414140de5dae2223'
        'b00361a396177a9cb410ff61f20015ad',
    }


def test_take_record_missing_file(tmp_path: Path) -> None:
    """A file that is not there is named."""
    path = tmp_path / 'gone.toml'
    with pytest.raises(ConfigError) as error:
        take_record(paths=[path])
    assert str(error.value) == f'{path}: No such file or directory'


def test_write_record_is_read_by_stale(tmp_path: Path) -> None:
    """A record is not stale until a file changes or is swapped."""
    record, path, other = (tmp_path / name for name in 'rab')
    path.write_bytes(b'abc')
    other.write_bytes(b'abc')
    write_record(record=take_record(paths=[path]), path=record)
    assert not stale(record=record, paths=[path])
    assert stale(record=record, paths=[other])
    path.write_bytes(b'abd')
    assert stale(record=record, paths=[path])
