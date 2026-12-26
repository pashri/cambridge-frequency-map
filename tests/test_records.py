"""Tests for the records of what a table was made from."""
from pathlib import Path

import pytest

from cfm.config import ConfigError
from cfm.records import digests, recording, stale, take_record
from cfm.settings import InsetSettings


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


def test_take_record_of_groups(tmp_path: Path) -> None:
    """A group has an entry of its own that changes with its values."""
    path = tmp_path / 'a.txt'
    path.write_bytes(b'abc')
    one, other = (
        take_record(paths=[path], groups={
            'insets': InsetSettings(
                scale=scale, centre=(0, 0, 1, 1), station=(0, 0, 1, 1),
                hospital=(0, 0, 1, 1),
            ),
        })
        for scale in (1, 2)
    )
    assert list(one) == ['a.txt', '[insets]']
    assert one['a.txt'] == other['a.txt']
    assert one['[insets]'] != other['[insets]']


def test_recording_is_read_by_stale(tmp_path: Path) -> None:
    """A record is stale when it is of other digests."""
    path = tmp_path / 'record.json'
    with recording(record={'a': '1'}, path=path):
        assert stale(path=path, record={'a': '1'})
    assert not stale(path=path, record={'a': '1'})
    assert stale(path=path, record={'a': '2'})
    assert stale(path=path, record={'b': '1'})


def test_recording_a_run_that_fails(tmp_path: Path) -> None:
    """When writing the tables fails, not even the old record is left."""
    path = tmp_path / 'record.json'
    with recording(record={'a': '1'}, path=path):
        pass
    with pytest.raises(OSError, match='full'):
        with recording(record={'a': '1'}, path=path):
            raise OSError('full')
    assert not path.exists()


@pytest.mark.parametrize('data', [b'', b'{"a": "1', b'\xff', b'[]'])
def test_stale_damaged_record(tmp_path: Path, data: bytes) -> None:
    """A record that cannot be read is stale."""
    path = tmp_path / 'record.json'
    path.write_bytes(data)
    assert stale(path=path, record={'a': '1'})
