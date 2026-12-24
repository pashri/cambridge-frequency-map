"""Records of what a table was made from."""
import hashlib
import json
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

from cfm.config import ConfigError

if TYPE_CHECKING:
    from _typeshed import DataclassInstance


def digests(*, paths: Sequence[Path]) -> dict[str, str]:
    """Return a digest of the contents of each file.

    Parameters
    ----------
    paths : Sequence[Path]
        The files. No two have the same name.

    Returns
    -------
    dict[str, str]
        SHA-256 in hexadecimal by file name.
    """
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in paths
    }


def take_record(
    *,
    paths: Sequence[Path],
    groups: Mapping[str, 'DataclassInstance'] | None = None,
) -> dict[str, str]:
    """Return the digests of what a command is about to read.

    Parameters
    ----------
    paths : Sequence[Path]
        The files. No two have the same name.
    groups : Mapping[str, DataclassInstance] | None
        Groups of settings by name.

    Returns
    -------
    dict[str, str]
        The digests by file name, and by name of group in brackets.

    Raises
    ------
    ConfigError
        If a file cannot be opened.
    """
    try:
        record = digests(paths=paths)
    except OSError as error:
        raise ConfigError(f'{error.filename}: {error.strerror}') from error
    for name, group in (groups or {}).items():
        text = json.dumps(asdict(group))
        record[f'[{name}]'] = hashlib.sha256(text.encode()).hexdigest()
    return record


@contextmanager
def recording(*, record: Mapping[str, str], path: Path) -> Iterator[None]:
    """Write a record once the tables that it is of are written.

    Parameters
    ----------
    record : Mapping[str, str]
        The digests.
    path : Path
        A JSON file. An old one is deleted first, so that none is left when
        the tables are only partly written.

    Yields
    ------
    None
        Write the tables here.
    """
    path.unlink(missing_ok=True)
    yield
    path.write_text(f'{json.dumps(record, indent=2)}\n', encoding='utf-8')


def stale(*, path: Path, record: Mapping[str, str]) -> bool:
    """Decide if something has changed since a record was written.

    Parameters
    ----------
    path : Path
        A JSON file from `recording`.
    record : Mapping[str, str]
        The digests as they are now.

    Returns
    -------
    bool
        True when any digest differs, or when the file cannot be read.
    """
    try:
        written = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return True
    return bool(written != record)
