"""Records of the files that a table was made from."""
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

from cfm.config import ConfigError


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


def take_record(*, paths: Sequence[Path]) -> dict[str, str]:
    """Return the digests of the files that a command is about to read.

    Parameters
    ----------
    paths : Sequence[Path]
        The files. No two have the same name.

    Returns
    -------
    dict[str, str]
        The digests by file name.

    Raises
    ------
    ConfigError
        If a file cannot be opened.
    """
    try:
        return digests(paths=paths)
    except OSError as error:
        raise ConfigError(f'{error.filename}: {error.strerror}') from error


def write_record(*, record: dict[str, str], path: Path) -> None:
    """Write digests as a JSON file.

    Parameters
    ----------
    record : dict[str, str]
        Digests by file name.
    path : Path
        The file.
    """
    path.write_text(f'{json.dumps(record, indent=2)}\n', encoding='utf-8')


def stale(*, record: Path, paths: Sequence[Path]) -> bool:
    """Decide if files have changed since their digests were written.

    Parameters
    ----------
    record : Path
        A JSON file of `digests`.
    paths : Sequence[Path]
        The files that the record is of.

    Returns
    -------
    bool
        True when any digest differs, or when the record is of other files.
    """
    written = json.loads(record.read_text(encoding='utf-8'))
    return bool(written != digests(paths=paths))
