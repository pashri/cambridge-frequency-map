"""Read the files of the config folder."""
import tomllib
from pathlib import Path
from typing import Any


class ConfigError(ValueError):
    """A config file cannot be read, or holds something wrong."""


def read_toml(*, path: Path) -> dict[str, Any]:
    """Read a TOML file.

    Parameters
    ----------
    path : Path
        The file.

    Returns
    -------
    dict[str, Any]
        Its tables and values.

    Raises
    ------
    ConfigError
        If the file cannot be opened or is not TOML. The message has the
        path and, for a mistake in the TOML, its line.
    """
    try:
        return tomllib.loads(path.read_text(encoding='utf-8'))
    except OSError as error:
        raise ConfigError(f'{path}: {error.strerror}') from error
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as error:
        raise ConfigError(f'{path}: {error}') from error
